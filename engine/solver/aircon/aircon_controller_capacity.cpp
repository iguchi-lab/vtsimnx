#include <string_view>
#include "core/coupling_options.h"
#include "simulation_error.h"
#include "core/auto_hvac.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/humidity_network.h"
#include "aircon/aircon_controller.h"
#include "aircon/duct_operating_point.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_capacity.h"
#include "aircon/heating_constraint.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_tolerances.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_saturation.h"

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "archenv/include/archenv.h"
#include "core/thermal/thermal_moist_air.h"
#include "utils/utils.h"
#include "acmodel/acmodel.h"
#include "acmodel/duct_central_model.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>


namespace {
double capacitySearchWidthK(double heatDeltaW, double airFlowM3s) {
    const double denom = std::max(
        aircon::tol::kHeatDenom,
        archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * airFlowM3s);
    return std::clamp(2.0 * std::abs(heatDeltaW) / denom, 0.005, 0.25);
}

bool isDirectRoomCapacityUnit(const VertexProperties& unit) {
    return unit.aircon_step.rac_enthalpy_load && !unit.aircon_step.humidity_overcool_hold &&
        (unit.model == "RAC" || unit.model == "CRIEPI") && !unit.set_node.empty() &&
        unit.in_node == unit.set_node && unit.control_mode == AirconControlMode::TemperaturePriority;
}

bool needsHumiditySearch(const VertexProperties& nodeProps, double airFlowRate) {
    return aircon::humidity_control::enabled(nodeProps) && nodeProps.aircon_step.humidity_overcool_hold &&
        nodeProps.aircon_control_state != AirconControlState::CapacityLimited &&
        airFlowRate > aircon::tol::kHasFlowM3s && std::isfinite(nodeProps.aircon_step.humidity_supply_request);
}

bool tryCapacityFlowBoost(VentilationNetwork& ventNetwork, const VertexProperties& nodeProps,
                          OperationMode mode, double equipmentMaxW, double fanFlowRate,
                          bool ductCoolingFallback) {
    const auto flow = aircon::airflow::computeTargetFlowFromProcessedHeat(
        nodeProps, mode, equipmentMaxW, nodeProps.vol_zero, 0.0);
    // A coil-temperature ceiling is NOT the equipment rating.
    // Using that small ceiling here could reduce airflow and
    // turn the requested-temperature retry into an extreme trial.
    // A design-flow command is not the measured PQ operating point.
    // For both sensible and enthalpy runs compare fan speed ratios before relaxing Troom.
    const double threshold = fanFlowRate + aircon::airflow::kCapacityBoostFlowM3s;
    if (!flow || !(ductCoolingFallback || *flow > threshold)) return false;
    aircon::airflow::DuctCentralFlowWrite write;
    write.ratioTol = aircon::airflow::kFanTrialRatioTol;
    write.fixedFlowTolM3s = aircon::airflow::kCircuitFlowTolM3s;
    if (ductCoolingFallback) {
        write.fanUpdate = aircon::airflow::FanSpeedUpdate::IncreaseOnly;
        write.increaseFixedFlowAbove = fanFlowRate;
    }
    return aircon::airflow::applyDuctCentralTargetFlow(
        ventNetwork, nodeProps, mode, *flow, write);
}

aircon::capacity::CapacityBracket humidityCapacityBracket(double setpoint, double excessW, double flow) {
    const double width = capacitySearchWidthK(excessW, flow);
    return {setpoint, std::min(50.0, setpoint + width), false, true};
}

void startNeutralBracket(ThermalNetwork& thermalNetwork, const SimulationConstants& constants,
                         const std::string& airconKey, const VertexProperties& nodeProps,
                         OperationMode mode, double airconTemp,
                         aircon::capacity::CapacityBracketMap& brackets, std::ostream& logs) {
    const bool useNeutral = nodeProps.model == "RAC" ||
        (nodeProps.model == "CRIEPI" && mode == OperationMode::Cooling);
    if (useNeutral && nodeProps.in_node == nodeProps.set_node &&
        nodeProps.control_mode == AirconControlMode::TemperaturePriority &&
        !brackets.count(airconKey)) {
        const double set = nodeProps.current_pre_temp;
        const auto neutral = ThermalSolverLinearDirect::racNeutralTemperature(
            thermalNetwork, airconKey, constants, logs);
        const bool heating = mode == OperationMode::Heating;
        if (neutral && (heating ? set > *neutral : set < *neutral) &&
            (nodeProps.model == "RAC" ||
             aircon::capacity::unsafeCoolingTrial(set, airconTemp, *neutral))) {
            auto& bracket = brackets[airconKey];
            bracket.tLow = std::min(set, *neutral);
            bracket.tHigh = std::max(set, *neutral);
            bracket.interpolate = true;
        }
    }
}

bool usesDuctEnthalpy(const VertexProperties& unit) {
    // The coil heat is an air-side enthalpy balance, independent of the
    // solver and optional active capacity constraints.
    return unit.control_mode == AirconControlMode::TemperaturePriority &&
        unit.in_node != unit.set_node && aircon::airflow::isDuctCentralModel(unit) &&
        (unit.current_mode == AirconRequestedMode::Heating ||
         unit.current_mode == AirconRequestedMode::Cooling);
}

void recordCapacityTrial(const std::string& airconKey, const VertexProperties& nodeProps,
                         double current, std::optional<double> maxHeatCapacity, double fanFlowRate,
                         bool unitAdjusted, std::vector<AirconStateProposal>* outProposals) {
    if (outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.processedHeatW = current;
        if (maxHeatCapacity) {
            proposal.maxCapacityW = *maxHeatCapacity;
            proposal.hasMaxCapacity = true;
        }
        proposal.currentFlowRate = fanFlowRate;
        proposal.proposedFlowRate = fanFlowRate;
        proposal.reasons = unitAdjusted ? AirconRecomputeReason::CapacitySetpointChanged
                                        : AirconRecomputeReason::None;
        outProposals->push_back(std::move(proposal));
    }
}

// A solved duct row owns the setpoint until its full duty changes.
// A separate wet-coil floor or a pending room search still needs the controller.
bool finishDuctCapacityTrial(const std::string& key, const VertexProperties& unit,
                             OperationMode mode, double current, double flow,
                             bool& refresh, std::vector<AirconStateProposal>* proposals,
                             const aircon::capacity::CapacityBracketMap& brackets) {
    std::string source;
    const auto maximum = aircon::capacity::resolveMaxHeatCapacity(unit, mode, source);
    if (!maximum) return false;
    if (std::abs(current - *maximum) > 0.001) {
        refresh = true;
        return true;
    }
    if (!brackets.empty() || !usesDuctEnthalpy(unit) || aircon::humidity_control::enabled(unit) ||
        unit.aircon_control_state != AirconControlState::CapacityLimited ||
        !(std::abs(unit.current_pre_temp - unit.current_requested_pre_temp) > aircon::tol::kSetpointK) ||
        (mode == OperationMode::Cooling && aircon::latent::usesPhysicalCoil(unit))) return false;
    const double target = aircon::capacity::boundedSearchTargetW(*maximum);
    if (aircon::capacity::capacityBand(current, target) != aircon::capacity::CapacityBand::Within)
        return false;
    recordCapacityTrial(key, unit, current, target, flow, false, proposals);
    return true;
}

bool usesRoomEnthalpy(const VertexProperties& nodeProps, bool standardLoads,
                      const char* beta, bool checkEnthalpy, double flow) {
    const bool rac = nodeProps.model == "RAC";
    // Explicit HVAC comparison modes historically included RAC enthalpy
    // even when the active constraints were disabled.
    const bool equipment = (standardLoads && (rac || nodeProps.model == "CRIEPI")) ||
        (rac && beta && beta_coupling::usesHvacLoads(beta));
    return checkEnthalpy && equipment &&
        nodeProps.in_node == nodeProps.set_node &&
        nodeProps.control_mode == AirconControlMode::TemperaturePriority &&
        flow > aircon::tol::kHasFlowM3s;
}

bool canReopenHumiditySearch(const VertexProperties& unit, double flow,
                             const aircon::capacity::CapacityBracketMap& brackets,
                             const std::string& key) {
    return unit.aircon_step.humidity_overcool_hold &&
           unit.aircon_control_state == AirconControlState::CapacityLimited &&
           !brackets.count(key) && flow > aircon::tol::kHasFlowM3s;
}

struct CapacityTrial {
    const VertexProperties& nodeProps;
    OperationMode mode;
    std::size_t runningUnits;
    const aircon::capacity::CapacityBracketMap& brackets;
    const std::string& airconKey;

    bool needsDuctFallback(double current, double rating, bool humidityCalc) const {
        // After releasing the active limit, a slower fan and new return
        // humidity can put a setpoint solution just above the rating. Keep
        // the sequential fallback's entire acceptance band below the cap.
        return (current > rating + 0.001 || brackets.count(airconKey)) &&
            mode == OperationMode::Cooling && runningUnits == 1 &&
            nodeProps.control_mode == AirconControlMode::TemperaturePriority &&
            nodeProps.in_node != nodeProps.set_node && aircon::airflow::isDuctCentralModel(nodeProps) &&
            humidityCalc && aircon::airflow::ductCoolingLimitEnabled();
    }

    bool canUseHeatingResponse(bool serialized, double flow, double lift,
                               double sensibleQ, double latentQ) const {
        return aircon::capacity::heatingResponseEnabled(runningUnits) && !serialized &&
            mode == OperationMode::Heating &&
            nodeProps.current_mode == AirconRequestedMode::Heating &&
            nodeProps.control_mode == AirconControlMode::TemperaturePriority &&
            !aircon::airflow::isDuctCentralModel(nodeProps) &&
            nodeProps.in_node == nodeProps.set_node && !nodeProps.set_node.empty() &&
            !brackets.count(airconKey) &&
            flow > aircon::tol::kHasFlowM3s && lift > 1e-6 &&
            sensibleQ > 0.0 && latentQ == 0.0 && std::isfinite(lift);
    }
};

struct FleetSearch {
    std::vector<std::string> keys;
    bool serialized;
    std::string activeKey;
};

template<class Candidate>
FleetSearch planFleetSearch(ThermalNetwork& thermalNetwork, std::vector<Candidate>& candidates,
                            const aircon::capacity::CapacityBracketMap& brackets) {
    // A serialized capacity search can stop within tolerance at different
    // points when the first room changes. Tie priority to the controlled
    // rooms, not to the spelling of the equipment keys. Keep the existing
    // order for remote controls, mixed fleets and humidity searches.
    const auto directRoom = [&](const Candidate& c) {
        return isDirectRoomCapacityUnit(thermalNetwork.getNode(c.key));
    };
    if (candidates.size() > 1 && std::all_of(candidates.begin(), candidates.end(), directRoom)) {
        std::sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
            const auto& left = thermalNetwork.getNode(a.key).set_node;
            const auto& right = thermalNetwork.getNode(b.key).set_node;
            return left == right ? a.key < b.key : left < right;
        });
    }
    // Keep the first active bracket and freeze the other controls.
    bool anyHumidityHold = false;
    bool multipleRac = candidates.size() > 1;
    std::string firstBracket;
    std::vector<std::string> fleetKeys;
    fleetKeys.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        const auto& state = thermalNetwork.getNode(candidate.key).aircon_step;
        anyHumidityHold = anyHumidityHold || state.humidity_overcool_hold;
        multipleRac = multipleRac && state.rac_enthalpy_load;
        if (firstBracket.empty() && brackets.count(candidate.key))
            firstBracket = candidate.key;
        fleetKeys.push_back(candidate.key);
    }
    const bool serializeCapacitySearch = anyHumidityHold || multipleRac;
    return {std::move(fleetKeys), serializeCapacitySearch, serializeCapacitySearch ? firstBracket : std::string{}};
}
} // namespace

void AirconController::applyCoolingCoilCapacityCeiling(
    const VertexProperties& nodeProps,
    const RuntimeContext& context,
    const aircon::latent::LatentProcessResult& loads,
    std::optional<double>& maxHeatCapacity,
    std::string& sourceLabel) const {
    if (context.operationMode != OperationMode::Cooling) return;
    if (!aircon::humidity_control::enabled(nodeProps) && !aircon::latent::usesPhysicalCoil(nodeProps))
        return;
    // The coldest permitted wet coil also bounds cooling capacity.
    // Feed that bound into the shared capacity search so a large
    // sensible load cannot bypass the coil-temperature limit.
    auto floorData = context.validData;
    floorData.airconTemp = aircon::latent::minimumCoolingOutletTemperature(
        context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_);
    floorData.additionalSupplyXUpperBound = std::numeric_limits<double>::infinity();
    auto floorNode = nodeProps;
    floorNode.control_mode = AirconControlMode::HumidityPriority;
    floorNode.current_pre_rh = std::numeric_limits<double>::quiet_NaN();
    if (aircon::humidity_control::simultaneous(nodeProps))
        floorNode.ac_spec["latent_method"] = "none";
    const double floorSensible = archenv::DENSITY_DRY_AIR * context.airFlowRate *
        archenv::SPECIFIC_HEAT_AIR * std::max(0.0, floorData.indoorTemp - floorData.airconTemp);
    const double coilLimit = aircon::latent::totalHeatCapacity(
        aircon::latent::estimateLatentProcess(floorData, context.operationMode, floorSensible,
            context.airFlowRate, floorNode, moistEnthalpyEnabled_));
    if (coilLimit > aircon::tol::kCoilLimitW && (!maxHeatCapacity || coilLimit < *maxHeatCapacity)) {
        // The watt acceptance band must not permit a temperature
        // below the physical coil floor. Reserve that band inside
        // the coil-derived limit, without changing equipment Qmax.
        maxHeatCapacity = aircon::capacity::boundedSearchTargetW(coilLimit);
        // At the exact physical floor, subtracting and re-adding
        // the watt tolerance can round one ulp below the load.
        // Do not start a room-temperature capacity search for it.
        const double exactFloorRoundoff = 64.0*std::numeric_limits<double>::epsilon()*
            std::max(1.0, coilLimit);
        if (loads.coilTemp >= nodeProps.min_coil_temperature - aircon::tol::kCoilHitK &&
            std::abs(aircon::latent::totalHeatCapacity(loads)-coilLimit) <= exactFloorRoundoff)
            maxHeatCapacity = coilLimit;
        sourceLabel = "min_coil_temperature";
    }
}

void AirconController::rebaseHumiditySearchesExcept(const std::vector<std::string>& fleetKeys,
                                                    const std::string& exceptKey) const {
    for (const auto& key : fleetKeys)
        if (key != exceptKey) timestep_.humiditySearchRebase.insert(key);
}

AirconController::CapacityUnitOutcome AirconController::advanceCapacityLimitSearch(
    ThermalNetwork& thermalNetwork, const SimulationConstants& constants,
    VentilationNetwork& ventNetwork,
    const std::string& airconKey,
    VertexProperties& nodeProps,
    const RuntimeContext& context,
    const aircon::latent::LatentProcessResult& loads,
    bool serializeCapacitySearch, std::size_t runningUnits,
    std::string& capacitySearchKey,
    std::optional<double>& pendingRecovery,
    std::ostream& logs,
    std::vector<AirconStateProposal>* outProposals) const {
    pendingRecovery.reset();
    std::string sourceLabel = "unknown";
    auto maxHeatCapacity = aircon::capacity::resolveMaxHeatCapacity(
        nodeProps, context.operationMode, sourceLabel);
    const auto equipmentMaxHeatCapacity = maxHeatCapacity;
    applyCoolingCoilCapacityCeiling(nodeProps, context, loads, maxHeatCapacity, sourceLabel);
    if (equipmentMaxHeatCapacity && maxHeatCapacity) {
        // Never add the bracket tolerance on top of the equipment rating.
        *maxHeatCapacity = std::min(*maxHeatCapacity,
            aircon::capacity::boundedSearchTargetW(*equipmentMaxHeatCapacity));
        sourceLabel += " (physical search target)";
    }
    const double sensibleQ = std::max(0.0, loads.sensibleHeatCapacity);
    const double latentQ = std::max(0.0, loads.latentHeatCapacity);
    const double current = aircon::latent::totalHeatCapacity(loads);
    // The load and limit stay fixed for this pass. The bracket can change.
    using aircon::capacity::CapacityBand;
    const auto band = maxHeatCapacity ? aircon::capacity::capacityBand(current, *maxHeatCapacity)
                                      : CapacityBand::Invalid;
    auto& brackets = timestep_.capacityLimitBracket;
    const CapacityTrial policy{nodeProps, context.operationMode, runningUnits, brackets, airconKey};
    const bool ductCoolingFallback = maxHeatCapacity && equipmentMaxHeatCapacity &&
        policy.needsDuctFallback(current, *equipmentMaxHeatCapacity, constants.humidityCalc);

    std::ostringstream oss;
    oss << "　" << airconKey << " 最大処理熱量=";
    if (maxHeatCapacity) {
        oss << std::fixed << std::setprecision(2) << *maxHeatCapacity << "W";
        oss << " (" << sourceLabel << " 基準)";
    } else {
        oss << "N/A";
    }
    oss << ", 現在処理熱量(全熱)=" << std::fixed << std::setprecision(2) << current
        << "W (顕熱=" << sensibleQ << "W, 潜熱=" << latentQ << "W)";

    // Re-bracket a settled humidistat near its current capacity root.
    // Other rooms may change the load; retain this unit's constrained
    // humidity boundary while recovering either excess or spare capacity.
    if (band == CapacityBand::Exceeded && canReopenHumiditySearch(nodeProps, context.airFlowRate, brackets, airconKey)) {
        brackets[airconKey] = humidityCapacityBracket(
            nodeProps.current_pre_temp, current - *maxHeatCapacity, context.airFlowRate);
    }
    if (auto it = brackets.find(airconKey); it != brackets.end() && nodeProps.aircon_step.humidity_overcool_hold)
        it->second.interpolate = true;
    bool unitAdjusted = false;
    if (band == CapacityBand::Exceeded) {
        // Moisture can push a previously feasible Newton trial over capacity.
        // Let the direct constraint solve run before changing the setpoint.
        if (thermalNetwork.getLastThermalMethod() == "HVAC-Newton" &&
            ThermalSolverLinearDirect::usesCoolingConstraint(thermalNetwork, airconKey, constants))
            return CapacityUnitOutcome::Adjusted;
        if (!aircon::humidity_control::enabled(nodeProps) &&
            aircon::airflow::isDuctCentralModel(nodeProps) && equipmentMaxHeatCapacity &&
            timestep_.capacityFlowBoost.insert(airconKey).second &&
            tryCapacityFlowBoost(ventNetwork, nodeProps, context.operationMode, *equipmentMaxHeatCapacity,
                                 context.fanFlowRate, ductCoolingFallback)) {
            brackets.erase(airconKey);
            nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            if (outProposals) {
                auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
                proposal.reasons = AirconRecomputeReason::AirflowChanged;
                outProposals->push_back(std::move(proposal));
            }
            writeDomainLog(logs, "空調", "能力判定: 最大側風量で要求設定を再評価 " + airconKey);
            return CapacityUnitOutcome::FlowBoosted;
        }
        if (aircon::humidity_control::enabled(nodeProps) &&
            !brackets.count(airconKey)) {
            brackets[airconKey] = humidityCapacityBracket(
                nodeProps.current_pre_temp, current - *maxHeatCapacity, context.airFlowRate);
        }
        startNeutralBracket(thermalNetwork, constants, airconKey, nodeProps, context.operationMode,
                            context.validData.airconTemp, brackets, logs);
        // Eliminate the heat balance rows from the active constraint
        // Q + (Q / lift) * d(lift)/dTset * deltaTset = Qmax.
        std::optional<double> trial;
        const double lift = context.validData.airconTemp - context.validData.indoorTemp;
        if (policy.canUseHeatingResponse(serializeCapacitySearch, context.airFlowRate, lift, sensibleQ, latentQ)) {
            if (const auto gain = ThermalSolverLinearDirect::heatingLiftResponse(
                    thermalNetwork, airconKey, constants)) {
                trial = nodeProps.current_pre_temp + (*maxHeatCapacity - current) *
                        lift / (sensibleQ * *gain);
            }
        }
        aircon::capacity::applyExceededCapacityAdjustment(
            airconKey, nodeProps, context.operationMode, context.validData.indoorTemp,
            context.airFlowRate, *maxHeatCapacity, current, brackets, oss, unitAdjusted, trial);
    } else if (band == CapacityBand::Spare && brackets.count(airconKey)) {
        aircon::capacity::applyUnderCapacityBracketAdjustment(
            airconKey, nodeProps, context.operationMode, context.validData.indoorTemp,
            context.airFlowRate, *maxHeatCapacity, current, brackets, oss, unitAdjusted);
    } else {
        oss << " → OK";
        // A settled load inside the capacity band closes the search,
        // including when a different controller moved its root.
        if (maxHeatCapacity) brackets.erase(airconKey);
        const bool atRequested = std::abs(nodeProps.current_pre_temp -
            nodeProps.current_requested_pre_temp) <= aircon::tol::kSetpointK;
        if ((nodeProps.aircon_control_state != AirconControlState::CapacityLimited || atRequested) &&
            !brackets.count(airconKey)) {
            if (!nodeProps.aircon_step.humidity_overcool_hold)
                nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        } else if (band == CapacityBand::Spare &&
                   !aircon::humidity_control::enabled(nodeProps) &&
                   timestep_.capacityRecoveryAttempted.insert(airconKey).second) {
            // Trial, not unconditional release: re-solve at the request
            // and retain the hard capacity guard if that trial fails.
            nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            unitAdjusted = true;
            oss << ", 要求設定への復帰を試算";
        }
    }
    if (serializeCapacitySearch && brackets.count(airconKey) && capacitySearchKey.empty())
        capacitySearchKey = airconKey;
    if (!unitAdjusted && band == CapacityBand::Spare &&
        canReopenHumiditySearch(nodeProps, context.airFlowRate, brackets, airconKey) &&
        nodeProps.current_pre_temp > nodeProps.current_requested_pre_temp-nodeProps.max_overcooling+aircon::tol::kTempSearchK) {
        pendingRecovery = *maxHeatCapacity;
    }
    writeDomainLog(logs, "空調", oss.str());

    recordCapacityTrial(airconKey, nodeProps, current, maxHeatCapacity, context.fanFlowRate,
                        unitAdjusted, outProposals);
    return unitAdjusted ? CapacityUnitOutcome::Adjusted : CapacityUnitOutcome::Unchanged;
}

AirconController::HumidityRecoveryOutcome AirconController::recoverHumiditySpareCapacity(
    const std::string& airconKey,
    VertexProperties& nodeProps,
    const RuntimeContext& context,
    const aircon::latent::LatentProcessResult& loads,
    double maxHeatCapacity,
    std::ostream& logs,
    std::vector<AirconStateProposal>* outProposals) const {
    const auto report = [&](HumidityRecoveryOutcome outcome) {
        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
            proposal.reasons = AirconRecomputeReason::CapacitySetpointChanged;
            outProposals->push_back(std::move(proposal));
        }
        return outcome;
    };
    const double desiredCoil = nodeProps.aircon_step.humidity_demand
        ? aircon::latent::humidityRequestedOutletTemperature(
            context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_)
        : context.validData.indoorTemp;
    if (nodeProps.current_pre_temp <= nodeProps.current_requested_pre_temp+aircon::tol::kTempBandK &&
        context.validData.airconTemp <= desiredCoil+aircon::tol::kTempBandK) {
        // Demand has fallen below capacity. Return to the humidistat
        // instead of forcing full output without a humidity need.
        nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        nodeProps.aircon_step.humidity_search_low = nodeProps.aircon_step.humidity_search_high =
            std::numeric_limits<double>::quiet_NaN();
        return report(HumidityRecoveryOutcome::SettledToHumidistat);
    }
    const double floor = nodeProps.current_requested_pre_temp - nodeProps.max_overcooling;
    const double current = aircon::latent::totalHeatCapacity(loads);
    const double width = capacitySearchWidthK(maxHeatCapacity - current, context.airFlowRate);
    timestep_.capacityLimitBracket[airconKey] = {std::max(floor, nodeProps.current_pre_temp - width),
                                               nodeProps.current_pre_temp, false, true};
    std::ostringstream oss;
    bool changed = false;
    aircon::capacity::applyUnderCapacityBracketAdjustment(
        airconKey, nodeProps, context.operationMode, context.validData.indoorTemp,
        context.airFlowRate, maxHeatCapacity, current, timestep_.capacityLimitBracket, oss, changed);
    writeDomainLog(logs, "空調", airconKey + oss.str());
    return changed ? report(HumidityRecoveryOutcome::BracketMoved) : HumidityRecoveryOutcome::Unchanged;
}

bool AirconController::checkAndAdjustCapacity(ThermalNetwork& thermalNetwork,
                                              VentilationNetwork& ventNetwork,
                                              const SimulationConstants& constants,
                                              const FlowRateMap& flowRates,
                                              std::ostream& logs,
                                              bool* supplyHumidityChanged,
                                              double humidityAbsTol,
                                              std::vector<AirconStateProposal>* outProposals,
                                              bool ductCapacityLimited,
                                              aircon::airflow::DuctOperatingPoint* point) const {
    moistEnthalpyEnabled_ = constants.moistEnthalpyEnabled;
    const double xTol = (humidityAbsTol > 0.0) ? humidityAbsTol : aircon::tol::kSupplyX;
    // 分岐: (1) 超過 → 公式で補正可能なら limitedSetpoint 適用、でなければ bracket 二分探索
    //       (2) 不足かつ bracket あり → 二分探索継続（設定温度を上げて再計算）
    //       (3) それ以外 → OK
    bool adjustmentMade = false;
    struct Candidate {
        std::string key;
        RuntimeContext context;
        aircon::latent::LatentProcessResult loads;
    };
    const char* beta = coupling_options::requestedMode();
    // The equipment's enthalpy rise/drop is independent of how the air
    // flow is found. Fixed-volume circuits also provide a dry-air mass flow
    // through prepareRuntimeContext; pressure solving is not a prerequisite.
    const bool checkEnthalpy = constants.humidityCalc && constants.temperatureCalc;
    const bool standardLoads = aircon::capacity::directCapacityEnabled();
    std::vector<Candidate> candidates;
    std::size_t runningUnits = 0;
    // Evaluate the whole fleet from one state, then apply boundaries together.
    // Updating one unit must not alter another unit's capacity observation.
    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        if (!nodeProps.on) continue;
        ++runningUnits;
        if (aircon::humidity_control::idealRoomLoad(nodeProps)) continue;
        auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
        // Re-evaluate #291 with the settled intake humidity and flow, even
        // after an ordinary fallback or a fan correction. The existing bracket
        // re-solves the network at a relaxed setpoint instead of clipping T.
        nodeProps.aircon_step.rac_enthalpy_load = usesRoomEnthalpy(
            nodeProps, standardLoads, beta, checkEnthalpy, context.airFlowRate);
        const bool ductEnthalpy = usesDuctEnthalpy(nodeProps);
        if ((constants.humidityCalc && (aircon::capacity::heatingConstraintEnabled(nodeProps) || ductEnthalpy)) ||
            ThermalSolverLinearDirect::usesCoolingConstraint(thermalNetwork, airconKey, constants))
            nodeProps.aircon_step.rac_enthalpy_load = true;
        auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
            nodeProps, moistEnthalpyEnabled_);
        candidates.push_back({airconKey, context, loads});
    }
    bool boundariesChanged = false;
    const bool preciseBoundary = ductCapacityLimited || (point && point->ownsSpeed());
    const double boundaryTol = preciseBoundary ? std::min(xTol, aircon::tol::kSupplyX) : xTol;
    for (const auto& candidate : candidates) {
        if (applySupplyHumidityBoundary(thermalNetwork, candidate.key,
                                        thermalNetwork.getNode(candidate.key),
                                        candidate.context, candidate.loads, boundaryTol, logs,
                                        supplyHumidityChanged, outProposals, ductCapacityLimited))
            boundariesChanged = true;
    }
    if (boundariesChanged) return false;
    if (point && !moistEnthalpyEnabled_ && !ductCapacityLimited &&
        candidates.size() == 1 && outProposals &&
        timestep_.capacityLimitBracket.empty() && timestep_.capacityFlowBoost.empty()) {
        const auto& c = candidates.front();
        const auto& unit = thermalNetwork.getNode(c.key);
        const double watts = aircon::latent::totalHeatCapacity(c.loads);
        if (point->advance(ventNetwork, unit, watts, logs)) {
            auto change = makeAirconStateProposalBase(c.key, unit);
            change.processedHeatW = watts;
            change.reasons = AirconRecomputeReason::AirflowChanged;
            outProposals->push_back(std::move(change));
            return false;
        }
    } else if (point && point->ownsSpeed()) point->cancel();
    // In decoupled humidity mode the return can change after Newton,
    // even when the supply boundary is already exact (e.g. RH95).
    // Refresh the same power constraint before starting a capacity bracket.
    if (ductCapacityLimited && candidates.size() == 1 && supplyHumidityChanged) {
        const auto& c = candidates.front();
        if (finishDuctCapacityTrial(c.key, thermalNetwork.getNode(c.key), c.context.operationMode,
                                    aircon::latent::totalHeatCapacity(c.loads), c.context.fanFlowRate,
                                    *supplyHumidityChanged, outProposals, timestep_.capacityLimitBracket))
            return false;
    }
    auto [fleetKeys, serializeCapacitySearch, capacitySearchKey] =
        planFleetSearch(thermalNetwork, candidates, timestep_.capacityLimitBracket);
    std::unordered_map<std::string, double> pendingHumidityCapacityRecovery;
    for (const auto& candidate : candidates) {
        const auto& airconKey = candidate.key;
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        const auto& context = candidate.context;
        const bool searchHumidity = needsHumiditySearch(nodeProps, context.airFlowRate);
        if (!capacitySearchKey.empty() && (searchHumidity || airconKey != capacitySearchKey)) {
            // Revisit the deferred controller even if the other capacity
            // bracket closes without changing its setpoint in this pass.
            adjustmentMade = true;
            continue;
        }
        if (advanceHumidityOvercoolSearch(airconKey, nodeProps, context, logs, outProposals)) {
            adjustmentMade = true;
            continue;
        }
        std::optional<double> pendingRecovery;
        const auto outcome = advanceCapacityLimitSearch(
            thermalNetwork, constants, ventNetwork, airconKey, nodeProps, context, candidate.loads,
            serializeCapacitySearch, runningUnits, capacitySearchKey, pendingRecovery, logs, outProposals);
        if (pendingRecovery) pendingHumidityCapacityRecovery[airconKey] = *pendingRecovery;
        if (outcome == CapacityUnitOutcome::FlowBoosted || outcome == CapacityUnitOutcome::Adjusted)
            adjustmentMade = true;
        if (outcome == CapacityUnitOutcome::Adjusted)
            rebaseHumiditySearchesExcept(fleetKeys, airconKey);
    }
    // Recover spare capacity only after the free humidistats settle. Chasing
    // their intermediate loads would restart the capacity root at every step.
    if (!adjustmentMade) {
        for (const auto& candidate : candidates) {
            const auto found = pendingHumidityCapacityRecovery.find(candidate.key);
            if (found == pendingHumidityCapacityRecovery.end()) continue;
            const auto recovery = recoverHumiditySpareCapacity(
                candidate.key, thermalNetwork.getNode(candidate.key), candidate.context,
                candidate.loads, found->second, logs, outProposals);
            if (recovery == HumidityRecoveryOutcome::SettledToHumidistat)
                adjustmentMade = true;
            else if (recovery == HumidityRecoveryOutcome::BracketMoved) {
                rebaseHumiditySearchesExcept(fleetKeys, candidate.key);
                adjustmentMade = true;
            }
            break;
        }
    }
    return adjustmentMade;
}
