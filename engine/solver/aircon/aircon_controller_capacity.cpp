#include "core/coupling_options.h"
#include "core/trial_mode.h"
#include "core/coupled_solver.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "aircon/aircon_controller.h"
#include "aircon/duct_operating_point.h"
#include "aircon/aircon_capacity.h"
#include "aircon/heating_constraint.h"
#include "aircon/aircon_airflow.h"
#include "aircon/hvac_options.h"
#include "aircon/aircon_tolerances.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "archenv/include/archenv.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <unordered_set>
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
        aircon::capacity::directRoomTemperatureControl(unit) && !unit.set_node.empty();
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

// Without reheat, a humidistat first selects its own overcooling target.
// Only after that search settles may capacity move it toward zero lift.
bool directCoolingOrTemperature(const VertexProperties& unit) {
    return aircon::capacity::directRoomUnit(unit) &&
        (unit.control_mode == AirconControlMode::TemperaturePriority ||
         (unit.control_mode == AirconControlMode::HumidityPriority &&
          unit.current_mode == AirconRequestedMode::Cooling));
}

void startNeutralBracket(ThermalNetwork& thermalNetwork, const SimulationConstants& constants,
                         const std::string& airconKey, const VertexProperties& nodeProps,
                         OperationMode mode, double airconTemp,
                         aircon::capacity::CapacityBracketMap& brackets, std::ostream& logs) {
    if (!directCoolingOrTemperature(nodeProps) || brackets.count(airconKey))
        return;
    const bool rac = nodeProps.model == "RAC";
    const bool heating = mode == OperationMode::Heating;
    if (!rac && heating) return;
    const double set = nodeProps.current_pre_temp;
    const auto neutral = ThermalSolverLinearDirect::racNeutralTemperature(
        thermalNetwork, airconKey, constants, logs);
    if (neutral && (heating ? set > *neutral : set < *neutral) &&
        (rac || aircon::capacity::unsafeCoolingTrial(set, airconTemp, *neutral))) {
        brackets.emplace(airconKey, aircon::capacity::CapacityBracket{
            std::min(set, *neutral), std::max(set, *neutral), false, true});
    }
}

bool usesDuctEnthalpy(const VertexProperties& unit) {
    // The coil heat is an air-side enthalpy balance, independent of the
    // solver and optional active capacity constraints.
    return aircon::airflow::remoteDuctTemperatureControl(unit) &&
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

double setpointShift(const VertexProperties& unit) {
    return std::abs(unit.current_pre_temp - unit.current_requested_pre_temp);
}

// A solved duct row owns the setpoint until its full duty changes.
// A separate wet-coil floor or a pending room search still needs the controller.
bool finishDuctCapacityTrial(const std::string& key, const VertexProperties& unit,
                             OperationMode mode, double current, double flow,
                             bool& refresh, std::vector<AirconStateProposal>* proposals,
                             const aircon::capacity::CapacityBracketMap& brackets) {
    const auto maximum = aircon::capacity::resolveMaxHeatCapacity(unit, mode);
    if (!maximum) return false;
    if (std::abs(current - *maximum) > aircon::capacity::capacityResidualToleranceW(*maximum)) {
        refresh = true;
        return true;
    }
    if (!brackets.empty() || !usesDuctEnthalpy(unit) || aircon::humidity_control::enabled(unit) ||
        unit.aircon_control_state != AirconControlState::CapacityLimited ||
        !(setpointShift(unit) > aircon::tol::kSetpointK) ||
        (mode == OperationMode::Cooling && aircon::latent::usesPhysicalCoil(unit))) return false;
    const double target = aircon::capacity::boundedSearchTargetW(*maximum);
    if (aircon::capacity::capacityBand(current, target) != aircon::capacity::CapacityBand::Within)
        return false;
    recordCapacityTrial(key, unit, current, target, flow, false, proposals);
    return true;
}

bool usesRoomEnthalpy(const VertexProperties& nodeProps, bool standardLoads,
                      bool compareLoads, bool checkEnthalpy, double flow) {
    // Explicit HVAC comparisons retain the legacy RAC enthalpy basis.
    const bool comparison = nodeProps.model == "RAC" && compareLoads;
    return checkEnthalpy && (standardLoads || comparison) && directCoolingOrTemperature(nodeProps) &&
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
    VertexProperties& nodeProps;
    OperationMode mode;
    std::size_t runningUnits;
    aircon::capacity::CapacityBracketMap& brackets;
    const std::string& airconKey;

    bool settle(aircon::capacity::CapacityBand band, bool hasLimit,
                std::unordered_set<std::string>& recoveryAttempted, std::ostringstream& oss) {
        // A settled load inside the capacity band closes the search,
        // including when a different controller moved its root.
        if (hasLimit) brackets.erase(airconKey);
        const bool atRequested = setpointShift(nodeProps) <= aircon::tol::kSetpointK;
        if ((nodeProps.aircon_control_state != AirconControlState::CapacityLimited || atRequested) &&
            !brackets.count(airconKey)) {
            if (!nodeProps.aircon_step.humidity_overcool_hold)
                nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        } else if (band == aircon::capacity::CapacityBand::Spare &&
                   !aircon::humidity_control::enabled(nodeProps) &&
                   recoveryAttempted.insert(airconKey).second) {
            // Trial, not unconditional release: re-solve at the request
            // and retain the hard capacity guard if that trial fails.
            nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            oss << ", 要求設定への復帰を試算";
            return true;
        }
        return false;
    }

    bool needsDuctFallback(double current, double rating, bool humidityCalc) const {
        // After releasing the active limit, a slower fan and new return
        // humidity can put a setpoint solution just above the rating. Keep
        // the sequential fallback's entire acceptance band below the cap.
        return (aircon::capacity::physicalCapacityExceedsLimit(current, rating) || brackets.count(airconKey)) &&
            mode == OperationMode::Cooling && runningUnits == 1 &&
            aircon::airflow::remoteDuctTemperatureControl(nodeProps) &&
            aircon::DuctOptions().capacityLimit(mode, humidityCalc);
    }

    // A boost is attempted only once per unit, even if no higher flow
    // is available. It uses the equipment rating, never the coil floor.
    bool boostFlow(VentilationNetwork& vent, std::unordered_set<std::string>& attempted,
                   std::optional<double> rating, double current, double fanFlow, bool humidityCalc) const {
        if (!rating || aircon::humidity_control::enabled(nodeProps) ||
            !aircon::airflow::isDuctCentralModel(nodeProps) ||
            !attempted.insert(airconKey).second) return false;
        return tryCapacityFlowBoost(vent, nodeProps, mode, *rating, fanFlow,
                                    needsDuctFallback(current, *rating, humidityCalc));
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
    for (const auto& candidate : candidates) {
        const auto& state = thermalNetwork.getNode(candidate.key).aircon_step;
        anyHumidityHold = anyHumidityHold || state.humidity_overcool_hold;
        multipleRac = multipleRac && state.rac_enthalpy_load;
        if (firstBracket.empty() && brackets.count(candidate.key))
            firstBracket = candidate.key;
    }
    const bool serializeCapacitySearch = anyHumidityHold || multipleRac;
    return {serializeCapacitySearch, serializeCapacitySearch ? firstBracket : std::string{}};
}
} // namespace

// One observation per unit. A recovery later in this pass must refer to
// the same inlet, flow and coil duty as the original capacity decision.
struct AirconController::CapacityCandidate {
    std::string key;
    RuntimeContext context;
    aircon::latent::LatentProcessResult loads;

    // Without reheat, neither fan-only nor wet cooling can target a supply
    // temperature below both the return and the minimum coil temperature.
    bool belowHumiditySearchRange(const ThermalNetwork& thermal, const VertexProperties& unit,
                                  bool moist) const {
        const auto& data = context.validData;
        return moist && !unit.aircon_step.humidity_search.settleSupply &&
               data.airconTemp < std::min(data.indoorTemp, unit.min_coil_temperature) &&
               needsHumiditySearch(unit, context.airFlowRate) && coupled_solver::fixedHumidityDuct(thermal);
    }

    double requestedHumidityOutlet(const VertexProperties& unit, bool moist) const {
        return unit.aircon_step.humidity_demand
            ? aircon::latent::humidityRequestedOutletTemperature(
                context.validData, unit, context.airFlowRate, moist)
            : context.validData.indoorTemp;
    }

    bool canReduceBindingCooling(const VertexProperties& unit, bool moist) const {
        // Capacity is an upper bound, not the demand. If the active limit
        // already over-delivers moisture removal and the room can warm
        // within the original comfort interval, reopen the humidistat.
        return moist && unit.control_mode==AirconControlMode::HumidityPriority &&
            aircon::airflow::isDuctCentralModel(unit) && aircon::latent::usesPhysicalCoil(unit) &&
            unit.current_pre_temp < unit.current_requested_pre_temp-aircon::tol::kTempBandK &&
            context.validData.airconTemp < requestedHumidityOutlet(unit,moist)-aircon::tol::kTempBandK;
    }

    bool reopenHumiditySearch(const VertexProperties& unit, bool moist, aircon::capacity::CapacityBand band,
                              const aircon::capacity::CapacityBracketMap& brackets,
                              std::unordered_set<std::string>& attempted) const {
        if (!canReopenHumiditySearch(unit,context.airFlowRate,brackets,key)) return false;
        const bool spare=band == aircon::capacity::CapacityBand::Spare &&
            unit.current_pre_temp > unit.current_requested_pre_temp-unit.max_overcooling+aircon::tol::kTempSearchK;
        const bool excess=band == aircon::capacity::CapacityBand::Within &&
            canReduceBindingCooling(unit,moist) && attempted.insert(key).second;
        return spare || excess;
    }

    double totalW() const { return aircon::latent::totalHeatCapacity(loads); }
    double sensibleW() const { return std::max(0., loads.sensibleHeatCapacity); }
    double latentW() const { return std::max(0., loads.latentHeatCapacity); }

    aircon::capacity::CapacityAdjustment adjustment(VertexProperties& unit, double limit,
            aircon::capacity::CapacityBracketMap& brackets, std::ostringstream& log) const {
        return {key, unit, context.operationMode, context.validData.indoorTemp,
                context.airFlowRate, limit, totalW(), brackets, log};
    }

    bool advanceDuct(aircon::airflow::DuctOperatingPoint& point, ThermalNetwork& thermal,
                     VentilationNetwork& vent, std::ostream& logs,
                     std::vector<AirconStateProposal>& proposals) const {
        const auto& unit = thermal.getNode(key);
        const double watts = totalW();
        if (!point.advance(vent, unit, watts, logs)) return false;
        auto change = makeAirconStateProposalBase(key, unit);
        change.processedHeatW = watts;
        change.reasons = AirconRecomputeReason::AirflowChanged;
        proposals.push_back(std::move(change));
        return true;
    }

    void logLoad(std::ostringstream& oss, std::optional<double> maxHeatCapacity,
                 bool rated, const std::string& sourceLabel) const {
        oss << "　" << key << " 最大処理熱量=";
        if (maxHeatCapacity) {
            oss << std::fixed << std::setprecision(2) << *maxHeatCapacity << "W";
            oss << " (" << sourceLabel;
            if (rated) oss << " (physical search target)";
            oss << " 基準)";
        } else {
            oss << "N/A";
        }
        oss << ", 現在処理熱量(全熱)=" << std::fixed << std::setprecision(2) << totalW()
            << "W (顕熱=" << sensibleW() << "W, 潜熱=" << latentW() << "W)";
    }
};

std::vector<AirconController::CapacityCandidate> AirconController::collectCapacityCandidates(
    ThermalNetwork& thermalNetwork, const SimulationConstants& constants,
    const FlowRateMap& flowRates, std::size_t& runningUnits) const {
    const bool compareLoads = coupled_solver::TrialMode(coupling_options::requestedMode()).usesHvacLoads();
    // The equipment's enthalpy rise/drop is independent of how the air
    // flow is found. Fixed-volume circuits also provide a dry-air mass flow
    // through prepareRuntimeContext; pressure solving is not a prerequisite.
    const bool checkEnthalpy = constants.humidityCalc && constants.temperatureCalc;
    const bool standardLoads = aircon::capacity::directCapacityEnabled();
    std::vector<CapacityCandidate> candidates;
    const auto& keys = getAirconKeys();
    // Evaluate the whole fleet from one state, then apply boundaries together.
    // Updating one unit must not alter another unit's capacity observation.
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto& airconKey = keys[i];
        auto& nodeProps = thermalNetwork.getGraph()[unitVertex(thermalNetwork, i)];
        if (!nodeProps.on) continue;
        ++runningUnits;
        if (aircon::humidity_control::idealRoomLoad(nodeProps)) continue;
        auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
        // Re-evaluate #291 with the settled intake humidity and flow, even
        // after an ordinary fallback or a fan correction. The existing bracket
        // re-solves the network at a relaxed setpoint instead of clipping T.
        nodeProps.aircon_step.rac_enthalpy_load =
            usesRoomEnthalpy(nodeProps, standardLoads, compareLoads, checkEnthalpy, context.airFlowRate) ||
            (constants.humidityCalc && (aircon::capacity::heatingConstraintEnabled(nodeProps) ||
                                        usesDuctEnthalpy(nodeProps))) ||
            ThermalSolverLinearDirect::usesCoolingConstraint(thermalNetwork, airconKey, constants);
        if (candidates.empty()) candidates.reserve(keys.size());
        candidates.push_back({airconKey, context, evaluateLoads(context, nodeProps)});
    }
    return candidates;
}

std::optional<double> AirconController::capacitySearchTarget(
    const VertexProperties& unit, const CapacityCandidate& candidate,
    std::optional<double> rating, std::string* source) const {
    using aircon::capacity::boundedSearchTargetW;
    const auto& context = candidate.context;
    // Reserve the search tolerance inside the physical equipment rating.
    std::optional<double> target;
    if (rating) target = boundedSearchTargetW(*rating);
    if (context.operationMode != OperationMode::Cooling ||
        (!aircon::humidity_control::enabled(unit) && !aircon::latent::usesPhysicalCoil(unit)))
        return target;

    const double coilLimit = aircon::latent::coolingCapacityAtFloor(
        context.validData, unit, context.airFlowRate, moistEnthalpyEnabled_);
    if (!(coilLimit > aircon::tol::kCoilLimitW) || (rating && coilLimit >= *rating)) return target;
    if (source) *source = "min_coil_temperature";

    // At the exact floor the tolerance round trip can undershoot by one
    // ulp. Keep that endpoint, still subject to the equipment ceiling.
    const double roundoff = 64.0*std::numeric_limits<double>::epsilon()*std::max(1.0, coilLimit);
    const bool atFloor = candidate.loads.coilTemp >= unit.min_coil_temperature - aircon::tol::kCoilHitK &&
        std::abs(candidate.totalW() - coilLimit) <= roundoff;
    const double coilTarget = atFloor ? coilLimit : boundedSearchTargetW(coilLimit);
    return target ? std::min(coilTarget, *target) : coilTarget;
}

AirconController::CapacityUnitOutcome AirconController::advanceCapacityLimitSearch(
    const CapacityPass& pass, const CapacityCandidate& candidate,
    VertexProperties& nodeProps, std::optional<double>& pendingRecovery) {
    const auto& [thermalNetwork, constants, ventNetwork, serializeCapacitySearch,
                 runningUnits, capacitySearchKey, logs, outProposals] = pass;
    const auto& airconKey = candidate.key;
    const auto& context = candidate.context;
    pendingRecovery.reset();
    std::string sourceLabel;
    auto* source = logVerbosity_ > 0 ? &sourceLabel : nullptr;
    const auto equipmentMaxHeatCapacity = aircon::capacity::resolveMaxHeatCapacity(
        nodeProps, context.operationMode, source);
    const auto maxHeatCapacity = capacitySearchTarget(nodeProps, candidate, equipmentMaxHeatCapacity, source);
    const double current = candidate.totalW();
    // The load and limit stay fixed for this pass. The bracket can change.
    using aircon::capacity::CapacityBand;
    const auto band = maxHeatCapacity ? aircon::capacity::capacityBand(current, *maxHeatCapacity)
                                      : CapacityBand::Invalid;
    auto& brackets = timestep_.capacityLimitBracket;
    CapacityTrial policy{nodeProps, context.operationMode, runningUnits, brackets, airconKey};

    std::ostringstream oss;
    if (source) candidate.logLoad(oss, maxHeatCapacity, equipmentMaxHeatCapacity.has_value(), sourceLabel);

    if (auto it = brackets.find(airconKey); it != brackets.end() && nodeProps.aircon_step.humidity_overcool_hold)
        it->second.interpolate = true;
    bool unitAdjusted = false;
    if (band == CapacityBand::Exceeded) {
        // Moisture can push a previously feasible Newton trial over capacity.
        // Let the direct constraint solve run before changing the setpoint.
        if (thermalNetwork.getLastThermalMethod() == "HVAC-Newton" &&
            ThermalSolverLinearDirect::usesCoolingConstraint(thermalNetwork, airconKey, constants))
            return CapacityUnitOutcome::Adjusted;
        if (policy.boostFlow(ventNetwork, timestep_.capacityFlowBoost, equipmentMaxHeatCapacity, current,
                             context.fanFlowRate, constants.humidityCalc)) {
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
        startNeutralBracket(thermalNetwork, constants, airconKey, nodeProps, context.operationMode,
                            context.validData.airconTemp, brackets, logs);
        // Use a local flow estimate only when no thermal endpoint is available.
        if (!brackets.count(airconKey) && (aircon::humidity_control::enabled(nodeProps) ||
            canReopenHumiditySearch(nodeProps, context.airFlowRate, brackets, airconKey))) {
            brackets[airconKey] = humidityCapacityBracket(
                nodeProps.current_pre_temp, current - *maxHeatCapacity, context.airFlowRate);
        }
        // Eliminate the heat balance rows from the active constraint
        // Q + (Q / lift) * d(lift)/dTset * deltaTset = Qmax.
        std::optional<double> trial;
        const double lift = context.validData.airconTemp - context.validData.indoorTemp;
        if (policy.canUseHeatingResponse(serializeCapacitySearch, context.airFlowRate, lift,
                                         candidate.sensibleW(), candidate.latentW())) {
            if (const auto gain = ThermalSolverLinearDirect::heatingLiftResponse(
                    thermalNetwork, airconKey, constants)) {
                trial = nodeProps.current_pre_temp + (*maxHeatCapacity - current) *
                        lift / (candidate.sensibleW() * *gain);
            }
        }
        unitAdjusted = candidate.adjustment(nodeProps, *maxHeatCapacity, brackets, oss).exceeded(trial);
    } else if (band == CapacityBand::Spare && brackets.count(airconKey)) {
        unitAdjusted = candidate.adjustment(nodeProps, *maxHeatCapacity, brackets, oss).spare();
    } else {
        if (logVerbosity_ > 0) oss << " → OK";
        unitAdjusted = policy.settle(band, maxHeatCapacity.has_value(), timestep_.capacityRecoveryAttempted, oss);
    }
    if (serializeCapacitySearch && brackets.count(airconKey) && capacitySearchKey.empty())
        capacitySearchKey = airconKey;
    if (!unitAdjusted && candidate.reopenHumiditySearch(nodeProps,moistEnthalpyEnabled_,band,
                                                       brackets,timestep_.capacityRecoveryAttempted))
        pendingRecovery = *maxHeatCapacity;
    if (logVerbosity_ > 0) writeDomainLog(logs, "空調", oss.str());

    recordCapacityTrial(airconKey, nodeProps, current, maxHeatCapacity, context.fanFlowRate,
                        unitAdjusted, outProposals);
    return unitAdjusted ? CapacityUnitOutcome::Adjusted : CapacityUnitOutcome::Unchanged;
}

AirconController::HumidityRecoveryOutcome AirconController::recoverHumiditySpareCapacity(
    const CapacityCandidate& candidate, VertexProperties& nodeProps,
    double maxHeatCapacity,
    std::ostream& logs,
    std::vector<AirconStateProposal>* outProposals) {
    const auto& airconKey = candidate.key;
    const auto& context = candidate.context;
    const auto report = [&](HumidityRecoveryOutcome outcome) {
        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(candidate.key, nodeProps);
            proposal.reasons = AirconRecomputeReason::CapacitySetpointChanged;
            outProposals->push_back(std::move(proposal));
        }
        return outcome;
    };
    const double desiredCoil = candidate.requestedHumidityOutlet(nodeProps,moistEnthalpyEnabled_);
    if (nodeProps.current_pre_temp <= nodeProps.current_requested_pre_temp+aircon::tol::kTempBandK &&
        context.validData.airconTemp <= desiredCoil+aircon::tol::kTempBandK) {
        // Demand has fallen below capacity. Return to the humidistat
        // instead of forcing full output without a humidity need.
        nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        nodeProps.aircon_step.humidity_search = {};
        return report(HumidityRecoveryOutcome::SettledToHumidistat);
    }
    const double floor = nodeProps.current_requested_pre_temp - nodeProps.max_overcooling;
    const double current = candidate.totalW();
    const double width = capacitySearchWidthK(maxHeatCapacity - current, context.airFlowRate);
    timestep_.capacityLimitBracket[airconKey] = {std::max(floor, nodeProps.current_pre_temp - width),
                                               nodeProps.current_pre_temp, false, true};
    std::ostringstream oss;
    const bool changed = candidate.adjustment(nodeProps, maxHeatCapacity, timestep_.capacityLimitBracket, oss).spare();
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
                                              aircon::airflow::DuctOperatingPoint* point) {
    moistEnthalpyEnabled_ = constants.moistEnthalpyEnabled;
    const double xTol = (humidityAbsTol > 0.0) ? humidityAbsTol : aircon::tol::kSupplyX;
    std::size_t runningUnits = 0;
    auto candidates = collectCapacityCandidates(thermalNetwork, constants, flowRates, runningUnits);
    bool boundariesChanged = false;
    const bool preciseBoundary = ductCapacityLimited || (point && point->ownsSpeed());
    for (const auto& candidate : candidates) {
        auto& unit = thermalNetwork.getNode(candidate.key);
        // Move the existing overcool bracket before iterating an infeasible
        // water boundary. Only a changed trial can skip to a fresh solve.
        if (candidate.belowHumiditySearchRange(thermalNetwork, unit, moistEnthalpyEnabled_) &&
            advanceHumidityOvercoolSearch(candidate.key, unit, candidate.context, logs, outProposals))
            return false;
        const double boundaryTol = supplyBoundaryTolerance(unit, xTol, preciseBoundary);
        // Visit every unit even if an earlier supply boundary changed.
        boundariesChanged |= applySupplyHumidityBoundary(
            thermalNetwork, candidate.key, unit, candidate.context, candidate.loads, boundaryTol,
            logs, supplyHumidityChanged, outProposals, ductCapacityLimited);
    }
    if (boundariesChanged) return false;
    const auto* single = candidates.size() == 1 ? &candidates.front() : nullptr;
    if (point) {
        const bool canAdvance = single && outProposals && !moistEnthalpyEnabled_ && !ductCapacityLimited &&
            timestep_.capacityLimitBracket.empty() && timestep_.capacityFlowBoost.empty();
        if (!canAdvance) {
            if (point->ownsSpeed()) point->cancel();
        } else if (single->advanceDuct(*point, thermalNetwork, ventNetwork, logs, *outProposals)) {
            return false;
        }
    }
    // A changed return may require another power solve even with exact supply humidity.
    if (ductCapacityLimited && single && supplyHumidityChanged &&
        finishDuctCapacityTrial(single->key, thermalNetwork.getNode(single->key), single->context.operationMode,
                                single->totalW(), single->context.fanFlowRate,
                                *supplyHumidityChanged, outProposals, timestep_.capacityLimitBracket))
        return false;
    auto fleet = planFleetSearch(thermalNetwork, candidates, timestep_.capacityLimitBracket);
    return advanceFleet({thermalNetwork, constants, ventNetwork, fleet.serialized, runningUnits,
                         fleet.activeKey, logs, outProposals}, candidates);
}

bool AirconController::advanceFleet(const CapacityPass& pass,
                                     const std::vector<CapacityCandidate>& candidates) {
    const auto rebaseOthers = [&](const std::string& key) {
        for (const auto& other : candidates)
            if (other.key != key) timestep_.humiditySearchRebase.insert(other.key);
    };
    // The first eligible candidate in fleet order owns the one recovery
    // allowed after all free humidistats have settled. No more sorting here.
    const CapacityCandidate* recoveryUnit = nullptr;
    double recoveryLimit = 0.;
    bool adjustmentMade = false;
    for (const auto& candidate : candidates) {
        const auto& airconKey = candidate.key;
        auto& nodeProps = pass.thermalNetwork.getNode(airconKey);
        const auto& context = candidate.context;
        const bool searchHumidity = needsHumiditySearch(nodeProps, context.airFlowRate);
        // Revisit a deferred controller even if the active bracket closes.
        if (pass.defer(airconKey, searchHumidity) ||
            (searchHumidity && advanceHumidityOvercoolSearch(
                airconKey, nodeProps, context, pass.logs, pass.proposals))) {
            adjustmentMade = true;
            continue;
        }
        std::optional<double> pendingRecovery;
        const auto outcome = advanceCapacityLimitSearch(pass, candidate, nodeProps, pendingRecovery);
        if (pendingRecovery && !recoveryUnit) {
            recoveryUnit = &candidate;
            recoveryLimit = *pendingRecovery;
        }
        if (outcome != CapacityUnitOutcome::Unchanged)
            adjustmentMade = true;
        if (outcome == CapacityUnitOutcome::Adjusted)
            rebaseOthers(airconKey);
    }
    if (adjustmentMade || !recoveryUnit) return adjustmentMade;
    const auto& c = *recoveryUnit;
    const auto recovery = recoverHumiditySpareCapacity(
        c, pass.thermalNetwork.getNode(c.key), recoveryLimit, pass.logs, pass.proposals);
    if (recovery == HumidityRecoveryOutcome::BracketMoved) rebaseOthers(c.key);
    return recovery != HumidityRecoveryOutcome::Unchanged;
}
