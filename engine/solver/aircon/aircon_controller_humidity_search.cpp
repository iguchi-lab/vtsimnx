#include "simulation_error.h"
#include "network/humidity_network.h"
#include "aircon/aircon_controller.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_capacity.h"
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
void logLatentBoundary(std::ostream& logs, const char* stage, const std::string& key,
                       const AirconValidationData& data, const aircon::latent::LatentProcessResult& loads,
                       const VertexProperties& node, double flow, double oldX, bool changed) {
    std::ostringstream out;
    out << std::setprecision(10) << "latent_boundary stage=" << stage << " key=" << key
        << " mode=" << node.current_mode << " regime=" << loads.regime
        << " T_in=" << data.indoorTemp << " T_supply=" << data.airconTemp
        << " x_in=" << data.indoorX << " x_old=" << oldX << " x_new=" << loads.supplyX
        << " pre_rh=";
    if (std::isnan(node.current_pre_rh)) out << "unset";
    else out << node.current_pre_rh;
    out << " flow=" << flow
        << " T_coil=" << loads.coilTemp << " x_coil=" << loads.coilX
        << " BF_operating=" << loads.effectiveBypassFactor
        << " sensible_W=" << loads.sensibleHeatCapacity << " latent_W=" << loads.latentHeatCapacity
        << " saturation_limited=" << loads.saturationLimited
        << " RH_supply=" << loads.supplyRhPercent
        << " removal_kg_s=" << loads.condensationRateKgPerS
        << " recompute=" << changed;
    writeDomainLog(logs, "空調診断", out.str());
}

// Retain the slope only to size the new interval when a different unit
// moved the root. Stagnation uses unit slope, without old endpoint data.
void reopenInterval(HumiditySearchBracket& b, double floor, double requested,
                    double old, double error, double slope = 1.) {
    const double width = std::max(aircon::tol::kTempSearchK, 2.0 * std::abs(error) /
        (std::isfinite(slope) && slope > 0.0 ? slope : 1.0));
    b = {error > 0.0 ? std::max(floor, old - width) : old,
         error > 0.0 ? old : std::min(requested, old + width)};
}

// Near fan-only operation a small room setpoint step can still move
// the supply temperature by more than the fan acceptance band.
// A small search error cannot settle a point outside the physical range.
// Give the bracket a one-sided residual there. Inside the range we keep
// the original target, and the solver always checks the actual outlet.
double humiditySearchError(const AirconValidationData& data, const VertexProperties& unit,
                           double flow, bool moist, double desired) {
    const double error = data.airconTemp - desired;
    constexpr double band = aircon::tol::kTempBandK;
    if (std::abs(error) > band) return error;
    if (data.airconTemp > data.indoorTemp) return error + band;
    if (error < 0. && data.airconTemp <
        aircon::latent::minimumCoolingOutletTemperature(data,unit,flow,moist))
        return error - band;
    return error;
}

double humidityStepTolerance(bool dryTarget) {
    return dryTarget ? aircon::tol::kBracketSpanK : aircon::tol::kSetpointK;
}

double nextHumiditySetpoint(HumiditySearchBracket& b, double floor, double requested,
                            double old, double error, bool rebase, bool dryFanTrial, bool dryTarget, bool safeguard) {
    using namespace aircon::tol;
    if (rebase) {
        const double span = b.high - b.low;
        const double slope = span > kBracketSpanK ? (b.errorHigh - b.errorLow) / span : 1.;
        reopenInterval(b, floor, requested, old, error, slope);
    }
    if (!(std::abs(error) > kTempBandK)) return old;
    double next;
    if (error > 0.0) {
        b.high = old;
        b.errorHigh = error;
        // Probe a nearby untested floor directly, never jump to a distant one.
        const bool probeFloor = !std::isfinite(b.errorLow) &&
            b.low - floor <= kSetpointK && old - floor <= kFloorProbeK;
        next = probeFloor ? floor : (old + b.low) / 2.0;
    } else {
        b.low = old;
        b.errorLow = error;
        next = (old + b.high) / 2.0;
        // Skip intermediate halvings near a dry fan-only endpoint.
        if (dryFanTrial && !std::isfinite(b.errorHigh) && b.high == requested &&
            old < requested && requested - old <= 100 * kTempBandK &&
            std::abs(error) <= 100 * kTempSearchK) {
            for (int i = 0; i < 6 && requested - next > kTempBandK; ++i)
                next = (next + requested) / 2.0;
        }
    }
    if (b.errorLow < 0.0 && b.errorHigh > 0.0) {
        double fraction = -b.errorLow / (b.errorHigh - b.errorLow);
        // Other units can move the fan-only root as the bracket narrows.
        if (safeguard) fraction = std::clamp(fraction, 0.1, 0.9);
        next = b.low + fraction * (b.high - b.low);
    }
    if (error > 0.0 && old - floor < kTempBandK) next = floor;
    // A return-air change can move the zero-duty root outside the old
    // interval. Resolve it to the same tolerance used for fan power.
    const double residualTol = dryTarget ? kTempBandK : kTempSearchK;
    if (std::abs(next - old) <= humidityStepTolerance(dryTarget) && std::abs(error) > residualTol &&
        ((error > 0.0 && old > floor + kTempBandK) ||
         (error < 0.0 && old < requested - kTempBandK))) {
        reopenInterval(b, floor, requested, old, error);
        // A provisional supply temperature may have excluded the root.
        // Rebuild this interval only from settled humidity boundaries.
        b.settleSupply = true;
        next = 0.5 * (b.low + b.high);
    }
    return next;
}
} // namespace

bool AirconController::advanceHumidityOvercoolSearch(const std::string& airconKey,
                                                     VertexProperties& nodeProps,
                                                     const RuntimeContext& context,
                                                     std::ostream& logs,
                                                     std::vector<AirconStateProposal>* outProposals) {
    auto& step = nodeProps.aircon_step;
    auto& bracket = step.humidity_search;
    const double requested = nodeProps.current_requested_pre_temp;
    const double floor = requested - nodeProps.max_overcooling;
    if (!std::isfinite(bracket.low)) bracket = {floor, requested};
    const double old = nodeProps.current_pre_temp;
    const double fanOnlyError = context.validData.airconTemp - context.validData.indoorTemp;
    bool fanDone = timestep_.humidityFanTrialDone.count(airconKey) != 0;
    const auto finishFan = [&](double upper) {
        timestep_.humidityFanTrialDone.insert(airconKey);
        fanDone = true;
        bracket = {floor, upper};
    };
    if (!fanDone && (std::abs(fanOnlyError) <= aircon::tol::kTempBandK ||
        (old >= requested - aircon::tol::kTempBandK && fanOnlyError < 0.0)))
        finishFan(old);
    // Mixing alone can satisfy RH. Without reheat the coil may not warm the return.
    const bool dryTarget = fanDone && !step.humidity_demand &&
        nodeProps.control_mode == AirconControlMode::HumidityPriority;
    const double desiredCoil = fanDone && step.humidity_demand
        ? aircon::latent::humidityRequestedOutletTemperature(
            context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_)
        : context.validData.indoorTemp;
    const double error = humiditySearchError(context.validData, nodeProps, context.airFlowRate,
                                             moistEnthalpyEnabled_, desiredCoil);
    const bool dryFanTrial = !fanDone && aircon::humidity_control::coupledEnabled() &&
        getAirconKeys().size() == 1 && airconHumidityPassthrough(nodeProps);
    const double next = nextHumiditySetpoint(bracket, floor, requested, old, error,
        timestep_.humiditySearchRebase.erase(airconKey) != 0, dryFanTrial, dryTarget,
        fanDone || getAirconKeys().size() > 1);
    if (!fanDone && step.humidity_demand &&
        std::abs(next-old) <= aircon::tol::kSetpointK && std::abs(fanOnlyError) <= aircon::tol::kTempSearchK) {
        // Re-evaluate the same temperature with humidity demand before acceptance.
        finishFan(std::clamp(old, floor, requested));
        return true;
    }
    if (logVerbosity_ >= 2) {
        std::ostringstream searchLog;
        searchLog << airconKey << " humidity search: room=" << old << "->" << next
            << ", coil_error=" << error << ", target_coil=" << desiredCoil
            << ", supply_request=" << nodeProps.aircon_step.humidity_supply_request
            << ", bracket=[" << bracket.low << "," << bracket.high << "]";
        writeDomainLog(logs, "空調", searchLog.str());
    }
    if (std::abs(next - old) > humidityStepTolerance(dryTarget)) {
        nodeProps.current_pre_temp = next;
        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
            proposal.reasons = AirconRecomputeReason::CapacitySetpointChanged;
            outProposals->push_back(std::move(proposal));
        }
        return true;
    }
    return false;
}

double AirconController::supplyBoundaryTolerance(const VertexProperties& unit, double xTol,
                                                   bool fixedDuct) {
    // Humidistat airflow candidates also keep speed fixed during a coil solve.
    // Use the existing precise boundary, not the looser outer humidity defect.
    const bool fixedHumidistat = aircon::humidity_control::enabled(unit) &&
        aircon::airflow::isDuctCentralModel(unit);
    return fixedDuct || fixedHumidistat ? std::min(xTol, aircon::tol::kSupplyX) : xTol;
}

bool AirconController::applySupplyHumidityBoundary(ThermalNetwork& thermalNetwork,
                                                   const std::string& airconKey,
                                                   VertexProperties& nodeProps,
                                                   const RuntimeContext& context,
                                                   const aircon::latent::LatentProcessResult& loads,
                                                   double xTol,
                                                   std::ostream& logs,
                                                   bool* supplyHumidityChanged,
                                                   std::vector<AirconStateProposal>* outProposals,
                                                   bool ductCapacityLimited) {
    const double oldSupplyX = nodeProps.current_x;
    const double residual = loads.supplyX - oldSupplyX;
    const bool humidityPriority = aircon::humidity_control::enabled(nodeProps) &&
        !aircon::humidity_control::simultaneous(nodeProps);
    const bool wet = nodeProps.control_mode == AirconControlMode::TemperaturePriority &&
        context.operationMode == OperationMode::Cooling && loads.condensationRateKgPerS > 0.0 &&
        !loads.humidityCapacityLimited && !loads.saturationLimited &&
        nodeProps.aircon_control_state != AirconControlState::CapacityLimited;
    // For a feasible wet reheat point try the water-balance request in full.
    const bool reheat = aircon::humidity_control::coupledEnabled() && getAirconKeys().size() == 1 &&
        aircon::humidity_control::enabled(nodeProps) && aircon::humidity_control::simultaneous(nodeProps) &&
        loads.condensationRateKgPerS > 0.0 && !loads.humidityCapacityLimited &&
        !loads.saturationLimited && nodeProps.aircon_control_state != AirconControlState::CapacityLimited;
    // At fixed total power the unmet temperature is an output, not a
    // new control request. Keep secant history across moisture updates.
    const double request = ductCapacityLimited ? nodeProps.current_requested_pre_temp : nodeProps.current_pre_temp;
    auto& history = timestep_.boundaryIterations[airconKey];
    const bool contracting = (wet || humidityPriority) && history.contracting(residual, request, context.airFlowRate, loads.regime);
    const double relaxation = history.relaxation(
        oldSupplyX, residual, request, context.airFlowRate, loads.regime,
        humidityPriority || reheat || ductCapacityLimited, wet);
    const bool boundaryChanged = aircon::latent::applySupplyHumidityToAirconNode(
        thermalNetwork, airconKey, loads, xTol, relaxation, moistEnthalpyEnabled_, contracting);
    if (logVerbosity_ > 0 && (boundaryChanged || logVerbosity_ >= 2)) {
        logLatentBoundary(logs, "capacity", airconKey, context.validData, loads,
                          nodeProps, context.airFlowRate, oldSupplyX, boundaryChanged);
    }
    if (!boundaryChanged) return false;
    if (supplyHumidityChanged) *supplyHumidityChanged = true;
    if (outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.reasons = AirconRecomputeReason::SupplyHumidityChanged;
        outProposals->push_back(std::move(proposal));
    }
    // This load belongs to the old room moisture state. Do not
    // narrow a capacity bracket until its supply boundary settles.
    return true;
}
