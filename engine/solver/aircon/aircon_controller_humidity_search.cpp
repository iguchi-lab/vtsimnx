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
} // namespace

bool AirconController::advanceHumidityOvercoolSearch(const std::string& airconKey,
                                                     VertexProperties& nodeProps,
                                                     const RuntimeContext& context,
                                                     std::ostream& logs,
                                                     std::vector<AirconStateProposal>* outProposals) const {
    const bool searchHumidity = aircon::humidity_control::enabled(nodeProps) &&
        nodeProps.aircon_step.humidity_overcool_hold &&
        nodeProps.aircon_control_state != AirconControlState::CapacityLimited &&
        context.airFlowRate > aircon::tol::kHasFlowM3s &&
        std::isfinite(nodeProps.aircon_step.humidity_supply_request);
    if (!searchHumidity) return false;
    const double requested = nodeProps.current_requested_pre_temp;
    const double floor = requested - nodeProps.max_overcooling;
    if (!std::isfinite(nodeProps.aircon_step.humidity_search_low)) {
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        nodeProps.aircon_step.humidity_search_low = floor;
        nodeProps.aircon_step.humidity_search_high = requested;
    }
    const double old = nodeProps.current_pre_temp;
    const double fanOnlyError = context.validData.airconTemp - context.validData.indoorTemp;
    if (!timestep_.humidityFanTrialDone.count(airconKey) &&
        (std::abs(fanOnlyError) <= aircon::tol::kTempBandK ||
         (old >= requested - aircon::tol::kTempBandK && fanOnlyError < 0.0))) {
        timestep_.humidityFanTrialDone.insert(airconKey);
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        nodeProps.aircon_step.humidity_search_low = floor;
        nodeProps.aircon_step.humidity_search_high = old;
    }
    const double desiredCoil = timestep_.humidityFanTrialDone.count(airconKey) && nodeProps.aircon_step.humidity_demand
        ? aircon::latent::humidityRequestedOutletTemperature(
            context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_)
        : context.validData.indoorTemp;
    // Without reheat the coil cannot warm the return air. When
    // mixing alone satisfies RH, search for T_out == T_in (fan
    // only), subject to the same room overcooling bound.
    const double error = context.validData.airconTemp - desiredCoil;
    if (timestep_.humiditySearchRebase.erase(airconKey)) {
        // Another capacity root moved the response. Its old RH
        // bracket is no longer a bracket for the current network.
        const double span = nodeProps.aircon_step.humidity_search_high-nodeProps.aircon_step.humidity_search_low;
        const double slope = span > aircon::tol::kBracketSpanK
            ? (nodeProps.aircon_step.humidity_search_error_high-nodeProps.aircon_step.humidity_search_error_low)/span
            : std::numeric_limits<double>::quiet_NaN();
        const double width = std::max(aircon::tol::kTempSearchK, 2.0*std::abs(error) /
            (std::isfinite(slope) && slope > 0.0 ? slope : 1.0));
        nodeProps.aircon_step.humidity_search_low = error > 0.0 ? std::max(floor, old-width) : old;
        nodeProps.aircon_step.humidity_search_high = error > 0.0 ? old : std::min(requested, old+width);
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
    }
    double next = old;
    if (std::abs(error) > aircon::tol::kTempBandK) {
        if (error > 0.0) {
            nodeProps.aircon_step.humidity_search_high = old;
            nodeProps.aircon_step.humidity_search_error_high = error;
            // 下限側の符号が未確認で下限が近ければ、半分ずつ寄せず下限そのものを試す。
            // 遠いうちは飛ばない（極端な吹出温度の候補を作らないため）。
            const bool probeFloor = !std::isfinite(nodeProps.aircon_step.humidity_search_error_low) &&
                nodeProps.aircon_step.humidity_search_low - floor <= aircon::tol::kSetpointK &&
                old - floor <= aircon::tol::kFloorProbeK;
            next = probeFloor ? floor : (old + nodeProps.aircon_step.humidity_search_low) / 2.0;
        } else {
            nodeProps.aircon_step.humidity_search_low = old;
            nodeProps.aircon_step.humidity_search_error_low = error;
            next = (old + nodeProps.aircon_step.humidity_search_high) / 2.0;
            // In a dry fan-only approach, skip intermediate halvings near the
            // requested temperature. Keep the same one-sided endpoint trial.
            if (aircon::humidity_control::coupledEnabled() && getAirconKeys().size() == 1 &&
                airconHumidityPassthrough(nodeProps) && !timestep_.humidityFanTrialDone.count(airconKey) &&
                !std::isfinite(nodeProps.aircon_step.humidity_search_error_high) &&
                nodeProps.aircon_step.humidity_search_high == requested &&
                old < requested && requested - old <= 100 * aircon::tol::kTempBandK &&
                std::abs(error) <= 100 * aircon::tol::kTempSearchK) {
                for (int i = 0; i < 6 && requested - next > aircon::tol::kTempBandK; ++i)
                    next = (next + requested) / 2.0;
            }
        }
        if (nodeProps.aircon_step.humidity_search_error_low < 0.0 && nodeProps.aircon_step.humidity_search_error_high > 0.0) {
            const double fraction = std::clamp(-nodeProps.aircon_step.humidity_search_error_low /
                (nodeProps.aircon_step.humidity_search_error_high-nodeProps.aircon_step.humidity_search_error_low), 0.1, 0.9);
            next = nodeProps.aircon_step.humidity_search_low + fraction *
                (nodeProps.aircon_step.humidity_search_high-nodeProps.aircon_step.humidity_search_low);
        }
        if (error > 0.0 && old-floor < aircon::tol::kTempBandK) next = floor;
    }
    // A small trial step is not success when coupling moved the
    // root. Check after narrowing/interpolation, then reopen locally.
    if (std::abs(next-old) <= aircon::tol::kSetpointK && std::abs(error) > aircon::tol::kTempSearchK &&
        ((error > 0.0 && old > floor+aircon::tol::kTempBandK) ||
         (error < 0.0 && old < requested-aircon::tol::kTempBandK))) {
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        const double width = std::max(aircon::tol::kTempSearchK, 2.0*std::abs(error));
        nodeProps.aircon_step.humidity_search_low = error > 0.0 ? std::max(floor, old-width) : old;
        nodeProps.aircon_step.humidity_search_high = error > 0.0 ? old : std::min(requested, old+width);
        next = 0.5*(nodeProps.aircon_step.humidity_search_low+nodeProps.aircon_step.humidity_search_high);
    }
    if (!timestep_.humidityFanTrialDone.count(airconKey) && nodeProps.aircon_step.humidity_demand &&
        std::abs(next-old) <= aircon::tol::kSetpointK && std::abs(fanOnlyError) <= aircon::tol::kTempSearchK) {
        // A settled fan-only root is an intermediate phase when
        // humidity is still demanded. The room-step stopping band
        // can be reached before the stricter fan-error trigger
        // above; never accept that intermediate phase as final.
        timestep_.humidityFanTrialDone.insert(airconKey);
        nodeProps.aircon_step.humidity_search_low = floor;
        nodeProps.aircon_step.humidity_search_high = std::clamp(old, floor, requested);
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        return true;
    }
    if (logVerbosity_ >= 2) {
        std::ostringstream searchLog;
        searchLog << airconKey << " humidity search: room=" << old << "->" << next
            << ", coil_error=" << error << ", target_coil=" << desiredCoil
            << ", supply_request=" << nodeProps.aircon_step.humidity_supply_request
            << ", bracket=[" << nodeProps.aircon_step.humidity_search_low << "," << nodeProps.aircon_step.humidity_search_high << "]";
        writeDomainLog(logs, "空調", searchLog.str());
    }
    if (std::abs(next - old) > aircon::tol::kSetpointK) {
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

bool AirconController::applySupplyHumidityBoundary(ThermalNetwork& thermalNetwork,
                                                   const std::string& airconKey,
                                                   VertexProperties& nodeProps,
                                                   const RuntimeContext& context,
                                                   const aircon::latent::LatentProcessResult& loads,
                                                   double xTol,
                                                   std::ostream& logs,
                                                   bool* supplyHumidityChanged,
                                                   std::vector<AirconStateProposal>* outProposals,
                                                   bool ductCapacityLimited, bool multiDuctPtx) const {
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
    const bool contracting = multiDuctPtx && wet && !humidityPriority &&
        loads.regime == "bypass_factor" &&
        aircon::airflow::isDuctCentralModel(nodeProps) &&
        history.contractingBypass(residual, request, context.airFlowRate);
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
