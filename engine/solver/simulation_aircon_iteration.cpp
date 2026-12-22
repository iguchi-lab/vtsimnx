#include "simulation_data_profile.h"
#include "simulation_aircon_iteration.h"

#include "aircon/aircon_controller.h"
#include "aircon/aircon_airflow.h"
#include "simulation_inner_coupling.h"
#include "simulation_error.h"
#include "aircon/duct_operating_point.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_runner_helpers.h"
#include "utils/utils.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace simulation {

bool advancePtxRetry(AirconIterationContext& ctx, const PtxNumericalRetry& demand,
                      bool holdFanSpeed, std::size_t candidate) {
    const auto& graph = ctx.thermal.getGraph();
    // A numerical rejection says nothing about load sign, temperature
    // demand or capacity. Never run ON/OFF from a failed linearization.
    if (holdFanSpeed) return false;
    bool changed = false;
    for (const auto v : demand.units) {
        const auto& unit = graph[v];
        if (ctx.constants.logVerbosity > 0)
            ctx.logs << "[PTX numerical retry] owner=outer " << unit.key
                     << " candidate=" << candidate << "\n";
        changed |= aircon::airflow::increaseAirflowForNumericalRetry(ctx.ventilation,
            unit,ctx.logs,ctx.constants.logVerbosity>0,ctx.fanSearch);
    }
    if (changed) {
        recordAirconRecomputeMetrics(ctx.metrics, AirconRecomputeReason::AirflowChanged);
        if (ctx.metrics && ctx.metrics->airconProfile) {
            ++ctx.metrics->airconProfile->boosts;
            ctx.metrics->airconProfile->reasons = static_cast<unsigned>(AirconRecomputeReason::AirflowChanged);
        }
    }
    return changed;
}

static void clearNumericalFanRecovery(AirconIterationContext& ctx) {
    if (ctx.fanSearch) ctx.fanSearch->clearNumericalRecovery();
}

AirconIterationAction runAirconIteration(AirconIterationContext& ctx,
                                         const FlowRateMap& flowRates,
                                         int& totalIterations) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::AirconControl);
    if (auto* overrideFn = test_hooks::airconIterationOverride()) {
        if (auto forced = overrideFn(ctx)) {
            return *forced;
        }
    }

    const std::string meta(ctx.meta);
    auto* metrics = ctx.metrics;
    bool supplyHumidityChanged = false;
    // The coil load and the air-side enthalpy must use the same supply state.
    // A room-level humidity tolerance can leave a measurable latent load gap.
    constexpr double kMoistSupplyHumidityTol = 1e-8;  // kg/kg(DA)
    const double roomTol = detail::couplingHumidityTol(ctx.constants);
    const double humidityAbsTol = ctx.constants.moistEnthalpyEnabled
        ? std::min(kMoistSupplyHumidityTol, roomTol) : roomTol;
    std::vector<AirconStateProposal> proposals;
    auto* trace = metrics && metrics->airconProfile ? &*metrics->airconProfile : nullptr;
    if (trace) {
        for (const auto& key : ctx.aircon.getAirconKeys()) {
            const auto& n = ctx.thermal.getNode(key);
            trace->units.push_back({key, toWireString(n.current_mode), toWireString(n.control_mode),
                n.on, airconControlStateName(n.aircon_control_state), n.current_requested_pre_temp,
                n.current_pre_temp, n.required_heat_w, n.current_t, n.current_x});
        }
    }
    const auto finish = [&](AirconRecomputeReason reasons) {
        if (trace) {
            trace->reasons = static_cast<unsigned>(reasons);
            for (auto& unit : trace->units) {
                const auto& key = unit.at(0).get_ref<const std::string&>();
                const auto& n = ctx.thermal.getNode(key);
                unsigned mask = 0;
                nlohmann::json heat, maximum, flow, target;
                for (const auto& p : proposals) {
                    if (p.airconKey != key) continue;
                    mask |= static_cast<unsigned>(p.reasons);
                    if (p.hasMaxCapacity) {
                        maximum = p.maxCapacityW;
                        heat = p.processedHeatW;
                    }
                    if (p.currentFlowRate != 0 || p.proposedFlowRate != 0) {
                        flow = p.currentFlowRate;
                        target = p.proposedFlowRate;
                        heat = p.processedHeatW;
                    }
                }
                for (const auto& value : nlohmann::json::array({n.on, airconControlStateName(n.aircon_control_state),
                        n.current_pre_temp, n.current_x, mask, heat, maximum, flow, target}))
                    unit.push_back(value);
            }
        }
        return decideAirconIterationAction(reasons);
    };

    const bool provisional = ctx.ductPoint && !ctx.aircon.hasCapacityFlowBoost() &&
        (!ctx.fanSearch || !ctx.fanSearch->ownsSpeed()) &&
        ctx.ductPoint->provisionalSwitch(ctx.ventilation, ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()));
    // 1) ON/OFF（符号付き必要負荷）。OFF 変更があれば能力・風量より先に再計算へ戻る。
    bool allAirconControlled = false;
    {
        ScopedTimer timer(ctx.timings, "aircon_control", meta);
        const auto t0 = std::chrono::steady_clock::now();
        const auto onOffTiming = aircon::onoff::OnOffTimingLimits::fromSimulation(
            ctx.constants.airconMinOnTimesteps, ctx.constants.airconMinOffTimesteps,
            ctx.constants.airconControlIntervalTimesteps, ctx.simulationTimestepIndex);
        allAirconControlled = ctx.aircon.controlAllAircons(
            ctx.thermal, effectiveAirconTemperatureToleranceK(ctx.constants), ctx.logs,
            &supplyHumidityChanged, humidityAbsTol, &proposals, &flowRates,
            ctx.constants.airconRestartBandK, ctx.heatingRestartBandK, onOffTiming, provisional,
            ctx.ductPoint && ctx.constants.moistEnthalpyEnabled &&
            ctx.ductPoint->supportsFanOnly(ctx.ventilation, ctx.thermal.getNode(ctx.aircon.getAirconKeys().front())));
        if (metrics) {
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            metrics->airconMs += elapsed;
            if (trace) trace->stageMs[0] = elapsed;
        }
    }

    if (!allAirconControlled) {
        clearNumericalFanRecovery(ctx);
        if (provisional) ctx.ductPoint->switched(ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()).on);
        if (ctx.ductPoint && ctx.ductPoint->ownsSpeed()) ctx.ductPoint->cancel();
        const auto reasons = aggregateProposalReasons(proposals) |
                             reasonsFromAirconFlags(false, false, false, supplyHumidityChanged);
        recordAirconRecomputeMetrics(metrics, reasons);
        return finish(reasons);
    }

    // 2) 処理熱（能力制限）を先に確定する。探索中は風量を動かさない。
    bool adjustmentMade = false;
    {
        ScopedTimer timer(ctx.timings, "aircon_capacity_adjust", meta);
        const auto t0 = std::chrono::steady_clock::now();
        adjustmentMade = ctx.aircon.checkAndAdjustCapacity(
            ctx.thermal, ctx.ventilation, ctx.constants, flowRates, ctx.logs, totalIterations,
            &supplyHumidityChanged, humidityAbsTol, &proposals, ctx.ductCapacityLimited,
            aircon::airflow::DuctOperatingPoint::optionalCapacitySearchEnabled(ctx.constants.moistEnthalpyEnabled)
                ? ctx.ductPoint : nullptr);
        if (metrics) {
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            metrics->airconMs += elapsed;
            if (trace) trace->stageMs[1] = elapsed;
        }
    }
    if (ctx.ductPoint && ctx.ductPoint->ownsSpeed() && !adjustmentMade) {
        clearNumericalFanRecovery(ctx);
        // Hold each candidate until its moisture boundary is settled.
        const auto reasons = aggregateProposalReasons(proposals) |
            reasonsFromAirconFlags(false, true, false, supplyHumidityChanged);
        recordAirconRecomputeMetrics(metrics, reasons);
        return finish(reasons);
    }
    if (adjustmentMade) {
        clearNumericalFanRecovery(ctx);
        if (ctx.ductPoint && ctx.ductPoint->ownsSpeed()) ctx.ductPoint->cancel();
        const auto reasons = aggregateProposalReasons(proposals) |
                             reasonsFromAirconFlags(false, true, adjustmentMade, supplyHumidityChanged);
        recordAirconRecomputeMetrics(metrics, reasons);
        return finish(reasons);
    }

    // In moist enthalpy mode a changed supply humidity also changes the
    // thermal operating point. Settle it before choosing a new fan speed.
    if (ctx.constants.moistEnthalpyEnabled && supplyHumidityChanged) {
        const auto reasons = aggregateProposalReasons(proposals) |
                             reasonsFromAirconFlags(false, true, false, true);
        recordAirconRecomputeMetrics(metrics, reasons);
        return finish(reasons);
    }

    // A root flagged control-only may trigger the ordinary ON/OFF or
    // capacity correction above, but is not an accepted load sample for
    // the numerical fan continuation.
    if (ctx.controlOnly && ctx.fanSearch && ctx.fanSearch->numericalRecoveryActive())
        throw simulation::Error(simulation::ErrorCode::CapacityConstraintUnresolved,
            "Numerical fan continuation needs a physical PTX load observation");

    // 3) 処理熱が安定したあと、最後に DUCT_CENTRAL 風量を処理熱へ合わせる。
    bool ductFlowAdjusted = false;
    {
        ScopedTimer timer(ctx.timings, "aircon_duct_flow_adjust", meta);
        const auto t0 = std::chrono::steady_clock::now();
        ductFlowAdjusted = ctx.aircon.checkAndAdjustDuctCentralAirflow(
            ctx.thermal, ctx.ventilation, flowRates, ctx.logs, &supplyHumidityChanged,
            humidityAbsTol, &proposals, ctx.fanSearch);
        if (metrics) {
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            metrics->airconMs += elapsed;
            if (trace) trace->stageMs[2] = elapsed;
        }
    }

    const auto reasons = aggregateProposalReasons(proposals) |
                         reasonsFromAirconFlags(ductFlowAdjusted, true, false, supplyHumidityChanged);
    recordAirconRecomputeMetrics(metrics, reasons);
    return finish(reasons);
}

} // namespace simulation
