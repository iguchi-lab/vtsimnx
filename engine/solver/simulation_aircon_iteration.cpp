#include "simulation_data_profile.h"
#include "simulation_aircon_iteration.h"

#include "aircon/aircon_controller.h"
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

namespace {
void beginControlTrace(AirconProfile& trace, const AirconIterationContext& ctx) {
    for (const auto& key : ctx.run.aircon.getAirconKeys()) {
        const auto& n = ctx.run.thermal.getNode(key);
        trace.units.push_back({key, toWireString(n.current_mode), toWireString(n.control_mode),
            n.on, airconControlStateName(n.aircon_control_state), n.current_requested_pre_temp,
            n.current_pre_temp, n.required_heat_w, n.current_t, n.current_x});
    }
}

void finishControlTrace(AirconProfile& trace, const AirconIterationContext& ctx,
                        const std::vector<AirconStateProposal>& proposals, AirconRecomputeReason reasons) {
    trace.reasons = static_cast<unsigned>(reasons);
    for (auto& unit : trace.units) {
        const auto& key = unit.at(0).get_ref<const std::string&>();
        const auto& n = ctx.run.thermal.getNode(key);
        unsigned mask = 0;
        nlohmann::json heat, maximum, flow, target;
        for (const auto& p : proposals) {
            if (p.airconKey != key) continue;
            mask |= static_cast<unsigned>(p.reasons);
            if (p.maxCapacityW) {
                maximum = *p.maxCapacityW;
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

const VertexProperties& ductUnit(AirconIterationContext& ctx) {
    return ctx.run.thermal.getNode(ctx.run.aircon.getAirconKeys().front());
}

// Capacity and fan searches own the operating point until they finish.
bool tryProvisionalSwitch(AirconIterationContext& ctx) {
    if (!ctx.ductPoint || ctx.run.aircon.hasCapacityFlowBoost()) return false;
    if (ctx.fanSearch && ctx.fanSearch->ownsSpeed()) return false;
    return ctx.ductPoint->provisionalSwitch(ctx.run.ventilation, ductUnit(ctx));
}

} // namespace

AirconRecomputeReason runAirconIteration(AirconIterationContext& ctx,
                                         const FlowRateMap& flowRates) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::AirconControl);
    if (auto* overrideFn = test_hooks::airconIterationOverride()) {
        if (auto forced = overrideFn(ctx)) {
            return *forced;
        }
    }

    const std::string meta(ctx.meta);
    auto* metrics = ctx.run.metrics;
    bool supplyHumidityChanged = false;
    // The coil load and the air-side enthalpy must use the same supply state.
    // A room-level humidity tolerance can leave a measurable latent load gap.
    constexpr double kMoistSupplyHumidityTol = 1e-8;  // kg/kg(DA)
    const double roomTol = detail::couplingHumidityTol(ctx.run.constants);
    const double humidityAbsTol = ctx.run.constants.moistEnthalpyEnabled
        ? std::min(kMoistSupplyHumidityTol, roomTol) : roomTol;
    std::vector<AirconStateProposal> proposals;
    auto* trace = metrics && metrics->airconProfile ? &*metrics->airconProfile : nullptr;
    if (trace) beginControlTrace(*trace, ctx);
    using Reason = AirconRecomputeReason;
    const auto finish = [&](Reason reason) {
        auto reasons = aggregateProposalReasons(proposals) | reason;
        if (supplyHumidityChanged) reasons |= Reason::SupplyHumidityChanged;
        const auto action = decideAirconIterationAction(reasons, metrics);
        if (trace) finishControlTrace(*trace, ctx, proposals, reasons);
        return action;
    };

    const auto timed = [&](int stage, const char* label, auto evaluate) {
        ScopedTimer timer(ctx.run.timings, label, meta);
        const auto start = std::chrono::steady_clock::now();
        const bool result = evaluate();
        if (metrics) {
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            metrics->airconMs += elapsed;
            if (trace) trace->stageMs[stage] = elapsed;
        }
        return result;
    };

    const bool provisional = tryProvisionalSwitch(ctx);
    // 1) ON/OFF（符号付き必要負荷）。OFF 変更があれば能力・風量より先に再計算へ戻る。
    const bool allAirconControlled = timed(0, "aircon_control", [&] {
        const auto onOffTiming = aircon::onoff::OnOffTimingLimits::fromSimulation(
            ctx.run.constants.airconMinOnTimesteps, ctx.run.constants.airconMinOffTimesteps,
            ctx.run.constants.airconControlIntervalTimesteps, ctx.run.simulationTimestepIndex);
        return ctx.run.aircon.controlAllAircons(
            ctx.run.thermal, effectiveAirconTemperatureToleranceK(ctx.run.constants), ctx.run.logs,
            &supplyHumidityChanged, humidityAbsTol, &proposals, &flowRates,
            ctx.run.constants.airconRestartBandK, ctx.heatingRestartBandK, onOffTiming, provisional,
            ctx.ductPoint && ctx.run.constants.moistEnthalpyEnabled &&
            ctx.ductPoint->supportsFanOnly(ctx.run.ventilation, ductUnit(ctx)));
    });

    if (!allAirconControlled) {
        if (provisional) ctx.ductPoint->switched(ductUnit(ctx).on);
        if (ctx.ductPoint && ctx.ductPoint->ownsSpeed()) ctx.ductPoint->cancel();
        return finish(Reason::OnOffChanged);
    }

    // 2) 処理熱（能力制限）を先に確定する。探索中は風量を動かさない。
    const bool adjustmentMade = timed(1, "aircon_capacity_adjust", [&] {
        return ctx.run.aircon.checkAndAdjustCapacity(
            ctx.run.thermal, ctx.run.ventilation, ctx.run.constants, flowRates, ctx.run.logs,
            &supplyHumidityChanged, humidityAbsTol, &proposals, ctx.ductCapacityLimited, ctx.ductPoint);
    });
    const bool speedOwned = ctx.ductPoint && ctx.ductPoint->ownsSpeed();
    if (adjustmentMade && speedOwned) ctx.ductPoint->cancel();
    // Keep the fan fixed during capacity search and until the moist
    // boundary settles. Proposals may still request an earlier stage.
    if (adjustmentMade || speedOwned || (ctx.run.constants.moistEnthalpyEnabled && supplyHumidityChanged))
        return finish(adjustmentMade ? Reason::CapacitySetpointChanged : Reason::None);

    // 3) 処理熱が安定したあと、最後に DUCT_CENTRAL 風量を処理熱へ合わせる。
    const bool ductFlowAdjusted = timed(2, "aircon_duct_flow_adjust", [&] {
        return ctx.run.aircon.checkAndAdjustDuctCentralAirflow(
            ctx.run.thermal, ctx.run.ventilation, flowRates, ctx.run.logs, &proposals, ctx.fanSearch);
    });

    return finish(ductFlowAdjusted ? Reason::AirflowChanged : Reason::None);
}

} // namespace simulation
