#include "core/coupling_options.h"
#include "simulation_data_profile.h"
#include "simulation_runner.h"

#include "aircon/aircon_airflow.h"
#include "aircon/aircon_controller.h"
#include "aircon/duct_operating_point.h"
#include "aircon/aircon_humidity_control.h"
#include "core/thermal/thermal_linear_utils.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/room_condensation.h"
#include "network/contaminant_network.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_aircon_iteration.h"
#include "simulation_context.h"
#include "simulation_coupled_step.h"
#include "simulation_coupling_control.h"
#include "simulation_error.h"
#include "simulation_inner_coupling.h"
#include "simulation_metrics.h"
#include "simulation_runner_helpers.h"
#include "simulation_runtime_state.h"
#include "simulation_timestep_result.h"
#include "simulation_timestep_state.h"
#include "transport/concentration_solver.h"
#include "utils/utils.h"

#include <boost/range/iterator_range.hpp>
#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace simulation::detail;

// 空調ノードの ON/OFF・mode 署名（外側ウォームスタート無効化判定）
std::uint64_t airconStateSignature(const ThermalNetwork& thermal) {
    using thermal_linear_utils::fnv1a64_update;
    std::uint64_t h = 0;
    const auto& g = thermal.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(g))) {
        const auto& n = g[v];
        if (n.getTypeCode() != VertexProperties::TypeCode::Aircon) continue;
        h = fnv1a64_update(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(v)));
        h = fnv1a64_update(h, n.on ? 1u : 0u);
        // mode 文字列の簡易ハッシュ
        h = fnv1a64_update(h, static_cast<std::uint64_t>(static_cast<std::uint8_t>(n.current_mode)));
    }
    return h;
}

// 受理検査で得た欠損量。検査に合格した状態のログを、同じ状態に対して検査を
// 再実行せずに後から出すために保持する。
struct AcceptedStateSummary {
    double thermalMaxW = 0.0;
    double thermalDefectK = 0.0;
    double humidityDefectKgKg = 0.0;
    double latentDefectW = 0.0;
    double humidityRelativeResidual = 0.0;
};

void logAcceptedStateSummary(simulation::Context& ctx, const AcceptedStateSummary& summary) {
    if (ctx.constants.logVerbosity <= 0) return;
    std::ostringstream message;
    message << "最終状態整合: thermal_max_W=" << summary.thermalMaxW
            << ", thermal_defect_K=" << summary.thermalDefectK
            << ", humidity_defect_kgkg=" << summary.humidityDefectKgKg
            << ", latent_defect_W=" << summary.latentDefectW
            << ", humidity_relative_residual=" << summary.humidityRelativeResidual;
    writeDomainLog(ctx.logs, "受入検査", message.str());
}

// One acceptance gate for the state that will be exported. A small update or
// an earlier successful sub-solve is not a substitute for these residuals.
// 合格時のみ summaryOut に欠損量を書く（ログ出力は logAcceptedStateSummary で行う）。
bool acceptedStateConverged(simulation::Context& ctx,
                             const TimestepInitialState& initial,
                             const SeparatedHeatSources& heatSources,
                             const CoupledStepData& step,
                             AcceptedStateSummary* summaryOut = nullptr) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::Convergence);
    if (step.controlOnly) return false;
    const auto& flows = step.flowRates;
    if (ctx.constants.pressureCalc && !ctx.ventilation.getLastPressureConverged()) return false;
    auto& graph = ctx.thermal.getGraph();
    double thermalDefectK = 0.0;
    if (ctx.constants.temperatureCalc) {
        if (anyUnphysicalCalcTemperature(graph)) return false;
        // 熱収支は水分と同じく対角係数で正規化した欠損を、連成の温度許容で判定する。
        // The humidity solve changes enthalpy after the thermal solve.
        // Refine only final acceptance, preserving stricter user settings.
        const double requested = couplingTemperatureTol(ctx.constants);
        const double temperatureTol = ctx.constants.moistEnthalpyEnabled
            ? std::min(requested, 1e-5) : requested;
        if (!ThermalSolverLinearDirect::validateCurrentState(
                ctx.thermal, ctx.constants, temperatureTol, ctx.logs, &thermalDefectK)) {
            std::ostringstream message;
            message << "熱の受理検査不合格: defect_K=" << thermalDefectK << ", tolerance_K=" << temperatureTol
                    << ", thermal_max_W=" << ctx.thermal.getLastThermalMaxBalance();
            writeDomainLog(ctx.logs, "受入検査", message.str());
            return false;
        }
    }
    double waterDefect = 0.0;
    double waterRelativeResidual = 0.0;
    MoistureBalanceTerms water;
    HumidityNetworkTerms terms;
    if (ctx.constants.humidityCalc) {
        ctx.humidity.buildTerms(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView(),
                                ctx.ventilation, terms);
        core::humidity::evaluateMoistureBalanceTerms(
            graph, terms, initial.humidityX, ctx.constants.timestep, water);
        const auto& linear = ctx.humidity.humiditySolverContext();
        if (!terms.updateVertices.empty() &&
            (!linear.factorized || terms.updateVertices != linear.updateVertices)) return false;
        // Ideal-room-load set nodes carry a moisture residual equal to the
        // ideal AC sink S_ac = -required_moisture_kg_s. Explain it before
        // accepting the coupled state. Collect once; a nested vertex scan is N².
        const auto idealRemovalBySetKey = aircon::humidity_control::idealRemovalByRoom(
            graph, ctx.thermal.humidityObservationNodes().idealUnits);
        auto idealRemovalAt = [&](Vertex roomV) -> double {
            if (idealRemovalBySetKey.empty()) return 0.0;
            auto it = idealRemovalBySetKey.find(graph[roomV].key);
            return it == idealRemovalBySetKey.end() ? 0.0 : it->second;
        };

        double residualSquared = 0.0;
        for (auto v : terms.updateVertices) {
            if (couplingHumidityUnphysical(graph[v].current_x)) return false;
            const size_t i = static_cast<size_t>(v);
            const double capacity = graph[v].effectiveMoistureCapacity();
            double diagonal = capacity / ctx.constants.timestep + terms.outSum[i];
            for (const auto& link : terms.moistureLinks[i]) diagonal += link.second;
            const double explained = water.residual[i] + idealRemovalAt(v);
            const double defect = std::abs(explained) / std::max(diagonal, 1e-30);
            if (!std::isfinite(defect)) return false;
            waterDefect = std::max(waterDefect, defect);
            // Match the humidity solver's row scaling: inventory rows use
            // dt/C, algebraic rows remain in kg/s. Evaluate the current state,
            // not the pre-relaxation vector that the linear solver checked.
            const double scaled = explained *
                (capacity > 0.0 ? ctx.constants.timestep / capacity : 1.0);
            residualSquared += scaled * scaled;
        }
        ctx.humidity.setLastMoistureBalance(water);
        // This is an absolute humidity defect; the linear solver tolerance is
        // a dimensionless relative residual and must not be mixed with it.
        const double tolerance = couplingHumidityTol(ctx.constants);
        if (waterDefect > tolerance) {
            writeDomainLog(ctx.logs, "受入検査", "水分収支未達: normalized=" + std::to_string(waterDefect));
            return false;
        }
        if (!terms.updateVertices.empty()) {
            const double rhsNorm = linear.rhs.norm();
            waterRelativeResidual = std::sqrt(residualSquared);
            if (rhsNorm > 0.0) waterRelativeResidual /= rhsNorm;
            const double linearTolerance = ctx.constants.humiditySolverTolerance > 0.0
                ? ctx.constants.humiditySolverTolerance : 1e-9;
            if (!std::isfinite(waterRelativeResidual) || waterRelativeResidual > linearTolerance) {
                std::ostringstream message;
                message << "最終水分収支未達: relative=" << waterRelativeResidual
                        << ", tolerance=" << linearTolerance;
                writeDomainLog(ctx.logs, "受入検査", message.str());
                return false;
            }
        }
    }
    double latentDefect = 0.0;
    if (simulation::latentCouplingActive(ctx.constants)) {
        auto mixed = heatSources.humidityLatent;
        std::vector<double> raw;
        updateLatentFromPhaseChange(graph, water, 1.0, mixed, &raw,
                                    ctx.constants.moistEnthalpyEnabled ? &terms : nullptr);
        for (size_t i = 0; i < raw.size(); ++i) {
            const double defect = std::abs(raw[i] - heatSources.humidityLatent[i]);
            const double tolerance = simulation::detail::couplingLatentTolW(
                ctx.constants, std::max(std::abs(raw[i]), std::abs(heatSources.humidityLatent[i])));
            if (!std::isfinite(defect) || defect > tolerance) return false;
            latentDefect = std::max(latentDefect, defect);
        }
    }
    if (ctx.constants.temperatureCalc && ctx.constants.humidityCalc &&
        !ctx.aircon.acceptedHumidityConverged(ctx.thermal, flows, couplingHumidityTol(ctx.constants), ctx.logs)) return false;
    if (ctx.constants.temperatureCalc) ctx.aircon.validateAcceptedCapacity(ctx.thermal, flows);
    if (summaryOut) {
        summaryOut->thermalMaxW = ctx.thermal.getLastThermalMaxBalance();
        summaryOut->thermalDefectK = thermalDefectK;
        summaryOut->humidityDefectKgKg = waterDefect;
        summaryOut->latentDefectW = latentDefect;
        summaryOut->humidityRelativeResidual = waterRelativeResidual;
    }
    return true;
}
} // namespace

namespace { struct RetryWithoutEarlyStop {}; }

static void initializeAttemptHeatSources(simulation::Context& ctx, SeparatedHeatSources& heatSources) {
    ensureHeatSourceVectors(heatSources,
                            static_cast<size_t>(boost::num_vertices(ctx.thermal.getGraph())));
    // タイムステップ開始時の heat_source を scheduled として保持
    captureScheduledHeatSources(ctx.thermal.getGraph(), heatSources);
    std::fill(heatSources.airconSensible.begin(), heatSources.airconSensible.end(), 0.0);

    // 同一 ThermalNetwork に保持した前ステップ潜熱を latent(0) として引き継ぐ
    if (simulation::latentCouplingActive(ctx.constants) &&
        ctx.thermal.carriedHumidityLatent().size() == heatSources.humidityLatent.size()) {
        heatSources.humidityLatent = ctx.thermal.carriedHumidityLatent();
    } else {
        std::fill(heatSources.humidityLatent.begin(), heatSources.humidityLatent.end(), 0.0);
    }
}

static void commitHeatSources(simulation::Context& ctx, const SeparatedHeatSources& heatSources) {
    // Only scheduled sources survive a step. The previous latent load is
    // already retained separately as the next iteration's initial guess.
    // finish() removes the temporary condensation terms from this schedule.
    if (simulation::latentCouplingActive(ctx.constants)) {
        ctx.thermal.setCarriedHumidityLatent(heatSources.humidityLatent);
        auto& graph = ctx.thermal.getGraph();
        for (auto v : boost::make_iterator_range(boost::vertices(graph)))
            graph[v].heat_source = heatSources.scheduled[v];
    } else {
        ctx.thermal.clearCarriedHumidityLatent();
    }
}

static bool eligibleForEarlyStop(const VertexProperties& ac, bool heating) {
    return ac.on && (heating || ac.current_mode == AirconRequestedMode::Cooling) &&
        ac.control_mode == AirconControlMode::TemperaturePriority &&
        !ac.min_on_timesteps.value_or(0) && !ac.min_off_timesteps.value_or(0) &&
        aircon::airflow::isDuctCentralModel(ac) && !aircon::humidity_control::enabled(ac);
}

static void configureEarlyStop(simulation::Context& ctx, simulation::InnerCouplingContext& innerCtx,
                               CoupledStepData& step, bool& stoppedEarly, bool* earlyTrial,
                               bool findSpeed, std::optional<double> heatingRestartBandK,
                               simulation::AirconProfile* trace) {
    auto* metrics = ctx.metrics;
    // Predict only the rejection of an ON trial. The unconstrained OFF
    // solution must still pass the normal restart, humidity and balance checks.
    if (earlyTrial && findSpeed && coupling_options::earlyStop() &&
        !ctx.constants.airconControlIntervalTimesteps && !ctx.constants.airconMinOnTimesteps &&
        !ctx.constants.airconMinOffTimesteps) {
        const auto& ac = ctx.thermal.getNode(ctx.aircon.getAirconKeys().front());
        const bool heating = ac.current_mode == AirconRequestedMode::Heating;
        if (eligibleForEarlyStop(ac, heating)) {
            innerCtx.tryEarlyStop = [&ctx, &step, &stoppedEarly, &ac, heating, earlyTrial, heatingRestartBandK, metrics, trace] {
                const double demand = heating ? ac.required_heat_w : -ac.required_heat_w;
                // Screening margin only. Near zero, finish the usual ON solve.
                constexpr double reverseMarginW = 100.;
                if (!(std::isfinite(demand) && demand < -reverseMarginW) ||
                    ac.aircon_control_state != AirconControlState::SetpointControlled ||
                    ac.current_pre_temp != ac.current_requested_pre_temp ||
                    ctx.aircon.hasCapacityFlowBoost()) return false;
                const double outlet = ac.current_t, humidity = ac.current_x;
                bool changed = false;
                stoppedEarly = !ctx.aircon.controlAllAircons(
                    ctx.thermal, effectiveAirconTemperatureToleranceK(ctx.constants), ctx.logs,
                    &changed, couplingHumidityTol(ctx.constants), nullptr, &step.flowRates,
                    ctx.constants.airconRestartBandK, heatingRestartBandK, {}, true);
                if (stoppedEarly) {
                    *earlyTrial = true;
                    const auto reasons = simulation::reasonsFromAirconFlags(false, false, false, changed);
                    simulation::recordAirconRecomputeMetrics(metrics, reasons);
                    if (trace) {
                        trace->reasons = static_cast<unsigned>(reasons);
                        trace->units.push_back({ac.key, toWireString(ac.current_mode), toWireString(ac.control_mode),
                            true, airconControlStateName(AirconControlState::SetpointControlled),
                            ac.current_requested_pre_temp, ac.current_requested_pre_temp,
                            heating ? demand : -demand, outlet, humidity, ac.on,
                            airconControlStateName(ac.aircon_control_state), ac.current_pre_temp, ac.current_x,
                            trace->reasons, nullptr, nullptr, nullptr, nullptr});
                    }
                }
                return stoppedEarly;
            };
        }
    }
}

static void commitAttemptResult(simulation::Context& ctx, CoupledStepData& step,
                                const SeparatedHeatSources& heatSources, TimestepResult& timestepResultOut) {
    ctx.aircon.observeAirconStateSignature(airconStateSignature(ctx.thermal));

    const auto sharedNodeState = makeSharedNodeStateArgs(ctx.thermal);
    const auto concStats = transport::updateConcentrationIfEnabled(ctx.constants,
                                            ctx.ventilation,
                                            sharedNodeState.nodeGraph,
                                            sharedNodeState.nodeState,
                                            ctx.contaminant,
                                            ctx.logs,
                                            ctx.timings,
                                            std::string(ctx.meta));
    if (!concStats.converged) {
        throw simulation::Error(
            simulation::ErrorCode::ConcentrationNotConverged,
            "Concentration transport solve failed (singular, non-finite or negative solution)");
    }

    try {
        buildTimestepResult(ctx.constants, ctx.ventilation, ctx.thermal, ctx.humidity,
                            ctx.contaminant, ctx.aircon, step.flowRates, ctx.logs, timestepResultOut,
                            ctx.simulationTimestepIndex);
    } catch (const simulation::Error& error) {
        if (error.code() != simulation::ErrorCode::AirconPowerFailed) throw;
        throw simulation::Error(error.code(), std::string(error.what()) +
            ", step_index=" + std::to_string(ctx.simulationTimestepIndex));
    }
    commitHeatSources(ctx, heatSources);
}

// Capacity-constrained cooling must search an accepted physical operating
// point regardless of the selected room heat-balance equation. Keep the
// distinct opt-in stop/restart predictor and its startup policy unchanged.
static aircon::airflow::DuctOperatingPoint* ductPointForControl(
    simulation::Context& ctx, aircon::airflow::DuctOperatingPoint& point, bool tryRestart) {
    if (ctx.aircon.getAirconKeys().size() != 1 || !ctx.constants.temperatureCalc ||
        !ctx.constants.pressureCalc || !ctx.constants.humidityCalc) return nullptr;
    const auto& ac = ctx.thermal.getNode(ctx.aircon.getAirconKeys().front());
    if (tryRestart && point.useForControl(ctx.constants.moistEnthalpyEnabled, ac)) return &point;
    const bool capacitySearch = point.enabled(true) &&
        ac.current_mode == AirconRequestedMode::Cooling && aircon::airflow::isDuctCentralModel(ac);
    return capacitySearch ? &point : nullptr;
}

static bool prepareDuctTrial(simulation::Context& ctx, simulation::InnerCouplingContext& innerCtx,
                             aircon::airflow::DuctOperatingPoint& ductPoint,
                             const simulation::AirconIterationBudget& budget,
                             std::size_t airconCount, std::size_t iteration, bool tryRestart) {
    if (tryRestart) ductPoint.seedRestart(ctx.ventilation,
        ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()), ctx.logs);

    // Capacity-driven airflow and the operating-point search take
    // precedence over the inner sensible-load speed correction.
    // This must also hold with all beta options disabled (#295).
    // In a slow wet-coil solve, provisional fan corrections move the
    // humidity root. Finish the boundary at fixed speed, then still
    // require the outer fan curve and all acceptance checks to pass.
    const bool wetDuct = ctx.constants.moistEnthalpyEnabled && airconCount == 1 &&
        ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()).current_mode == AirconRequestedMode::Cooling &&
        aircon::airflow::isDuctCentralModel(ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()));
    const bool refineFan = wetDuct && budget.control > budget.maxControl / 2;
    if (refineFan) {
        innerCtx.constants.ventilationTolerance = std::min(ctx.constants.ventilationTolerance, 5e-9);
        innerCtx.constants.couplingHumidityTolerance = std::min(couplingHumidityTol(ctx.constants), 1e-10);
        // Resolve temperature noise below the relative fan-speed tolerance
        // for a 1 K coil lift. Never loosen a stricter user tolerance.
        innerCtx.constants.couplingTemperatureTolerance = std::min(
            couplingTemperatureTol(innerCtx.constants), aircon::airflow::kFanRatioTol);
    }
    innerCtx.holdFanSpeed = (wetDuct && iteration > 0) ||
        ductPoint.ownsSpeed() ||
        (airconCount == 1 && ctx.aircon.hasCapacityFlowBoost());
    return wetDuct;
}

static void setTrialRelaxation(simulation::Context& ctx, simulation::InnerCouplingContext& innerCtx,
                               const simulation::AirconIterationBudget& budget, bool wetDuct,
                               bool dampDuctRetry, unsigned consecutiveRejections) {
    // A small alternating pressure/temperature cycle can span
    // several final checks. Dampen the next trial only, keeping
    // all tolerances and the independent balance check intact.
    innerCtx.constants.temperatureRelaxation = ctx.constants.temperatureRelaxation;
    const bool slowBoundary = wetDuct && budget.boundary > 3 * budget.maxBoundary / 4;
    if (dampDuctRetry || slowBoundary || (ctx.constants.moistEnthalpyEnabled && consecutiveRejections >= 4)) {
        auto& alpha = innerCtx.constants.temperatureRelaxation;
        if (!(alpha > 0.0 && alpha <= 0.5)) alpha = 0.5;
    }
    if (dampDuctRetry)
        innerCtx.constants.humidityRelaxation = std::min(0.5, ctx.constants.humidityRelaxation);
}

// A numerical failure is not evidence of a reverse load. Preserve only
// the affected equipment identifiers so the outer controller can evaluate
// an independent, fully accepted free-temperature PTX trial.
struct PtxRetryExhausted : std::runtime_error {
    beta_coupling::TrialRetryUnits units;
    explicit PtxRetryExhausted(const simulation::PtxNumericalRetry& retry)
        : std::runtime_error(retry.failure), units(retry.units) {}
};

// A rejected trial may not bypass explicit timing guards on a new OFF
// command. Use the same accepted-duration state and policy as controlAllAircons.
static bool permitsNumericalOffProbe(const VertexProperties& unit,
                                     const aircon::AirconAttemptWarmState& warm,
                                     const SimulationConstants& constants, long timestep) {
    const auto timing = aircon::onoff::OnOffTimingLimits::fromSimulation(
        constants.airconMinOnTimesteps, constants.airconMinOffTimesteps,
        constants.airconControlIntervalTimesteps, timestep);
    if (aircon::onoff::shouldThrottleOnOffControl(timing)) return false;
    const auto began = warm.onOffDurationBeganOn.find(unit.key);
    const bool acceptedOn = began == warm.onOffDurationBeganOn.end() ? unit.on : began->second;
    const auto duration = warm.onOffDuration.find(unit.key);
    const auto state = duration == warm.onOffDuration.end()
        ? aircon::onoff::OnOffDurationState{} : duration->second;
    return !aircon::onoff::applyMinOnOffDuration(false, acceptedOn, state,
        aircon::onoff::resolveMinOnTimesteps(unit.min_on_timesteps, timing.minOnTimesteps),
        aircon::onoff::resolveMinOffTimesteps(unit.min_off_timesteps, timing.minOffTimesteps)).shouldBeOn;
}

static void setOffControlCommand(VertexProperties& unit) {
    unit.current_mode = AirconRequestedMode::Off;
    unit.on = false;
    unit.aircon_control_state = AirconControlState::Off;
    unit.current_pre_temp = unit.current_requested_pre_temp;
    unit.required_heat_w = std::numeric_limits<double>::quiet_NaN();
}

static void retryPtxNumericalRetry(simulation::Context& ctx, simulation::InnerCouplingContext& innerCtx,
                                  const simulation::PtxNumericalRetry& demand,
                                  simulation::AirconIterationBudget& budget, std::size_t iteration) {
    auto airconCtx = simulation::makeAirconIterationContext(ctx, ctx.meta);
    airconCtx.fanSearch = innerCtx.fanSearch;
    // One outer control pass per command change; do not grant an extra
    // retry budget or run normal controls on a failed physical candidate.
    const bool hold = innerCtx.holdFanSpeed || budget.control + 1 >= budget.maxControl;
    if (!simulation::advancePtxRetry(airconCtx, demand, hold, iteration + 1))
        throw PtxRetryExhausted(demand);
    budget.count(simulation::AirconIterationAction::RecomputeForFlow, innerCtx.refreshDuctLimit);
    innerCtx.changedBoundary = "ptx_numerical_retry";
}

namespace {
struct AirconPassRecorder {
    simulation::AirconProfile* trace;
    const simulation::TimestepSolveMetrics& metrics;
    std::size_t iteration;
    std::size_t innerStart = 0;
    double p0 = 0, t0 = 0, x0 = 0;

    AirconPassRecorder(simulation::AirconProfile* profile, const simulation::TimestepSolveMetrics& stats,
                       std::size_t index) : trace(profile), metrics(stats), iteration(index) {
        if (!trace) return;
        trace->begin();
        innerStart = metrics.coupledIterations;
        p0 = metrics.pressureMs;
        t0 = metrics.thermalMs;
        x0 = metrics.humidityMs;
    }

    void operator()(const char* exitName) const {
        if (!trace) return;
        trace->record({iteration + 1, exitName, trace->reasons, metrics.coupledIterations - innerStart,
                       trace->boosts, trace->heatingRetries, metrics.pressureMs - p0,
                       metrics.thermalMs - t0, metrics.humidityMs - x0,
                       trace->stageMs[0], trace->stageMs[1], trace->stageMs[2], std::move(trace->units)});
    }
};
} // namespace

static void runTimestepAttempt(simulation::Context& ctx, TimestepResult& timestepResultOut,
                               std::optional<double> heatingRestartBandK, bool* earlyTrial = nullptr,
                               bool dampDuctRetry = false, bool predictOnly = false) {
    auto* metrics = ctx.metrics;
    metrics->reset();

    const bool logEnabled = (ctx.constants.logVerbosity > 0);
    int totalIterations = 0;
    CoupledStepData step;

    const TimestepInitialState initial =
        captureTimestepInitialState(ctx.thermal, ctx.constants.humidityCalc);
    ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(ctx.thermal);

    // The same X_n is required by any exact water-block reduction,
    // including sensible heat with humidity-dependent equipment.
    if (ctx.constants.humidityCalc) {
        ctx.thermal.setMoistEnthalpyHumidityXn(initial.humidityX);
    } else {
        ctx.thermal.clearMoistEnthalpyHumidityXn();
    }
    ctx.aircon.setMoistEnthalpyEnabled(ctx.constants.moistEnthalpyEnabled);

    std::optional<core::humidity::RoomCondensation> condensation;
    // Explicit beta runs retain their sequential solver and compatibility checks.
    // Moist balances subtract the drained vapour enthalpy as well as releasing latent heat.
    if (ctx.constants.temperatureCalc && ctx.constants.humidityCalc &&
        coupling_options::condensation().enabled(true)) {
        condensation.emplace(ctx.humidity.humiditySolverContext(), ctx.thermal.getGraph(), ctx.constants.moistEnthalpyEnabled);
    }
    SeparatedHeatSources heatSources;
    initializeAttemptHeatSources(ctx, heatSources);

    // 1 台のときだけ区間探索する。試行のローカルなので TimestepAttemptStart には入れない。
    aircon::airflow::HeatingFanSpeedSearch heatingFanSearch;
    auto innerCtx = simulation::makeInnerCouplingContext(ctx);
    const auto airconCount = ctx.aircon.getAirconKeys().size();
    // Preserve the minimum-speed opt-in; ordinary sensible recovery is
    // distinct from the existing lower-feasible-speed search.
    aircon::airflow::DuctOperatingPoint ductPoint{
        !aircon::airflow::DuctOperatingPoint::enabled(ctx.constants.moistEnthalpyEnabled)};
    const bool tryRestart = airconCount == 1 && ctx.constants.temperatureCalc &&
        ctx.constants.pressureCalc && ctx.constants.humidityCalc &&
        aircon::airflow::DuctOperatingPoint::enabled(ctx.constants.moistEnthalpyEnabled);
    const bool findSpeed = tryRestart && !ctx.constants.moistEnthalpyEnabled;
    if (airconCount && simulation::AirconProfile::enabled()) metrics->airconProfile.emplace();
    auto* trace = metrics->airconProfile ? &*metrics->airconProfile : nullptr;
    if (airconCount == 1) {
        innerCtx.fanSearch = &heatingFanSearch;
        innerCtx.startedOff = !ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()).on;
    }

    bool stoppedEarly = false;
    configureEarlyStop(ctx, innerCtx, step, stoppedEarly, earlyTrial, findSpeed, heatingRestartBandK, trace);

    const std::uint64_t airconSigBefore = airconStateSignature(ctx.thermal);
    const bool forceMinTwo = ctx.aircon.shouldForceMinTwoCouplingIters(airconSigBefore);
    // Current-step capacity, humidity and airflow trials start from fresh search state.
    ctx.aircon.resetTimestepControlSearches();

    simulation::AirconIterationBudget budget{
        effectiveMaxAirconControlIterations(ctx.constants),
        effectiveMaxCouplingIterations(ctx.constants), 8 * airconCount};
    const auto requireNextCandidate = [&]() {
        if (!budget.startNextCandidate())
            throw simulation::Error(simulation::ErrorCode::CouplingMaxIterations,
                                    "Humidity airflow candidate limit exceeded");
    };
    SeparatedHeatSources acceptedCandidateHeatSources = heatSources;
    bool outerLoopConverged = false;
    bool stateAcceptanceRejected = false;
    unsigned consecutiveRejections = 0;
    for (std::size_t iteration = 0; budget.control < budget.maxControl; ++iteration) {
        const AirconPassRecorder recordPass(trace, *metrics, iteration);
        heatingFanSearch.beginIteration();
        consecutiveRejections = stateAcceptanceRejected ? consecutiveRejections + 1 : 0;
        stateAcceptanceRejected = false;
        metrics->outerIterations = iteration + 1;
        // 外側反復開始時: 空調顕熱をクリア（scheduled / latent は維持）
        std::fill(heatSources.airconSensible.begin(), heatSources.airconSensible.end(), 0.0);
        composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);

        const int loopIndex1Based = simulation::toLogIndex1Based(iteration);
        const std::string loopLabel =
            "圧力-温度連成計算-エアコン制御ループ " + std::to_string(loopIndex1Based) + ":";
        {
            ScopedLogSection coupledScope(ctx.logs, loopLabel);

            // 湿度連成の前に空調吹出境界を整える（current_x=0 固定境界による室内乾燥を防ぐ）
            ctx.aircon.syncHumidityBoundariesBeforeSolve(ctx.thermal);
            ctx.aircon.prepareAirflowForSolve(ctx.thermal, ctx.ventilation);
            const bool wetDuct = prepareDuctTrial(ctx, innerCtx, ductPoint, budget,
                                                  airconCount, iteration, tryRestart);
            try {
                setTrialRelaxation(ctx, innerCtx, budget, wetDuct, dampDuctRetry, consecutiveRejections);
                if (const auto demand = runInnerCoupling(innerCtx, logEnabled, iteration, initial, step,
                        totalIterations, heatSources, forceMinTwo && iteration == 0)) {
                    retryPtxNumericalRetry(ctx, innerCtx, *demand, budget, iteration);
                    heatSources = acceptedCandidateHeatSources;
                    recordPass("ptx_demand");
                    logAirconRecompute(ctx.logs, logEnabled);
                    continue;
                }
            } catch (const simulation::Error& error) {
                if (dynamic_cast<const simulation::OppositeModeOutletTemperatureError*>(&error) != nullptr)
                    throw;
                const bool unavailableTrial =
                    dynamic_cast<const simulation::ThermalDomainError*>(&error) != nullptr ||
                    error.code() == simulation::ErrorCode::CouplingMaxIterations;
                if (!unavailableTrial || !ctx.aircon.rejectHumidityAirflowCandidate(
                        ctx.thermal, ctx.ventilation, ctx.logs, error.what()))
                    throw;
                if (!budget.startNextCandidate()) throw;
                recordPass("trial_rejected");
                heatSources = acceptedCandidateHeatSources;
                continue;
            }

            if (!ctx.constants.pressureCalc) {
                step.flowRates = ctx.ventilation.collectFlowRateMap();
            }

            if (stoppedEarly) {
                stoppedEarly = false;
                innerCtx.refreshDuctLimit = false;
                ++budget.control;
                recordPass("early_stop");
                continue;
            }
            runDecoupledHumidityStep(innerCtx, initial, step, iteration, &heatSources);

            const std::string airconMeta =
                simulation::appendLoopMeta(ctx.meta, loopIndex1Based);
            auto airconCtx = simulation::makeAirconIterationContext(ctx, airconMeta);
            airconCtx.fanSearch = innerCtx.fanSearch;
            airconCtx.ductCapacityLimited = innerCtx.refreshDuctLimit;
            airconCtx.ductPoint = ductPointForControl(ctx, ductPoint, tryRestart);
            airconCtx.heatingRestartBandK = heatingRestartBandK;
            const auto airconAction =
                runAirconIteration(airconCtx, step.flowRates, totalIterations);

            // Never let an early stop create a new on/off hold. A restart
            // must replay the original ON branch (including minimum speed).
            if (earlyTrial && *earlyTrial && ctx.thermal.getNode(ctx.aircon.getAirconKeys().front()).on)
                throw RetryWithoutEarlyStop{};

            if (!budget.count(airconAction, innerCtx.refreshDuctLimit)) {
                throw simulation::Error(simulation::ErrorCode::HumidityNotConverged,
                    "Aircon supply humidity boundary did not converge at step " + std::to_string(ctx.simulationTimestepIndex));
            }
            if (airconAction != simulation::AirconIterationAction::Accept) {
                innerCtx.changedBoundary = simulation::airconPassName(airconAction);
                recordPass(simulation::airconPassName(airconAction));
                logAirconRecompute(ctx.logs, logEnabled);
                continue;
            }

            const auto invalidOutlet = ctx.constants.humidityCalc
                ? ctx.aircon.invalidMixedSupplyOutlet(ctx.thermal, step.flowRates) : std::string{};
            if (!invalidOutlet.empty()) {
                if (!ctx.aircon.rejectHumidityAirflowCandidate(
                        ctx.thermal, ctx.ventilation, ctx.logs, invalidOutlet))
                    throw simulation::Error(simulation::ErrorCode::CapacityConstraintUnresolved, invalidOutlet);
                requireNextCandidate();
                recordPass("invalid_outlet");
                heatSources = acceptedCandidateHeatSources;
                continue;
            }
            // 同一状態の受理検査は 1 回だけ行う。advanceHumidityAirflowSearch が false の
            // ときは熱・湿気・換気の状態を変えないため、この結果をそのまま最終判定に使う。
            AcceptedStateSummary acceptedSummary;
            // A changed control already restarted the loop above. If ON
            // was held, reuse the ordinary unchanged-boundary retry.
            stateAcceptanceRejected = !acceptedStateConverged(
                ctx, initial, heatSources, step, &acceptedSummary);
            if (stateAcceptanceRejected) {
                recordPass("acceptance_rejected");
                continue;
            }

            acceptedCandidateHeatSources = heatSources;
            if (ctx.constants.humidityCalc && ctx.constants.temperatureCalc &&
                ctx.aircon.advanceHumidityAirflowSearch(ctx.thermal, ctx.ventilation, step.flowRates, ctx.logs)) {
                requireNextCandidate();
                recordPass("humidity_search");
                continue;
            }
            // 熱の合否は acceptedStateConverged（validateCurrentState）が温度欠損で判定済み。
            // 状態は変わっていないので再検査せず、ログだけ出す。
            if (condensation && condensation->advance(ctx.thermal.getGraph(), ctx.constants.timestep, heatSources.scheduled)) {
                acceptedCandidateHeatSources = heatSources;
                innerCtx.refineCondensationFlow();
                // A 1e-3 room tolerance is too coarse for the saturation
                // boundary. Refine only this attempt, never the user's input.
                if (ctx.constants.moistEnthalpyEnabled) {
                    auto& local = innerCtx.constants;
                    local.couplingHumidityTolerance = std::min(couplingHumidityTol(local), 1e-10);
                    local.couplingTemperatureTolerance = std::min(couplingTemperatureTol(local), 1e-6);
                }
                recordPass("room_condensation");
                continue;
            }
            logAcceptedStateSummary(ctx, acceptedSummary);

            recordPass("accepted");
            outerLoopConverged = true;
            logOuterLoopConverged(ctx.logs, logEnabled, loopIndex1Based);
            break;
        }
    }

    if (!outerLoopConverged && stateAcceptanceRejected) {
        throw simulation::Error(simulation::ErrorCode::CouplingMaxIterations,
            "Final coupled state did not satisfy thermal/moisture/latent acceptance criteria within the iteration limit");
    }
    ensureOuterAirconLoopConverged(outerLoopConverged);
    // Discard a free-temperature prediction before committing any history or output.
    if (predictOnly) return;

    commitAttemptResult(ctx, step, heatSources, timestepResultOut);

    if (condensation) condensation->finish(ctx.thermal.getGraph(), metrics);
    logTimestepFinished(ctx.logs, logEnabled, totalIterations);
    metrics->finalizeTimestepOuterStats();
}

void runSimulation(VentilationNetwork& ventNetwork,
                   ThermalNetwork& thermalNetwork,
                   HumidityNetwork& humidityNetwork,
                   ContaminantNetwork& contaminantNetwork,
                   AirconController& airconController,
                   const SimulationConstants& constants,
                   TimestepResult& timestepResultOut,
                   std::ostream& logs,
                   TimingList& timings,
                   const std::string& meta,
                   simulation::TimestepSolveMetrics* metricsIn,
                   long simulationTimestepIndex) {
    simulation::TimestepSolveMetrics localMetrics;
    auto* metrics = metricsIn ? metricsIn : &localMetrics;
    simulation::Context ctx{ventNetwork, thermalNetwork, humidityNetwork, contaminantNetwork,
                            airconController, constants, logs, timings, meta, metrics,
                            simulationTimestepIndex};
    TimestepResult scratch;
    simulation::detail::solveIntoScratch(ctx, scratch);
    timestepResultOut = std::move(scratch);
}

void simulation::detail::solveIntoScratch(simulation::Context& ctx, TimestepResult& timestepResultOut) {
    const auto& constants = ctx.constants;
    auto& thermalNetwork = ctx.thermal;
    auto& airconController = ctx.aircon;
    auto& logs = ctx.logs;
    auto* metrics = ctx.metrics;
    metrics->offOutletRetryAccepted = 0;
    metrics->offOutletRetryRejected = 0;
    struct TimestepAttemptStart {
        CoupledNetworkRuntimeState& network;  // 毎ステップ確保し直さず使い回す
        ventilation::WindPressureHistory windHistory;
        bool pressureConverged = false;
        aircon::AirconAttemptWarmState airconWarm;

        explicit TimestepAttemptStart(CoupledNetworkRuntimeState& buffer) : network(buffer) {}
        void capture(simulation::Context& ctx) {
            simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::RetryCapture);
            network.capture(ctx.thermal.getGraph(), ctx.ventilation.getGraph());
            windHistory = ctx.ventilation.windPressureHistory();
            pressureConverged = ctx.ventilation.getLastPressureConverged();
            ctx.aircon.captureAttemptWarmState(airconWarm);
        }
        void restore(simulation::Context& ctx,
                     ThermalChange change = ThermalChange::Pattern) const {
            simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::RetryRestore);
            network.restore(ctx.thermal.getGraph(), ctx.ventilation.getGraph());
            ctx.ventilation.windPressureHistory() = windHistory;
            ctx.ventilation.setLastPressureConverged(pressureConverged);
            ctx.ventilation.invalidatePressureSolverContext();
            ctx.thermal.notifyChanged(change);
            ctx.thermal.syncFlowRatesFromVentilationNetwork(ctx.ventilation);
            ctx.humidity.invalidateCaches();
            ctx.aircon.restoreAttemptWarmState(airconWarm);
        }
    };
    TimestepAttemptStart start(ctx.aircon.attemptStateBuffer());
    // Resolve all enabled units together using the same free temperatures.
    using Mode = AirconRequestedMode;
    std::vector<std::pair<std::string, Mode>> choices;
    if (constants.temperatureCalc) {
        for (const auto& key : airconController.getAirconKeys()) {
            const auto& unit = thermalNetwork.getNode(key);
            if (unit.auto_setpoints && unit.current_mode == Mode::Auto)
                choices.emplace_back(key, Mode::Off);
        }
    }
    if (!choices.empty()) {
        start.capture(ctx);
        for (const auto& choice : choices) {
            auto& unit = thermalNetwork.getNode(choice.first);
            unit.current_mode = Mode::Off;
            unit.on = false;
        }
        // 停止試算は発停だけを変え、熱回路網の節点・枝の構成は変えない。
        // 記号解析は残し、因子は捨てる。疎パターンが変われば patternHash の照合で再解析される。
        thermalNetwork.notifyChanged(ThermalChange::Values);
        try {
            runTimestepAttempt(ctx, timestepResultOut, std::nullopt, nullptr, false, true);
            for (auto& [key, mode] : choices) {
                const auto& unit = thermalNetwork.getNode(key);
                const double t = thermalNetwork.getNode(unit.set_node).current_t;
                const auto [heat, cool] = *unit.auto_setpoints;
                if (t < heat) mode = Mode::Heating;
                if (t > cool) mode = Mode::Cooling;
            }
        } catch (...) {
            start.restore(ctx, ThermalChange::Values);
            throw;
        }
        start.restore(ctx, ThermalChange::Values);
        for (const auto& [key, mode] : choices) {
            auto& unit = thermalNetwork.getNode(key);
            unit.current_mode = mode;
            const auto [heat, cool] = *unit.auto_setpoints;
            unit.current_pre_temp = unit.current_requested_pre_temp = mode == Mode::Cooling ? cool : heat;
            if (mode == Mode::Off) unit.on = false;
        }
    }
    bool ordinaryHeating = false;
    bool canRetryOppositeOutlet = false;
    if (constants.temperatureCalc) {
        for (const auto& key : airconController.getAirconKeys()) {
            const auto& node = thermalNetwork.getNode(key);
            ordinaryHeating |= !constants.airconRestartBandExplicit &&
                aircon::onoff::usesOrdinaryHeatingRestartBand(node.current_mode, node.control_mode);
            canRetryOppositeOutlet |= node.control_mode == AirconControlMode::TemperaturePriority &&
                (node.current_mode == AirconRequestedMode::Heating ||
                 node.current_mode == AirconRequestedMode::Cooling) &&
                aircon::airflow::isDuctCentralModel(node);
        }
    }
    if (!ordinaryHeating && !canRetryOppositeOutlet) {
        runTimestepAttempt(ctx, timestepResultOut, std::nullopt);
        return;
    }

    start.capture(ctx);
    const auto& bands = aircon::onoff::kHeatingRestartBandsK;
    const auto bandCount = ordinaryHeating ? bands.size() : 1;
    simulation::TimestepDiagnostics retries;
    simulation::AirconProfile::Timer attempt;
    attempt.restart();
    const auto recordDiscarded = [&](nlohmann::json event) {
        attempt.stampDiscarded(event);
        retries.record(std::move(event));
    };
    // 同じ設定幅での再試行は1回だけ。再試行中の例外をこの層で捕捉し直さない。
    const auto runDuctAttempt = [&](std::optional<double> band) {
        bool earlyTrial = false;
        bool damped = false;
        try {
            runTimestepAttempt(ctx, timestepResultOut, band, &earlyTrial);
            return;
        } catch (const RetryWithoutEarlyStop&) {
            // 仮停止を解除して再計算する。
        } catch (const simulation::Error& error) {
            if (!earlyTrial) {
                const auto& keys = ctx.aircon.getAirconKeys();
                if (!constants.moistEnthalpyEnabled || keys.size() != 1 ||
                    error.code() != simulation::ErrorCode::CouplingMaxIterations ||
                    !aircon::airflow::DuctOperatingPoint::enabled(true) ||
                    thermalNetwork.getNode(keys.front()).current_mode != AirconRequestedMode::Cooling)
                    throw;
                // 全熱交換器の還気履歴による二周期振動に対する緩和。
                damped = true;
                recordDiscarded({{"kind", "duct_moist_coupling_retry"},
                                {"previous_error", error.what()}});
            }
        }
        if (!damped) {
            recordDiscarded({{"kind", "duct_early_stop_rejected"},
                            {"discarded_coupled_iterations", metrics->coupledIterations},
                            {"discarded_pressure_solves", metrics->pressureSolveCalls}});
        }
        start.restore(ctx);
        attempt.restart();
        runTimestepAttempt(ctx, timestepResultOut, band, nullptr, damped);
    };

    bool outletRetried = false;
    // The same bounded OFF retry is used after either a solved outlet
    // observation or independently verified reverse thermostat demand.
    const auto retryOff = [&](const std::string& key, std::optional<double> band,
                              nlohmann::json event) {
        outletRetried = true;
        start.restore(ctx);
        auto& unit = thermalNetwork.getNode(key);
        const auto scheduledMode = unit.current_mode;
        setOffControlCommand(unit);
        const bool heating = scheduledMode == AirconRequestedMode::Heating;
        const bool freeProbe = event.value("basis", std::string{}) == "accepted_ptx_free_temperature";
        writeDomainLog(logs, "空調", unit.key + (freeProbe
            ? " 停止PTXの室温が逆負荷を確認。OFFで同じ時刻を再計算"
            : heating ? " 吹出低温候補を棄却。暖房OFFで同じ時刻を再計算"
                      : " 吹出高温候補を棄却。冷房OFFで同じ時刻を再計算"));
        event["kind"] = heating ? "cold_outlet_off_retry" : "hot_outlet_off_retry";
        event["aircon"] = unit.key;
        attempt.restart();
        try {
            runTimestepAttempt(ctx, timestepResultOut, band);
        } catch (...) {
            unit.current_mode = scheduledMode;
            event["accepted"] = false;
            ++metrics->offOutletRetryRejected;
            retries.record(std::move(event));
            throw;
        }
        event["accepted"] = true;
        ++metrics->offOutletRetryAccepted;
        writeDomainLog(logs, "空調", unit.key + (freeProbe
            ? " 停止PTXで確認した逆負荷によりこの時刻はOFFで確定"
            : heating ? " 予定は暖房だが、逆モード吹出のためこの時刻はOFFで確定"
                      : " 予定は冷房だが、逆モード吹出のためこの時刻はOFFで確定"));
        unit.current_mode = scheduledMode;
        retries.record(std::move(event));
    };

    struct FreeTemperatureEvidence {
        std::string unit;
        double freeTemperature, target, tolerance;
    };
    const auto probeReverseDemand = [&](const beta_coupling::TrialRetryUnits& units,
                                        std::optional<double> band) -> std::optional<FreeTemperatureEvidence> {
        for (const auto v : units) {
            start.restore(ctx);
            auto& unit = thermalNetwork.getGraph()[v];
            const auto mode = unit.current_mode;
            if (unit.control_mode != AirconControlMode::TemperaturePriority ||
                (mode != Mode::Heating && mode != Mode::Cooling) || unit.set_node.empty()) continue;
            if (!permitsNumericalOffProbe(unit, start.airconWarm, constants,
                                          ctx.simulationTimestepIndex)) continue;
            const auto key = unit.key;
            const auto room = unit.set_node;
            const double target = unit.current_requested_pre_temp;
            const double tolerance = effectiveAirconTemperatureToleranceK(constants);
            // Probe one command at a time from the same physical timestep
            // start. Other units retain their original control modes.
            setOffControlCommand(unit);
            thermalNetwork.notifyChanged(ThermalChange::Values);
            double freeT = std::numeric_limits<double>::quiet_NaN();
            try {
                // predictOnly returns only after the ordinary independent
                // heat/water/pressure acceptance gate; no history or output.
                runTimestepAttempt(ctx, timestepResultOut, band, nullptr, false, true);
                if (metrics->ptxSolved) freeT = thermalNetwork.getNode(room).current_t;
            } catch (const std::runtime_error& failure) {
                writeDomainLog(logs, "空調", key + " PTX free-temperature probe rejected: " + failure.what());
            } catch (...) {
                start.restore(ctx, ThermalChange::Values);
                throw;
            }
            start.restore(ctx, ThermalChange::Values);
            if (!std::isfinite(freeT)) continue;
            const bool reverse = mode == Mode::Heating
                ? freeT > target + tolerance : freeT < target - tolerance;
            if (reverse) return FreeTemperatureEvidence{key,freeT,target,tolerance};
        }
        return std::nullopt;
    };

    const auto runWithOutletRetry = [&](std::optional<double> band) {
        try {
            runDuctAttempt(band);
        } catch (const simulation::OppositeModeOutletTemperatureError& error) {
            if (!canRetryOppositeOutlet || outletRetried) throw;
            nlohmann::json event;
            attempt.stampDiscarded(event);
            event["previous_error"] = error.what();
            event["basis"] = "solved_outlet";
            retryOff(error.airconKey(), band, std::move(event));
        } catch (const PtxRetryExhausted& error) {
            if (!canRetryOppositeOutlet || outletRetried) throw;
            nlohmann::json event;
            attempt.stampDiscarded(event);
            const auto evidence = probeReverseDemand(error.units, band);
            if (!evidence) throw;
            event["previous_error"] = error.what();
            event["basis"] = "accepted_ptx_free_temperature";
            event["free_temperature_k_difference"] = evidence->freeTemperature - evidence->target;
            event["free_temperature_c"] = evidence->freeTemperature;
            event["target_temperature_c"] = evidence->target;
            event["temperature_tolerance_k"] = evidence->tolerance;
            writeDomainLog(logs, "空調", evidence->unit +
                " [PTX accepted free temperature] owner=outer T=" +
                std::to_string(evidence->freeTemperature) + " target=" +
                std::to_string(evidence->target));
            retryOff(evidence->unit, band, std::move(event));
        }
    };
    nlohmann::json previousAttempt;
    for (std::size_t i = 0; i < bandCount; ++i) {
        const auto retryEvent = [&] {
            previousAttempt["previous_band_k"] = bands[i - 1];
            previousAttempt["retry_band_k"] = bands[i];
            return std::move(previousAttempt);
        };
        try {
            runWithOutletRetry(ordinaryHeating ? std::optional<double>{bands[i]} : std::nullopt);
        } catch (const simulation::Error& error) {
            if (i != 0) {
                auto event = retryEvent();
                event["accepted"] = false;
                event["retry_error_code"] = simulation::toErrorCodeString(error.code());
                event["retry_error"] = error.what();
                retries.record(std::move(event));
            }
            if (error.code() != simulation::ErrorCode::AirconMaxIterations || outletRetried || i + 1 == bandCount) {
                metrics->timestepRetryDiagnostics = std::move(retries);
                throw;
            }
            previousAttempt = {{"previous_error", error.what()}};
            attempt.stampDiscarded(previousAttempt);
            // These failures precede the commit of conduction history and carried latent heat.
            start.restore(ctx);
            attempt.restart();
            continue;
        }
        if (i != 0) {
            auto event = retryEvent();
            event["accepted"] = true;
            retries.record(std::move(event));
        }
        metrics->timestepRetryDiagnostics = std::move(retries);
        return;
    }
}
