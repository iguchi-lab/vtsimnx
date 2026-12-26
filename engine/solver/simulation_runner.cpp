#include "core/coupling_options.h"
#include <cstdlib>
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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace simulation::detail;

// 空調ノードの ON/OFF・mode 署名（外側ウォームスタート無効化判定）
std::uint64_t airconStateSignature(const ThermalNetwork& thermal) {
    using thermal_linear_utils::fnv1a64_update;
    std::uint64_t h = 0;
    const auto& g = thermal.getGraph();
    for (auto v : g.vertices()) {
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

// Reassemble transport from the accepted graph, independent of solver scratch.
// Recompute the normalized defect and the scaled residual from the final
// graph. HRV outlets obey a mixing equation, not a room inventory equation.
std::pair<double,double> humidityRowError(const Graph& graph, const HumidityNetworkTerms& terms,
                                          Vertex v, double dt, double explained) {
    const auto mix = terms.boundaryMix.find(v);
    if (mix != terms.boundaryMix.end()) {
        double error = graph[v].current_x;
        for (const auto& [from, weight] : mix->second)
            error -= weight * graph[from].current_x;
        return {std::abs(error), error};
    }
    const double capacity = graph[v].effectiveMoistureCapacity();
    double diagonal = capacity / dt + terms.outSum[v];
    for (const auto& link : terms.moistureLinks[v]) diagonal += link.second;
    return {std::abs(explained) / std::max(diagonal, 1e-30),
            explained * (capacity > 0.0 ? dt / capacity : 1.0)};
}

bool acceptedHumidityConverged(simulation::Context& ctx, const TimestepInitialState& initial,
                               AcceptedStateSummary& summary) {
    const auto& graph = ctx.thermal.getGraph();
    auto& workspace = ctx.humidity.evaluationWorkspace();
    auto& terms = workspace.terms;
    auto& water = workspace.balance;
    double& waterDefect = summary.humidityDefectKgKg;
    double& waterRelativeResidual = summary.humidityRelativeResidual;
    ctx.humidity.buildStepTerms(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView(),
                                ctx.ventilation, terms, core::humidity::useDryRecoveryRows(ctx.constants));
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
        const auto [defect, scaled] = humidityRowError(graph, terms, v, ctx.constants.timestep,
                                                       water.residual[v] + idealRemovalAt(v));
        if (!std::isfinite(defect)) return false;
        waterDefect = std::max(waterDefect, defect);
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
    return true;
}

bool acceptedLatentConverged(simulation::Context& ctx, const SeparatedHeatSources& heatSources,
                             AcceptedStateSummary& summary) {
    auto& workspace = ctx.humidity.evaluationWorkspace();
    auto& raw = workspace.latentHeat;
    double& latentDefect = summary.latentDefectW;
    evaluatePhaseChangeHeat(ctx.thermal.getGraph(), workspace.balance, raw,
                            ctx.constants.moistEnthalpyEnabled ? &workspace.terms : nullptr);
    for (size_t i = 0; i < raw.size(); ++i) {
        const double defect = std::abs(raw[i] - heatSources.humidityLatent[i]);
        const double tolerance = simulation::detail::couplingLatentTolW(
            ctx.constants, std::max(std::abs(raw[i]), std::abs(heatSources.humidityLatent[i])));
        if (!std::isfinite(defect) || defect > tolerance) return false;
        latentDefect = std::max(latentDefect, defect);
    }
    return true;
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
    AcceptedStateSummary summary;
    if (ctx.constants.humidityCalc && !acceptedHumidityConverged(ctx, initial, summary)) return false;
    if (simulation::latentCouplingActive(ctx.constants) &&
        !acceptedLatentConverged(ctx, heatSources, summary)) return false;
    if (ctx.constants.temperatureCalc && ctx.constants.humidityCalc &&
        !ctx.aircon.acceptedHumidityConverged(ctx.thermal, flows, couplingHumidityTol(ctx.constants), ctx.logs)) return false;
    if (ctx.constants.temperatureCalc) ctx.aircon.validateAcceptedCapacity(ctx.thermal, flows);
    if (summaryOut) {
        summary.thermalMaxW = ctx.thermal.getLastThermalMaxBalance();
        summary.thermalDefectK = thermalDefectK;
        *summaryOut = summary;
    }
    return true;
}
} // namespace

namespace { struct RetryWithoutEarlyStop {}; }

static void initializeAttemptHeatSources(simulation::Context& ctx, SeparatedHeatSources& heatSources) {
    ensureHeatSourceVectors(heatSources,
                            static_cast<size_t>(ctx.thermal.getGraph().vertexCount()));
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
        for (auto v : graph.vertices())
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
                            ctx.simulationTimestepIndex, ctx.metrics);
    } catch (const simulation::Error& error) {
        if (error.code() != simulation::ErrorCode::AirconPowerFailed) throw;
        throw simulation::Error(error.code(), std::string(error.what()) +
            ", step_index=" + std::to_string(ctx.simulationTimestepIndex));
    }
    commitHeatSources(ctx, heatSources);
}

static bool needsCoolingBisection(simulation::Context& ctx, std::size_t airconCount,
                                  std::size_t controlPasses, bool speedOwned) {
    // Let ordinary predictor/corrector transients finish before switching methods.
    constexpr std::size_t kSlowCoolingPasses = 48;
    if (ctx.constants.moistEnthalpyEnabled || controlPasses < kSlowCoolingPasses ||
        airconCount != 1 || speedOwned || ctx.aircon.hasCapacityFlowBoost()) return false;
    const auto& unit = ctx.thermal.getNode(ctx.aircon.getAirconKeys().front());
    return unit.control_mode == AirconControlMode::TemperaturePriority &&
        unit.current_mode == AirconRequestedMode::Cooling && aircon::airflow::isDuctCentralModel(unit);
}

static void prepareFanSpeed(simulation::Context& ctx, simulation::InnerCouplingContext& innerCtx,
                            aircon::airflow::DuctOperatingPoint& ductPoint,
                            const simulation::AirconIterationBudget& budget,
                            std::size_t airconCount, std::size_t iteration, bool wetDuct) {
    const bool lateCooling = needsCoolingBisection(ctx, airconCount, budget.control, ductPoint.ownsSpeed());
    innerCtx.outerFanOnly = lateCooling &&
        ctx.aircon.beginCoolingFanBisection(ctx.aircon.getAirconKeys().front());
    innerCtx.holdFanSpeed = lateCooling || (wetDuct && iteration > 0) ||
        ductPoint.ownsSpeed() ||
        (airconCount == 1 && ctx.aircon.hasCapacityFlowBoost());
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
    prepareFanSpeed(ctx, innerCtx, ductPoint, budget, airconCount, iteration, wetDuct);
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

static void resetAttemptMetrics(simulation::TimestepSolveMetrics& metrics) {
    // Retain the first-pass decision and outcome across a timestep retry.
    // A retried attempt always takes the sequential path.
    const bool selected = metrics.autoNewton && !metrics.autoAttempted;
    const bool attempted = metrics.autoAttempted;
    const char* rejection = metrics.autoRejection;
    metrics.reset();
    metrics.autoNewton = selected;
    metrics.autoAttempted = attempted;
    metrics.autoRejection = attempted && !rejection ? "timestep_retry" : rejection;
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

// The active temperature boundary is a trial, not a prescribed operating
// schedule. The ordinary controller uses signed required_heat_w to release
// a boundary with no demand and handles capacity, cycling and airflow.
// Only another violated boundary requires a new coupled candidate.
struct AutoBandControl {
    using Mode = AirconRequestedMode;
    std::vector<std::pair<std::string, Mode>> choices;
    bool changed = false;
    bool restart = false;
    bool freeStart = false;

    explicit AutoBandControl(const simulation::Context& ctx) {
        if (!ctx.constants.temperatureCalc) return;
        const auto& keys = ctx.aircon.getAirconKeys();
        freeStart = !keys.empty();
        for (const auto& key : keys) {
            const auto& unit = ctx.thermal.getNode(key);
            if (!unit.auto_setpoints || unit.current_mode != Mode::Auto) continue;
            const double t = ctx.thermal.getNode(unit.set_node).current_t;
            const auto [heat, cool] = *unit.auto_setpoints;
            // Warm-start the active boundary, including an exact setpoint.
            const double guessBand = std::min(effectiveAirconTemperatureToleranceK(ctx.constants),
                                              (cool - heat) / 3.);
            choices.emplace_back(key, t <= heat + guessBand ? Mode::Heating :
                                       t >= cool - guessBand ? Mode::Cooling : Mode::Off);
            // Reuse only a genuinely stopped network. A partial switch
            // would change the other rooms' free response.
            freeStart = freeStart && choices.back().second == Mode::Off && !unit.on &&
                unit.vol_zero == 0. && unit.control_mode == AirconControlMode::TemperaturePriority &&
                !aircon::humidity_control::enabled(unit) &&
                (aircon::airflow::isDuctCentralModel(unit) ? keys.size() == 1 : unit.in_node == unit.set_node);
        }
        freeStart = freeStart && choices.size() == keys.size();
    }

    void apply(simulation::Context& ctx) const {
        for (const auto& [key, mode] : choices) {
            auto& unit = ctx.thermal.getNode(key);
            const auto [heat, cool] = *unit.auto_setpoints;
            unit.current_mode = mode;
            unit.current_pre_temp = unit.current_requested_pre_temp =
                mode == Mode::Cooling ? cool : heat;
            if (mode == Mode::Off) unit.on = false;
            else if (restart) unit.on = true;
            unit.aircon_control_state = unit.on
                ? AirconControlState::SetpointControlled : AirconControlState::Off;
        }
    }

    // The previous OFF trial already provides the free room temperature.
    // Only seed an ON trial beyond every applicable restart band. No
    // flow, thermal history or duration is committed by this prediction.
    static bool canRestart(const SimulationConstants& c, const VertexProperties& unit,
                           Mode mode, double t, double target) {
        if (unit.in_node != unit.set_node || aircon::airflow::isDuctCentralModel(unit) ||
            c.airconControlIntervalTimesteps >= 2 ||
            unit.min_on_timesteps.value_or(c.airconMinOnTimesteps) ||
            unit.min_off_timesteps.value_or(c.airconMinOffTimesteps) ||
            unit.control_mode != AirconControlMode::TemperaturePriority ||
            aircon::humidity_control::enabled(unit)) return false;
        const double floor = mode == Mode::Heating && !c.airconRestartBandExplicit
            ? aircon::onoff::kHeatingRestartBandsK.back() : c.airconRestartBandK;
        return aircon::onoff::temperatureWouldRestart(mode,t,target,
            aircon::onoff::restartBandK(effectiveAirconTemperatureToleranceK(c),floor));
    }

    // Select all violated bounds from one free solution. Leave the actual
    // OFF-to-ON transitions, timing guards and airflow to normal control.
    void selectBoundaries(simulation::Context& ctx, std::size_t iteration) {
        if (iteration || !freeStart) return;
        freeStart = false;
        if (!reconsider(ctx)) return;
        if (restart) {
            // All requested units can start together. Preserve the joint
            // ON trial from the original timestep (including its fan state).
            for (auto& choice : choices) choice.second = Mode::Off;
            return;
        }
        apply(ctx);
    }

    bool reconsider(const simulation::Context& ctx) {
        changed = false;
        // A free response must not include a different active boundary.
        restart = choices.size() == ctx.aircon.getAirconKeys().size() &&
            std::all_of(choices.begin(),choices.end(),[](const auto& u){ return u.second == Mode::Off; });
        for (auto& [key, mode] : choices) {
            const auto& unit = ctx.thermal.getNode(key);
            const double t = ctx.thermal.getNode(unit.set_node).current_t;
            const auto [heat, cool] = *unit.auto_setpoints;
            // Keep a capacity-/timing-limited result on its own side. An
            // inactive or opposite boundary must instead be activated.
            const Mode next = t < heat ? Mode::Heating :
                              t > cool ? Mode::Cooling : mode;
            // Activate the complete set or let the ordinary controller
            // resolve it. A partial restart changes the other room loads.
            if (restart && next != Mode::Off)
                restart = canRestart(ctx.constants,unit,next,t,next==Mode::Heating ? heat : cool);
            changed |= next != mode;
            mode = next;
        }
        return changed;
    }
};

static void runTimestepAttempt(simulation::Context& ctx, TimestepResult& timestepResultOut,
                               std::optional<double> heatingRestartBandK, bool* earlyTrial,
                               bool dampDuctRetry, AutoBandControl& band) {
    auto* metrics = ctx.metrics;
    resetAttemptMetrics(*metrics);

    const bool logEnabled = (ctx.constants.logVerbosity > 0);
    int totalIterations = 0;
    CoupledStepData step;

    const TimestepInitialState initial =
        captureTimestepInitialState(ctx.thermal, ctx.constants.humidityCalc);
    ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(ctx.thermal);

    if (ctx.constants.needsCoupledHumidity() && ctx.constants.humidityCalc) {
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
        condensation.emplace(ctx.humidity, static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView(),
                             ctx.constants.moistEnthalpyEnabled);
    }
    SeparatedHeatSources heatSources;
    initializeAttemptHeatSources(ctx, heatSources);

    // 1 台のときだけ区間探索する。試行のローカルなので TimestepAttemptStart には入れない。
    aircon::airflow::HeatingFanSpeedSearch heatingFanSearch;
    auto innerCtx = simulation::makeInnerCouplingContext(ctx);
    const auto airconCount = ctx.aircon.getAirconKeys().size();
    aircon::airflow::DuctOperatingPoint ductPoint;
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
                runInnerCoupling(innerCtx, logEnabled, iteration, initial, step, totalIterations,
                                 heatSources, forceMinTwo && iteration == 0);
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
            runDecoupledHumidityStep(innerCtx, initial, iteration, &heatSources);

            band.selectBoundaries(ctx, iteration);
            const std::string airconMeta =
                simulation::appendLoopMeta(ctx.meta, loopIndex1Based);
            auto airconCtx = simulation::makeAirconIterationContext(ctx, airconMeta);
            airconCtx.fanSearch = innerCtx.fanSearch;
            airconCtx.ductCapacityLimited = innerCtx.refreshDuctLimit;
            // Wet heating may retry once without enabling the cooling
            // fan-only trial, dry capacity search or early-stop predictor.
            if (tryRestart && ductPoint.useForControl(ctx.constants.moistEnthalpyEnabled,
                    ctx.thermal.getNode(ctx.aircon.getAirconKeys().front())))
                airconCtx.ductPoint = &ductPoint;
            airconCtx.heatingRestartBandK = heatingRestartBandK;
            const auto airconAction =
                runAirconIteration(airconCtx, step.flowRates);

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
                // Resolve feedback through either enthalpy or density at the
                // saturation boundary. Refine only this attempt.
                if (ctx.constants.needsCoupledHumidity()) {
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
    // A different active temperature boundary must be solved before any
    // timestep history, concentration, condensation events or output commits.
    if (band.reconsider(ctx)) return;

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
        if (change == ThermalChange::AirconValues) ctx.humidity.invalidateTrialValues();
        else ctx.humidity.invalidateCaches();
        ctx.aircon.restoreAttemptWarmState(airconWarm);
    }
};

static void solveSelectedModes(simulation::Context& ctx, TimestepResult& timestepResultOut,
                               TimestepAttemptStart& start, AutoBandControl& bandControl) {
    const auto& constants = ctx.constants;
    auto& thermalNetwork = ctx.thermal;
    auto& airconController = ctx.aircon;
    auto& logs = ctx.logs;
    auto* metrics = ctx.metrics;
    const auto restoreSelected = [&] {
        start.restore(ctx);
        bandControl.apply(ctx);
    };
    const auto hasOrdinaryHeating = [&] {
        const auto& keys = airconController.getAirconKeys();
        return std::any_of(keys.begin(), keys.end(), [&](const auto& key) {
            const auto& unit = thermalNetwork.getNode(key);
            return aircon::onoff::usesOrdinaryHeatingRestartBand(unit.current_mode, unit.control_mode);
        });
    };
    const bool ordinaryHeating = !constants.airconRestartBandExplicit && constants.temperatureCalc &&
        (bandControl.freeStart || hasOrdinaryHeating());
    bool canRetryOppositeOutlet = false;
    if (constants.temperatureCalc) {
        for (const auto& key : airconController.getAirconKeys()) {
            const auto& node = thermalNetwork.getNode(key);
            canRetryOppositeOutlet |= node.control_mode == AirconControlMode::TemperaturePriority &&
                (bandControl.freeStart || node.current_mode == AirconRequestedMode::Heating ||
                 node.current_mode == AirconRequestedMode::Cooling) &&
                aircon::airflow::isDuctCentralModel(node);
        }
    }
    if (!ordinaryHeating && !canRetryOppositeOutlet) {
        runTimestepAttempt(ctx, timestepResultOut, std::nullopt, nullptr, false, bandControl);
        return;
    }

    if (bandControl.choices.empty()) start.capture(ctx);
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
        const bool selected = metrics->autoNewton;
        bool earlyTrial = false;
        bool damped = false;
        try {
            runTimestepAttempt(ctx, timestepResultOut, band, &earlyTrial, false, bandControl);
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
        restoreSelected();
        metrics->autoNewton = selected;
        metrics->autoAttempted = false;
        attempt.restart();
        runTimestepAttempt(ctx, timestepResultOut, band, nullptr, damped, bandControl);
    };

    bool outletRetried = false;
    const auto runWithOutletRetry = [&](std::optional<double> band) {
        try {
            runDuctAttempt(band);
        } catch (const simulation::OppositeModeOutletTemperatureError& error) {
            if (!canRetryOppositeOutlet || outletRetried) throw;
            outletRetried = true;
            nlohmann::json event;
            attempt.stampDiscarded(event);
            restoreSelected();
            auto& unit = thermalNetwork.getNode(error.airconKey());
            auto scheduledMode = std::exchange(unit.current_mode, AirconRequestedMode::Off);
            unit.on = false;
            const bool heating = scheduledMode == AirconRequestedMode::Heating;
            writeDomainLog(logs, "空調", unit.key + (heating
                ? " 吹出低温候補を棄却。暖房OFFで同じ時刻を再計算"
                : " 吹出高温候補を棄却。冷房OFFで同じ時刻を再計算"));
            event["kind"] = heating ? "cold_outlet_off_retry" : "hot_outlet_off_retry";
            event["aircon"] = unit.key;
            event["previous_error"] = error.what();
            attempt.restart();
            try {
                runTimestepAttempt(ctx, timestepResultOut, band, nullptr, false, bandControl);
            } catch (...) {
                unit.current_mode = std::move(scheduledMode);
                event["accepted"] = false;
                ++metrics->offOutletRetryRejected;
                retries.record(std::move(event));
                throw;
            }
            event["accepted"] = true;
            ++metrics->offOutletRetryAccepted;
            writeDomainLog(logs, "空調", unit.key + (heating
                ? " 予定は暖房だが、逆モード吹出のためこの時刻はOFFで確定"
                : " 予定は冷房だが、逆モード吹出のためこの時刻はOFFで確定"));
            unit.current_mode = std::move(scheduledMode);
            retries.record(std::move(event));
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
            if (error.code() != simulation::ErrorCode::AirconMaxIterations || outletRetried || i + 1 == bandCount || !hasOrdinaryHeating()) {
                metrics->timestepRetryDiagnostics = std::move(retries);
                throw;
            }
            previousAttempt = {{"previous_error", error.what()}};
            attempt.stampDiscarded(previousAttempt);
            // These failures precede the commit of conduction history and carried latent heat.
            restoreSelected();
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

void simulation::detail::solveIntoScratch(simulation::Context& ctx, TimestepResult& timestepResultOut) {
    const auto& constants = ctx.constants;
    auto& thermalNetwork = ctx.thermal;
    auto* metrics = ctx.metrics;
    if (std::getenv("VTSIMNX_TEST_826")) {
        auto& net = ctx.ventilation;
        const auto& g = ctx.thermal.getGraph();
        const auto& v = net.getGraph();
        const auto step = ctx.simulationTimestepIndex;
        if (step != net.step826+1 || net.p826.size()!=v.vertexCount() || net.t826.size()!=g.vertexCount()) {
            net.p826.assign(v.vertexCount(), {});
            net.t826.assign(g.vertexCount(), {});
        }
        net.ready826 = step >= 3 && net.step826+1 == step;
        net.step826 = step;
        for (auto i : v.vertices()) net.p826[i].observe(v[i].current_p);
        for (auto i : g.vertices()) net.t826[i].observe(g[i].current_t);
    }
    metrics->offOutletRetryAccepted = 0;
    metrics->offOutletRetryRejected = 0;
    TimestepAttemptStart start(ctx.aircon.attemptStateBuffer());
    AutoBandControl band(ctx);
    if (band.choices.empty()) {
        solveSelectedModes(ctx, timestepResultOut, start, band);
        return;
    }

    // No mandatory all-OFF prediction. A converged first candidate is
    // directly committed. Rejected boundary choices restore the original
    // timestep state, never an already committed temperature or humidity.
    start.capture(ctx);
    const bool selected = metrics->autoNewton;
    simulation::AutoBandProfile profile;
    profile.steps = 1;
    for (std::size_t pass = 0; pass < effectiveMaxAirconControlIterations(constants); ++pass) {
        band.changed = false;
        band.apply(ctx);
        thermalNetwork.notifyChanged(ThermalChange::AirconValues);
        const auto begin = std::chrono::steady_clock::now();
        solveSelectedModes(ctx, timestepResultOut, start, band);
        ++profile.attempts;
        if (!band.changed) {
            metrics->autoBand = profile;
            return;
        }
        profile.discardedIterations += metrics->coupledIterations;
        profile.discardedPressureSolves += metrics->pressureSolveCalls;
        profile.discardedMs += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        start.restore(ctx, ThermalChange::AirconValues);
        metrics->autoNewton = selected;
        metrics->autoAttempted = false;
        metrics->autoRejection = nullptr;
    }
    throw simulation::Error(simulation::ErrorCode::AirconMaxIterations,
                            "AUTO temperature band did not converge");
}
