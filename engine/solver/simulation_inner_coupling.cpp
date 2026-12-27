#include "simulation_inner_coupling.h"
#include "simulation_inner_state.h"
#include "core/dry_coupling.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "hrv/hrv_controller.h"

#include "aircon/aircon_airflow.h"
#include "aircon/heating_constraint.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/humidity_solver.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_coupled_step.h"
#include "simulation_coupling_control.h"
#include "simulation_coupling_observer.h"
#include "simulation_error.h"
#include "simulation_metrics.h"
#include "simulation_runner_helpers.h"
#include "utils/utils.h"

#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace simulation {

// Trial-local limits. Repeated corrections must retain tighter user or
// boundary tolerances, including those from a preceding condensation pass.
void InnerCouplingContext::refineMoistureBoundary(double temperatureLimitK, bool refineFlow) {
    if (refineFlow) {
        // At X=0.01, 1.2 kg/m3 * 5e-9 m3/s * X is 0.216 mg/h.
        constants.ventilationTolerance = std::min(constants.ventilationTolerance, 5e-9);
    }
    constants.couplingHumidityTolerance = std::min(detail::couplingHumidityTol(constants), 1e-10);
    constants.couplingTemperatureTolerance = std::min(detail::couplingTemperatureTol(constants), temperatureLimitK);
}

void InnerCouplingContext::refineCondensation() {
    if (constants.pressureCalc) changedBoundary = "condensation";
    if (constants.needsCoupledHumidity())
        refineMoistureBoundary(1e-6, constants.pressureCalc);
}

namespace {

// Maximum change in X [kg/kg] for reuse of a previous PT or PTX candidate.
constexpr double kHumidityReuseTolerance = 1e-10;

// A stopped zero-volume unit with only an inlet has no humidity
// diagonal. Re-solve pressure before rejecting the step. Never discard
// an inlet or accept an unbalanced moisture equation here.
bool stalledPassiveAircon(const Graph& graph, const HumidityNetworkTerms& terms) {
    for (const auto v : terms.updateVertices) {
        const auto& node = graph[v];
        if (node.type == "aircon" && !node.on && node.v == 0. && node.moisture_capacity == 0. &&
            terms.outSum[v] == 0. && !terms.inflow[v].empty() &&
            terms.moistureLinks[v].empty() && !terms.genByVertex.count(v))
            return true;
    }
    return false;
}

using detail::InnerCouplingAction;
using detail::InnerCouplingEval;
using detail::SeparatedHeatSources;

using detail::calculateHumidityChangeByVertex;
using detail::calculatePressureChange;
using detail::calculateTemperatureChangeByVertex;
using detail::captureCouplingPrevState;
using detail::composeHeatSourcesIntoGraph;
using detail::evaluateInnerCoupling;
using detail::logHumiditySolverNotConverged;
using detail::logInnerCouplingConverged;
using detail::logInnerCouplingDelta;
using detail::logInnerCouplingMaxIteration;
using detail::logInnerCouplingNotNeeded;
using detail::logPressureFallbackStop;
using detail::makeSharedNodeStateArgs;
using detail::LatentUpdate;
using detail::relaxHumidityByVertex;
using detail::relaxTemperatureByVertex;
using detail::anyUnphysicalCalcHumidity;
using detail::couplingTemperatureRelaxation;
using detail::couplingTemperatureTol;
using detail::needsInnerCoupledIteration;
using detail::CoupledDelta;

std::string invalidStateDetail(const Graph& graph, bool temperature) {
    for (auto v : graph.vertices()) {
        const auto& node = graph[v];
        const double value = temperature ? node.current_t : node.current_x;
        if ((temperature ? node.calc_t : humiditySolveNode(node)) &&
            (temperature ? detail::couplingTemperatureUnphysical(value)
                         : detail::couplingHumidityUnphysical(value))) {
            std::ostringstream message;
            message << "node=" << node.key << ", "
                    << (temperature ? "T_C=" : "x_kg_kg=") << value;
            return message.str();
        }
    }
    return "unknown node";
}

// A room-level tolerance may leave unequal moisture transfer at the two
// fixed HRV boundaries. Cap their absolute x residual independently.
double hrvHumidityTolerance(const SimulationConstants& constants) {
    return std::min(detail::couplingHumidityTol(constants), 1e-8);
}

// Revisit the same state only on failure, without updating either graph.
std::string hrvFailure(InnerCouplingContext& ctx, const std::string& meta,
                       bool checkTemperature, bool checkHumidity, bool pressureBoundarySettled,
                       std::size_t humidityPass = 0) {
    std::ostringstream message;
    message.precision(12);
    message << (humidityPass ? "HRV humidity" : "HRV recovery")
            << " boundaries did not converge " << meta
            << " pressure_boundary_settled=" << pressureBoundarySettled;
    if (humidityPass) message << " pass=" << humidityPass;
    if (checkTemperature) message << " tol_T_K=" << detail::couplingTemperatureTol(ctx.constants);
    if (checkHumidity) message << " tol_x_kg_kg=" << hrvHumidityTolerance(ctx.constants);
    hrv::boundaryError(ctx.thermal, ctx.ventilation,
                       !humidityPass && ctx.constants.moistEnthalpyEnabled, &message);
    return message.str();
}

struct FanRetryPolicy {
    explicit FanRetryPolicy(const InnerCouplingContext& ctx)
        : tryHeatSpeed(ctx.constants.pressureCalc && ctx.constants.temperatureCalc &&
                       aircon::airflow::HeatSpeedTrial::shouldTry(ctx.holdFanSpeed)),
          coupledFan(tryHeatSpeed && aircon::airflow::HeatSpeedTrial::coupledFanEnabled()) {}

    bool tryHeatSpeed;
    bool coupledFan;
};

using detail::TemperatureChange;

// A retry restores the thermal state and consumes this iteration. Only a
// retained candidate may reach the early-stop and relaxation decisions.
std::optional<TemperatureChange> evaluateFanTrial(
        InnerCouplingContext& ctx, detail::InnerCouplingState& state,
        detail::CouplingObserver& observer, const FanRetryPolicy& policy,
        bool hvacSolved, bool logEnabled) {
    auto& history = state.history;
    const auto& snap = state.snap;
    const auto coupledIter = state.coupledIter;
    auto* metrics = ctx.metrics;
    // 冷暖房の必要負荷が増えたとき、古い小風量のまま設定温度拘束を
    // 収束させようとしない。候補は採用せず、増やした風量で解き直す。
    // 能力探索中は対象外。減速などの最終制御は内側収束後に行う。
    const auto trial = ctx.constants.temperatureCalc
        ? calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature)
        : TemperatureChange{};
    const bool unphysicalTemperature = trial.unphysicalTemperature;
    const auto dominant = trial.dominant;
    const double signedChange = trial.signedChange;
    // A successful joint trial already solved the bounded speed row.
    // Fixed-fan retries clear solveDuct. Keep their airflow corrections.
    const bool projectedFan = hvacSolved && state.solveDuct && !history.reuseTransportState;
    const bool airflowChanged = !projectedFan && ctx.constants.temperatureCalc &&
        (!ctx.outerFanOnly || unphysicalTemperature) &&
        !(ctx.constants.moistEnthalpyEnabled && ctx.holdFanSpeed) &&
        aircon::airflow::increaseAirflowForCoupledSolve(
            ctx.ventilation, ctx.thermal.getGraph(), ctx.logs, logEnabled, ctx.fanSearch);
    const double rawTemperatureChange = airflowChanged ? 0.0 : trial.maxChange;
    if (projectedFan)
        return trial;
    // Reopen the fan solve after pressure/thermal iteration. This threshold
    // only schedules a trial. All final convergence checks still apply.
    constexpr double kFanTrialChangeK = 0.1;
    state.heatSpeed.lateCorrection = coupledIter != state.heatSpeed.passes + 1;
    const bool retryFan = policy.coupledFan && !history.reuseTransportState && rawTemperatureChange < kFanTrialChangeK;
    if (retryFan && state.heatSpeed.lateCorrection) state.heatSpeed.root = {};
    const bool corrected = policy.tryHeatSpeed && !unphysicalTemperature && !airflowChanged &&
        (!state.heatSpeed.lateCorrection || retryFan) &&
        coupledIter + 3 < detail::effectiveMaxCouplingIterations(ctx.constants) &&
        state.heatSpeed.correct(ctx.ventilation, ctx.thermal.getGraph(), ctx.fanSearch);
    bool heatingTrialRejected = false;
    if (!airflowChanged && !corrected && ctx.constants.pressureCalc &&
        ctx.fanSearch && ctx.fanSearch->ownsSpeed()) {
        const bool drifting = !unphysicalTemperature && !hvacSolved && !history.reuseTransportState &&
            !ctx.holdFanSpeed && history.outletDrift.update(coupledIter, dominant, signedChange,
                                                   couplingTemperatureTol(ctx.constants));
        if (unphysicalTemperature || drifting) {
            heatingTrialRejected = aircon::airflow::retryHeatingFan(
                ctx.ventilation, ctx.thermal.getGraph(), detail::kCouplingTemperatureAbsMax,
                *ctx.fanSearch, ctx.logs, drifting ? &ctx.thermal.getGraph()[dominant].key : nullptr);
        }
    }
    const bool coolingRetry = !airflowChanged && !corrected && !hvacSolved && !history.reuseTransportState &&
        !ctx.constants.moistEnthalpyEnabled && policy.tryHeatSpeed && !unphysicalTemperature &&
        !(ctx.fanSearch && ctx.fanSearch->ownsSpeed()) &&
        history.outletDrift.update(coupledIter, dominant, std::abs(signedChange),
                                   couplingTemperatureTol(ctx.constants)) &&
        aircon::airflow::retryCoolingFan(ctx.ventilation, ctx.thermal.getGraph());
    if (airflowChanged || corrected || heatingTrialRejected || coolingRetry) {
        if (metrics && metrics->airconProfile) {
            if (corrected) ++metrics->airconProfile->heatSpeedTrials;
            else if (airflowChanged || coolingRetry) ++metrics->airconProfile->boosts;
            else ++metrics->airconProfile->heatingRetries;
        }
        observer.retry(airflowChanged || corrected || coolingRetry);
        detail::restoreTemperaturesByVertex(ctx.thermal.getGraph(), snap.temperature);
        ctx.ventilation.syncTemperaturesFromThermalNetwork(ctx.thermal, /*calculatedOnly=*/true);
        detail::invalidateAirconRequiredHeat(ctx.thermal.getGraph());
        state.resetForAirflowRetry();
        if (coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants)) {
            throw Error(ErrorCode::CouplingMaxIterations,
                        "Maximum iteration count reached while updating aircon airflow");
        }
        return std::nullopt;
    }

    state.airflowSettled();
    return trial;
}

double trialTemperatureRelaxation(const InnerCouplingContext& ctx,
                                  detail::InnerCouplingState& state,
                                  const TemperatureChange& trial) {
    auto& history = state.history;
    const auto coupledIter = state.coupledIter;
    const auto dominant = trial.dominant;
    const double signedChange = trial.signedChange;
    const double rawTemperatureChange = trial.maxChange;
    const double tol = couplingTemperatureTol(ctx.constants);
    double temperatureAlpha = couplingTemperatureRelaxation(
        ctx.constants.temperatureRelaxation,
        coupledIter,
        rawTemperatureChange,
        history.prevRawTemperatureChange,
        tol);
    // 大きい側だけが既に緩和される往復も、実際の更新幅で検出する。
    // 収束判定には従来どおり緩和前の変化量も使う。
    const double observedChange = rawTemperatureChange > 10.0 * tol
        ? temperatureAlpha * signedChange : signedChange;
    // Counterflow can reverse near equal room temperatures while the
    // moisture balance still oscillates. Keep the original acceptance tests.
    const bool alternating = history.oscillation.update(dominant, observedChange, tol, history.humidityPending);
    if (ctx.constants.pressureCalc && history.oscillation.persistentCycle()) {
        state.refinePressure = true;
    }
    const bool slowReversal = ctx.fanSearch && ctx.constants.pressureCalc &&
        history.largeOscillation.update(dominant, signedChange, tol);
    if (alternating || history.oscillation.persistentCycle() || slowReversal) {
        temperatureAlpha = std::min(temperatureAlpha, detail::kCouplingTemperatureStallRelaxation);
    }
    // Keep damping through reversals until the boundary changes. Even
    // sub-tolerance humidity changes can move the density and pressure.
    const bool densityStall = ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc &&
        ctx.constants.humidityCouplingActive() && coupledIter > 1 &&
        rawTemperatureChange > tol && rawTemperatureChange >= history.prevRawTemperatureChange;
    const bool persistent = history.humidityPending && history.oscillation.persistentCycle() &&
        coupledIter > detail::effectiveMaxCouplingIterations(ctx.constants) / 2;
    history.dampMoistureCycle |= densityStall || persistent;
    if (history.dampMoistureCycle) {
        temperatureAlpha = std::min(temperatureAlpha,
            0.5 * detail::kCouplingTemperatureStallRelaxation);
    }
    // Retain the full heat solution at convergence, but do not release
    // damping while the previous moisture/recovery trial is still pending.
    return rawTemperatureChange <= tol && !history.humidityPending ? 1.0 : temperatureAlpha;
}

void updateTrialTemperature(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                            TemperatureChange& trial, bool hvacSolved, bool logEnabled) {
    if (!ctx.constants.temperatureCalc) return;
    if (trial.unphysicalTemperature) {
        const auto detail = invalidStateDetail(ctx.thermal.getGraph(), true);
        auto unit = aircon::airflow::oppositeModeOutletAircon(
            ctx.thermal, ctx.ventilation,
            detail::kCouplingTemperatureAbsMin, detail::kCouplingTemperatureAbsMax);
        if (!unit.empty()) throw OppositeModeOutletTemperatureError(detail, std::move(unit));
        throw ThermalDomainError(detail);
    }
    const double rawTemperatureChange = trial.maxChange;
    state.passTemperatureAlpha = 1.;
    // Only relax a Picard retry. A single temperature solve must keep the
    // full coil temperature change immediately after starting the unit.
    if (!hvacSolved && !state.history.reuseTransportState && needsInnerCoupledIteration(ctx.constants)) {
        const double temperatureAlpha = trialTemperatureRelaxation(ctx, state, trial);
        state.passTemperatureAlpha = temperatureAlpha;
        // The sequential solve has already synchronized the unrelaxed
        // temperatures. Only a mixed trial needs a second transfer.
        if (temperatureAlpha > 0.0 && temperatureAlpha < 1.0) {
            relaxTemperatureByVertex(ctx.thermal.getGraph(), state.snap.temperature, temperatureAlpha, trial);
            ctx.ventilation.syncTemperaturesFromThermalNetwork(ctx.thermal, /*calculatedOnly=*/true);
        }
        if (logEnabled && temperatureAlpha < 1.0) {
            writeDomainLog(
                ctx.logs,
                "連成",
                "温度緩和: alpha=" + std::to_string(temperatureAlpha) +
                    ", 生温度変化量: " + std::to_string(rawTemperatureChange) + " K");
        }
    }
    state.history.prevRawTemperatureChange = rawTemperatureChange;
}

// A missing result requests a refined pressure solve before applying latent heat.
// Restore the same material history on every attempt. A decoupled pass
// reads x_n from the restored unknowns, leaving supply boundaries intact.
auto solveHumidityFromInitialState(InnerCouplingContext& ctx,
                                   const detail::TimestepInitialState& initial,
                                   const std::string& meta, bool coupled) {
    const auto shared = makeSharedNodeStateArgs(ctx.thermal);
    initial.restoreMoisture(shared.nodeGraph, ctx.ventilation, coupled);
    const auto start = std::chrono::steady_clock::now();
    const auto stats = core::humidity::updateHumidityIfEnabled(
        ctx.constants, ctx.ventilation, shared.nodeGraph, shared.nodeState, ctx.humidity,
        ctx.timings, meta, coupled ? &initial.humidityX : nullptr, ctx.metrics);
    if (ctx.metrics)
        ctx.metrics->humidityMs += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    return stats;
}

std::optional<double> updateTrialHumidity(InnerCouplingContext& ctx,
                                          detail::InnerCouplingState& state,
                                          const detail::TimestepInitialState& initial,
                                          const std::string& loopMeta,
                                          bool logEnabled) {
    const auto& snap = state.snap;
    state.lastHumiditySolveStats = solveHumidityFromInitialState(ctx, initial, loopMeta, true);
    logHumiditySolverNotConverged(ctx.logs, logEnabled, state.lastHumiditySolveStats);
    if (!state.lastHumiditySolveStats.converged) {
        if (!state.refinePressure && ctx.constants.pressureCalc &&
            state.coupledIter < detail::effectiveMaxCouplingIterations(ctx.constants) &&
            stalledPassiveAircon(ctx.thermal.getGraph(), ctx.humidity.termsBuffer())) {
            state.refinePressure = true;
            state.history.reuseTransportState = false;
            return std::nullopt;
        }
        throw Error(
            ErrorCode::HumidityNotConverged,
            "Humidity solver did not converge during inner coupling");
    }
    bool invalidHumidity = false;
    const double rawHumidityChange = calculateHumidityChangeByVertex(
        ctx.thermal.getGraph(), snap.humidity, false, &invalidHumidity);
    if (invalidHumidity) {
        throw Error(ErrorCode::HumidityNotConverged,
                    "Unphysical humidity candidate rejected; " +
                    invalidStateDetail(ctx.thermal.getGraph(), false));
    } else {
        // Damp X with T only while T still requires another iteration.
        // A final candidate needs the actual implicit water solution.
        double alpha = ctx.constants.humidityRelaxation;
        if (ctx.constants.ventilationMoistDensity &&
            state.history.prevRawTemperatureChange > detail::couplingTemperatureTol(ctx.constants))
            alpha = std::min(alpha, state.passTemperatureAlpha);
        relaxHumidityByVertex(ctx.thermal.getGraph(), ctx.ventilation, snap.humidity, alpha);
    }
    return rawHumidityChange;
}

bool recoveryBoundarySettled(InnerCouplingContext& ctx,
                             detail::InnerCouplingState& state,
                             bool hasRecovery, bool humidityActive,
                             const std::string& loopMeta) {
    // HRV is an internal boundary, including in a temperature- or
    // humidity-only solve. Do not accept a state with lagged recovery.
    const auto hrvError = hasRecovery
        ? hrv::boundaryError(ctx.thermal,ctx.ventilation,ctx.constants.moistEnthalpyEnabled)
        : hrv::BoundaryError{};
    // A recovery outlet can still oscillate below the general room
    // tolerance. Retain its reversal history until its own check passes.
    if (ctx.constants.moistEnthalpyEnabled && hasRecovery && humidityActive &&
        hrvError.humidity >= hrvHumidityTolerance(ctx.constants)) {
        state.history.humidityPending = true;
    }
    const bool pressureBoundarySettled = !hasRecovery || !ctx.constants.pressureCalc ||
        ctx.constants.temperatureCalc || !ctx.constants.humidityCalc ||
        calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), state.snap.temperature).maxChange <
            detail::couplingTemperatureTol(ctx.constants);
    const bool checkHrvTemperature = ctx.constants.temperatureCalc ||
        (ctx.constants.pressureCalc && ctx.constants.humidityCalc);
    const bool hrvSettled = pressureBoundarySettled &&
        (!checkHrvTemperature ||
         hrvError.temperature < detail::couplingTemperatureTol(ctx.constants)) &&
        (!humidityActive || hrvError.humidity < hrvHumidityTolerance(ctx.constants));
    if (!hrvSettled && state.coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants))
        throw Error(ErrorCode::CouplingMaxIterations,
                    hrvFailure(ctx, loopMeta, checkHrvTemperature, humidityActive,
                               pressureBoundarySettled));
    return hrvSettled;
}


// A rejected variable-fan trial can still have a usable fixed-fan
// solution. The outer controller owns fan and equipment acceptance.
bool tryCoupledPrediction(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                          beta_coupling::TrialMode mode, const SeparatedHeatSources& heatSources,
                          bool& controlOnly) {
    auto* metrics = ctx.metrics;
    const auto tryNewton = [&] {
        return beta_coupling::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs, mode,
                                     mode.automatic() && metrics && !metrics->autoAttempted ? &metrics->autoRejection : nullptr, state.solveDuct,
                                     &ctx.refreshDuctLimit, &ctx.humidity, &heatSources.humidityLatent, &controlOnly);
    };
    // A fixed-speed trial leaves airflow control to the outer controller.
    const bool retryFixedFan = state.solveDuct;
    const bool accepted = tryNewton();
    if (accepted || !retryFixedFan) return accepted;
    state.solveDuct = false;
    controlOnly = false;
    return tryNewton();
}

bool solveCoupledTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                       detail::CouplingObserver& observer, CoupledStepData& step,
                       const std::string& loopMeta, beta_coupling::TrialMode mode, bool attempt,
                       const SeparatedHeatSources& heatSources) {
    auto* metrics = ctx.metrics;
    // Unlike a dry shortcut this trial must pass through the fan search,
    // humidity/latent iteration and outer controls. Snapshot before solving.
    bool controlOnly = false;
    const bool hvacSolved = attempt && tryCoupledPrediction(ctx, state, mode, heatSources, controlOnly);
    if (mode.automatic() && attempt && metrics && !metrics->autoAttempted) {
        metrics->autoAttempted = true;
        metrics->autoSolved = hvacSolved;
    }
    if (state.history.reuseTransportState) {
        // Humidity still evolves. Refresh HRV return/supply humidity before
        // rebuilding the moisture terms; pressure and dry heat are unchanged.
        hrv::updateSupplyBoundaries(ctx.thermal,ctx.ventilation,false,ctx.logs,
                                    ctx.constants.logVerbosity,false,true);
    } else if (hvacSolved) {
        step = CoupledStepData{};
        step.controlOnly = controlOnly;
    } else {
        ScopedTimer timer(ctx.timings, "performCoupledCalculation", loopMeta);
        step = performCoupledStepCalculation(ctx.ventilation, ctx.thermal, ctx.constants,
                                             ctx.logs, ctx.timings, loopMeta, metrics, state.refinePressure);
    }
    if (metrics && !state.history.reuseTransportState) metrics->lastCoupled = hvacSolved;
    observer.finish(ctx.ventilation.getGraph(), state.refinePressure, state.coupledIter);
    return hvacSolved;
}


LatentUpdate updateTrialLatent(InnerCouplingContext& ctx, SeparatedHeatSources& heatSources,
                               const detail::TimestepInitialState& initial, bool latentActive) {
    // Disabled attempts start with zero latent heat. The scheduled sources
    // have already been composed before the trial, including condensation.
    if (!latentActive) return {};
    auto& workspace = ctx.humidity.evaluationWorkspace();
    auto& terms = workspace.terms;
    auto& bal = ctx.humidity.moistureBalanceBuffer();
    auto& graph = ctx.thermal.getGraph();
    ctx.humidity.buildTerms(makeSharedNodeStateArgs(ctx.thermal).nodeState, ctx.ventilation, terms);
    core::humidity::evaluateMoistureBalanceTerms(
        graph, terms, initial.humidityX, ctx.constants.timestep, bal);
    detail::evaluatePhaseChangeHeat(graph, bal, workspace.latentHeat,
                                    ctx.constants.moistEnthalpyEnabled ? &terms : nullptr);
    const auto update = detail::relaxLatentHeat(
        workspace.latentHeat, ctx.constants.latentRelaxation, heatSources.humidityLatent);
    composeHeatSourcesIntoGraph(graph, heatSources);
    return update;
}

CoupledDelta measureTrialChanges(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                                 const TemperatureChange& trial,
                                 double rawHumidityChange, bool humidityActive,
                                 const LatentUpdate& latent) {
    const auto& snap = state.snap;
    CoupledDelta delta{};
    if (ctx.constants.pressureCalc) {
        delta.pressureChange =
            calculatePressureChange(ctx.ventilation, snap.pressure);
    }
    // Relaxation records the applied delta alongside the raw trial. The
    // subsequent humidity and latent updates do not write temperatures.
    delta.temperatureChange = trial.maxChange;
    if (humidityActive) {
        // Density also responds to prescribed HRV and supply humidities.
        delta.humidityChange = std::max(rawHumidityChange, calculateHumidityChangeByVertex(
            ctx.thermal.getGraph(), snap.humidity,
            ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc));
    }
    state.history.humidityPending = ctx.constants.moistEnthalpyEnabled && humidityActive &&
        delta.humidityChange >= detail::couplingHumidityTol(ctx.constants);
    delta.latentHeatChange = latent.change;
    delta.latentHeatScale = latent.scale;
    return delta;
}

bool finishCouplingTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                         detail::CouplingObserver& observer, const InnerCouplingEval& eval,
                         bool hrvSettled, bool humidityActive,
                         double rawHumidityChange, std::size_t minCouplingIters, bool logEnabled) {
    const auto coupledIter = state.coupledIter;
    if (eval.action == InnerCouplingAction::ThrowPressureNonConvergence) {
        logPressureFallbackStop(ctx.logs, logEnabled);
        throw Error(ErrorCode::PressureNotConverged,
                    "Disabled final normal solve: stopping after fallback non-convergence");
    }
    if (eval.action == InnerCouplingAction::BreakNoNeed) {
        if (!hrvSettled) return false;
        logInnerCouplingNotNeeded(ctx.logs, logEnabled);
        return true;
    }

    logInnerCouplingDelta(ctx.logs, logEnabled, eval.delta, state.lastLatentAppliedW, state.lastHumiditySolveStats);

    if (eval.action == InnerCouplingAction::BreakConverged) {
        const bool moistDensityPressure = ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc;
        if (!hrvSettled) {
            // Recovery can remain unsettled after the room tolerances pass:
            // refine the pressure solution before repeating moist-density transport.
            state.refinePressure |= moistDensityPressure;
            return false;
        }
        if (moistDensityPressure && humidityActive) {
            // The humidity update changes buoyancy and dry-air density.
            // Recheck pressure at the final state, including after Newton.
            ctx.ventilation.syncTransportState(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView());
            ventilation::flow_curve::applySimulationTuning(ctx.constants);
            const auto pressures = ventilation::snapshotPressures(ctx.ventilation.getGraph());
            PressureFlowEval check(ctx.ventilation, ctx.logs);
            const auto accepted = check.evaluatePressureSolution(
                pressures, ctx.constants.ventilationTolerance, false,
                effectiveVentilationBalanceRelativeTolerance(ctx.constants));
            if (!accepted.accepted) {
                if (coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants))
                    throw Error(ErrorCode::CouplingMaxIterations, "Moist density pressure residual did not converge");
                // Pressure refinement alone cannot settle a moving density.
                // After a repeated rejection keep damping across reversals,
                // even when temperature briefly falls below its own tolerance.
                state.history.dampMoistureCycle |= state.refinePressure;
                state.refinePressure = true;
                return false;
            }
        }
        // A room-level humidity tolerance can still leave a large
        // capacity error at the inlet. Refresh before testing the coil.
        if (ctx.refreshDuctLimit && state.newton != detail::InnerCouplingState::NewtonTrial::Idle && humidityActive &&
            rawHumidityChange > kHumidityReuseTolerance && coupledIter < detail::effectiveMaxCouplingIterations(ctx.constants))
            return false;
        logInnerCouplingConverged(ctx.logs, logEnabled, coupledIter);
        return true;
    }
    if (eval.action == InnerCouplingAction::ThrowMaxIteration) {
        logInnerCouplingMaxIteration(ctx.logs, logEnabled, coupledIter, eval,
                                     state.lastLatentAppliedW, state.lastHumiditySolveStats);
        throw Error(ErrorCode::CouplingMaxIterations,
                    "Maximum iteration count reached: stopping after maximum iteration count");
    }
    // Local to this inner loop: retain precision until convergence, then
    // reset for the next timestep / air-conditioner control iteration.
    observer.next(coupledIter < minCouplingIters, eval.blockers);
    state.refinePressure = state.refinePressure || eval.refinePressure;
    return false;
}

bool capacityDependsOnHumidity(InnerCouplingContext& ctx) {
    if (!ctx.constants.humidityCalc || !aircon::capacity::directCapacityEnabled()) return false;
    const auto& g = ctx.thermal.getGraph();
    for (auto v : ctx.thermal.nodeGroups().aircons)
        if (g[v].on) {
            const auto& unit = g[v];
            if (aircon::capacity::heatingConstraintEligible(unit)) return true;
            // Even with prescribed airflow the attainable cooling load
            // depends on the return humidity after the moisture solve.
            if (!ctx.constants.pressureCalc && unit.current_mode == AirconRequestedMode::Cooling &&
                unit.in_node == unit.set_node && (unit.model == "RAC" || unit.model == "CRIEPI") &&
                unit.control_mode == AirconControlMode::TemperaturePriority) return true;
        }
    return false;
}

// Final-state rejection still takes the sequential recovery path. A
// changed physical boundary defines a new problem, even after a fallback.
beta_coupling::TrialMode selectInnerTrialMode(InnerCouplingContext& ctx, std::size_t outerIteration) {
    const auto boundary = ctx.changedBoundary;
    ctx.changedBoundary = {};
    const bool initial = outerIteration == 0 || ctx.refreshDuctLimit;
    if (!initial && boundary.empty()) return beta_coupling::TrialMode{};
    const beta_coupling::TrialMode mode(beta_coupling::selectedMode(ctx.ventilation, ctx.thermal, ctx.constants));
    // PT can rebuild the running set and fan transport. A trial must
    // respect the selector's decision for this timestep. X alone is
    // downstream of sensible PT.
    if (initial || (mode.automatic() && ctx.metrics && ctx.metrics->autoNewton)) return mode;
    if (!mode.moist()) return beta_coupling::TrialMode{};
    if (ctx.constants.logVerbosity > 0)
        ctx.logs << "[beta-coupling] retry moist " << boundary << '\n';
    return mode;
}

bool hasActiveDuct(const ThermalNetwork& thermal) {
    const auto& graph = thermal.getGraph();
    for (auto v : thermal.nodeGroups().aircons)
        if (graph[v].on && aircon::airflow::isDuctCentralModel(graph[v]))
            return true;
    return false;
}

bool shouldTryNewton(beta_coupling::TrialMode mode, bool automaticNewton) {
    return mode.coupled() && (!mode.automatic() || automaticNewton);
}

void initializeNewtonTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                           beta_coupling::TrialMode mode) {
    auto* metrics = ctx.metrics;
    using Trial = detail::InnerCouplingState::NewtonTrial;
    const bool enabled = shouldTryNewton(mode, metrics && metrics->autoNewton);
    state.newton = enabled ? Trial::Ready : Trial::Idle;
    if (enabled &&
        (!mode.moist() || (ctx.constants.moistEnthalpyEnabled && !ctx.holdFanSpeed)) &&
        hasActiveDuct(ctx.thermal)) {
        // Respect an active fixed-speed boundary search. Otherwise the
        // same bounded fan-load row can participate in both PT and PTX.
        if (aircon::airflow::ductNewtonEnabled()) {
            state.solveDuct = !ctx.holdFanSpeed && (!ctx.fanSearch || !ctx.fanSearch->ownsSpeed());
        } else if (!mode.moist()) {
            state.newton = Trial::WaitingForAirflow;
        }
    }

    // Fixed-fan and sequential trials retain the common outer controller.
    if (!state.solveDuct) ctx.refreshDuctLimit = false;
}

// The ordinary water step can use other rows than PTX (HRV outlets and coils
// are boundaries there), so its matrix cache misses although X is the same.
// Compare the states. 1e-10 kg/kg is the humidity change already treated as
// settled here, and shifts a room heat balance by about the PTX tolerance.
bool matchesCoupledTrialHumidity(const InnerCouplingContext& ctx) {
    const auto& trial = ctx.humidity.humiditySolverContext().coupledTrialX;
    const auto& graph = ctx.thermal.getGraph();
    for (const auto& [v, x] : trial)
        if (!(std::abs(graph[v].current_x - x) <= kHumidityReuseTolerance)) return false;
    return !trial.empty();
}

// A direct reduced PTX trial has already checked P/T with the water
// solution factored for that exact candidate. If the ordinary water step
// reused that solution unchanged, another nonlinear trial would only
// reproduce it. Keep the usual final-state and minimum-iteration checks.
bool exactReducedMoistTrial(const InnerCouplingContext& ctx, const detail::InnerCouplingState& state,
                            beta_coupling::TrialMode mode, bool accepted, bool humidityActive, bool latentActive) {
    const auto& h = state.lastHumiditySolveStats;
    return accepted && mode.moist() &&
           humidityActive && !latentActive && !state.refinePressure &&
           h.updated && h.converged &&
           ((h.solutionReuse == 1 && h.factorizes == 0 && h.rhsOnlySolves == 0) ||
            matchesCoupledTrialHumidity(ctx)) &&
           state.passTemperatureAlpha == 1. && ctx.constants.humidityRelaxation == 1.;
}

// A converged downstream water solve cannot change a reusable dry PT
// solution. Keep recovery, duct and final residual checks in the normal path.
bool pressureSettledForHumidity(const InnerCouplingContext& ctx, const detail::InnerCouplingState& state,
                               bool accepted, bool hrvSettled) {
    return !ctx.constants.pressureCalc ||
           (accepted && state.history.reuseTransportState && hrvSettled &&
            !state.refinePressure && state.lastHumiditySolveStats.updated);
}

void updateConvergencePredictors(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                                 CoupledDelta& delta, bool humidityActive, bool latentActive,
                                 bool humidityDependentCapacity, bool pressureSettled, double rawHumidityChange,
                                 double latentDefect) {
    // 熱→湿気の順に1回解いた結果が確定しているか（仕様書 第6章 §4）。
    // - 圧力が固定、または湿度に依存しない圧力・温度の連成解が確定
    // - 温度・湿度とも緩和なし（1回目の解がそのまま採用されている）
    // - 熱計算に効く潜熱が変わらない（latentOk と同じ許容）
    // - 湿り空気比熱を使う場合は湿度も変わらない
    if (state.coupledIter == 1 && humidityActive && ctx.constants.temperatureCalc &&
        pressureSettled && state.passTemperatureAlpha >= 1.0 &&
        ctx.constants.humidityRelaxation >= 1.0 &&
        (!humidityDependentCapacity || rawHumidityChange <= kHumidityReuseTolerance) &&
        (!ctx.constants.moistEnthalpyEnabled ||
         delta.humidityChange < detail::couplingHumidityTol(ctx.constants))) {
        delta.firstPassExact = !latentActive || delta.latentSettled(ctx.constants, latentDefect);
    }

    if (!ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc && ctx.constants.temperatureCalc &&
        (!humidityActive || ctx.constants.humidityRelaxation >= 1.0)) {
        state.history.changePredictor.update(delta, state.passTemperatureAlpha);
    }
}


} // namespace

void runDecoupledHumidityStep(InnerCouplingContext& ctx,
                              const detail::TimestepInitialState& initial,
                              std::size_t outerIteration) {
    if (!(ctx.constants.humidityCalc && !ctx.constants.moistureCouplingEnabled)) {
        return;
    }
    const std::string humMeta = appendLoopMeta(ctx.meta, toLogIndex1Based(outerIteration));
    const bool hasRecovery = hrv::hasRecovery(ctx.thermal);
    for (std::size_t pass = 0;; ++pass) {
        if (hasRecovery) hrv::updateSupplyBoundaries(ctx.thermal, ctx.ventilation, false,
            ctx.logs, ctx.constants.logVerbosity, false, true);
        const auto humStats = solveHumidityFromInitialState(ctx, initial, humMeta, false);
        if (!humStats.converged) {
            throw Error(
                ErrorCode::HumidityNotConverged,
                "Humidity solver did not converge during decoupled humidity step");
        }

        if (anyUnphysicalCalcHumidity(ctx.thermal.getGraph())) {
            throw Error(ErrorCode::HumidityNotConverged,
                        "Unphysical humidity candidate rejected; " +
                        invalidStateDetail(ctx.thermal.getGraph(), false));
        }

        if (!hasRecovery || hrv::boundaryError(ctx.thermal, ctx.ventilation, false).humidity <
            hrvHumidityTolerance(ctx.constants)) break;
        if (pass + 1 >= detail::effectiveMaxCouplingIterations(ctx.constants))
            throw Error(ErrorCode::HumidityNotConverged,
                        hrvFailure(ctx, humMeta, false, true, true, pass + 1));
    }
}

void runInnerCoupling(InnerCouplingContext& ctx,
                      bool logEnabled,
                      std::size_t outerIteration,
                      const detail::TimestepInitialState& initial,
                      CoupledStepData& step,
                      int& totalIterations,
                      SeparatedHeatSources& heatSources,
                      bool forceMinTwoCouplingIters) {
    detail::InnerCouplingState state;
    auto& history = state.history;
    auto& snap = state.snap;
    auto& coupledIter = state.coupledIter;
    const std::string meta(ctx.meta);
    const int outerLogIndex = toLogIndex1Based(outerIteration);
    auto* metrics = ctx.metrics;
    const bool humidityActive = ctx.constants.humidityCouplingActive();
    const bool latentActive = ctx.constants.latentCouplingActive();
    const bool hasRecovery = hrv::hasRecovery(ctx.thermal);
    const bool humidityDependentCapacity = capacityDependsOnHumidity(ctx);
    const std::size_t minCouplingIters = forceMinTwoCouplingIters ? 2 : 1;

    const size_t nV = static_cast<size_t>(ctx.thermal.getGraph().vertexCount());
    detail::ensureHeatSourceVectors(heatSources, nV);
    // The outer pass owns the schedule, including condensation corrections
    // and rollback. Only updateTrialLatent changes the sources within it.
    composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
    state.heatSpeed.startup = ctx.startedOff && outerIteration == 1;
    const FanRetryPolicy fanPolicy(ctx);
    detail::CouplingObserver observer(metrics, ctx.constants.pressureCalc);

    // Only a supply humidity update can reopen our own active cooling
    // constraint. Never override a controller bracket or a rejected state.
    const auto mode = selectInnerTrialMode(ctx, outerIteration);
    initializeNewtonTrial(ctx, state, mode);

    while (true) {
        ++coupledIter;
        ++totalIterations;
        if (metrics) ++metrics->coupledIterations;

        // The first outer pass or an actual fixed-rate phase retry may
        // take the shortcut. A failed final state check still restarts
        // with the ordinary coupled solver.
        const bool hvacTrial = state.takeNewtonTrial();
        if (coupledIter == 1 && !mode.name.empty() && !mode.coupled() &&
            beta_coupling::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs, mode)) {
            step = CoupledStepData{};
            return;
        }
        if (ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc)
            ctx.ventilation.syncTransportState(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView());
        captureCouplingPrevState(snap, ctx.ventilation, ctx.thermal, ctx.constants, humidityActive);
        if (hasRecovery && ctx.constants.pressureCalc && !ctx.constants.temperatureCalc && ctx.constants.humidityCalc)
            detail::capturePrevTempsByVertex(ctx.thermal.getGraph(), snap.temperature);

        std::unique_ptr<ScopedLogSection> iterScope;
        if (logEnabled) {
            iterScope = std::make_unique<ScopedLogSection>(
                ctx.logs,
                "空気-熱-湿気 連成反復 " + std::to_string(coupledIter) + ":");
        }

        observer.begin(ctx.ventilation.getGraph());
        const std::string loopMeta =
            appendLoopMeta(meta, outerLogIndex, static_cast<int>(coupledIter));
        const bool hvacSolved = solveCoupledTrial(ctx, state, observer, step, loopMeta,
                                                  mode, hvacTrial, heatSources);

        auto trial = evaluateFanTrial(ctx, state, observer, fanPolicy, hvacSolved, logEnabled);
        if (!trial) {
            // The controller changed the physical fan setting. Reopen only
            // the fixed-fan coupled solve, not the speed equation.
            if (!state.refinePressure && shouldTryNewton(mode, metrics && metrics->autoNewton)) {
                state.solveDuct = false;
                state.newton = detail::InnerCouplingState::NewtonTrial::Ready;
            }
            continue;
        }
        if (outerIteration == 0 && coupledIter == 1 && !trial->unphysicalTemperature &&
            ctx.tryEarlyStop && ctx.tryEarlyStop()) return;
        if (hvacSolved && !trial->unphysicalTemperature && !humidityActive && !latentActive) return;
        double rawHumidityChange = 0.0;

        updateTrialTemperature(ctx, state, *trial, hvacSolved, logEnabled);

        if (humidityActive) {
            const auto change = updateTrialHumidity(ctx, state, initial, loopMeta, logEnabled);
            if (!change) continue;
            rawHumidityChange = *change;
        }

        const auto latent = updateTrialLatent(ctx, heatSources, initial, latentActive);
        state.lastLatentAppliedW = latent.appliedAbsW;

        // Only a downstream water solve can leave the PT solution reusable.
        const bool humidityChanged = rawHumidityChange > kHumidityReuseTolerance;
        history.reuseTransportState = (hvacSolved || history.reuseTransportState) && humidityActive &&
            !ctx.constants.ventilationMoistDensity && !ctx.constants.moistEnthalpyEnabled &&
            latent.unchanged && !(humidityDependentCapacity && humidityChanged);
        // An active duct limit depends on return humidity in both modes.
        if (ctx.refreshDuctLimit && (humidityChanged || !history.reuseTransportState)) {
            history.reuseTransportState = false;
            state.newton = detail::InnerCouplingState::NewtonTrial::Ready;
        }
        auto delta = measureTrialChanges(ctx, state, *trial, rawHumidityChange,
                                          humidityActive, latent);

        const bool hrvSettled = recoveryBoundarySettled(ctx, state, hasRecovery, humidityActive, loopMeta);

        const bool pressureSettled = pressureSettledForHumidity(ctx, state, hvacSolved, hrvSettled);
        updateConvergencePredictors(ctx, state, delta, humidityActive, latentActive,
                                    humidityDependentCapacity, pressureSettled, rawHumidityChange, latent.defect);
        delta.firstPassExact |= exactReducedMoistTrial(ctx, state, mode, hvacSolved, humidityActive, latentActive);

        const InnerCouplingEval eval = evaluateInnerCoupling(
            ctx.constants,
            humidityActive,
            latentActive,
            coupledIter,
            minCouplingIters,
            delta,
            ctx.ventilation.getLastPressureConverged());

        observer.trace(ctx.ventilation, snap, eval, outerLogIndex, coupledIter,
                       ctx.thermal.getGraph(), trial->dominant, trial->signedChange, state.passTemperatureAlpha);
        if (finishCouplingTrial(ctx, state, observer, eval, hrvSettled, humidityActive,
                                rawHumidityChange, minCouplingIters, logEnabled)) break;
        // Keep sequential recovery after rejection or pressure refinement.
        // Otherwise a changed thermal boundary needs a fresh coupled solve.
        if (!hvacSolved || state.refinePressure) continue;
        if (mode.moist() && coupledIter < minCouplingIters && delta.firstPassExact &&
            hrvSettled && !ctx.refreshDuctLimit) {
            history.reuseTransportState = true;
        } else if (mode.moist() || (mode.automatic() && !history.reuseTransportState)) {
            state.newton = detail::InnerCouplingState::NewtonTrial::Ready;
        }
    }
}

} // namespace simulation
