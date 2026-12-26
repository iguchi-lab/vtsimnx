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
namespace {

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
using detail::calculateMaxAbsDiff;
using detail::calculateTemperatureChangeByVertex;
using detail::captureCouplingPrevState;
using detail::composeHeatSourcesIntoGraph;
using detail::evaluateInnerCoupling;
using detail::humidityCouplingActive;
using detail::logHumiditySolverNotConverged;
using detail::logInnerCouplingConverged;
using detail::logInnerCouplingDelta;
using detail::logInnerCouplingMaxIteration;
using detail::logInnerCouplingNotNeeded;
using detail::logPressureFallbackStop;
using detail::makeSharedNodeStateArgs;
using detail::maxAbsLatentHeatChange;
using detail::relaxHumidityByVertex;
using detail::relaxTemperatureByVertex;
using detail::anyUnphysicalCalcTemperature;
using detail::anyUnphysicalCalcHumidity;
using detail::couplingTemperatureRelaxation;
using detail::couplingTemperatureTol;
using detail::needsInnerCoupledIteration;
using detail::restoreWPrevToGraph;
using detail::updateLatentFromPhaseChange;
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

double maxAbsVector(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

double sumAbs(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += std::abs(x);
    return s;
}

double applyLatentHeatSources(LatentCouplingMode mode,
                              InnerCouplingContext& ctx,
                              SeparatedHeatSources& heatSources,
                              const std::vector<double>& xN,
                              double dt,
                              double latentRelaxation,
                               std::vector<double>* rawOut = nullptr) {
    if (mode == LatentCouplingMode::Disabled) {
        std::fill(heatSources.humidityLatent.begin(), heatSources.humidityLatent.end(), 0.0);
        composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
        return 0.0;
    }
    auto& workspace = ctx.humidity.evaluationWorkspace();
    auto& terms = workspace.terms;
    auto& bal = workspace.balance;
    const auto shared = makeSharedNodeStateArgs(ctx.thermal);
    ctx.humidity.buildTerms(shared.nodeState, ctx.ventilation, terms);
    core::humidity::evaluateMoistureBalanceTerms(
        ctx.thermal.getGraph(), terms, xN, dt, bal);
    ctx.humidity.setLastMoistureBalance(bal);
    updateLatentFromPhaseChange(
        ctx.thermal.getGraph(), bal, latentRelaxation, heatSources.humidityLatent, rawOut,
        ctx.constants.moistEnthalpyEnabled ? &terms : nullptr);
    composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
    return sumAbs(heatSources.humidityLatent);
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

struct TemperatureTrial {
    bool unphysicalTemperature;
    std::size_t dominant;
    double signedChange;
    double rawTemperatureChange;
};

// A retry restores the thermal state and consumes this iteration. Only a
// retained candidate may reach the early-stop and relaxation decisions.
std::optional<TemperatureTrial> evaluateFanTrial(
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
    const bool unphysicalTemperature = ctx.constants.temperatureCalc &&
        anyUnphysicalCalcTemperature(ctx.thermal.getGraph());
    // A successful joint trial already solved the bounded speed row.
    // Fixed-fan retries clear solveDuct. Keep their airflow corrections.
    const bool projectedFan = hvacSolved && state.solveDuct && !history.reuseDryState;
    const bool airflowChanged = !projectedFan && ctx.constants.temperatureCalc &&
        (!ctx.outerFanOnly || unphysicalTemperature) &&
        !(ctx.constants.moistEnthalpyEnabled && ctx.holdFanSpeed) &&
        aircon::airflow::increaseAirflowForCoupledSolve(
            ctx.ventilation, ctx.thermal.getGraph(), ctx.logs, logEnabled, ctx.fanSearch);
    std::size_t dominant = 0;
    double signedChange = 0.0;
    const double rawTemperatureChange = ctx.constants.temperatureCalc && !airflowChanged
        ? calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature,
                                             &dominant, &signedChange)
        : 0.0;
    if (projectedFan)
        return TemperatureTrial{unphysicalTemperature, dominant, signedChange, rawTemperatureChange};
    // Reopen the fan solve after pressure/thermal iteration. This threshold
    // only schedules a trial. All final convergence checks still apply.
    constexpr double kFanTrialChangeK = 0.1;
    state.heatSpeed.lateCorrection = coupledIter != state.heatSpeed.passes + 1;
    const bool retryFan = policy.coupledFan && !history.reuseDryState && rawTemperatureChange < kFanTrialChangeK;
    if (retryFan && state.heatSpeed.lateCorrection) state.heatSpeed.root = {};
    const bool corrected = policy.tryHeatSpeed && !unphysicalTemperature && !airflowChanged &&
        (!state.heatSpeed.lateCorrection || retryFan) &&
        coupledIter + 3 < detail::effectiveMaxCouplingIterations(ctx.constants) &&
        state.heatSpeed.correct(ctx.ventilation, ctx.thermal.getGraph(), ctx.fanSearch);
    bool heatingTrialRejected = false;
    if (!airflowChanged && !corrected && ctx.constants.pressureCalc &&
        ctx.fanSearch && ctx.fanSearch->ownsSpeed()) {
        const bool drifting = !unphysicalTemperature && !hvacSolved && !history.reuseDryState &&
            !ctx.holdFanSpeed && history.outletDrift.update(coupledIter, dominant, signedChange,
                                                   couplingTemperatureTol(ctx.constants));
        if (unphysicalTemperature || drifting) {
            heatingTrialRejected = aircon::airflow::retryHeatingFan(
                ctx.ventilation, ctx.thermal.getGraph(), detail::kCouplingTemperatureAbsMax,
                *ctx.fanSearch, ctx.logs, drifting ? &ctx.thermal.getGraph()[dominant].key : nullptr);
        }
    }
    const bool coolingRetry = !airflowChanged && !corrected && !hvacSolved && !history.reuseDryState &&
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
        detail::restoreTemperaturesByVertex(
            ctx.thermal.getGraph(), ctx.ventilation, snap.temperature);
        detail::invalidateAirconRequiredHeat(ctx.thermal.getGraph());
        state.resetForAirflowRetry();
        if (coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants)) {
            throw Error(ErrorCode::CouplingMaxIterations,
                        "Maximum iteration count reached while updating aircon airflow");
        }
        return std::nullopt;
    }

    state.airflowSettled();
    return TemperatureTrial{unphysicalTemperature, dominant, signedChange, rawTemperatureChange};
}

double trialTemperatureRelaxation(const InnerCouplingContext& ctx,
                                  detail::InnerCouplingState& state,
                                  const TemperatureTrial& trial) {
    auto& history = state.history;
    const auto coupledIter = state.coupledIter;
    const auto dominant = trial.dominant;
    const double signedChange = trial.signedChange;
    const double rawTemperatureChange = trial.rawTemperatureChange;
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
        humidityCouplingActive(ctx.constants) && coupledIter > 1 &&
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
                            const TemperatureTrial& trial, bool hvacSolved, bool logEnabled) {
    if (!ctx.constants.temperatureCalc) return;
    if (trial.unphysicalTemperature) {
        const auto detail = invalidStateDetail(ctx.thermal.getGraph(), true);
        auto unit = aircon::airflow::oppositeModeOutletAircon(
            ctx.thermal, ctx.ventilation,
            detail::kCouplingTemperatureAbsMin, detail::kCouplingTemperatureAbsMax);
        if (!unit.empty()) throw OppositeModeOutletTemperatureError(detail, std::move(unit));
        throw ThermalDomainError(detail);
    }
    const double rawTemperatureChange = trial.rawTemperatureChange;
    state.passTemperatureAlpha = 1.;
    // Only relax a Picard retry. A single temperature solve must keep the
    // full coil temperature change immediately after starting the unit.
    if (!hvacSolved && !state.history.reuseDryState && needsInnerCoupledIteration(ctx.constants)) {
        const double temperatureAlpha = trialTemperatureRelaxation(ctx, state, trial);
        state.passTemperatureAlpha = temperatureAlpha;
        relaxTemperatureByVertex(ctx.thermal.getGraph(), ctx.ventilation, state.snap.temperature,
                                 temperatureAlpha);
        if (ctx.constants.pressureCalc) {
            ctx.ventilation.syncTemperaturesFromThermalNetwork(ctx.thermal);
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
std::optional<double> updateTrialHumidity(InnerCouplingContext& ctx,
                                          detail::InnerCouplingState& state,
                                          const detail::TimestepInitialState& initial,
                                          const std::string& loopMeta,
                                          bool logEnabled) {
    auto* metrics = ctx.metrics;
    const auto& snap = state.snap;
    const auto sharedNodeState = makeSharedNodeStateArgs(ctx.thermal);
    restoreWPrevToGraph(sharedNodeState.nodeGraph, initial.moistureW);
    const auto t0 = std::chrono::steady_clock::now();
    state.lastHumiditySolveStats = core::humidity::updateHumidityIfEnabled(
        ctx.constants,
        ctx.ventilation,
        sharedNodeState.nodeGraph,
        sharedNodeState.nodeState,
        ctx.humidity, ctx.timings,
        loopMeta,
        &initial.humidityX,
        metrics);
    if (metrics) {
        ctx.metrics->humidityMs +=
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0)
                .count();
    }
    logHumiditySolverNotConverged(ctx.logs, logEnabled, state.lastHumiditySolveStats);
    if (!state.lastHumiditySolveStats.converged) {
        if (!state.refinePressure && ctx.constants.pressureCalc &&
            state.coupledIter < detail::effectiveMaxCouplingIterations(ctx.constants) &&
            stalledPassiveAircon(ctx.thermal.getGraph(), ctx.humidity.termsBuffer())) {
            state.refinePressure = true;
            state.history.reuseDryState = false;
            return std::nullopt;
        }
        throw Error(
            ErrorCode::HumidityNotConverged,
            "Humidity solver did not converge during inner coupling");
    }
    const double rawHumidityChange = calculateHumidityChangeByVertex(ctx.thermal.getGraph(), snap.humidity);
    if (anyUnphysicalCalcHumidity(ctx.thermal.getGraph())) {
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
        calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), state.snap.temperature) <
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


// A rejected variable-fan PTX trial has not committed state;
// retain the existing fixed-fan candidate before sequential fallback.
bool tryCoupledPrediction(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                          beta_coupling::TrialMode mode, const SeparatedHeatSources& heatSources,
                          bool& controlOnly) {
    auto* metrics = ctx.metrics;
    const auto tryNewton = [&] {
        return beta_coupling::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs, mode,
                                     mode.automatic() && metrics ? &metrics->autoRejection : nullptr, state.solveDuct,
                                     &ctx.refreshDuctLimit, &ctx.humidity, &heatSources.humidityLatent, &controlOnly);
    };
    if (tryNewton()) return true;
    if (!state.solveDuct || !mode.moist()) return false;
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
    if (mode.automatic() && attempt && metrics) {
        metrics->autoAttempted = true;
        metrics->autoSolved = hvacSolved;
    }
    if (state.history.reuseDryState) {
        // Humidity still evolves. Refresh HRV return/supply humidity before
        // rebuilding the moisture terms; pressure and dry heat are unchanged.
        hrv::updateSupplyBoundaries(ctx.thermal,ctx.ventilation,false,ctx.logs,
                                    ctx.constants.logVerbosity,false,true);
    } else if (hvacSolved) {
        step = CoupledStepData{};
        step.controlOnly = controlOnly;
        step.flowRates = ctx.ventilation.collectFlowRateMap();
    } else {
        ScopedTimer timer(ctx.timings, "performCoupledCalculation", loopMeta);
        step = performCoupledStepCalculation(ctx.ventilation, ctx.thermal, ctx.constants,
                                             ctx.logs, ctx.timings, loopMeta, metrics, state.refinePressure);
    }
    observer.finish(ctx.ventilation.getGraph(), state.refinePressure, state.coupledIter);
    if (!ctx.constants.pressureCalc) {
        step.flowRates = ctx.ventilation.collectFlowRateMap();
    }
    return hvacSolved;
}


struct LatentUpdate {
    std::vector<double> previous;
    std::vector<double> raw;
};

LatentUpdate updateTrialLatent(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                               SeparatedHeatSources& heatSources,
                               const detail::TimestepInitialState& initial,
                               LatentCouplingMode latentMode, double dt,
                               bool latentActive, bool humidityActive) {
    LatentUpdate update{heatSources.humidityLatent, {}};
    if (!latentActive) {
        std::fill(heatSources.humidityLatent.begin(), heatSources.humidityLatent.end(), 0.0);
        composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
        state.lastLatentAppliedW = 0.0;
    } else if (humidityActive) {
        state.lastLatentAppliedW = applyLatentHeatSources(
            latentMode,
            ctx,
            heatSources,
            initial.humidityX,
            dt,
            ctx.constants.latentRelaxation, &update.raw);
    } else {
        composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
        state.lastLatentAppliedW = sumAbs(heatSources.humidityLatent);
    }
    return update;
}


CoupledDelta measureTrialChanges(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                                 detail::CouplingObserver& observer, TemperatureTrial& trial,
                                 double rawHumidityChange, bool humidityActive, bool latentActive,
                                 const LatentUpdate& latent, const SeparatedHeatSources& heatSources) {
    const auto& snap = state.snap;
    const auto& latentPrev = latent.previous;
    const auto& latentRaw = latent.raw;
    CoupledDelta delta{};
    if (ctx.constants.pressureCalc) {
        delta.pressureChange =
            calculateMaxAbsDiff(snap.pressure, ctx.ventilation.collectPressureValues());
    }
    if (ctx.constants.temperatureCalc) {
        delta.temperatureChange =
            std::max(trial.rawTemperatureChange,
                     calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature));
        if (observer.tracing() && delta.temperatureChange > trial.rawTemperatureChange)
            calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature, &trial.dominant, &trial.signedChange);
    }
    if (humidityActive) {
        delta.humidityChange =
            std::max(rawHumidityChange,
                     calculateHumidityChangeByVertex(ctx.thermal.getGraph(), snap.humidity));
        if (ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc) {
            // HRV and supply nodes may have prescribed x, not calc_x.
            const auto& g = ctx.thermal.getGraph();
            for (auto v : g.vertices())
                delta.humidityChange = std::max(delta.humidityChange,
                    std::abs(g[v].current_x - snap.humidity[v]));
        }
    }
    state.history.humidityPending = ctx.constants.moistEnthalpyEnabled && humidityActive &&
        delta.humidityChange >= detail::couplingHumidityTol(ctx.constants);
    if (latentActive) {
        delta.latentHeatChange = std::max(maxAbsLatentHeatChange(latentPrev, heatSources.humidityLatent),
                                          maxAbsLatentHeatChange(latentPrev, latentRaw));
        delta.latentHeatScale =
            std::max({maxAbsVector(latentPrev), maxAbsVector(heatSources.humidityLatent), maxAbsVector(latentRaw)});
    }
    return delta;
}

bool finishCouplingTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                         detail::CouplingObserver& observer, const InnerCouplingEval& eval,
                         const CoupledDelta& delta, bool hrvSettled, bool humidityActive,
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

    logInnerCouplingDelta(ctx.logs, logEnabled, delta, state.lastLatentAppliedW, state.lastHumiditySolveStats);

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
            const auto& g = ctx.ventilation.getGraph();
            VertexPressures pressures(g.vertexCount());
            for (auto v : g.vertices()) pressures[v] = g[v].current_p;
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
            rawHumidityChange > 1e-10 && coupledIter < detail::effectiveMaxCouplingIterations(ctx.constants))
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
    for (auto v : g.vertices())
        if (g[v].type == "aircon" && g[v].on) {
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

// Final-state rejection still takes the sequential recovery path. Only
// a real change of phase rate or of a wet duct's controller boundary
// earns another opt-in PTX trial. Eligibility and actual physical acceptance
// remain unchanged.
beta_coupling::TrialMode selectInnerTrialMode(InnerCouplingContext& ctx, std::size_t outerIteration) {
    const auto boundary = ctx.changedBoundary;
    ctx.changedBoundary = {};
    const bool initial = outerIteration == 0 || ctx.refreshDuctLimit;
    if (!initial && boundary.empty()) return beta_coupling::TrialMode{};
    const beta_coupling::TrialMode mode(beta_coupling::selectedMode(ctx.ventilation, ctx.thermal, ctx.constants));
    if (initial) return mode;
    if (!mode.moist()) return beta_coupling::TrialMode{};
    if (ctx.constants.logVerbosity > 0)
        ctx.logs << "[beta-coupling] retry moist " << boundary << '\n';
    return mode;
}

bool hasActiveDuct(const Graph& graph) {
    for (auto v : graph.vertices())
        if (graph[v].type=="aircon" && graph[v].on && aircon::airflow::isDuctCentralModel(graph[v]))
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
        hasActiveDuct(ctx.thermal.getGraph())) {
        // Respect an active fixed-speed boundary search. Otherwise the
        // same bounded fan-load row can participate in both PT and PTX.
        if (aircon::airflow::ductNewtonEnabled()) {
            state.solveDuct = !ctx.fanSearch || !ctx.fanSearch->ownsSpeed();
            if (!state.solveDuct && !mode.moist()) state.newton = Trial::Idle;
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
        if (!(std::abs(graph[v].current_x - x) <= 1e-10)) return false;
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
           (accepted && state.history.reuseDryState && hrvSettled &&
            !state.refinePressure && state.lastHumiditySolveStats.updated);
}

void updateConvergencePredictors(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                                 CoupledDelta& delta, bool humidityActive, bool latentActive,
                                 bool humidityDependentCapacity, bool pressureSettled, double rawHumidityChange,
                                 const std::vector<double>& latentRaw, const SeparatedHeatSources& heatSources) {
    // 熱→湿気の順に1回解いた結果が確定しているか（仕様書 第6章 §4）。
    // - 圧力が固定、または湿度に依存しない圧力・温度の連成解が確定
    // - 温度・湿度とも緩和なし（1回目の解がそのまま採用されている）
    // - 熱計算に効く潜熱が変わらない（latentOk と同じ許容）
    // - 湿り空気比熱を使う場合は湿度も変わらない
    if (state.coupledIter == 1 && humidityActive && ctx.constants.temperatureCalc &&
        pressureSettled && state.passTemperatureAlpha >= 1.0 &&
        ctx.constants.humidityRelaxation >= 1.0 &&
        (!humidityDependentCapacity || rawHumidityChange <= 1e-10) &&
        (!ctx.constants.moistEnthalpyEnabled ||
         delta.humidityChange < detail::couplingHumidityTol(ctx.constants))) {
        bool latentSettled = true;
        if (latentActive) {
            const double tol = detail::couplingLatentTolW(ctx.constants, delta.latentHeatScale);
            latentSettled = delta.latentHeatChange <= tol &&
                (latentRaw.empty() || maxAbsLatentHeatChange(latentRaw, heatSources.humidityLatent) <= tol);
        }
        delta.firstPassExact = latentSettled;
    }

    if (!ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc && ctx.constants.temperatureCalc &&
        (!humidityActive || ctx.constants.humidityRelaxation >= 1.0)) {
        state.history.changePredictor.update(delta, state.passTemperatureAlpha);
    }
}


} // namespace

void runDecoupledHumidityStep(InnerCouplingContext& ctx,
                              const detail::TimestepInitialState& initial,
                              std::size_t outerIteration,
                              detail::SeparatedHeatSources* heatSources) {
    if (!(ctx.constants.humidityCalc && !ctx.constants.moistureCouplingEnabled)) {
        return;
    }
    const auto sharedNodeState = makeSharedNodeStateArgs(ctx.thermal);
    const bool hasRecovery = hrv::hasRecovery(ctx.thermal);
    for (std::size_t pass = 0;; ++pass) {
        if (hasRecovery) hrv::updateSupplyBoundaries(ctx.thermal, ctx.ventilation, false,
            ctx.logs, ctx.constants.logVerbosity, false, true);
        // 非連成: 未知ノードだけを x_n に戻してから解く（xN=nullptr → ソルバが現グラフを x_n に採用）。
        // calc_x=false の固定境界（空調吹出 supplyX など）は外側反復の更新を保持する。
        detail::restoreUnknownHumidityStateToGraph(
            sharedNodeState.nodeGraph, ctx.ventilation, initial.humidityX);
        restoreWPrevToGraph(sharedNodeState.nodeGraph, initial.moistureW);
        const int outerLog = toLogIndex1Based(outerIteration);
        const std::string humMeta = appendLoopMeta(ctx.meta, outerLog);
        const auto t0 = std::chrono::steady_clock::now();
        const auto humStats = core::humidity::updateHumidityIfEnabled(
            ctx.constants,
            ctx.ventilation,
            sharedNodeState.nodeGraph,
            sharedNodeState.nodeState,
            ctx.humidity,
            ctx.timings,
            humMeta,
            /*xN=*/nullptr,
            ctx.metrics);
        if (ctx.metrics) {
            ctx.metrics->humidityMs +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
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
    if (heatSources != nullptr && latentCouplingActive(ctx.constants)) {
        const size_t nV = static_cast<size_t>(ctx.thermal.getGraph().vertexCount());
        detail::ensureHeatSourceVectors(*heatSources, nV);
        applyLatentHeatSources(
            latentCouplingModeFromConstants(ctx.constants),
            ctx,
            *heatSources,
            initial.humidityX,
            static_cast<double>(ctx.constants.timestep),
            ctx.constants.latentRelaxation);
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
    const bool latentActive = latentCouplingActive(ctx.constants);
    const bool hasRecovery = hrv::hasRecovery(ctx.thermal);
    const LatentCouplingMode latentMode = latentCouplingModeFromConstants(ctx.constants);
    const bool humidityDependentCapacity = capacityDependsOnHumidity(ctx);
    const std::size_t minCouplingIters = forceMinTwoCouplingIters ? 2 : 1;
    const double dt = static_cast<double>(ctx.constants.timestep);

    const size_t nV = static_cast<size_t>(ctx.thermal.getGraph().vertexCount());
    detail::ensureHeatSourceVectors(heatSources, nV);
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
        const bool humidityActive = humidityCouplingActive(ctx.constants);

        // 熱計算前に分離熱源を合成（潜熱は前反復値 = latent(k)）
        composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
        // The first outer pass or an actual fixed-rate phase retry may
        // take the shortcut. A failed final state check still restarts
        // with the ordinary coupled solver.
        const bool hvacTrial = state.takeNewtonTrial();
        if (coupledIter == 1 && !mode.name.empty() && !mode.coupled() &&
            beta_coupling::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs, mode)) {
            step = CoupledStepData{};
            step.flowRates = ctx.ventilation.collectFlowRateMap();
            return;
        }
        if (coupledIter == 1) {
            // restore 用に scheduled+sensible をキャプチャ（潜熱は別管理）
            snap.heatSource = heatSources.scheduled;
            for (size_t i = 0; i < nV; ++i) {
                if (i < heatSources.airconSensible.size()) {
                    snap.heatSource[i] += heatSources.airconSensible[i];
                }
            }
            snap.latentHeatSource = heatSources.humidityLatent;
        }

        if (ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc)
            ctx.ventilation.syncTransportState(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView());
        captureCouplingPrevState(snap, ctx.ventilation, ctx.thermal, ctx.constants, humidityActive);
        if (hasRecovery && ctx.constants.pressureCalc && !ctx.constants.temperatureCalc && ctx.constants.humidityCalc)
            detail::capturePrevTempsByVertex(ctx.thermal.getGraph(), snap.temperature);
        snap.latentHeatSource = heatSources.humidityLatent;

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
        if (!trial) continue;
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

        // 湿気更新＋緩和の直後に latent を更新。湿度未更新の内側パスでは持ち越し値を維持。
        const auto latent = updateTrialLatent(ctx, state, heatSources, initial, latentMode,
                                              dt, latentActive, humidityActive);
        const auto& latentPrev = latent.previous;
        const auto& latentRaw = latent.raw;

        // Valid only within this fixed-control inner loop. Newton excludes
        // moist enthalpy. Even a tiny change to latent forcing requires a solve.
        history.reuseDryState = !ctx.constants.ventilationMoistDensity && (hvacSolved || history.reuseDryState) && humidityActive &&
            !ctx.constants.moistEnthalpyEnabled && latentPrev == heatSources.humidityLatent;
        const bool humidityChanged = rawHumidityChange > 1e-10;
        if (humidityDependentCapacity && humidityChanged) history.reuseDryState = false;
        // An active duct limit depends on return humidity in both modes.
        if (ctx.refreshDuctLimit && (humidityChanged || !history.reuseDryState)) {
            history.reuseDryState = false;
            state.newton = detail::InnerCouplingState::NewtonTrial::Ready;
        }
        auto delta = measureTrialChanges(ctx, state, observer, *trial, rawHumidityChange,
                                          humidityActive, latentActive, latent, heatSources);

        const bool hrvSettled = recoveryBoundarySettled(ctx, state, hasRecovery, humidityActive, loopMeta);

        const bool pressureSettled = pressureSettledForHumidity(ctx, state, hvacSolved, hrvSettled);
        updateConvergencePredictors(ctx, state, delta, humidityActive, latentActive,
                                    humidityDependentCapacity, pressureSettled, rawHumidityChange, latentRaw, heatSources);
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
        if (finishCouplingTrial(ctx, state, observer, eval, delta, hrvSettled, humidityActive,
                                rawHumidityChange, minCouplingIters, logEnabled)) break;
        // A failed trial or a pressure refinement keeps sequential recovery.
        if (hvacSolved && mode.moist() && !state.refinePressure) state.newton = detail::InnerCouplingState::NewtonTrial::Ready;
    }
}

} // namespace simulation
