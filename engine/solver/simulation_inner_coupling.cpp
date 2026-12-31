#include "simulation_inner_coupling.h"
#include "simulation_inner_state.h"
#include "core/coupled_solver.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "hrv/hrv_controller.h"

#include "aircon/aircon_airflow.h"
#include "aircon/hvac_options.h"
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
#include <iostream>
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
          coupledFan(tryHeatSpeed && aircon::DuctOptions{}.coupleFan) {}

    bool tryHeatSpeed;
    bool coupledFan;
};

using detail::TemperatureChange;

enum class FanRetry { None, Boost, Correction, Heating };

// Reject an unphysical heating trial immediately. Otherwise wait for
// persistent drift (signed for heating and absolute for cooling).
FanRetry retryOutletDrift(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                          const FanRetryPolicy& policy, const TemperatureChange& trial, bool hvacSolved) {
    auto& history = state.history;
    const bool heating = ctx.fanSearch && ctx.fanSearch->ownsSpeed();
    if (heating ? !ctx.constants.pressureCalc : (!policy.tryHeatSpeed || ctx.constants.moistEnthalpyEnabled))
        return FanRetry::None;
    if (trial.unphysicalTemperature) {
        if (!heating) return FanRetry::None;
    } else {
        if (hvacSolved || history.reuseTransportState || (heating && ctx.holdFanSpeed)) return FanRetry::None;
        const double change = heating ? trial.signedChange : std::abs(trial.signedChange);
        if (!history.outletDrift.update(state.coupledIter, trial.dominant, change, couplingTemperatureTol(ctx.constants)))
            return FanRetry::None;
    }
    if (!heating)
        return aircon::airflow::retryCoolingFan(ctx.ventilation, ctx.thermal) ? FanRetry::Boost : FanRetry::None;
    const auto* outlet = trial.unphysicalTemperature ? nullptr : &ctx.thermal.getGraph()[trial.dominant].key;
    return aircon::airflow::retryHeatingFan(ctx.ventilation, ctx.thermal, detail::kCouplingTemperatureAbsMax,
                                            *ctx.fanSearch, ctx.logs, outlet) ? FanRetry::Heating : FanRetry::None;
}

// Each pass may change speed once: first boost, then correct, then check outlet drift.
FanRetry adjustFan(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                   const FanRetryPolicy& policy, const TemperatureChange& trial,
                   bool hvacSolved, bool logEnabled) {
    auto& history = state.history;
    const auto coupledIter = state.coupledIter;
    // 冷暖房の必要負荷が増えたとき、古い小風量のまま設定温度拘束を
    // 収束させようとしない。候補は採用せず、増やした風量で解き直す。
    // 能力探索中は対象外。減速などの最終制御は内側収束後に行う。
    const bool airflowChanged = ctx.constants.temperatureCalc &&
        (!ctx.outerFanOnly || trial.unphysicalTemperature) &&
        !(ctx.constants.moistEnthalpyEnabled && ctx.holdFanSpeed) &&
        aircon::airflow::increaseAirflowForCoupledSolve(
            ctx.ventilation, ctx.thermal, ctx.logs, logEnabled, ctx.fanSearch);
    // Reopen the fan solve after pressure/thermal iteration. This threshold
    // only schedules a trial. All final convergence checks still apply.
    constexpr double kFanTrialChangeK = 0.1;
    state.heatSpeed.lateCorrection = coupledIter != state.heatSpeed.passes + 1;
    const bool retryFan = policy.coupledFan && !history.reuseTransportState && (airflowChanged || trial.maxChange < kFanTrialChangeK);
    if (retryFan && state.heatSpeed.lateCorrection) state.heatSpeed.root = {};
    if (airflowChanged) return FanRetry::Boost;
    if (policy.tryHeatSpeed && !trial.unphysicalTemperature &&
        (!state.heatSpeed.lateCorrection || retryFan) &&
        coupledIter + 3 < detail::effectiveMaxCouplingIterations(ctx.constants) &&
        state.heatSpeed.correct(ctx.ventilation, ctx.thermal, ctx.fanSearch))
        return FanRetry::Correction;

    return retryOutletDrift(ctx, state, policy, trial, hvacSolved);
}

// A retry restores the thermal state and consumes this iteration.
std::optional<TemperatureChange> evaluateFanTrial(
        InnerCouplingContext& ctx, detail::InnerCouplingState& state,
        detail::CouplingObserver& observer, const FanRetryPolicy& policy,
        bool hvacSolved, bool logEnabled) {
    const auto& snap = state.snap;
    const auto trial = ctx.constants.temperatureCalc
        ? calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature)
        : TemperatureChange{};
    // A successful joint trial already solved the bounded speed row.
    if (hvacSolved && state.solveDuct && !state.history.reuseTransportState) return trial;
    const auto retry = adjustFan(ctx, state, policy, trial, hvacSolved, logEnabled);
    if (retry == FanRetry::None) {
        state.airflowSettled();
        return trial;
    }
    if (ctx.metrics && ctx.metrics->airconProfile) {
        auto& profile = *ctx.metrics->airconProfile;
        if (retry == FanRetry::Correction) ++profile.heatSpeedTrials;
        else if (retry == FanRetry::Boost) ++profile.boosts;
        else ++profile.heatingRetries;
    }
    observer.retry(retry != FanRetry::Heating);
    detail::restoreTemperaturesByVertex(ctx.thermal.getGraph(), snap.temperature);
    ctx.ventilation.syncTemperaturesFromThermalNetwork(ctx.thermal, /*calculatedOnly=*/true);
    detail::invalidateAirconRequiredHeat(ctx.thermal.getGraph());
    state.resetForAirflowRetry(hvacSolved);
    if (state.coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants)) {
        throw Error(ErrorCode::CouplingMaxIterations,
                    "Maximum iteration count reached while updating aircon airflow");
    }
    return std::nullopt;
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
                          coupled_solver::TrialMode mode, const SeparatedHeatSources& heatSources,
                          bool& controlOnly, const char*& rejection) {
    auto* trial = mode.automatic() ? ctx.automatic : nullptr;
    const auto tryNewton = [&] {
        return coupled_solver::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs, mode,
            &rejection, state.solveDuct,
            &ctx.refreshDuctLimit, &ctx.humidity, &heatSources.humidityLatent, &controlOnly);
    };
    bool solved = tryNewton();
    if (!solved && state.solveDuct) {
        // Keep the fixed-speed attempt within the same selection.
        state.solveDuct = false;
        controlOnly = false;
        solved = tryNewton();
    }
    if (trial) trial->record(solved, rejection);
    return solved;
}

bool solveCoupledTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                       detail::CouplingObserver& observer, CoupledStepData& step,
                       const std::string& loopMeta, coupled_solver::TrialMode mode, bool attempt,
                       const SeparatedHeatSources& heatSources,
                       std::string_view probeBoundary, const char* rejection, bool directAttempt) {
    auto* metrics = ctx.metrics;
    // Unlike a dry shortcut this trial must pass through the fan search,
    // humidity/latent iteration and outer controls. Snapshot before solving.
    bool controlOnly = false;
    const bool hvacSolved = attempt && tryCoupledPrediction(ctx, state, mode, heatSources, controlOnly, rejection);
    if (state.history.reuseTransportState) {
        // Humidity still evolves. Refresh HRV return/supply humidity before
        // rebuilding the moisture terms; pressure and dry heat are unchanged.
        hrv::updateSupplyBoundaries(ctx.thermal,ctx.ventilation,false,ctx.logs,
                                    ctx.constants.logVerbosity,false,true);
    } else if (hvacSolved) {
        step = CoupledStepData{};
        step.controlOnly = controlOnly;
    } else {
        // Validation branch only: enumerate the actual legacy orchestration entry.
        // No equation, candidate acceptance, or recovery is altered in trace/off.
        const char* flag = std::getenv("VTSIMNX_PROBE_SEQUENTIAL");
        if (flag && (std::string_view(flag) == "trace" || std::string_view(flag) == "strict")) {
            const auto* policy = coupled_solver::selectedMode(ctx.ventilation, ctx.thermal, ctx.constants);
            std::cerr << "SEQ_PROBE\tstep=" << (ctx.simulationTimestepIndex + 1) << "," << loopMeta
                      << '\t' << (mode.name.empty() ? "-" : mode.name)
                      << '\t' << (policy ? policy : "-")
                      << '\t' << (probeBoundary.empty() ? "-" : probeBoundary)
                      << '\t' << (attempt || directAttempt ? "attempted" : "not_attempted")
                      << '\t' << (rejection ? rejection : "-")
                      << '\t' << state.refinePressure
                      << '\t' << ctx.constants.pressureCalc << ctx.constants.temperatureCalc
                      << ctx.constants.humidityCalc
                      << '\t' << (ctx.automatic ? ctx.automatic->outcome() : "-") << '\n';
            if (std::string_view(flag) == "strict") {
                // Deliberate process stop with a distinct code, before the legacy
                // call; no candidate is accepted and no AUTO retry can hide it.
                std::cerr.flush();
                std::exit(86);
            }
        }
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
    const bool reverse = state.history.sustainedReverseLoad(
        coupledIter, detail::effectiveMaxCouplingIterations(ctx.constants), ctx.reverseLoad);
    if (eval.action == InnerCouplingAction::ThrowMaxIteration) {
        logInnerCouplingMaxIteration(ctx.logs, logEnabled, coupledIter, eval,
                                     state.lastLatentAppliedW, state.lastHumiditySolveStats);
        const Error limit(ErrorCode::CouplingMaxIterations,
                          "Maximum iteration count reached: stopping after maximum iteration count");
        if (reverse) throw ReverseLoadLimit(limit);
        throw limit;
    }
    // Local to this inner loop: retain precision until convergence, then
    // reset for the next timestep / air-conditioner control iteration.
    observer.next(coupledIter < minCouplingIters, eval.blockers);
    state.refinePressure = state.refinePressure || eval.refinePressure;
    return false;
}

// After a fan stops a volume may have only vapour storage left in its
// heat equation. Start X at the same time level as the stored enthalpy:
// an old trial's latent change otherwise acts on vapour heat capacity alone.
void restartVapourStorage(InnerCouplingContext& ctx, const detail::TimestepInitialState& initial) {
    if (ctx.changedBoundary != "onoff" || !ctx.constants.moistEnthalpyEnabled ||
        !ctx.constants.humidityCouplingActive()) return;
    auto& graph = ctx.thermal.getGraph();
    for (Vertex v : ctx.thermal.directTContext().topology.vapourOnlyVertices)
        if (humiditySolveNode(graph[v])) ctx.ventilation.syncHumidity(graph[v], initial.humidityX.at(v));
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
                aircon::capacity::directRoomUnit(unit) &&
                unit.control_mode == AirconControlMode::TemperaturePriority) return true;
        }
    return false;
}

// Final-state rejection still takes the sequential recovery path. A
// changed physical boundary defines a new problem, even after a fallback.
coupled_solver::TrialMode selectInnerTrialMode(InnerCouplingContext& ctx, std::size_t outerIteration) {
    const auto boundary = ctx.changedBoundary;
    ctx.changedBoundary = {};
    const bool initial = outerIteration == 0 || ctx.refreshDuctLimit;
    const bool prescribedWater = !ctx.constants.pressureCalc && ctx.constants.needsCoupledHumidity();
    if (!initial && boundary.empty() && !prescribedWater) return coupled_solver::TrialMode{};
    const coupled_solver::TrialMode mode(coupled_solver::selectedMode(ctx.ventilation, ctx.thermal, ctx.constants));
    // Each fixed-flow moisture trial has its own effective setpoint.
    // Reuse the same equations after outer updates, not stale trial state.
    if (initial || (prescribedWater && boundary.empty() && mode.moist())) return mode;
    const bool selected = ctx.automatic && ctx.automatic->enabled();
    const bool humidityControlRetry = mode.useNewton(selected) &&
        (boundary == "capacity" || boundary == "humidity_search") &&
        (coupled_solver::fixedHumidityDuct(ctx.thermal) ||
         (prescribedWater && mode.moist() && coupled_solver::eligibleMoistState(ctx.thermal,false,true)));
    // A direct-room capacity search changes its effective setpoint,
    // not the pressure equations. The shared coil limits can be retried.
    const auto& units = ctx.thermal.nodeGroups().aircons;
    const auto& graph = ctx.thermal.getGraph();
    const bool directCapacityRetry = ctx.constants.pressureCalc && !ctx.constants.moistEnthalpyEnabled &&
        mode.useNewton(selected) && boundary == "capacity" && !units.empty() &&
        std::all_of(units.begin(),units.end(),[&](Vertex v) {
            return aircon::capacity::directRoomTemperatureControl(graph[v]);
        });
    if (!humidityControlRetry && !directCapacityRetry &&
        (boundary == "humidity_search" || !mode.retriesBoundary(boundary, selected)))
        return coupled_solver::TrialMode{};
    if (mode.moist() && ctx.constants.logVerbosity > 0)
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

void initializeNewtonTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                           coupled_solver::TrialMode mode) {
    using Trial = detail::InnerCouplingState::NewtonTrial;
    const bool enabled = mode.useNewton(ctx.automatic && ctx.automatic->enabled());
    state.newton = enabled ? Trial::Ready : Trial::Idle;
    // The humidistat's candidate already prescribes a fan command.
    const bool fixedHumidityFan = mode.coupled() && coupled_solver::fixedHumidityDuct(ctx.thermal);
    if (enabled && hasActiveDuct(ctx.thermal) && !fixedHumidityFan) {
        // Respect an active fixed-speed boundary search. Otherwise the
        // same bounded fan-load row can participate in both PT and PTX.
        if (aircon::DuctOptions{}.useNewton) {
            const bool speedOwned = ctx.holdFanSpeed || (ctx.fanSearch && ctx.fanSearch->ownsSpeed());
            state.solveDuct = !speedOwned && (!mode.moist() || ctx.constants.moistEnthalpyEnabled);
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

// Fixed during one inner solve. A humidity change can invalidate both the
// pressure/temperature solution and its capacity-limited duct operating point.
struct MoistureCoupling {
    bool active;
    bool latent;
    bool capacityDepends;

    void updateTransportReuse(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                              bool hvacSolved, double rawHumidityChange, bool latentUnchanged) const {
        auto& history = state.history;
        // Only a downstream water solve can leave the PT solution reusable.
        const bool humidityChanged = rawHumidityChange > kHumidityReuseTolerance;
        history.reuseTransportState = (hvacSolved || history.reuseTransportState) && active &&
            !ctx.constants.ventilationMoistDensity && !ctx.constants.moistEnthalpyEnabled &&
            latentUnchanged && !(capacityDepends && humidityChanged);
        // An active duct limit depends on return humidity in both modes.
        if (ctx.refreshDuctLimit && (humidityChanged || !history.reuseTransportState)) {
            history.reuseTransportState = false;
            state.newton = detail::InnerCouplingState::NewtonTrial::Ready;
        }
    }
};

// A direct reduced PTX trial has already checked P/T with the water
// solution factored for that exact candidate. If the ordinary water step
// reused that solution unchanged, another nonlinear trial would only
// reproduce it. Keep the usual final-state and minimum-iteration checks.
bool exactReducedMoistTrial(const InnerCouplingContext& ctx, const detail::InnerCouplingState& state,
                            coupled_solver::TrialMode mode, bool accepted, const MoistureCoupling& moisture) {
    const auto& h = state.lastHumiditySolveStats;
    return accepted && mode.moist() &&
           moisture.active && !moisture.latent && !state.refinePressure &&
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
                                 CoupledDelta& delta, const MoistureCoupling& moisture, bool pressureSettled,
                                 double rawHumidityChange, double latentDefect) {
    // 熱→湿気の順に1回解いた結果が確定しているか（仕様書 第6章 §4）。
    // - 圧力が固定、または湿度に依存しない圧力・温度の連成解が確定
    // - 温度・湿度とも緩和なし（1回目の解がそのまま採用されている）
    // - 熱計算に効く潜熱が変わらない（latentOk と同じ許容）
    // - 湿り空気比熱を使う場合は湿度も変わらない
    if (state.coupledIter == 1 && moisture.active && ctx.constants.temperatureCalc &&
        pressureSettled && state.passTemperatureAlpha >= 1.0 &&
        ctx.constants.humidityRelaxation >= 1.0 &&
        (!moisture.capacityDepends || rawHumidityChange <= kHumidityReuseTolerance) &&
        (!ctx.constants.moistEnthalpyEnabled ||
         delta.humidityChange < detail::couplingHumidityTol(ctx.constants))) {
        delta.firstPassExact = !moisture.latent || delta.latentSettled(ctx.constants, latentDefect);
    }

    if (!ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc && ctx.constants.temperatureCalc &&
        (!moisture.active || ctx.constants.humidityRelaxation >= 1.0)) {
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
    auto& snap = state.snap;
    auto& coupledIter = state.coupledIter;
    const std::string meta(ctx.meta);
    const int outerLogIndex = toLogIndex1Based(outerIteration);
    auto* metrics = ctx.metrics;
    const MoistureCoupling moisture{ctx.constants.humidityCouplingActive(), ctx.constants.latentCouplingActive(),
                                    capacityDependsOnHumidity(ctx)};
    const bool hasRecovery = hrv::hasRecovery(ctx.thermal);
    const std::size_t minCouplingIters = forceMinTwoCouplingIters ? 2 : 1;

    detail::prepareTrialHeatSources(ctx.thermal.getGraph(), heatSources, moisture.latent);
    state.heatSpeed.startup = ctx.startedOff && outerIteration == 1;
    const FanRetryPolicy fanPolicy(ctx);
    detail::CouplingObserver observer(metrics, ctx.constants.pressureCalc);

    restartVapourStorage(ctx, initial);

    // Only a supply humidity update can reopen our own active cooling
    // constraint. Never override a controller bracket or a rejected state.
    const auto probeBoundary = ctx.changedBoundary;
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
        const char* rejection = nullptr;
        const bool directAttempt = coupledIter == 1 && !mode.name.empty() && !mode.coupled();
        if (directAttempt &&
            coupled_solver::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs, mode, &rejection)) {
            step = CoupledStepData{};
            if (metrics) metrics->lastCoupled = true;
            return;
        }
        if (ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc)
            ctx.ventilation.syncTransportState(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView());
        captureCouplingPrevState(snap, ctx.ventilation, ctx.thermal, ctx.constants, moisture.active);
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
                                                  mode, hvacTrial, heatSources, probeBoundary, rejection, directAttempt);

        auto trial = evaluateFanTrial(ctx, state, observer, fanPolicy, hvacSolved, logEnabled);
        if (!trial) continue;
        if (hvacSolved && !trial->unphysicalTemperature && !moisture.active && !moisture.latent) return;
        double rawHumidityChange = 0.0;

        updateTrialTemperature(ctx, state, *trial, hvacSolved, logEnabled);

        if (moisture.active) {
            const auto change = updateTrialHumidity(ctx, state, initial, loopMeta, logEnabled);
            if (!change) continue;
            rawHumidityChange = *change;
        }

        const auto latent = updateTrialLatent(ctx, heatSources, initial, moisture.latent);
        state.lastLatentAppliedW = latent.appliedAbsW;

        moisture.updateTransportReuse(ctx, state, hvacSolved, rawHumidityChange, latent.unchanged);
        auto delta = measureTrialChanges(ctx, state, *trial, rawHumidityChange,
                                          moisture.active, latent);

        const bool hrvSettled = recoveryBoundarySettled(ctx, state, hasRecovery, moisture.active, loopMeta);

        const bool pressureSettled = pressureSettledForHumidity(ctx, state, hvacSolved, hrvSettled);
        updateConvergencePredictors(ctx, state, delta, moisture, pressureSettled, rawHumidityChange, latent.defect);
        delta.firstPassExact |= exactReducedMoistTrial(ctx, state, mode, hvacSolved, moisture);

        const InnerCouplingEval eval = evaluateInnerCoupling(
            ctx.constants,
            moisture.active,
            moisture.latent,
            coupledIter,
            minCouplingIters,
            delta,
            ctx.ventilation.getLastPressureConverged());

        observer.trace(ctx.ventilation, snap, eval, outerLogIndex, coupledIter,
                       ctx.thermal.getGraph(), trial->dominant, trial->signedChange, state.passTemperatureAlpha);
        if (finishCouplingTrial(ctx, state, observer, eval, hrvSettled, moisture.active,
                                rawHumidityChange, minCouplingIters, logEnabled)) break;
        const bool exactRepeat = coupledIter < minCouplingIters && delta.firstPassExact &&
                                 hrvSettled && !ctx.refreshDuctLimit;
        state.scheduleNextTrial(mode, hvacSolved, exactRepeat);
    }
}

} // namespace simulation
