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
using detail::anyUnphysicalCalcHumidity;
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
    if (retry == FanRetry::None) return trial;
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
    state.resetForAirflowRetry();
    if (state.coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants)) {
        throw Error(ErrorCode::CouplingMaxIterations,
                    "Maximum iteration count reached while updating aircon airflow");
    }
    return std::nullopt;
}

void validateTrialTemperature(InnerCouplingContext& ctx, const TemperatureChange& trial) {
    if (!ctx.constants.temperatureCalc) return;
    if (trial.unphysicalTemperature) {
        const auto detail = invalidStateDetail(ctx.thermal.getGraph(), true);
        auto unit = aircon::airflow::oppositeModeOutletAircon(
            ctx.thermal, ctx.ventilation,
            detail::kCouplingTemperatureAbsMin, detail::kCouplingTemperatureAbsMax);
        if (!unit.empty()) throw OppositeModeOutletTemperatureError(detail, std::move(unit));
        throw ThermalDomainError(detail);
    }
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
        relaxHumidityByVertex(ctx.thermal.getGraph(), ctx.ventilation, snap.humidity, ctx.constants.humidityRelaxation);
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
void solveTransport(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                          coupled_solver::TrialMode mode, const SeparatedHeatSources& heatSources,
                          bool& controlOnly) {
    auto* trial = mode.automatic() ? ctx.automatic : nullptr;
    const char* rejection = nullptr;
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
    if (!solved)
        throw Error(ErrorCode::CouplingMaxIterations,
                    std::string("Coupled trial rejected: ") + (rejection ? rejection : "unknown"));
}

bool solveCoupledTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                       detail::CouplingObserver& observer, CoupledStepData& step,
                       const std::string& loopMeta, coupled_solver::TrialMode mode,
                       const SeparatedHeatSources& heatSources) {
    auto* metrics = ctx.metrics;
    const bool fresh = state.needsTransportSolve();
    if (!fresh) {
        // Humidity still evolves. Refresh HRV return/supply humidity before
        // rebuilding the moisture terms; pressure and dry heat are unchanged.
        hrv::updateSupplyBoundaries(ctx.thermal,ctx.ventilation,false,ctx.logs,
                                    ctx.constants.logVerbosity,false,true);
    } else if (mode.coupled()) {
        bool controlOnly = false;
        solveTransport(ctx, state, mode, heatSources, controlOnly);
        step = CoupledStepData{};
        step.controlOnly = controlOnly;
    } else {
        if (needsInnerCoupledIteration(ctx.constants))
            throw Error(ErrorCode::CouplingUnavailable, "No coupled solve for this configuration");
        ScopedTimer timer(ctx.timings, "performCoupledCalculation", loopMeta);
        step = performCoupledStepCalculation(ctx.ventilation, ctx.thermal, ctx.constants,
                                             ctx.logs, ctx.timings, loopMeta, metrics, state.refinePressure);
    }
    if (metrics && fresh) metrics->lastCoupled = mode.coupled();
    observer.finish(ctx.ventilation.getGraph(), state.refinePressure, state.coupledIter);
    return fresh && mode.coupled();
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
    delta.temperatureChange = trial.maxChange;
    if (humidityActive) {
        // Density also responds to prescribed HRV and supply humidities.
        delta.humidityChange = std::max(rawHumidityChange, calculateHumidityChangeByVertex(
            ctx.thermal.getGraph(), snap.humidity,
            ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc));
    }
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
                state.refinePressure = true;
                return false;
            }
        }
        // A room-level humidity tolerance can still leave a large
        // capacity error at the inlet. Refresh before testing the coil.
        if (ctx.refreshDuctLimit && humidityActive &&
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

// A prescribed inflow is data, not a reason to change numerical methods.
// Identify the source and its downstream balance before assembling TX.
void validatePrescribedHumidity(InnerCouplingContext& ctx) {
    const auto& graph = ctx.thermal.getGraph();
    for (auto v : graph.vertices()) {
        const auto& node = graph[v];
        if (!detail::couplingHumidityUnphysical(node.current_x)) continue;
        std::string detailText = "invalid humidity at " + node.key +
            ", x_kg_kg=" + std::to_string(node.current_x);
        const auto& vg = ctx.ventilation.getGraph();
        for (auto e : vg.edges()) {
            const auto& edge = vg[e];
            if (!edge.current_enabled || edge.current_vol == 0.) continue;
            const auto from = edge.current_vol > 0. ? vg.source(e) : vg.target(e);
            const auto to = edge.current_vol > 0. ? vg.target(e) : vg.source(e);
            if (vg[from].key != node.key) continue;
            detailText += ", receiving node=" + vg[to].key;
            if (ctx.constants.moistEnthalpyEnabled)
                throw ThermalDomainError(detailText + ", inlet T_C=" + std::to_string(node.current_t));
            break;
        }
        throw Error(ErrorCode::HumidityNotConverged,detailText);
    }
}

// Reopen the selected solver on a changed boundary; the controller retains
// ownership of capacity and fan commands.
coupled_solver::TrialMode selectInnerTrialMode(InnerCouplingContext& ctx) {
    const auto boundary = ctx.changedBoundary;
    ctx.changedBoundary = {};
    // A forced HVAC mode must not turn pressure-only runs into PT.
    if (!needsInnerCoupledIteration(ctx.constants)) return coupled_solver::TrialMode{};
    const coupled_solver::TrialMode mode(coupled_solver::selectedMode(ctx.ventilation, ctx.thermal, ctx.constants));
    if (mode.coupled() && !ctx.constants.pressureCalc) validatePrescribedHumidity(ctx);
    if (mode.moist() && !boundary.empty() && ctx.constants.logVerbosity > 0)
        ctx.logs << "[beta-coupling] retry moist " << boundary << '\n';
    return mode;
}

const VertexProperties* activeDuctFan(const ThermalNetwork& thermal) {
    const auto& graph = thermal.getGraph();
    const VertexProperties* active=nullptr;
    for (auto v : thermal.nodeGroups().aircons) {
        if (!graph[v].on) continue;
        // Joint fan Newton has exactly one controlled outlet. Other
        // active coils use the same prescribed-command solve.
        if (active || !graph[v].calc_p || !aircon::airflow::ductTemperatureControl(graph[v])) return nullptr;
        active=&graph[v];
    }
    return active;
}

void initializeNewtonTrial(InnerCouplingContext& ctx, detail::InnerCouplingState& state,
                           coupled_solver::TrialMode mode) {
    // The outer search owns prescribed fan commands.
    const bool speedOwned = ctx.holdFanSpeed || (ctx.fanSearch && ctx.fanSearch->ownsSpeed());
    const auto* duct = activeDuctFan(ctx.thermal);
    state.solveDuct = mode.coupled() && !speedOwned && aircon::DuctOptions{}.useNewton &&
        (!mode.moist() || ctx.constants.moistEnthalpyEnabled) && duct;
    // Refresh follows the actual active control state, not a prior trial.
    ctx.refreshDuctLimit = state.solveDuct &&
        duct->aircon_control_state==AirconControlState::CapacityLimited;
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
        }
    }
};

// A direct reduced PTX trial has already checked P/T with the water
// solution factored for that exact candidate. If the ordinary water step
// reused that solution unchanged, another nonlinear trial would only
// reproduce it. Keep the usual final-state and minimum-iteration checks.
bool exactReducedMoistTrial(const InnerCouplingContext& ctx, const detail::InnerCouplingState& state,
                            bool accepted, const MoistureCoupling& moisture) {
    const auto& h = state.lastHumiditySolveStats;
    return accepted && !ctx.humidity.humiditySolverContext().coupledTrialX.empty() &&
           moisture.active && !moisture.latent && !state.refinePressure &&
           h.updated && h.converged &&
           ((h.solutionReuse == 1 && h.factorizes == 0 && h.rhsOnlySolves == 0) ||
            matchesCoupledTrialHumidity(ctx)) &&
           ctx.constants.humidityRelaxation == 1.;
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
        pressureSettled &&
        ctx.constants.humidityRelaxation >= 1.0 &&
        (!moisture.capacityDepends || rawHumidityChange <= kHumidityReuseTolerance) &&
        (!ctx.constants.moistEnthalpyEnabled ||
         delta.humidityChange < detail::couplingHumidityTol(ctx.constants))) {
        delta.firstPassExact = !moisture.latent || delta.latentSettled(ctx.constants, latentDefect);
    }

    if (!ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc && ctx.constants.temperatureCalc &&
        (!moisture.active || ctx.constants.humidityRelaxation >= 1.0)) {
        state.history.changePredictor.update(delta, 1.0);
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
    const auto mode = selectInnerTrialMode(ctx);
    initializeNewtonTrial(ctx, state, mode);

    while (true) {
        ++coupledIter;
        ++totalIterations;
        if (metrics) ++metrics->coupledIterations;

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
                                                  mode, heatSources);

        auto trial = evaluateFanTrial(ctx, state, observer, fanPolicy, hvacSolved, logEnabled);
        if (!trial) continue;
        if (hvacSolved && !trial->unphysicalTemperature && !moisture.active && !moisture.latent) return;
        double rawHumidityChange = 0.0;

        validateTrialTemperature(ctx, *trial);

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
        delta.firstPassExact |= exactReducedMoistTrial(ctx, state, hvacSolved, moisture);

        const InnerCouplingEval eval = evaluateInnerCoupling(
            ctx.constants,
            moisture.active,
            moisture.latent,
            coupledIter,
            minCouplingIters,
            delta,
            ctx.ventilation.getLastPressureConverged());

        observer.trace(ctx.ventilation, snap, eval, outerLogIndex, coupledIter,
                       ctx.thermal.getGraph(), trial->dominant, trial->signedChange, 1.0);
        if (finishCouplingTrial(ctx, state, observer, eval, hrvSettled, moisture.active,
                                rawHumidityChange, minCouplingIters, logEnabled)) break;
        const bool exactRepeat = coupledIter < minCouplingIters && delta.firstPassExact &&
                                 hrvSettled && !ctx.refreshDuctLimit;
        state.reuseExactTrial(hvacSolved, exactRepeat);
    }
}

} // namespace simulation

