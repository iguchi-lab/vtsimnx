#include "simulation_inner_coupling.h"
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
#include <sstream>
#include <string>
#include <vector>

#include <boost/range/iterator_range.hpp>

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

// Compare adjacent calls within one timestep, including outer aircon restarts.
// The graph topology and branch laws are fixed within this timestep. Capture
// active endpoints before dead-end reduction, and committed outputs afterwards.
struct PressureObservation {
    CouplingProfile& profile;
    double pressureStart, thermalStart;
    std::string input, temperatureBand;
    bool sameSeed = true;
    std::vector<double> previousFlows;
    bool wasRefined = false;

    PressureObservation(CouplingProfile& p, const TimestepSolveMetrics& m, const Graph& g)
        : profile(p), pressureStart(m.pressureMs), thermalStart(m.thermalMs) {
        std::vector<double> temp, fixed, controls, seed;
        for (auto v : boost::make_iterator_range(boost::vertices(g))) {
            seed.push_back(g[v].current_p);
            if (!g[v].calc_p) fixed.push_back(g[v].current_p);
        }
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            const auto& b = g[e];
            controls.push_back(b.current_enabled ? 1.0 : 0.0);
            if (!b.current_enabled) continue;
            temp.push_back(g[boost::source(e,g)].current_t);
            temp.push_back(g[boost::target(e,g)].current_t);
            controls.insert(controls.end(), {b.current_vol, b.p_max, b.p1, b.q_max, b.q1,
                b.alpha, b.area, b.a, b.n, b.h_from, b.h_to, b.k_total, b.friction_factor,
                b.length, b.diameter, b.zeta_total});
        }
        if (p.seen) {
            sameSeed = seed == p.pressure;
            if (temp != p.temperature) input += "T";
            if (fixed != p.boundary) input += "P";
            if (controls != p.branch) input += "B";
            if (input.empty()) input = "same";
            if (temp.size() == p.temperature.size() && controls == p.branch) {
                double d = 0;
                for (size_t i = 0; i < temp.size(); ++i)
                    d = std::max(d, std::abs(temp[i] - p.temperature[i]));
                temperatureBand = d == 0 ? "equal" : d < 1e-6 ? "lt1e-6" :
                    d < 1e-4 ? "lt1e-4" : d < 1e-2 ? "lt1e-2" : "ge1e-2";
            }
        } else input = "first";
        p.temperature.swap(temp);
        p.boundary.swap(fixed);
        p.branch.swap(controls);
    }

    void finish(const TimestepSolveMetrics& m, const Graph& g, const std::string& cause,
                bool refine, size_t iteration) {
        const CouplingProfile::Totals cost{1, m.pressureMs-pressureStart, m.thermalMs-thermalStart};
        auto add = [&](const std::string& key) { profile.groups[key].add(cost); };
        add("cause/" + cause);
        add("inputs/" + input);
        add("inner/" + std::to_string(std::min<size_t>(iteration, 10)));
        if (refine) add("refined");
        if (!temperatureBand.empty()) add("deltaT/" + temperatureBand);
        std::vector<double> pressures, flows;
        for (auto v : boost::make_iterator_range(boost::vertices(g))) pressures.push_back(g[v].current_p);
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            flows.push_back(g[e].flow_rate);
            flows.push_back(g[e].advection_density_ratio);
        }
        if (profile.seen) {
            const bool sameP = pressures == profile.pressure;
            const bool sameFlow = flows == profile.transport;
            if (sameP) add("same_pressure");
            if (sameFlow) add("same_transport");
            if (sameP && sameFlow) add("same_outputs");
            if (input == "same" && sameSeed && !refine && sameP && sameFlow)
                add("repeat_candidate");
        }
        profile.pressure.swap(pressures);
        profile.transport.swap(flows);
        if (CouplingProfile::tracing()) previousFlows.swap(flows);
        wasRefined = refine;
        profile.seen = true;
    }
};

using detail::CouplingSnapshot;
using detail::InnerCouplingAction;
using detail::InnerCouplingEval;
using detail::SeparatedHeatSources;

// Only compare branch flows from consecutive solves in the same inner loop.
// The signed difference follows the stored edge direction. A flow change is
// an observation, not a stopping criterion.
void traceCoupling(PressureObservation& observation, const VentilationNetwork& vent,
                   const CouplingSnapshot& snap, const InnerCouplingEval& eval,
                   int outer, size_t inner, const std::string& cause,
                   const std::string& temperatureKey, double signedTemperature,
                   double alpha, bool refined) {
    auto& profile = observation.profile;
    simulation::CouplingProfile::Peak pressure, flow, atPressure, atTemperature;
    const auto& keys = vent.getPressureKeys();
    const auto values = vent.collectPressureValues();
    for (size_t i = 0; i < std::min({keys.size(), values.size(), snap.pressure.size()}); ++i)
        pressure.consider(keys[i], values[i] - snap.pressure[i]);

    const auto& g = vent.getGraph();
    const auto& prev = observation.previousFlows;
    const bool comparable = inner > 1 && prev.size() == 2 * boost::num_edges(g);
    if (comparable) {
        size_t i = 0;
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            const auto& a = g[boost::source(e, g)].key;
            const auto& b = g[boost::target(e, g)].key;
            const auto& edge = g[e];
            const double change = edge.flow_rate - prev[i];
            i += 2;
            flow.consider(edge.unique_id, change);
            if (a == pressure.key || b == pressure.key) atPressure.consider(edge.unique_id, change);
            if (a == temperatureKey || b == temperatureKey) atTemperature.consider(edge.unique_id, change);
        }
    }
    profile.record({outer, inner, cause, eval.blockers, refined, alpha,
                    pressure.key, pressure.delta, temperatureKey, signedTemperature,
                    comparable, flow.key, flow.delta, atPressure.key, atPressure.delta,
                    atTemperature.key, atTemperature.delta, eval.delta.pressureChange,
                    eval.delta.temperatureChange, eval.pressureTol, eval.temperatureTol});
}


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
using detail::updateLatentFromHumidityChange;
using detail::updateLatentFromPhaseChange;
using detail::CoupledDelta;

std::string invalidStateDetail(const Graph& graph, bool temperature) {
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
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
    if (mode == LatentCouplingMode::FromPhaseChange) {
        HumidityNetworkTerms terms;
        MoistureBalanceTerms bal;
        const auto shared = makeSharedNodeStateArgs(ctx.thermal);
        ctx.humidity.buildTerms(shared.nodeState, ctx.ventilation, terms);
        core::humidity::evaluateMoistureBalanceTerms(
            ctx.thermal.getGraph(), terms, xN, dt, bal);
        ctx.humidity.setLastMoistureBalance(bal);
        updateLatentFromPhaseChange(
            ctx.thermal.getGraph(), bal, latentRelaxation, heatSources.humidityLatent, rawOut);
    } else {
        updateLatentFromHumidityChange(
            ctx.thermal.getGraph(), xN, dt, latentRelaxation, heatSources.humidityLatent, rawOut);
    }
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

} // namespace

void runDecoupledHumidityStep(InnerCouplingContext& ctx,
                              const detail::TimestepInitialState& initial,
                              CoupledStepData& step,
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
            step.flowRates,
            ctx.logs,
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
        const size_t nV = static_cast<size_t>(boost::num_vertices(ctx.thermal.getGraph()));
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
    CouplingSnapshot snap;
    double lastLatentAppliedW = 0.0;
    core::humidity::HumiditySolveStats lastHumiditySolveStats{};
    std::size_t coupledIter = 0;
    const std::string meta(ctx.meta);
    const int outerLogIndex = toLogIndex1Based(outerIteration);
    auto* metrics = ctx.metrics;
    const bool latentActive = latentCouplingActive(ctx.constants);
    const bool hasRecovery = hrv::hasRecovery(ctx.thermal);
    const LatentCouplingMode latentMode = latentCouplingModeFromConstants(ctx.constants);
    const bool humidityDependentCapacity = ctx.constants.humidityCalc &&
        aircon::capacity::directCapacityEnabled() && [&] {
        const auto& g = ctx.thermal.getGraph();
        for (auto v : boost::make_iterator_range(boost::vertices(g)))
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
    }();
    const std::size_t minCouplingIters = forceMinTwoCouplingIters ? 2 : 1;
    const double dt = static_cast<double>(ctx.constants.timestep);

    const size_t nV = static_cast<size_t>(boost::num_vertices(ctx.thermal.getGraph()));
    detail::ensureHeatSourceVectors(heatSources, nV);
    // 履歴がないあいだは無限大（「前反復から減っていない」と判定しない）。
    double prevRawTemperatureChange = std::numeric_limits<double>::infinity();
    detail::CouplingChangePredictor changePredictor;
    detail::TemperatureOscillation oscillation;
    bool humidityPending = false;
    bool dampMoistureCycle = false;
    detail::LargeTemperatureOscillation largeOscillation;
    aircon::airflow::HeatingOutletDrift outletDrift;
    aircon::airflow::HeatSpeedTrial heatSpeed;
    heatSpeed.startup = ctx.startedOff && outerIteration == 1;
    const bool tryHeatSpeed = ctx.constants.pressureCalc && ctx.constants.temperatureCalc &&
        aircon::airflow::HeatSpeedTrial::shouldTry(
            aircon::airflow::HeatSpeedTrial::enabled(), ctx.holdFanSpeed);
    const bool coupledFan = tryHeatSpeed && aircon::airflow::HeatSpeedTrial::coupledFanEnabled();
    bool refinePressure = false;
    double passTemperatureAlpha = 1.0;
    const bool profile = metrics && ctx.constants.pressureCalc && CouplingProfile::enabled();
    std::string cause;
    if (profile) {
        if (!metrics->couplingProfile) metrics->couplingProfile.emplace();
        cause = metrics->couplingProfile->seen ? "outer_restart" : "first";
    }

    // Only a supply humidity update can reopen our own active cooling
    // constraint. Never override a controller bracket or a rejected state.
    const char* mode = (outerIteration == 0 || ctx.refreshDuctLimit)
        ? beta_coupling::selectedMode(ctx.ventilation, ctx.thermal, ctx.constants) : nullptr;
    const bool automatic = mode && std::string_view(mode) == "auto_hvac";
    const bool hvacMode = mode && (automatic || std::string_view(mode) == "newton_hvac");
    bool reuseDryState = false;
    bool pendingNewton = hvacMode && (!automatic || (metrics && metrics->autoNewton));
    bool waitingForAirflow = false;
    bool solveDuct = false;
    if (pendingNewton) {
        // Ducted units select flow from a provisional load. Preserve those
        // sequential trials before solving for a fixed fan setting.
        const auto& g = ctx.thermal.getGraph();
        for (auto v : boost::make_iterator_range(boost::vertices(g)))
            if (g[v].type == "aircon" && g[v].on && aircon::airflow::isDuctCentralModel(g[v]))
                waitingForAirflow = true;
        if (waitingForAirflow && aircon::airflow::ductNewtonEnabled()) {
            solveDuct = !ctx.fanSearch || !ctx.fanSearch->ownsSpeed();
            waitingForAirflow = false;
            if (!solveDuct) pendingNewton = false;
        }
    }

    if (!solveDuct) ctx.refreshDuctLimit = false;

    while (true) {
        ++coupledIter;
        ++totalIterations;
        if (metrics) ++metrics->coupledIterations;
        const bool humidityActive = humidityCouplingActive(ctx.constants);

        // 熱計算前に分離熱源を合成（潜熱は前反復値 = latent(k)）
        composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
        // Only the first outer pass can take the shortcut. A failed final state
        // check therefore always restarts with the ordinary coupled solver.
        const bool hvacTrial = pendingNewton && !waitingForAirflow;
        if (hvacTrial) pendingNewton = false;
        if (coupledIter == 1 && mode && !hvacMode &&
            beta_coupling::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs)) {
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

        std::optional<PressureObservation> observation;
        if (profile) observation.emplace(*metrics->couplingProfile, *metrics, ctx.ventilation.getGraph());
        const std::string loopMeta =
            appendLoopMeta(meta, outerLogIndex, static_cast<int>(coupledIter));
        // Unlike a dry shortcut this trial must pass through the fan search,
        // humidity/latent iteration and outer controls. Snapshot before solving.
        const bool hvacSolved = hvacTrial &&
            beta_coupling::tryPrediction(ctx.ventilation, ctx.thermal, ctx.constants, ctx.logs,
                                         automatic && metrics ? &metrics->autoRejection : nullptr, solveDuct,
                                         &ctx.refreshDuctLimit);
        if (automatic && hvacTrial && metrics) {
            metrics->autoAttempted = true;
            metrics->autoSolved = hvacSolved;
        }
        if (reuseDryState) {
            // Humidity still evolves. Refresh HRV return/supply humidity before
            // rebuilding the moisture terms; pressure and dry heat are unchanged.
            hrv::updateSupplyBoundaries(ctx.thermal,ctx.ventilation,false,ctx.logs,
                                        ctx.constants.logVerbosity,false,true);
        } else if (hvacSolved) {
            step = CoupledStepData{};
            step.flowRates = ctx.ventilation.collectFlowRateMap();
        } else {
            ScopedTimer timer(ctx.timings, "performCoupledCalculation", loopMeta);
            step = performCoupledStepCalculation(ctx.ventilation, ctx.thermal, ctx.constants,
                                                 ctx.logs, ctx.timings, loopMeta, metrics, refinePressure);
        }
        if (observation) observation->finish(*metrics, ctx.ventilation.getGraph(), cause, refinePressure, coupledIter);
        if (!ctx.constants.pressureCalc) {
            step.flowRates = ctx.ventilation.collectFlowRateMap();
        }

        // 冷暖房の必要負荷が増えたとき、古い小風量のまま設定温度拘束を
        // 収束させようとしない。候補は採用せず、増やした風量で解き直す。
        // 能力探索中は対象外。減速などの最終制御は内側収束後に行う。
        const bool unphysicalTemperature = ctx.constants.temperatureCalc &&
            anyUnphysicalCalcTemperature(ctx.thermal.getGraph());
        const bool airflowChanged = ctx.constants.temperatureCalc &&
            !(ctx.constants.moistEnthalpyEnabled && ctx.holdFanSpeed) &&
            aircon::airflow::increaseAirflowForCoupledSolve(
                ctx.ventilation, ctx.thermal.getGraph(), ctx.logs, logEnabled, ctx.fanSearch);
        std::size_t dominant = 0;
        double signedChange = 0.0;
        const double rawTemperatureChange = ctx.constants.temperatureCalc && !airflowChanged
            ? calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature,
                                                 &dominant, &signedChange)
            : 0.0;
        // Reopen the fan solve after pressure/thermal iteration. This threshold
        // only schedules a trial. All final convergence checks still apply.
        constexpr double kFanTrialChangeK = 0.1;
        heatSpeed.lateCorrection = coupledIter != heatSpeed.passes + 1;
        const bool retryFan = coupledFan && !reuseDryState && rawTemperatureChange < kFanTrialChangeK;
        if (retryFan && heatSpeed.lateCorrection) heatSpeed.root = {};
        const bool corrected = tryHeatSpeed && !unphysicalTemperature && !airflowChanged &&
            (!heatSpeed.lateCorrection || retryFan) &&
            coupledIter + 3 < detail::effectiveMaxCouplingIterations(ctx.constants) &&
            heatSpeed.correct(ctx.ventilation, ctx.thermal.getGraph(), ctx.fanSearch);
        bool heatingTrialRejected = false;
        if (!airflowChanged && !corrected && ctx.constants.pressureCalc &&
            ctx.fanSearch && ctx.fanSearch->ownsSpeed()) {
            const bool drifting = !unphysicalTemperature && !hvacSolved && !reuseDryState &&
                !ctx.holdFanSpeed && outletDrift.update(coupledIter, dominant, signedChange,
                                                       couplingTemperatureTol(ctx.constants));
            if (unphysicalTemperature || drifting) {
                heatingTrialRejected = aircon::airflow::retryHeatingFan(
                    ctx.ventilation, ctx.thermal.getGraph(), detail::kCouplingTemperatureAbsMax,
                    *ctx.fanSearch, ctx.logs, drifting ? &ctx.thermal.getGraph()[dominant].key : nullptr);
            }
        }
        if (airflowChanged || corrected || heatingTrialRejected) {
            reuseDryState = false;
            if (metrics && metrics->airconProfile) {
                if (corrected) ++metrics->airconProfile->heatSpeedTrials;
                else if (airflowChanged) ++metrics->airconProfile->boosts;
                else ++metrics->airconProfile->heatingRetries;
            }
            if (profile) cause = (airflowChanged || corrected) ? "airflow" : "heating_retry";
            detail::restoreTemperaturesByVertex(
                ctx.thermal.getGraph(), ctx.ventilation, snap.temperature);
            detail::invalidateAirconRequiredHeat(ctx.thermal.getGraph());
            prevRawTemperatureChange = std::numeric_limits<double>::infinity();
            changePredictor.reset();
            oscillation = {};
            humidityPending = false;
            dampMoistureCycle = false;
            largeOscillation = {};
            outletDrift = {};
            if (coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants)) {
                throw Error(ErrorCode::CouplingMaxIterations,
                            "Maximum iteration count reached while updating aircon airflow");
            }
            continue;
        }

        waitingForAirflow = false;
        if (outerIteration == 0 && coupledIter == 1 && !unphysicalTemperature &&
            ctx.tryEarlyStop && ctx.tryEarlyStop()) return;
        if (hvacSolved && !unphysicalTemperature && !humidityActive && !latentActive) return;
        double rawHumidityChange = 0.0;

        if (ctx.constants.temperatureCalc) {
            if (unphysicalTemperature) {
                const auto detail = invalidStateDetail(ctx.thermal.getGraph(), true);
                auto unit = aircon::airflow::oppositeModeOutletAircon(
                    ctx.thermal, ctx.ventilation,
                    detail::kCouplingTemperatureAbsMin, detail::kCouplingTemperatureAbsMax);
                if (!unit.empty()) throw OppositeModeOutletTemperatureError(detail, std::move(unit));
                throw ThermalDomainError(detail);
            } else if (!hvacSolved && !reuseDryState && needsInnerCoupledIteration(ctx.constants)) {
                // 20K 混合は Picard 再反復があるときだけ。温度だけの 1 回解に
                // 掛けると空調 ON 直後のコイル ΔT が切れ、次ステップで除熱になる。
                const double tol = couplingTemperatureTol(ctx.constants);
                double temperatureAlpha = couplingTemperatureRelaxation(
                    ctx.constants.temperatureRelaxation,
                    coupledIter,
                    rawTemperatureChange,
                    prevRawTemperatureChange,
                    tol);
                // 大きい側だけが既に緩和される往復も、実際の更新幅で検出する。
                // 収束判定には従来どおり緩和前の変化量も使う。
                const double observedChange = rawTemperatureChange > 10.0 * tol
                    ? temperatureAlpha * signedChange : signedChange;
                // Counterflow can reverse near equal room temperatures while the
                // moisture balance still oscillates. Keep the original acceptance tests.
                const bool alternating = oscillation.update(dominant, observedChange, tol, humidityPending);
                if (ctx.constants.pressureCalc && oscillation.persistentCycle()) {
                    refinePressure = true;
                }
                const bool slowReversal = ctx.fanSearch && ctx.constants.pressureCalc &&
                    largeOscillation.update(dominant, signedChange, tol);
                if (alternating || oscillation.persistentCycle() || slowReversal) {
                    temperatureAlpha = std::min(temperatureAlpha, detail::kCouplingTemperatureStallRelaxation);
                }
                // A near two-cycle can survive the first damping stage: with
                // gain near -1 at alpha=0.5, halving alpha gives gain near 0.
                // Require repeated same-node reversals and unresolved moisture.
                // Acceptance still tests the unrelaxed temperature and humidity.
                if (humidityPending && oscillation.persistentCycle() &&
                    coupledIter > detail::effectiveMaxCouplingIterations(ctx.constants) / 2) {
                    // Keep the step while the dominant node switches between
                    // the room and the recovery outlet. Reset on a fan change.
                    dampMoistureCycle = true;
                }
                if (dampMoistureCycle) {
                    temperatureAlpha = std::min(temperatureAlpha,
                        0.5 * detail::kCouplingTemperatureStallRelaxation);
                }
                passTemperatureAlpha = temperatureAlpha;
                relaxTemperatureByVertex(ctx.thermal.getGraph(), ctx.ventilation, snap.temperature,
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
                prevRawTemperatureChange = rawTemperatureChange;
            } else {
                prevRawTemperatureChange = rawTemperatureChange;
            }
        }

        if (humidityActive) {
            const auto sharedNodeState = makeSharedNodeStateArgs(ctx.thermal);
            restoreWPrevToGraph(sharedNodeState.nodeGraph, initial.moistureW);
            const auto t0 = std::chrono::steady_clock::now();
            lastHumiditySolveStats = core::humidity::updateHumidityIfEnabled(
                ctx.constants,
                ctx.ventilation,
                sharedNodeState.nodeGraph,
                sharedNodeState.nodeState,
                ctx.humidity,
                step.flowRates, ctx.logs, ctx.timings,
                loopMeta,
                &initial.humidityX,
                metrics);
            if (metrics) {
                ctx.metrics->humidityMs +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
            }
            logHumiditySolverNotConverged(ctx.logs, logEnabled, lastHumiditySolveStats);
            if (!lastHumiditySolveStats.converged) {
                if (!refinePressure && ctx.constants.pressureCalc &&
                    coupledIter < detail::effectiveMaxCouplingIterations(ctx.constants) &&
                    stalledPassiveAircon(ctx.thermal.getGraph(), ctx.humidity.termsBuffer())) {
                    refinePressure = true;
                    reuseDryState = false;
                    continue;
                }
                throw Error(
                    ErrorCode::HumidityNotConverged,
                    "Humidity solver did not converge during inner coupling");
            }
            rawHumidityChange = calculateHumidityChangeByVertex(ctx.thermal.getGraph(), snap.humidity);
            if (anyUnphysicalCalcHumidity(ctx.thermal.getGraph())) {
                throw Error(ErrorCode::HumidityNotConverged,
                            "Unphysical humidity candidate rejected; " +
                            invalidStateDetail(ctx.thermal.getGraph(), false));
            } else {
                relaxHumidityByVertex(ctx.thermal.getGraph(), ctx.ventilation, snap.humidity,
                                      ctx.constants.humidityRelaxation);
            }
        }

        // 湿気更新＋緩和の直後に latent を更新。湿度未更新の内側パスでは持ち越し値を維持。
        const std::vector<double> latentPrev = heatSources.humidityLatent;
        std::vector<double> latentRaw;
        if (!latentActive) {
            std::fill(heatSources.humidityLatent.begin(), heatSources.humidityLatent.end(), 0.0);
            composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
            lastLatentAppliedW = 0.0;
        } else if (humidityActive) {
            lastLatentAppliedW = applyLatentHeatSources(
                latentMode,
                ctx,
                heatSources,
                initial.humidityX,
                dt,
                ctx.constants.latentRelaxation, &latentRaw);
        } else {
            composeHeatSourcesIntoGraph(ctx.thermal.getGraph(), heatSources);
            lastLatentAppliedW = sumAbs(heatSources.humidityLatent);
        }

        // Valid only within this fixed-control inner loop. Newton excludes
        // moist enthalpy. Even a tiny change to latent forcing requires a solve.
        reuseDryState = !ctx.constants.ventilationMoistDensity && (hvacSolved || reuseDryState) && humidityActive &&
            !ctx.constants.moistEnthalpyEnabled && latentPrev == heatSources.humidityLatent;
        if (humidityDependentCapacity && rawHumidityChange > 1e-10) reuseDryState = false;
        // An active duct limit depends on return humidity in both modes.
        if (ctx.refreshDuctLimit && (rawHumidityChange > 1e-10 || !reuseDryState)) {
            reuseDryState = false;
            pendingNewton = true;
        }
        CoupledDelta delta{};
        if (ctx.constants.pressureCalc) {
            delta.pressureChange =
                calculateMaxAbsDiff(snap.pressure, ctx.ventilation.collectPressureValues());
        }
        if (ctx.constants.temperatureCalc) {
            delta.temperatureChange =
                std::max(rawTemperatureChange,
                         calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature));
            if (observation && CouplingProfile::tracing() && delta.temperatureChange > rawTemperatureChange)
                calculateTemperatureChangeByVertex(ctx.thermal.getGraph(), snap.temperature, &dominant, &signedChange);
        }
        if (humidityActive) {
            delta.humidityChange =
                std::max(rawHumidityChange,
                         calculateHumidityChangeByVertex(ctx.thermal.getGraph(), snap.humidity));
            if (ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc) {
                // HRV and supply nodes may have prescribed x, not calc_x.
                const auto& g = ctx.thermal.getGraph();
                for (auto v : boost::make_iterator_range(boost::vertices(g)))
                    delta.humidityChange = std::max(delta.humidityChange,
                        std::abs(g[v].current_x - snap.humidity[v]));
            }
        }
        humidityPending = ctx.constants.moistEnthalpyEnabled && humidityActive &&
            delta.humidityChange >= detail::couplingHumidityTol(ctx.constants);
        if (latentActive) {
            delta.latentHeatChange = std::max(maxAbsLatentHeatChange(latentPrev, heatSources.humidityLatent),
                                              maxAbsLatentHeatChange(latentPrev, latentRaw));
            delta.latentHeatScale =
                std::max({maxAbsVector(latentPrev), maxAbsVector(heatSources.humidityLatent), maxAbsVector(latentRaw)});
        }

        // HRV is an internal boundary, including in a temperature- or
        // humidity-only solve. Do not accept a state with lagged recovery.
        const auto hrvError = hasRecovery
            ? hrv::boundaryError(ctx.thermal,ctx.ventilation,ctx.constants.moistEnthalpyEnabled)
            : hrv::BoundaryError{};
        // A recovery outlet can still oscillate below the general room
        // tolerance. Retain its reversal history until its own check passes.
        if (ctx.constants.moistEnthalpyEnabled && hasRecovery && humidityActive &&
            hrvError.humidity >= hrvHumidityTolerance(ctx.constants)) {
            humidityPending = true;
        }
        const bool pressureBoundarySettled = !hasRecovery || !ctx.constants.pressureCalc ||
            ctx.constants.temperatureCalc || !ctx.constants.humidityCalc ||
            calculateTemperatureChangeByVertex(ctx.thermal.getGraph(),snap.temperature) <
                detail::couplingTemperatureTol(ctx.constants);
        const bool checkHrvTemperature = ctx.constants.temperatureCalc ||
            (ctx.constants.pressureCalc && ctx.constants.humidityCalc);
        const bool hrvSettled = pressureBoundarySettled &&
            (!checkHrvTemperature ||
             hrvError.temperature < detail::couplingTemperatureTol(ctx.constants)) &&
            (!humidityActive || hrvError.humidity < hrvHumidityTolerance(ctx.constants));
        if (!hrvSettled && coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants))
            throw Error(ErrorCode::CouplingMaxIterations,
                        hrvFailure(ctx, loopMeta, checkHrvTemperature, humidityActive,
                                   pressureBoundarySettled));

        // 熱→湿気の順に1回解いた結果が確定しているか（仕様書 第6章 §4）。
        // - 圧力を解かない（圧力は温度に依存するため）
        // - 温度・湿度とも緩和なし（1回目の解がそのまま採用されている）
        // - 熱計算に効く潜熱が変わらない（latentOk と同じ許容）
        // - 湿り空気比熱を使う場合は湿度も変わらない
        if (coupledIter == 1 && humidityActive && ctx.constants.temperatureCalc &&
            !ctx.constants.pressureCalc && passTemperatureAlpha >= 1.0 &&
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
            changePredictor.update(delta, passTemperatureAlpha);
        }

        const InnerCouplingEval eval = evaluateInnerCoupling(
            ctx.constants,
            humidityActive,
            latentActive,
            coupledIter,
            minCouplingIters,
            delta,
            ctx.ventilation.getLastPressureConverged());

        if (observation && CouplingProfile::tracing()) {
            const std::string key = signedChange == 0 ? std::string{} : ctx.thermal.getGraph()[dominant].key;
            traceCoupling(*observation, ctx.ventilation, snap, eval, outerLogIndex, coupledIter,
                          cause, key, signedChange, passTemperatureAlpha, observation->wasRefined);
        }
        if (eval.action == InnerCouplingAction::ThrowPressureNonConvergence) {
            logPressureFallbackStop(ctx.logs, logEnabled);
            throw Error(ErrorCode::PressureNotConverged,
                        "Disabled final normal solve: stopping after fallback non-convergence");
        }
        if (eval.action == InnerCouplingAction::BreakNoNeed && !hrvSettled) continue;
        if (eval.action == InnerCouplingAction::BreakNoNeed) {
            logInnerCouplingNotNeeded(ctx.logs, logEnabled);
            break;
        }

        logInnerCouplingDelta(ctx.logs, logEnabled, delta, lastLatentAppliedW, lastHumiditySolveStats);

        if (eval.action == InnerCouplingAction::BreakConverged) {
            if (!hrvSettled) continue;
            if (ctx.constants.ventilationMoistDensity && ctx.constants.pressureCalc && humidityActive) {
                // The humidity update changes buoyancy and dry-air density.
                // Recheck pressure at the final state, including after Newton.
                ctx.ventilation.syncTransportState(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView());
                ventilation::flow_curve::applySimulationTuning(ctx.constants);
                const auto& g = ctx.ventilation.getGraph();
                VertexPressures pressures(boost::num_vertices(g));
                for (auto v : boost::make_iterator_range(boost::vertices(g))) pressures[v] = g[v].current_p;
                PressureFlowEval check(ctx.ventilation, ctx.logs);
                const auto accepted = check.evaluatePressureSolution(
                    pressures, ctx.constants.ventilationTolerance, false,
                    effectiveVentilationBalanceRelativeTolerance(ctx.constants));
                if (!accepted.accepted) {
                    if (coupledIter >= detail::effectiveMaxCouplingIterations(ctx.constants))
                        throw Error(ErrorCode::CouplingMaxIterations, "Moist density pressure residual did not converge");
                    refinePressure = true;
                    continue;
                }
            }
            // A room-level humidity tolerance can still leave a large
            // capacity error at the inlet. Refresh before testing the coil.
            if (ctx.refreshDuctLimit && pendingNewton && humidityActive &&
                rawHumidityChange > 1e-10 && coupledIter < detail::effectiveMaxCouplingIterations(ctx.constants))
                continue;
            logInnerCouplingConverged(ctx.logs, logEnabled, coupledIter);
            break;
        }
        if (eval.action == InnerCouplingAction::ThrowMaxIteration) {
            logInnerCouplingMaxIteration(ctx.logs, logEnabled, coupledIter, eval,
                                         lastLatentAppliedW, lastHumiditySolveStats);
            throw Error(ErrorCode::CouplingMaxIterations,
                        "Maximum iteration count reached: stopping after maximum iteration count");
        }
        // Local to this inner loop: retain precision until convergence, then
        // reset for the next timestep / air-conditioner control iteration.
        if (profile) {
            cause = coupledIter < minCouplingIters ? "minimum" : "";
            if (eval.blockers & 1u) cause += "P";
            if (eval.blockers & 2u) cause += "T";
            if (eval.blockers & 4u) cause += "X";
            if (eval.blockers & 8u) cause += "Q";
        }
        refinePressure = refinePressure || eval.refinePressure;
    }
}

} // namespace simulation
