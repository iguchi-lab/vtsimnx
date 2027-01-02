#include "aircon/aircon_airflow.h"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "parser/sim_constants_parser.h"
#include "simulation_aircon_iteration.h"
#include "simulation_coupling_control.h"
#include "simulation_error.h"
#include "simulation_inner_coupling.h"
#include "simulation_inner_state.h"
#include "simulation_context.h"
#include "simulation_metrics.h"
#include "simulation_runner_helpers.h"
#include "types/aircon_control_state.h"
#include "types/common_types.h"

namespace {

using simulation::AirconIterationAction;
using simulation::decideAirconIterationAction;
using simulation::detail::CoupledDelta;
using simulation::detail::InnerCouplingAction;
using simulation::detail::InnerCouplingEval;
using simulation::detail::effectiveMaxAirconControlIterations;
using simulation::detail::effectiveMaxCouplingIterations;
using simulation::detail::ensureOuterAirconLoopConverged;
using simulation::detail::evaluateInnerCoupling;

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

void testAutomaticTrial() {
    using Trial = simulation::AutomaticTrial;
    Trial trial;
    expectTrue(!trial.enabled() && !trial.attempted(), "unselected timestep");
    trial.state = Trial::State::Ready;
    const auto initial = trial;
    trial.record(true, "discarded_fan_trial");
    trial.record(false, "late_boundary");
    expectTrue(!trial.rejection && std::string(trial.outcome()) == "accepted",
               "fixed-fan success discards the failed fan reason");
    expectTrue(trial.enabled() && trial.accepted(), "boundary retry preserves first outcome");
    trial.retryStep();
    expectTrue(trial.enabled() && !trial.attempted() && !trial.accepted() && !trial.rejection,
               "discarded timestep starts a new coupled attempt");
    trial = initial;
    trial.record(false, "rac_capacity");
    trial.record(true);
    expectTrue(std::string(trial.outcome()) == "rac_capacity", "retain the first failed selection");
    expectTrue(trial.enabled() && trial.attempted() && !trial.accepted(), "changed boundary remains eligible");
    trial.retryStep();
    expectTrue(trial.enabled() && !trial.attempted() && !trial.rejection,
               "previous failure cannot disable a coupled retry");
    trial.record(true);
    expectTrue(trial.accepted(), "successful retry is recorded");
}

void testAirflowRetryState() {
    simulation::detail::InnerCouplingState state;
    state.coupledIter = 7;
    state.heatSpeed.passes = 3;
    state.refinePressure = true;
    state.snap.temperature = {19.5};
    auto& h = state.history;
    h.reuseTransportState = true;
    h.previousReverseLoad = true;
    state.resetForAirflowRetry();
    expectTrue(!h.previousReverseLoad && !h.reuseTransportState, "airflow change discards history");
    expectTrue(state.coupledIter == 7 && state.heatSpeed.passes == 3 &&
               state.refinePressure &&
               state.snap.temperature.at(0) == 19.5,
               "airflow retry preserves budget, snapshot, search and refinement");
    expectTrue(state.needsTransportSolve(), "new airflow requires fresh transport");
    state.reuseExactTrial(true, true);
    expectTrue(!h.reuseTransportState, "refinement prevents reuse of an exact trial");
    h.reuseTransportState = true;
    expectTrue(state.needsTransportSolve(), "pressure refinement overrides reuse");
    state.refinePressure = false;
    expectTrue(!state.needsTransportSolve(), "unchanged transport can be reused");
    state.resetForAirflowRetry();
    expectTrue(state.needsTransportSolve() && state.coupledIter == 7,
               "new fan boundary invalidates transport without resetting the iteration budget");
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    const double diff = std::abs(actual - expected);
    if (diff > tol) {
        fail(msg + " actual=" + std::to_string(actual) + " expected=" + std::to_string(expected));
    }
}

void expectEqAction(InnerCouplingAction actual, InnerCouplingAction expected, const std::string& msg) {
    if (actual != expected) {
        fail(msg + " (action mismatch)");
    }
}

void expectEqAircon(AirconIterationAction actual, AirconIterationAction expected, const std::string& msg) {
    if (actual != expected) {
        fail(msg + " (aircon action mismatch)");
    }
}

SimulationConstants baseConstants() {
    SimulationConstants c{};
    c.maxInnerIterations = 5;
    c.maxCouplingIterations = 5;
    c.maxAirconControlIterations = 3;
    c.pressureCalc = true;
    c.temperatureCalc = true;
    c.humidityCalc = false;
    c.moistureCouplingEnabled = true;
    c.convergenceTolerance = 1e-3;
    c.couplingPressureTolerance = 1e-3;
    c.couplingTemperatureTolerance = 1e-3;
    c.couplingHumidityTolerance = 1e-3;
    return c;
}

CoupledDelta largeDelta() {
    CoupledDelta d{};
    d.pressureChange = 1.0;
    d.temperatureChange = 1.0;
    d.humidityChange = 1.0;
    return d;
}

CoupledDelta tinyDelta() {
    CoupledDelta d{};
    d.pressureChange = 1e-9;
    d.temperatureChange = 1e-9;
    d.humidityChange = 1e-9;
    return d;
}

void testAirconProfile() {
    simulation::TimestepSolveMetrics m;
    expectTrue(!m.toJson().contains("aircon_profile"), "aircon profile absent by default");
    simulation::AirconProfile run, step;
    step.begin();
    step.boosts = 1;
    step.heatSpeedTrials = 2;
    step.record({1, "flow", 12, 1, 0, 0, 0., 0., 0., -1., -1., 0., nlohmann::json::array()});
    step.begin();
    expectTrue(!step.boosts && step.stageMs[2] < 0 && step.units.empty(), "clear only per-pass data");
    run.merge(step, 41);
    const auto j = run.json();
    const auto& row = j.at("rows").at(0);
    const bool detailed = simulation::AirconProfile::level() == 2;
    expectTrue(row.size() == j.at("columns").size() && row.size() == (detailed ? 15 : 14),
               "profile row matches schema");
    nlohmann::json event = nlohmann::json::object();
    step.pass.stampDiscarded(event);
    expectTrue(event.contains("discarded_attempt_ms") == detailed, "retry timing is opt-in");
    if (detailed) {
        expectTrue(j.at("columns").at(13) == "pass_ms" && row.at(13).get<double>() >= 0.,
                   "pass timing before timestep");
    }
    expectTrue(j.at("heat_speed_trials") == 2, "merge inner corrections across passes");
    expectTrue(j.at("rows").at(0).back() == 41 && j.at("rows").at(0).at(2) == 12,
               "keep simultaneous reasons and timestep");
}

void testCouplingTrace() {
    simulation::CouplingProfile::Peak peak;
    peak.consider("first", -2);
    peak.consider("tie", 2);
    expectTrue(peak.key == "first" && peak.delta == -2, "trace keeps first signed maximum");
    simulation::CouplingProfile step, run;
    expectTrue(!run.json().contains("trace"), "no trace by default");
    step.record({1, 2});
    run.merge(step, 17);
    const auto out = run.json();
    expectTrue(out.at("trace").at("rows").at(0).at(2) == 17, "trace carries timestep");
}

void testInnerCouplingBreakNoNeed() {
    auto c = baseConstants();
    c.pressureCalc = true;
    c.temperatureCalc = false;
    c.humidityCalc = false;
    const auto eval = evaluateInnerCoupling(c, false, false, 1, 2, largeDelta(), true);
    expectEqAction(eval.action, InnerCouplingAction::BreakNoNeed, "inner: no-need exits after first iter");
}

void testInnerCouplingConvergedOnSecond() {
    auto c = baseConstants();
    const auto eval = evaluateInnerCoupling(c, false, false, 2, 2, tinyDelta(), true);
    expectEqAction(eval.action, InnerCouplingAction::BreakConverged, "inner: converge on second iter");
}

void testInnerCouplingContinueOnFirst() {
    auto c = baseConstants();
    // min=2 のとき1回目は Continue
    const auto eval = evaluateInnerCoupling(c, false, false, 1, 2, largeDelta(), true);
    expectEqAction(eval.action, InnerCouplingAction::Continue, "inner: first coupled iter continues");
}

void testInnerCouplingAllowFirstWhenMinOne() {
    auto c = baseConstants();
    const auto eval = evaluateInnerCoupling(c, false, false, 1, 1, tinyDelta(), true);
    expectEqAction(eval.action, InnerCouplingAction::BreakConverged, "inner: min=1 allows first-iter converge");
}

void testInnerCouplingFirstPassExact() {
    auto c = baseConstants();
    c.pressureCalc = false;
    c.temperatureCalc = true;
    c.humidityCalc = true;
    c.moistureCouplingEnabled = true;
    auto d = largeDelta();
    d.firstPassExact = true;
    auto eval = evaluateInnerCoupling(c, true, false, 1, 1, d, true);
    expectEqAction(eval.action, InnerCouplingAction::BreakConverged,
                   "inner: exact first pass skips the confirming pass");
    // 空調状態の変化直後（最小2回）は打ち切らない
    eval = evaluateInnerCoupling(c, true, false, 1, 2, d, true);
    expectEqAction(eval.action, InnerCouplingAction::Continue,
                   "inner: exact first pass still honours min two iterations");
    d.firstPassExact = false;
    eval = evaluateInnerCoupling(c, true, false, 1, 1, d, true);
    expectEqAction(eval.action, InnerCouplingAction::Continue,
                   "inner: large first-pass delta continues without exact flag");
}

void testInnerCouplingPredictedChange() {
    using simulation::detail::CouplingChangePredictor;
    auto c = baseConstants();
    c.humidityCalc = true;
    c.couplingPressureTolerance = c.couplingTemperatureTolerance = c.couplingHumidityTolerance = 1e-3;
    const auto pass = [](double p, double t, double x) {
        CoupledDelta d{};
        d.pressureChange = p;
        d.temperatureChange = t;
        d.humidityChange = x;
        return d;
    };
    const auto action = [&](const CoupledDelta& d, std::size_t minIters = 1) {
        return evaluateInnerCoupling(c, true, false, 3, minIters, d, true).action;
    };
    CouplingChangePredictor predictor;
    auto previous = pass(0.04, 0.25, 1e-4);
    predictor.update(previous, 1.0);
    expectEqAction(action(previous), InnerCouplingAction::Continue, "no history: ordinary criterion");
    // 1/100 に縮んだ。次の変化は 3 倍の余裕をみても許容値未満。
    auto settled = pass(0.02, 0.0025, 1e-6);
    predictor.update(settled, 1.0);
    expectNear(settled.nextTemperatureChange, 7.5e-5, 1e-12, "predicted temperature change");
    expectNear(settled.nextPressureChange, 6e-4, 1e-12, "predicted pressure change");
    expectEqAction(action(settled), InnerCouplingAction::BreakConverged, "small predicted change converges");
    expectEqAction(action(settled, 4), InnerCouplingAction::Continue, "minimum iterations still apply");

    const auto after = [&](CoupledDelta next, double previousAlpha, double alpha) {
        CouplingChangePredictor p;
        auto first = pass(0.04, 0.25, 1e-4);
        p.update(first, previousAlpha);
        p.update(next, alpha);
        return next;
    };
    const auto slow = after(pass(1e-4, 0.05, 1e-6), 1.0, 1.0);
    expectTrue(std::isinf(slow.nextTemperatureChange), "slow contraction keeps the ordinary temperature criterion");
    expectEqAction(action(slow), InnerCouplingAction::Continue, "slow contraction continues");
    expectTrue(std::isinf(after(pass(0.02, 0.0025, 1e-3), 1.0, 1.0).nextTemperatureChange),
               "growing humidity change blocks the prediction");
    expectTrue(std::isinf(after(pass(0.02, 0.0025, 1e-6), 1.0, 0.5).nextPressureChange),
               "relaxed pass is not predicted");
    expectNear(after(pass(0.02, 0.0025, 1e-6), 0.5, 1.0).nextTemperatureChange, 1.5e-4, 1e-12,
               "ratio uses the change applied by a relaxed pass");
    predictor.reset();
    auto restarted = pass(0.02, 0.0025, 1e-6);
    predictor.update(restarted, 1.0);
    expectTrue(std::isinf(restarted.nextPressureChange), "airflow restart discards the history");

    auto moving = pass(0.5, 0.0025, 1e-6);
    moving.nextTemperatureChange = 1e-5;
    expectTrue(!evaluateInnerCoupling(c, true, false, 3, 1, moving, true).refinePressure,
               "pressure still following temperature does not request refinement");
}

void testInnerCouplingPressureFirstFail() {
    auto c = baseConstants();
    const auto eval = evaluateInnerCoupling(c, false, false, 1, 2, largeDelta(), false);
    expectEqAction(eval.action, InnerCouplingAction::ThrowPressureNonConvergence,
                   "inner: pressure non-convergence on first iter");
}

void testPressureRefinementOnlyForRemainingPressureError() {
    auto c = baseConstants();
    c.humidityCalc = true;
    auto d = tinyDelta();
    c.maxCouplingIterations = 100;
    d.pressureChange = 3 * c.couplingPressureTolerance;
    d.temperatureChange = 8 * c.couplingTemperatureTolerance;
    expectTrue(!evaluateInnerCoupling(c, true, false, 3, 2, d, true).refinePressure, "early joint drift");
    const auto late = evaluateInnerCoupling(c, true, false, 80, 2, d, true);
    expectTrue(late.refinePressure && late.blockers == 3u, "late joint drift requests precision");
    expectEqAction(late.action, InnerCouplingAction::Continue, "still require both tolerances");
    d.temperatureChange = 1.0;
    expectTrue(!evaluateInnerCoupling(c, true, false, 80, 2, d, true).refinePressure, "large thermal drift");
    c = baseConstants();
    c.humidityCalc = true;
    d = tinyDelta();
    d.pressureChange = 0.01;
    auto eval = evaluateInnerCoupling(c, true, false, 2, 2, d, true);
    expectEqAction(eval.action, InnerCouplingAction::Continue, "pressure refinement does not accept the step");
    expectTrue(eval.blockers == 1u, "only pressure blocks convergence");
    expectTrue(eval.refinePressure, "stable temperature/humidity with drifting pressure requests precision");
    d.temperatureChange = 1.0;
    expectTrue(evaluateInnerCoupling(c, true, false, 2, 2, d, true).blockers == 3u,
               "pressure and temperature block convergence");
    expectTrue(!evaluateInnerCoupling(c, true, false, 2, 2, d, true).refinePressure,
               "temperature still changing: ordinary solve");
    d.temperatureChange = 1e-9;
    d.humidityChange = 1.0;
    expectTrue(!evaluateInnerCoupling(c, true, false, 2, 2, d, true).refinePressure,
               "humidity still changing: ordinary solve");
    d.humidityChange = 1e-9;
    d.latentHeatChange = 1e9;
    expectTrue(!evaluateInnerCoupling(c, true, true, 2, 2, d, true).refinePressure,
               "latent heat still changing: ordinary solve");
    expectTrue(!evaluateInnerCoupling(c, true, false, 1, 2, d, true).refinePressure,
               "minimum iteration guard retained");
    eval = evaluateInnerCoupling(c, true, false, 5, 2, d, true);
    expectEqAction(eval.action, InnerCouplingAction::ThrowMaxIteration, "refinement does not bypass iteration limit");
    expectTrue(!eval.refinePressure, "no request after iteration limit");
    d.pressureChange = std::numeric_limits<double>::quiet_NaN();
    expectTrue(!evaluateInnerCoupling(c, true, false, 2, 2, d, true).refinePressure,
               "non-finite pressure change cannot request refinement");
    d = tinyDelta();
    expectTrue(!evaluateInnerCoupling(c, true, false, 2, 2, d, true).refinePressure,
               "already converged: no refinement");
    c.pressureCalc = false;
    d.pressureChange = 1.0;
    expectTrue(!evaluateInnerCoupling(c, true, false, 2, 2, d, true).refinePressure,
               "disabled pressure: no refinement");
}

void testTransportInvalidation() {
    simulation::detail::InnerCouplingState s;
    s.reuseExactTrial(false, true);
    expectTrue(s.needsTransportSolve(), "never reuse a rejected trial");
    s.reuseExactTrial(true, false);
    expectTrue(s.needsTransportSolve(), "inexact trial requires a fresh solve");
    s.reuseExactTrial(true, true);
    expectTrue(!s.needsTransportSolve(), "exact accepted trial can supply mandatory repeat");
    s.resetForAirflowRetry();
    expectTrue(s.needsTransportSolve(), "changed airflow invalidates exact trial");
}

void testUnphysicalTemperatureDetection() {
    using simulation::detail::anyUnphysicalCalcTemperature;
    using simulation::detail::couplingTemperatureUnphysical;
    using simulation::detail::invalidateAirconRequiredHeat;
    using simulation::detail::kCouplingTemperatureAbsMax;
    using simulation::detail::kCouplingTemperatureAbsMin;

    expectTrue(!couplingTemperatureUnphysical(kCouplingTemperatureAbsMin),
               "T-bound: min is physical");
    expectTrue(!couplingTemperatureUnphysical(kCouplingTemperatureAbsMax),
               "T-bound: max is physical");
    expectTrue(!couplingTemperatureUnphysical(20.0), "T-bound: room T is physical");
    expectTrue(couplingTemperatureUnphysical(kCouplingTemperatureAbsMin - 0.1),
               "T-bound: below min is unphysical");
    expectTrue(couplingTemperatureUnphysical(kCouplingTemperatureAbsMax + 0.1),
               "T-bound: above max is unphysical");
    expectTrue(couplingTemperatureUnphysical(3479.0), "T-bound: 3479C is unphysical");
    expectTrue(couplingTemperatureUnphysical(std::numeric_limits<double>::quiet_NaN()),
               "T-bound: NaN is unphysical");
    expectTrue(couplingTemperatureUnphysical(std::numeric_limits<double>::infinity()),
               "T-bound: Inf is unphysical");

    Graph g;
    const auto room = g.addVertex();
    g[room].key = "ROOM";
    g[room].type = "normal";
    g[room].calc_t = true;
    g[room].current_t = 18.8;
    const auto wall = g.addVertex();
    g[wall].key = "WALL";
    g[wall].type = "layer";
    g[wall].calc_t = false;
    g[wall].current_t = 500.0;
    expectTrue(!anyUnphysicalCalcTemperature(g),
               "unphysical T: calc_t=false outliers are ignored");

    g[room].current_t = 206.0;
    expectTrue(anyUnphysicalCalcTemperature(g),
               "unphysical T: calc_t node at 206C is rejected");

    const auto ac = g.addVertex();
    g[ac].key = "AC";
    g[ac].type = "aircon";
    g[ac].required_heat_w = 61198.1;
    g[room].required_heat_w = 123.0;
    invalidateAirconRequiredHeat(g);
    expectTrue(!std::isfinite(g[ac].required_heat_w),
               "unphysical T: Qreq is cleared on aircon nodes");
    expectNear(g[room].required_heat_w, 123.0, 0.0,
               "unphysical T: non-aircon Qreq is unchanged");
}

void testUnphysicalHumidityDetection() {
    using simulation::detail::anyUnphysicalCalcHumidity;
    using simulation::detail::couplingHumidityUnphysical;
    using simulation::detail::kCouplingHumidityAbsMax;
    using simulation::detail::kCouplingHumidityAbsMin;

    expectTrue(!couplingHumidityUnphysical(0.0), "x-bound: 0 is physical");
    expectTrue(!couplingHumidityUnphysical(0.01), "x-bound: room humidity is physical");
    expectTrue(!couplingHumidityUnphysical(kCouplingHumidityAbsMax),
               "x-bound: max is physical");
    expectTrue(!couplingHumidityUnphysical(-1e-9),
               "x-bound: tiny negative is numerical noise");
    expectTrue(couplingHumidityUnphysical(kCouplingHumidityAbsMin - 1e-9),
               "x-bound: below min is unphysical");
    expectTrue(couplingHumidityUnphysical(kCouplingHumidityAbsMax + 0.01),
               "x-bound: above max is unphysical");
    expectTrue(couplingHumidityUnphysical(-0.01), "x-bound: clearly negative is unphysical");
    expectTrue(couplingHumidityUnphysical(std::numeric_limits<double>::quiet_NaN()),
               "x-bound: NaN is unphysical");
    expectTrue(couplingHumidityUnphysical(std::numeric_limits<double>::infinity()),
               "x-bound: Inf is unphysical");

    Graph g;
    const auto room = g.addVertex();
    g[room].key = "ROOM";
    g[room].type = "normal";
    g[room].calc_x = true;
    g[room].current_x = 0.008;
    const auto supply = g.addVertex();
    g[supply].key = "AC";
    g[supply].type = "normal";
    g[supply].calc_x = false;
    g[supply].current_x = 2.0;
    expectTrue(!anyUnphysicalCalcHumidity(g),
               "unphysical x: calc_x=false outliers are ignored");

    simulation::detail::HumiditySnapshot density;
    simulation::detail::captureHumidity(g, density, true);
    g[supply].current_x = 3.0;
    expectTrue(simulation::detail::calculateHumidityChangeByVertex(g, density, true) == 1. &&
               simulation::detail::calculateHumidityChangeByVertex(g, density) == 0.,
               "only density convergence includes prescribed boundaries");
    g[supply].current_x = 2.0;
    g[supply].type = "aircon";
    g[supply].on = true;
    g[supply].current_mode = AirconRequestedMode::Cooling;
    g[supply].aircon_moisture_removal_kg_s = 0.001;
    simulation::detail::HumiditySnapshot samples;
    simulation::detail::captureHumidity(g, samples, false);
    g[supply].current_x = 1.0;
    expectTrue(simulation::detail::calculateHumidityChangeByVertex(g, samples) == 0.,
               "fixed supply excluded during cooling");
    g[supply].on = false;
    expectTrue(simulation::detail::calculateHumidityChangeByVertex(g, samples) == 1.,
               "new mixing node retains its pre-trial value");
    expectTrue(anyUnphysicalCalcHumidity(g),
               "unphysical x: OFF aircon is a solved mixing node even with calc_x=false");
    g[supply].current_x = 0.008;
    expectTrue(!anyUnphysicalCalcHumidity(g),
               "physical room and mixing-node humidities are accepted");

    g[room].current_x = 0.8;
    expectTrue(anyUnphysicalCalcHumidity(g),
               "unphysical x: calc_x node at 0.8 kg/kg is rejected");
}

void testCouplingThresholds() {
    auto c = baseConstants();
    c.humidityCalc = true;
    c.couplingPressureTolerance = c.couplingTemperatureTolerance = c.couplingHumidityTolerance = .125;
    c.couplingLatentAbsoluteToleranceW = .25;
    c.couplingLatentRelativeTolerance = .125;
    auto d = tinyDelta();
    d.pressureChange = d.temperatureChange = d.humidityChange = .125;
    d.latentHeatScale = 2.;
    d.latentHeatChange = .5;
    const auto evaluate = [&] { return evaluateInnerCoupling(c, true, true, 2, 1, d, true); };
    expectTrue(evaluate().blockers == 7u, "P/T/X strict; latent equality accepted");
    expectTrue(!d.latentSettled(c,.51), "first pass still tests unrelaxed latent defect");
    d.nextTemperatureChange = d.nextHumidityChange = 0.;
    const auto predicted = evaluate();
    expectTrue(predicted.blockers == 1u && !predicted.refinePressure, "predictions cannot trigger refinement");
    d.nextPressureChange = 0.;
    d.latentHeatChange = .51;
    expectTrue(evaluate().blockers == 8u, "latent alone prevents convergence");
    c.maxCouplingIterations = 2;
    expectTrue(evaluate().dominant == "latent", "largest actual normalized change");
}

void testInnerCouplingMaxIterations() {
    auto c = baseConstants();
    c.maxCouplingIterations = 2;
    const auto eval = evaluateInnerCoupling(c, false, false, 2, 2, largeDelta(), true);
    expectEqAction(eval.action, InnerCouplingAction::ThrowMaxIteration, "inner: max coupling iterations");
}

void testHumidityCouplingFlags() {
    auto c = baseConstants();
    c.humidityCalc = true;
    c.moistureCouplingEnabled = true;
    expectTrue(c.humidityCouplingActive(), "humidity coupling ON");
    c.moistureCouplingEnabled = false;
    expectTrue(!c.humidityCouplingActive(), "humidity coupling OFF");
}

void testAirconDecideActions() {
    using Reason = AirconRecomputeReason;
    using simulation::recordAirconRecomputeMetrics;
    const auto flow = Reason::AirflowChanged;
    const auto control = Reason::OnOffChanged;
    const auto capacity = Reason::CapacitySetpointChanged;
    const auto humidity = Reason::SupplyHumidityChanged;
    expectEqAircon(decideAirconIterationAction(flow | capacity), AirconIterationAction::RecomputeForCapacity,
                   "aircon: capacity wins over flow");
    expectEqAircon(decideAirconIterationAction(control | capacity), AirconIterationAction::RecomputeForControl,
                   "aircon: control wins");
    expectEqAircon(decideAirconIterationAction(capacity), AirconIterationAction::RecomputeForCapacity,
                   "aircon: capacity");
    expectEqAircon(decideAirconIterationAction(flow), AirconIterationAction::RecomputeForFlow,
                   "aircon: flow after capacity settled");
    expectEqAircon(decideAirconIterationAction(humidity), AirconIterationAction::RecomputeForSupplyHumidity,
                   "aircon: supply humidity");
    expectEqAircon(decideAirconIterationAction(Reason::None), AirconIterationAction::Accept, "aircon: accept");
    expectEqAircon(decideAirconIterationAction(capacity | humidity), AirconIterationAction::RecomputeForCapacity,
                   "aircon: capacity before supply");

    const auto mixedReasons = flow | control | capacity | humidity;
    expectEqAircon(decideAirconIterationAction(mixedReasons), AirconIterationAction::RecomputeForControl,
                   "aircon reasons: onoff wins when present");
    expectTrue(hasReason(mixedReasons, AirconRecomputeReason::AirflowChanged), "mask has airflow");
    expectTrue(hasReason(mixedReasons, AirconRecomputeReason::OnOffChanged), "mask has onoff");
    expectTrue(hasReason(mixedReasons, AirconRecomputeReason::CapacitySetpointChanged), "mask has capacity");
    expectTrue(hasReason(mixedReasons, AirconRecomputeReason::SupplyHumidityChanged), "mask has humidity");

    // Independent truth table for all combinations, with and without instrumentation.
    using Action = AirconIterationAction;
    for (unsigned mask = 0; mask < 16; ++mask) {
        const auto reasons = static_cast<Reason>(mask);
        const auto expected = (mask & 1) ? Action::RecomputeForControl :
                              (mask & 2) ? Action::RecomputeForCapacity :
                              (mask & 4) ? Action::RecomputeForFlow :
                              (mask & 8) ? Action::RecomputeForSupplyHumidity : Action::Accept;
        simulation::TimestepSolveMetrics metrics;
        expectEqAircon(recordAirconRecomputeMetrics(&metrics, reasons), expected, "primary reason");
        expectEqAircon(recordAirconRecomputeMetrics(nullptr, reasons), expected, "unmeasured reason");
        expectTrue(metrics.airconRecomputeReasonsMask == mask, "retain all reasons");
        expectTrue(metrics.airconOnOffRecalc == (expected == Action::RecomputeForControl) &&
                   metrics.airconCapacityRecalc == (expected == Action::RecomputeForCapacity) &&
                   metrics.airconFlowAdjustRecalc == (expected == Action::RecomputeForFlow) &&
                   metrics.airconSupplyHumidityRecalc == (expected == Action::RecomputeForSupplyHumidity),
                   "count only the primary reason");
    }

    AirconStateProposal p1;
    p1.reasons = AirconRecomputeReason::CapacitySetpointChanged;
    AirconStateProposal p2;
    p2.reasons = AirconRecomputeReason::SupplyHumidityChanged;
    const auto agg = aggregateProposalReasons({p1, p2});
    expectEqAircon(decideAirconIterationAction(agg), AirconIterationAction::RecomputeForCapacity,
                   "aggregate proposals prefer capacity");

    simulation::TimestepSolveMetrics step;
    step.outerIterations = 4;
    step.airconCapacityRecalc = 3;
    step.airconOnOffRecalc = 1;
    step.finalizeTimestepOuterStats();
    expectTrue(step.solveTimesteps == 1, "finalize counts timestep");
    expectTrue(step.outerIterationsMax == 4, "finalize tracks max");
    expectTrue(step.outerIterationsGe3 == 1, "finalize tracks ge3");
    const auto j = step.toJson();
    expectTrue(j.contains("aircon_capacity_recalc_share"), "json has capacity share");
    expectTrue(std::abs(j["aircon_capacity_recalc_share"].get<double>() - 0.75) < 1e-12,
               "capacity share 3/4");
}

void testOuterMaxIterationsThrow() {
    const std::size_t maxOuter = effectiveMaxAirconControlIterations(baseConstants());
    bool outerLoopConverged = false;
    for (std::size_t iteration = 0; iteration < maxOuter; ++iteration) {
        const auto action = AirconIterationAction::RecomputeForCapacity;
        if (action != AirconIterationAction::Accept) {
            continue;
        }
        outerLoopConverged = true;
        break;
    }

    bool threw = false;
    try {
        ensureOuterAirconLoopConverged(outerLoopConverged);
    } catch (const simulation::Error& e) {
        threw = true;
        expectTrue(e.code() == simulation::ErrorCode::AirconMaxIterations, "outer: error code");
        expectTrue(std::string(simulation::toErrorCodeString(e.code())) == "aircon_max_iterations",
                   "outer: error_code string");
        expectTrue(std::string(e.what()).find("Aircon control did not converge") != std::string::npos,
                   "outer: message");
    }
    expectTrue(threw, "outer: must throw AirconMaxIterations");
    expectTrue(!outerLoopConverged, "outer: remained unconverged");
}

void testOuterAcceptDoesNotThrow() {
    bool threw = false;
    try {
        ensureOuterAirconLoopConverged(true);
    } catch (...) {
        threw = true;
    }
    expectTrue(!threw, "outer: Accept path must not throw");
}

void testLatentCouplingActiveRequiresHumidity() {
    SimulationConstants c{};
    c.humidityCalc = true;
    c.temperatureCalc = true;
    c.moistureCouplingEnabled = true;
    expectTrue(c.humidityCouplingActive() && !c.needsCoupledHumidity(),
               "downstream humidity iteration does not require a PTX state");
    c.ventilationMoistDensity = true;
    expectTrue(c.needsCoupledHumidity(), "pressure depends on humidity with moist density");
    c.latentCouplingMode = 2;
    expectTrue(c.latentCouplingActive(), "latent active for from_phase_change");
    c.humidityCalc = false;
    expectTrue(!c.latentCouplingActive(), "latent inactive when humidity off");
    c.humidityCalc = true;
    c.temperatureCalc = false;
    expectTrue(!c.latentCouplingActive(), "latent inactive when temperature off");
    c.temperatureCalc = true;
    c.moistureCouplingEnabled = false;
    expectTrue(!c.latentCouplingActive(), "latent inactive when moisture decoupled");
    c.moistureCouplingEnabled = true;
    c.latentCouplingMode = 0;
    expectTrue(!c.latentCouplingActive(), "latent inactive when disabled");
    c.latentCouplingMode = 1;
    bool rejected = false;
    try { (void)c.latentCouplingActive(); }
    catch (const std::invalid_argument&) { rejected = true; }
    expectTrue(rejected, "removed latent mode cannot silently disable coupling");
}

void testEffectiveIterationFallback() {
    SimulationConstants c{};
    c.maxInnerIterations = 7;
    c.maxCouplingIterations = 0;
    c.maxAirconControlIterations = 0;
    expectTrue(effectiveMaxCouplingIterations(c) == 7, "fallback coupling");
    expectTrue(effectiveMaxAirconControlIterations(c) == 7, "fallback aircon");
}

nlohmann::json minimalSimJson() {
    return nlohmann::json{
        {"simulation",
         {{"index",
           {{"start", "0"}, {"end", "1"}, {"timestep", 1}, {"length", 1}}},
          {"tolerance",
           {{"ventilation", 1e-6}, {"thermal", 1e-6}, {"convergence", 1e-6}}},
          {"calc_flag", {{"p", true}, {"t", true}, {"x", false}, {"c", false}}}}},
    };
}

void testSolverDefaults() {
    using aircon::airflow::HeatSpeedTrial;
    expectTrue(!HeatSpeedTrial::shouldTry(true), "outer speed control takes precedence");
    expectTrue(HeatSpeedTrial::shouldTry(false), "trial allowed when outer control releases speed");
    std::ostringstream logs;
    auto j = minimalSimJson();
    auto c = parseSimulationConstants(j, logs);
    expectTrue(c.autoCondensedThermal && !c.useCondensedThermal, "select by topology when omitted");
    expectTrue(preferThermalCondensation(768, 692) &&
               preferThermalCondensation(1000, 900), "large wall model, independent of HVAC");
    expectTrue(!preferThermalCondensation(767, 767) &&
               !preferThermalCondensation(768, 691) &&
               !preferThermalCondensation(1000, 899), "retain direct reuse");
    for (const auto* mode : {"direct", "condensed"}) {
        j["simulation"]["thermal_solver"] = mode;
        const auto explicitMode = parseSimulationConstants(j, logs);
        expectTrue(!explicitMode.autoCondensedThermal &&
                   explicitMode.useCondensedThermal == (std::string(mode) == "condensed"),
                   "honor explicit thermal solver");
    }
}

void testParserPositiveIntegerIterations() {
    std::ostringstream logs;

    {
        auto j = minimalSimJson();
        j["simulation"]["iteration"] = {{"max_inner", 12}};
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.maxInnerIterations == 12, "parser: max_inner integer");
        expectTrue(c.maxCouplingIterations == 12, "parser: coupling default copy");
        expectTrue(c.maxAirconControlIterations == 12, "parser: aircon default copy");
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["tolerance"]["thermal"] = 1e-3;
        j["simulation"]["tolerance"]["aircon_temperature"] = 0.5;
        j["simulation"]["tolerance"]["aircon_restart_band"] = 0.0;
        j["simulation"]["tolerance"]["thermal_balance"] = 2.0;
        j["simulation"]["tolerance"]["thermal_linear_residual"] = 1e-8;
        const auto c = parseSimulationConstants(j, logs);
        expectNear(c.thermalTolerance, 1e-3, 0.0, "parser: thermal compat");
        expectNear(c.airconTemperatureToleranceK, 0.5, 0.0, "parser: aircon_temperature");
        expectNear(c.airconRestartBandK, 0.0, 0.0, "parser: aircon_restart_band");
        expectNear(c.thermalBalanceToleranceW, 2.0, 0.0, "parser: thermal_balance");
        expectNear(c.thermalLinearResidualRelativeTolerance, 1e-8, 0.0,
                   "parser: thermal_linear_residual");
        expectNear(effectiveAirconTemperatureToleranceK(c), 0.5, 0.0, "effective aircon");
        expectNear(effectiveThermalBalanceToleranceW(c), 2.0, 0.0, "effective balance");
        expectNear(effectiveThermalLinearResidualRelativeTolerance(c), 1e-8, 0.0,
                   "effective linear residual");
    }

    {
        auto j = minimalSimJson();
        const auto c = parseSimulationConstants(j, logs);
        expectNear(c.airconRestartBandK, 0.01, 0.0, "parser: aircon_restart_band default 0.01");
        expectTrue(c.airconMinOnTimesteps == 0, "parser: min_on default off");
        expectTrue(c.airconMinOffTimesteps == 0, "parser: min_off default off");
        expectTrue(c.airconControlIntervalTimesteps == 0, "parser: control interval default off");
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["control"] = {{"min_on_timesteps", 4},
                                      {"min_off_timesteps", 2},
                                      {"control_interval_timesteps", 3}};
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.airconMinOnTimesteps == 4, "parser: min_on_timesteps");
        expectTrue(c.airconMinOffTimesteps == 2, "parser: min_off_timesteps");
        expectTrue(c.airconControlIntervalTimesteps == 3, "parser: control_interval_timesteps");
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["index"]["timestep"] = 900;
        j["simulation"]["control"] = {{"min_on_seconds", 1800.0}, {"control_interval_seconds", 3600.0}};
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.airconMinOnTimesteps == 2, "parser: min_on_seconds ceil to steps");
        expectTrue(c.airconControlIntervalTimesteps == 4,
                   "parser: control_interval_seconds ceil to steps");
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["index"]["timestep"] = 900;
        auto& control = j["simulation"]["control"];
        control = {{"min_on_seconds", 0}, {"min_off_seconds", 900.1}, {"control_interval_seconds", 1}};
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.airconMinOnTimesteps == 0 && c.airconMinOffTimesteps == 2 &&
                   c.airconControlIntervalTimesteps == 1, "parser: round each duration up independently");
        for (const std::string key : {"min_on", "min_off", "control_interval"}) {
            control[key + "_timesteps"] = 0;
            try {
                (void)parseSimulationConstants(j, logs);
                expectTrue(false, "parser: reject mixed time units");
            } catch (const std::runtime_error& e) {
                expectTrue(std::string(e.what()) == "simulation.control: specify only one of " +
                           key + "_timesteps and " + key + "_seconds", "parser: identify duplicate duration");
            }
            control.erase(key + "_timesteps");
        }
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["tolerance"]["aircon_restart_band"] = -0.1;
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("aircon_restart_band") != std::string::npos,
                       "parser: negative restart band message");
        }
        expectTrue(threw, "parser: negative aircon_restart_band rejected");
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["iteration"] = {{"max_inner", 3.8}};
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("positive integer") != std::string::npos,
                       "parser: float rejected message");
        }
        expectTrue(threw, "parser: reject non-integer max_inner");
    }

    {
        auto j = minimalSimJson();
        j["simulation"]["iteration"] = {{"max_inner", 0}};
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expectTrue(threw, "parser: reject non-positive max_inner");
    }

    {
        auto j = minimalSimJson();
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.latentCouplingMode == 0, "parser: latent default Disabled");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {{"latent_coupling_mode", "disabled"}};
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.latentCouplingMode == 0, "parser: disabled");
    }
    for (const auto& mode : nlohmann::json::array({"from_humidity_change", "FromHumidityChange",
                                                   "feedback_to_thermal", "FeedbackToThermal", 1})) {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {{"latent_coupling_mode", mode}};
        bool rejected = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            rejected = msg.find("disabled") != std::string::npos &&
                       msg.find("from_phase_change") != std::string::npos;
        }
        expectTrue(rejected, "removed latent mode must fail with migration guidance");
    }
    for (int mode : {0, 2}) {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {{"latent_coupling_mode", mode}};
        expectTrue(parseSimulationConstants(j, logs).latentCouplingMode == mode, "numeric latent mode");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {{"latent_coupling_mode", "from_phase_change"}};
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.latentCouplingMode == 2, "parser: from_phase_change");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {
            {"moisture_enabled", false},
            {"latent_coupling_mode", "from_phase_change"},
        };
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("moisture_enabled") != std::string::npos,
                       "parser: reject message mentions moisture_enabled");
        }
        expectTrue(threw, "parser: reject latent with moisture decoupled");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["calc_flag"] = {{"p", true}, {"t", false}, {"x", true}, {"c", false}};
        j["simulation"]["coupling"] = {{"latent_coupling_mode", "from_phase_change"}};
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("calc_flag.t") != std::string::npos,
                       "parser: reject message mentions calc_flag.t");
        }
        expectTrue(threw, "parser: reject latent without temperatureCalc");
    }
    {
        auto j = minimalSimJson();
        const auto c = parseSimulationConstants(j, logs);
        expectNear(c.temperatureRelaxation, 1.0, 1e-12, "parser: temperature_relaxation default 1");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {{"temperature_relaxation", 0.5}};
        const auto c = parseSimulationConstants(j, logs);
        expectNear(c.temperatureRelaxation, 0.5, 1e-12, "parser: temperature_relaxation 0.5");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["coupling"] = {{"temperature_relaxation", 0.0}};
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expectTrue(threw, "parser: reject temperature_relaxation 0");
    }
}

void testAirconIterationBudget() {
    using Action = simulation::AirconIterationAction;
    simulation::AirconIterationBudget budget{3, 4, 1};
    bool refresh = true;
    for (int pass = 1; pass <= 4; ++pass) {
        const bool allowed = budget.count(Action::RecomputeForSupplyHumidity, refresh);
        expectTrue(allowed == (pass < 4), "boundary limit checked after increment");
        expectTrue(refresh == (pass <= 2), "ordinary fallback starts after half the budget");
        expectTrue(budget.control == 0, "humidity preserves control iterations");
    }
    expectTrue(budget.count(Action::RecomputeForFlow, refresh) && budget.control == 1 &&
               budget.boundary == 0, "flow consumes control and resets boundary");
    expectTrue(budget.startNextCandidate() && budget.control == 0 && budget.boundary == 0,
               "new airflow candidate gets a fresh budget");
    for (auto action : {Action::RecomputeForControl, Action::RecomputeForCapacity, Action::Accept}) {
        refresh = true;
        expectTrue(budget.count(action, refresh) && !refresh, "ordinary pass clears duct refresh");
    }
    expectTrue(budget.control == 3 && !budget.startNextCandidate() && budget.control == 3,
               "rejected candidate cannot reset the control budget");
    simulation::AirconIterationBudget single{1, 1, 0};
    refresh = true;
    expectTrue(!single.count(Action::RecomputeForSupplyHumidity, refresh) && !refresh &&
               !single.startNextCandidate(), "one boundary step and no extra candidates");
    expectTrue(std::string(simulation::airconPassName(Action::RecomputeForControl)) == "onoff" &&
               std::string(simulation::airconPassName(Action::RecomputeForCapacity)) == "capacity" &&
               std::string(simulation::airconPassName(Action::RecomputeForFlow)) == "flow" &&
               std::string(simulation::airconPassName(Action::RecomputeForSupplyHumidity)) == "humidity",
               "stable trace labels");
}

} // namespace

int main() {
    testAutomaticTrial();
    testAirflowRetryState();
    testAirconIterationBudget();
    {
        aircon::airflow::FanSpeedFixedPoint legacy, reduced;
        expectNear(legacy.next(1, .1, false), .55, 1e-12, "default damping unchanged");
        // g(s) = .2 - .1 s, exact root 2/11
        expectNear(reduced.next(1, .1, false, true), .1, 1e-12, "frozen-load first trial");
        expectNear(reduced.next(.1, .19, false, true), 2.0/11, 1e-12, "linear reduced root");
        // Across the floor the residuals are +0.09 and -0.05. Interpolate
        // inside that bracket; without a sign change still use damping.
        expectNear(reduced.next(.2, .15, true, true), .1 + (.2 - .1)*.09/(.09 + .05), 1e-12,
                   "floor change with a sign bracket interpolates");
        aircon::airflow::FanSpeedFixedPoint stalled;
        stalled.beginBisection();
        expectNear(stalled.next(1, .1, false), .5, 1e-12, "bisect slow fan response");
        expectNear(stalled.next(1, .1, false), .75, 1e-12, "exclude rejected low trial");
        for (int i = 0; i < 8; ++i) stalled.next(.5 + .25 / (1 << i), .1, false);
        expectTrue(stalled.nearRoot(), "finish at fixed fan speed inside narrow interval");
        aircon::airflow::FanSpeedFixedPoint noBracket;
        noBracket.next(.1, .19, false, true);
        expectNear(noBracket.next(.2, .25, true, true), .225, 1e-12,
                   "floor change without a sign bracket damps");
    }
    testAirconProfile();
    testCouplingTrace();
    testInnerCouplingBreakNoNeed();
    testInnerCouplingConvergedOnSecond();
    testInnerCouplingContinueOnFirst();
    testInnerCouplingAllowFirstWhenMinOne();
    testInnerCouplingFirstPassExact();
    testInnerCouplingPredictedChange();
    testInnerCouplingPressureFirstFail();
    testPressureRefinementOnlyForRemainingPressureError();
    testInnerCouplingMaxIterations();
    testCouplingThresholds();
    testTransportInvalidation();
    testUnphysicalTemperatureDetection();
    testUnphysicalHumidityDetection();
    testHumidityCouplingFlags();
    testAirconDecideActions();
    testOuterMaxIterationsThrow();
    testOuterAcceptDoesNotThrow();
    testLatentCouplingActiveRequiresHumidity();
    testEffectiveIterationFallback();
    testSolverDefaults();
    testParserPositiveIntegerIterations();

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[DONE] failures=" << g_failures << "\n";
    return 1;
}
