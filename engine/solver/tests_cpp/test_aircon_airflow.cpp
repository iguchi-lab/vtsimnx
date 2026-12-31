#include "aircon/hvac_options.h"
// 空調の風量: 暖房ファン速度探索、ダクト風量補正、処理風量
#include "aircon_test_support.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/heating_constraint.h"
#include "core/coupling_options.h"
#include <cstdlib>

using namespace aircon_test;

namespace {

void testAirflowTrialState() {
    aircon::AirconTimestepSearches search;
    search.humidityFanTrialDone = {"a", "b"};
    search.capacityFlowBoost = {"a", "b"};
    search.boundaryIterations["a"] = {};
    search.humidityAirflowSearch["a"].tried = {1.};
    aircon::AirconTrialState saved;
    search.captureTrial(saved);
    search.beginAirflowTrial("a", {0., 27., false}, {"a", "b"});
    expectTrue(search.humidityFloorBlocked.count("a") && !search.humidityFanTrialDone.count("a"),
               "off trial blocks floor and clears fan status");
    expectTrue(search.capacityFlowBoost.count("b") && search.humidityFanTrialDone.count("b") &&
               !search.capacityFlowBoost.count("a") && search.boundaryIterations.empty(),
               "local resets preserve other units");
    expectTrue(search.humiditySearchRebase.size() == 2, "all coupled intervals invalidated");
    search.humidityAirflowSearch["a"].tried.push_back(.2);
    search.restoreTrial(saved);
    expectTrue(search.humidityAirflowSearch.at("a").tried.size() == 2 &&
               search.humiditySearchRebase.empty() && search.humidityFanTrialDone.count("a") &&
               search.boundaryIterations.count("a") && search.humidityFloorBlocked.empty(),
               "rollback retains tried speeds only");
    search.clearTimestep();
    expectTrue(search.humidityAirflowSearch.empty() && search.capacityFlowBoost.empty(),
               "new step has no previous trials");
}

void testCouplingDefaults() {
    using namespace coupling_options;
    constexpr const char* names[] = {
        "VTSIMNX_BETA_ROOM_CONDENSATION", "VTSIMNX_BETA_DUCT_MIN_SPEED",
        "VTSIMNX_BETA_DUCT_CYCLING", "VTSIMNX_BETA_COIL_MOISTURE"};
    std::vector<std::optional<std::string>> saved;
    for (auto name : names) {
        const auto* value = std::getenv(name);
        saved.push_back(value ? std::optional<std::string>(value) : std::nullopt);
        unsetenv(name);
    }
    expectTrue(condensation().enabled(true) && !condensation().enabled() &&
               minimumSpeed(true) && !minimumSpeed(false) &&
               !heatingRestart() && !cycling() && wetCoil(), "standard controls");
    for (auto name : names) {
        for (auto value : {"1", "0", "", "true", "01"}) {
            setenv(name, value, 1);
            const bool on = std::string_view(value) == "1";
            const auto enabled = [&](int i) { return name == names[i] && on; };
            expectTrue(condensation().enabled() == enabled(0) &&
                       condensation().enabled(true) == (name != names[0] || on) &&
                       minimumSpeed(false) == enabled(1) && minimumSpeed(true) == (name != names[1] || on) &&
                       !heatingRestart() &&
                       cycling() == enabled(2) && wetCoil() == (name != names[3] || on), "independent explicit settings");
        }
        unsetenv(name);
    }
    {
        RunSettings run;
        setenv(names[1], "moist_restart", 1);
        expectTrue(!heatingRestart(), "run snapshot");
        {
            RunSettings nested;
            expectTrue(heatingRestart() && minimumSpeed(true) && !minimumSpeed(false), "wet restart");
        }
        expectTrue(!heatingRestart(), "restore outer settings");
        unsetenv(names[1]);
    }
    for (size_t i = 0; i < saved.size(); ++i)
        if (saved[i]) setenv(names[i], saved[i]->c_str(), 1);
}

void testDuctTrialEntry() {
    using aircon::airflow::eligibleDuctTrial;
    VertexProperties ac{};
    ac.model = "duct_central";
    ac.in_node = "return";
    ac.set_node = "living";
    ac.control_mode = AirconControlMode::TemperaturePriority;
    ac.current_pre_temp = ac.current_requested_pre_temp = 27.;
    ac.aircon_control_state = AirconControlState::Off;
    ac.on = true;
    expectTrue(eligibleDuctTrial(ac, false, true) && !eligibleDuctTrial(ac, false, false),
               "startup with a preset requires capacity control");
    ac.aircon_control_state = AirconControlState::SetpointControlled;
    expectTrue(eligibleDuctTrial(ac, false, false) && !eligibleDuctTrial(ac, true, true),
               "ordinary setpoint is not a limit refresh");
    ac.current_pre_temp = 28.;
    expectTrue(!eligibleDuctTrial(ac, false, true), "do not start from an adjusted setpoint");
    ac.aircon_control_state = AirconControlState::CapacityLimited;
    expectTrue(eligibleDuctTrial(ac, true, true) && !eligibleDuctTrial(ac, true, false),
               "refresh only an active capacity constraint");
    ac.set_node = ac.in_node;
    expectTrue(!eligibleDuctTrial(ac, true, true), "direct return is not a remote duct");
}

void testDuctSwitches() {
    using namespace aircon::airflow;
    constexpr const char* keys[] = {
        "VTSIMNX_BETA_COUPLING", "VTSIMNX_BETA_HVAC_CONSTRAINTS", "VTSIMNX_BETA_DUCT_NEWTON",
        "VTSIMNX_BETA_DUCT_HEATING_LIMIT", "VTSIMNX_BETA_DUCT_COOLING_LIMIT"};
    std::vector<std::optional<std::string>> saved;
    for (auto key : keys) {
        const char* value = std::getenv(key);
        saved.push_back(value ? std::optional<std::string>(value) : std::nullopt);
        unsetenv(key);
    }
    auto checkConstraints = [](bool specified, bool direct, bool coupled) {
        expectTrue(coupling_options::constraints().specified() == specified &&
                   aircon::capacity::directCapacityEnabled() == direct &&
                   aircon::humidity_control::coupledEnabled() == coupled,
                   "explicit HVAC constraints and direct capacity defaults");
    };
    checkConstraints(false, true, false);
    for (const char* value : {"", "0", "01", "true"}) {
        setenv(keys[1], value, 1);
        checkConstraints(true, false, false);
    }
    setenv(keys[1], "1", 1);
    checkConstraints(true, true, true);
    unsetenv(keys[1]);
    auto check = [&](bool refine, bool coupled, bool newton, bool heat, bool cool, const char* label) {
        const aircon::DuctOptions options;
        expectTrue(options.refineFan == refine && options.coupleFan == coupled &&
                   options.useNewton == newton && options.heatingLimit == heat &&
                   options.coolingLimit == cool, label);
        expectTrue(options.capacityLimit(OperationMode::Heating, false) == heat &&
                   options.capacityLimit(OperationMode::Heating, true) == heat &&
                   options.capacityLimit(OperationMode::Cooling, true) == cool &&
                   !options.capacityLimit(OperationMode::Cooling, false), label);
    };
    check(true, true, true, true, true, "unconfigured duct defaults");
    for (int i = 0; i < 3; ++i) {
        const auto key = keys[i];
        setenv(key, "0", 1);
        check(false, false, false, false, false, "explicit off leaves standard mode");
        unsetenv(key);
    }
    setenv(keys[3], "0", 1);
    setenv(keys[4], "1", 1);
    check(true, true, true, true, true, "removed flags do not disable defaults");
    setenv(keys[0], "", 1);
    check(false, false, false, false, false, "empty is specified");
    setenv(keys[0], "auto_hvac", 1);
    check(true, false, false, false, false, "load mode alone");
    setenv(keys[2], "1", 1);
    check(true, false, false, false, false, "Newton needs constraints");
    setenv(keys[1], "1", 1);
    check(true, true, true, false, false, "removed flags cannot activate limits");
    setenv(keys[2], "both", 1);
    setenv(keys[0], "newton_moist_coupled", 1);
    check(false, false, false, false, false, "moist PTX alone does not opt in to duct controls");
    setenv(keys[0], "auto_hvac", 1);
    check(true, true, true, true, true, "explicit automatic with both limits");
    setenv(keys[2], "heating", 1);
    check(true, true, true, true, false, "compact heating");
    setenv(keys[0], "newton_hvac", 1);
    setenv(keys[2], "cooling", 1);
    check(true, true, true, false, true, "compact cooling");
    setenv(keys[2], "invalid", 1);
    check(true, true, false, false, false, "unknown policy cannot enable Newton");
    unsetenv(keys[2]);
    check(true, true, false, false, false, "limits require Newton");
    unsetenv(keys[3]);
    unsetenv(keys[4]);
    setenv(keys[2], "1", 1);
    check(true, true, true, false, false, "Newton alone");
    setenv(keys[2], "both", 1);
    check(true, true, true, true, true, "compact both");
    setenv(keys[0], "sequential_hvac", 1);
    check(true, true, true, false, false, "compact sequential excludes limits");
    setenv(keys[0], "auto_hvac", 1);
    setenv(keys[2], "0", 1);
    check(true, true, false, false, false, "fan coupling without Newton excludes limits");
    setenv(keys[1], "", 1);
    check(true, false, false, false, false, "empty constraints preserve refinement only");
    for (size_t i = 0; i < saved.size(); ++i) {
        if (saved[i]) setenv(keys[i], saved[i]->c_str(), 1);
        else unsetenv(keys[i]);
    }
}

void testOppositeModeOutletAircon() {
    using simulation::detail::kCouplingTemperatureAbsMax;
    using simulation::detail::kCouplingTemperatureAbsMin;
    VertexProperties unit{};
    unit.key = "AC";
    unit.type = "aircon";
    unit.model = "DUCT_CENTRAL";
    unit.on = true;
    unit.current_mode = AirconRequestedMode::Heating;
    unit.control_mode = AirconControlMode::TemperaturePriority;
    unit.aircon_control_state = AirconControlState::SetpointControlled;
    unit.calc_t = true;
    unit.current_t = 20.0;
    VertexProperties outlet{};
    outlet.key = "OUT";
    outlet.type = "normal";
    outlet.calc_t = true;
    outlet.current_t = 20.0;
    EdgeProperties supply{};
    supply.key = "supply";
    supply.source = "AC";
    supply.target = "OUT";
    supply.type = "fixed_flow";
    supply.subtype = "aircon";
    supply.current_enabled = true;
    SimulationConstants constants{};
    constants.temperatureCalc = true;
    constants.logVerbosity = 0;
    std::ostringstream logs;
    VentilationNetwork ventilation;
    ThermalNetwork thermal;
    ventilation.buildFromData({unit, outlet}, {supply}, constants, logs);
    thermal.buildFromData({unit, outlet}, {}, {supply}, constants, logs);
    const auto detect = [&] {
        return aircon::airflow::oppositeModeOutletAircon(
            thermal, ventilation, kCouplingTemperatureAbsMin, kCouplingTemperatureAbsMax);
    };
    expectTrue(detect().empty(), "in-range duct outlet is not opposite-mode");

    thermal.getNode("OUT").current_t = kCouplingTemperatureAbsMin - 12.0;
    expectTrue(detect() == "AC", "heating names the unit for a cold outlet");

    thermal.getNode("OUT").current_t = 20.0;
    thermal.getNode("AC").current_t = kCouplingTemperatureAbsMin - 12.0;
    expectTrue(detect() == "AC", "heating names the unit for a cold aircon node");

    thermal.getNode("AC").current_t = kCouplingTemperatureAbsMax + 30.0;
    expectTrue(detect().empty(), "heating overheat is not opposite-mode");

    thermal.getNode("AC").current_t = 20.0;
    thermal.getNode("OUT").current_t = kCouplingTemperatureAbsMax + 1.0;
    thermal.getNode("AC").current_mode = AirconRequestedMode::Cooling;
    expectTrue(detect() == "AC", "cooling names the unit for a hot outlet");

    thermal.getNode("OUT").current_t = kCouplingTemperatureAbsMin - 12.0;
    expectTrue(detect().empty(), "cooling cold outlet is not opposite-mode");

    thermal.getNode("OUT").current_t = kCouplingTemperatureAbsMax + 1.0;
    thermal.getNode("AC").on = false;
    expectTrue(detect().empty(), "an off unit is not retried");
    thermal.getNode("AC").on = true;
    thermal.getNode("AC").control_mode = AirconControlMode::HumidityPriority;
    expectTrue(detect().empty(), "humidity-priority units are not retried");
    thermal.getNode("AC").control_mode = AirconControlMode::TemperaturePriority;
    thermal.getNode("AC").aircon_control_state = AirconControlState::CapacityLimited;
    expectTrue(detect().empty(), "capacity-limited trials are not retried");
    thermal.getNode("AC").aircon_control_state = AirconControlState::SetpointControlled;
    thermal.getNode("AC").model = "RAC";
    expectTrue(detect().empty(), "RAC is not retried");
    thermal.getNode("AC").model = "DUCT_CENTRAL";
    thermal.getNode("OUT").calc_t = false;
    expectTrue(detect().empty(), "fixed outlet temperatures are ignored");
    thermal.getNode("OUT").calc_t = true;
    thermal.getNode("OUT").current_t = std::numeric_limits<double>::quiet_NaN();
    expectTrue(detect().empty(), "NaN is left to the generic thermal-domain path");
    thermal.getNode("OUT").current_t = kCouplingTemperatureAbsMax + 1.0;
    for (auto e : ventilation.getGraph().edges())
        ventilation.getGraph()[e].current_enabled = false;
    expectTrue(detect().empty(), "a disabled supply branch is ignored");
    for (auto e : ventilation.getGraph().edges())
        ventilation.getGraph()[e].current_enabled = true;
    expectTrue(detect() == "AC", "an enabled supply branch is scanned again");
}

void testAirflowRestoresControlRegime() {
    ThermalNetwork thermal;
    VentilationNetwork ventilation;
    auto room = makeNode("ROOM", "normal", 26.0);
    room.current_x = archenv::absolute_humidity(26.0, 65.0);
    auto ac = makeNode("AC", "aircon", 15.0);
    ac.model = "DUCT_CENTRAL"; ac.on = true;
    ac.in_node = ac.set_node = ac.outside_node = "ROOM";
    ac.current_requested_pre_temp = 27.0; ac.current_pre_temp = 26.0;
    ac.control_mode = AirconControlMode::HumidityPriority; ac.current_pre_rh = 60.0;
    ac.aircon_control_state = AirconControlState::SetpointControlled;
    ac.aircon_step.humidity_overcool_hold = false;
    ac.current_x = aircon::latent::saturationHumidityUpperBound(15.0);
    ac.ac_spec = {{"latent_method", "none"}, {"Q", {{"cooling", {{"rtd", 7.2}}}}},
                  {"V_inner", {{"cooling", {{"dsgn", 0.2}}}}}};
    ac.initializeAirconSpec();
    thermal.addNode(room); thermal.addNode(ac);
    auto& graph = ventilation.getGraph();
    const auto r = graph.addVertex(room), a = graph.addVertex(ac);
    EdgeProperties fan;
    fan.type = "fan"; fan.subtype = "aircon"; fan.flow_rate = 0.2;
    fan.fan_curve_rated = true;
    fan.q_max = fan.q_max_rated = 0.2; fan.q1 = fan.q1_rated = 0.1;
    fan.p_max = fan.p_max_rated = 80; fan.p1 = fan.p1_rated = 40;
    graph.addEdge(r, a, fan);
    TestController controller;
    controller.registerModelForTesting("AC", std::make_unique<FakeAirconModel>(nullptr, nullptr));
    FlowRateMap flows;
    flows[{"ROOM", "AC"}] = 0.2;
    std::ostringstream logs;
    bool changed = controller.advanceHumidityAirflowSearch(thermal, ventilation, flows, logs);
    bool restored = false;
    for (int trial = 0; changed && trial < 8; ++trial) {
        auto& node = thermal.getNode("AC");
        if (!node.aircon_step.humidity_overcool_hold) {
            restored = true;
            expectNear(node.current_pre_temp, 26.0, 0.0, "restore the selected effective temperature");
            break;
        }
        // Supply a worse accepted candidate. Restoring the first point must
        // restore its control regime, not force a different humidity root.
        thermal.getNode("ROOM").current_t = 25.0;
        thermal.getNode("ROOM").current_x = archenv::absolute_humidity(25.0, 70.0);
        node.current_pre_temp = 25.0;
        changed = controller.advanceHumidityAirflowSearch(thermal, ventilation, flows, logs);
    }
    expectTrue(restored, "restoring a candidate preserves its humidity hold state");
}

} // namespace

int main() {
    testCouplingDefaults();
    testAirflowTrialState();
    testDuctTrialEntry();
    testDuctSwitches();
    {
        aircon::airflow::FanSpeedFixedPoint solver;
        // g(s) = 0.2 + 0.6 s の解は 0.5。傾きが分かる 2 回目の更新で着く。
        auto request = [](double s) { return 0.2 + 0.6 * s; };
        double speed = solver.next(1.0, request(1.0), false);
        expectNear(speed, 0.9, 1e-12, "first update goes to the midpoint");
        speed = solver.next(speed, request(speed), false);
        expectNear(speed, 0.5, 1e-12, "second update solves a linear load/flow relation");
    }
    {
        aircon::airflow::FanSpeedFixedPoint solver;
        solver.next(0.4, 0.5, false);
        expectNear(solver.next(0.45, 0.65, false), 0.55, 1e-12, "a growing residual falls back to the midpoint");
        expectNear(solver.next(0.55, 0.65, true), 0.60, 1e-12, "a minimum-process change falls back to the midpoint");
    }
    {
        aircon::airflow::FanSpeedFixedPoint solver;
        // A sign-changing residual brackets the continuous minimum-flow law,
        // including when its diagnostic changes or the residual grows.
        solver.next(0.10, 0.101, true);
        expectNear(solver.next(0.102, 0.098, false), 0.1004, 1e-12,
                   "a sign-changing residual stays inside the bracket");
    }
    {
        aircon::airflow::FanSpeedFixedPoint solver;
        solver.next(0.5, 0.2, false);
        expectNear(solver.next(0.35, 0.06, false), 0.03, 1e-12,
                   "a steep secant must retain flow for a positive load");
    }
    {
        aircon::airflow::FanSpeedFixedPoint solver;
        expectNear(solver.next(0.5, 0.0, false, true), 0.0, 1e-12,
                   "a genuine stop request is not subject to the positive trial floor");
    }
    {
        aircon::airflow::HeatingFanSpeedSearch search;
        auto sample = [&](double speed, double request, bool increased = false, bool minimum = false) {
            search.beginIteration();
            if (increased) search.recordPredictorIncrease();
            return search.proposeSpeed(speed, request, minimum);
        };
        // A slow but progressing solve must keep using the ordinary update.
        for (int i = 0; i < 42; ++i) {
            expectTrue(!sample(0.4 - i * 0.001, 0.2),
                       "moving fan command should not activate the speed search");
        }
        expectTrue(!sample(0.15, 0.11, true), "isolated conflict keeps ordinary control");
        expectTrue(!sample(0.14, 0.11), "iteration without an increase clears conflict streak");
        for (int i = 0; i < 5; ++i) {
            expectTrue(!sample(0.15 + 0.003 * i, 0.11 + 0.001 * i, true),
                       "short conflict streak keeps ordinary control");
        }
        auto proposal = sample(0.18, 0.11, true);
        expectTrue(proposal && *proposal == 0.11, "non-repeating conflict should try the load command");
        expectTrue(search.ownsSpeed(), "hold the fan during inner coupling");
        proposal = sample(0.11, 0.13);
        expectTrue(proposal && std::abs(*proposal - 0.145) < 1e-12,
                   "opposite residuals should bisect the speed bracket");
        proposal = sample(0.145, 0.1454);
        expectTrue(proposal && *proposal == 0.145, "accept a small speed residual");
        proposal = sample(0.145, 0.17, false, true);
        expectTrue(proposal && *proposal == 0.17 && search.ownsSpeed(),
                   "minimum-process change resets bracket but retains speed ownership");
        search.beginIteration(); // ordinary airflow stage skipped (e.g. capacity adjustment)
        search.beginIteration();
        expectTrue(!search.ownsSpeed(), "skipped airflow stage releases speed ownership");
        for (int i = 0; i < 4; ++i) {
            expectTrue(!sample(0.2, i % 2 ? 0.18 : 0.22), "short series of reversals keeps ordinary control");
        }
        expectTrue(sample(0.2, 0.22).has_value() && search.ownsSpeed(),
                   "repeated changes of direction hand off even without the inner predictor");
    }
    {
        aircon::airflow::HeatingFanSpeedSearch search;
        for (int i = 0; i < 11; ++i) {
            search.beginIteration();
            if (i % 2 == 0) search.recordPredictorIncrease();
            auto next = search.proposeSpeed(i % 2 == 0 ? 0.11467 : 0.107335, 0.1, true);
            if (i < 10) expectTrue(!next, "wait for repeated interleaved predictor conflicts");
            else expectTrue(next && *next == 0.1, "try minimum demand under outer control");
        }
        search.beginIteration();
        auto next = search.proposeSpeed(0.1, 0.1, true);
        expectTrue(next && *next == 0.1, "confirm command against recomputed load");
    }
    {
        // Tokyo 05P step 878: the intermediate speed is within 1e-3 of
        // the command but outside the final curve tolerance of 1e-5.
        aircon::airflow::HeatingFanSpeedSearch floorSearch;
        const auto sample = [&](double speed, bool boost) {
            floorSearch.beginIteration();
            if (boost) floorSearch.recordPredictorIncrease();
            return floorSearch.proposeSpeed(speed, 0.1, true);
        };
        for (int i = 0; i < 5; ++i) {
            expectTrue(!sample(0.1010170248, true), "wait for repeated floor conflicts");
            expectTrue(!sample(0.1005085124, false), "midpoint leaves ordinary control in charge");
        }
        auto next = sample(0.1010170248, true);
        expectTrue(next && *next == 0.1 && floorSearch.ownsSpeed(), "try the minimum command");
        next = sample(0.1, false);
        expectTrue(next && *next == 0.1, "confirm the recomputed minimum");
        floorSearch = {};
        for (int i = 0; i < 8; ++i) {
            expectTrue(!sample(0.1010170248, true), "isolated predictor conflict");
            expectTrue(!sample(0.1005085124, false), "first midpoint");
            expectTrue(!sample(0.1002542562, false), "two ordinary steps clear the streak");
        }
    }
    {
        aircon::airflow::HeatingFanSpeedSearch search;
        // Tokyo 05P G4: the outlet stopped contracting, then grew without changing sign.
        aircon::airflow::HeatingOutletDrift drift;
        std::size_t pass = 68;
        for (double change : {0.0116254, 0.0116165, 0.0116228, 0.0116347, 0.0116479})
            expectTrue(!drift.update(pass++, 1, change, 0.001), "wait for sustained drift");
        expectTrue(drift.update(pass, 1, 0.011665, 0.001), "retry at iteration 73");
        expectTrue(!drift.update(pass + 2, 1, 0.012, 0.001), "skipped iteration interrupts drift");
        pass += 2;
        expectTrue(!drift.update(++pass, 2, 0.012, 0.001), "new dominant vertex starts fresh");
        for (int i = 1; i <= 8; ++i) {
            expectTrue(!drift.update(i, 2, 0.02 + i * 0.001, 0.001), "allow initial transients");
        }
        for (int i = 1; i <= 8; ++i)
            expectTrue(!drift.update(20 + i, 2, -0.03, 0.001), "exclude negative changes");
        for (int i = 1; i <= 8; ++i)
            expectTrue(!drift.update(30 + i, 2, i * 0.001, 0.001), "ignore near-tolerance drift");
        expectTrue(!search.rejectTrialSpeed(0.1), "ordinary control owns the fan before handoff");
        for (int i = 0; i < 6; ++i) {
            search.beginIteration();
            search.recordPredictorIncrease();
            search.proposeSpeed(0.2, 0.1, false);
        }
        search.beginIteration();
        auto trial = search.rejectTrialSpeed(0.1);
        expectTrue(trial && std::abs(*trial - 0.15) < 1e-12,
                   "overheating retries between the failed and the solved speed");
        trial = search.proposeSpeed(0.15, 0.09, true);
        expectTrue(trial && std::abs(*trial - 0.125) < 1e-12,
                   "changing minimum-process regime preserves the rejected speed bound");
        trial = search.rejectTrialSpeed(0.125);
        expectTrue(trial && std::abs(*trial - 0.1375) < 1e-12,
                   "a second rejection tightens the bound without using its load");
        trial = search.proposeSpeed(0.1255, 0.09, true);
        expectTrue(trial && *trial == 0.1255, "retain a solved speed at the infeasible boundary");
        expectTrue(!search.rejectTrialSpeed(1.0), "maximum speed cannot be retried");
        search.beginIteration();
        search.beginIteration();
        expectTrue(!search.ownsSpeed(), "control regime change releases the rejected speed bound");
    }
    testAirflowRestoresControlRegime();
    // A new requested temperature must not reuse the preceding overcooling
    // point's small fan speed before its first coupled solve.
    {
        ThermalNetwork thermal;
        VentilationNetwork ventilation;
        auto room = makeNode("ROOM", "normal", 25.0);
        auto node = makeNode("AC", "aircon", 12.0);
        node.model = "DUCT_CENTRAL";
        node.on = true;
        node.in_node = "ROOM";
        node.set_node = "ROOM";
        node.control_mode = AirconControlMode::HumidityPriority;
        node.current_pre_rh = 60;
        node.ac_spec = {{"Q", {{"cooling", {{"rtd", 7.2}}}}},
                        {"V_inner", {{"cooling", {{"dsgn", 0.2}}}}}};
        node.initializeAirconSpec();
        thermal.addNode(room); thermal.addNode(node);
        auto& graph = ventilation.getGraph();
        const auto r = graph.addVertex(room);
        const auto a = graph.addVertex(node);
        EdgeProperties fan;
        fan.type = "fan"; fan.subtype = "aircon";
        fan.flow_rate = 0.02;
        fan.fan_curve_rated = true;
        fan.q_max_rated = 0.2; fan.q1_rated = 0.1;
        fan.p_max_rated = 80; fan.p1_rated = 40;
        fan.q_max = 0.02; fan.q1 = 0.01;
        fan.p_max = 0.8; fan.p1 = 0.4;
        const auto edge = graph.addEdge(r, a, fan);
        TestController controller;
        controller.registerModelForTesting("AC", std::make_unique<FakeAirconModel>(nullptr, nullptr));
        controller.prepareAirflowForSolve(thermal, ventilation);
        expectNear(graph[edge].q_max, 0.2, 1e-12, "new humidity point starts at full fan speed");
        expectNear(graph[edge].p_max, 80, 1e-12, "startup pressure uses rated affinity");
        graph[edge] = fan;
        thermal.getNode("AC").control_mode = AirconControlMode::TemperaturePriority;
        controller.prepareAirflowForSolve(thermal, ventilation);
        expectNear(graph[edge].q_max, 0.02, 1e-12, "temperature-priority warm start is preserved");
    }
    {
        using namespace aircon::operating_point;
        CoolingRequest request;
        request.humidity = true;
        request.latentW = 500;
        expectTrue(request.on(), "humidity-only demand starts cooling without sensible demand");
        expectNear(request.coolingW(), 500, 1e-12, "latent demand participates in minimum-process request");
        request.humidity = false;
        expectTrue(!request.on(), "both fulfilled requests stop equipment");
        request.temperature = true;
        expectTrue(request.on(), "sensible demand persists after humidity is satisfied");
        request.blocked = true;
        expectTrue(!request.on(), "infeasible floor cannot force unreported heating");
        expectTrue(better({0, 0}, {0, 15}), "humidity feasibility is the airflow control objective");
        expectTrue(!better({0, 0}, {0, 0}), "equivalent feasible points retain the first solution");
        expectTrue(better({0, 5}, {2, 0}), "hot room cannot win through lower RH alone");
        // Identical feasible set, different first candidate. A low-power
        // infeasible trial must never displace a feasible operating point.
        for (double firstSpeed : {1., .2, .5}) {
            AirflowSearch reheat;
            reheat.tried.push_back(firstSpeed);
            for (double speed : {.2, .5, .7, 1.}) reheat.enqueue(speed);
            AirflowPoint point{firstSpeed, 27.};
            for (int i = 0; i < 4; ++i) {
                const double watts = point.ratio == .2 ? 10. : point.ratio == 1. ? 900. : 300.;
                const Score score{0., point.ratio == .2 ? .2 : 0., watts};
                const auto next = reheat.nextPoint(score, point, {}, i > 0);
                if (i < 3) expectTrue(next && !reheat.restoring, "all reheat candidates are evaluated");
                if (next) point = *next;
            }
            expectNear(point.ratio, .5, 1e-12, "lowest feasible power, lower speed on tie");
            expectNear(reheat.best.powerW.value(), 300., 1e-12, "order independent reheat power");
        }
        AirflowSearch search;
        search.minimumRatio = 0.2;
        search.tried = {0.2, 0.5};
        search.enqueue(0.0); search.enqueue(0.5); search.enqueue(0.8); search.enqueue(0.8);
        expectTrue(search.pending.size() == 1, "bounded candidate list excludes solved/duplicate points");

        // At fixed duty the air temperature drop varies inversely with flow.
        // Resolve equal relative changes, but never retry the solved endpoints.
        AirflowSearch grid;
        grid.minimumRatio = .1;
        grid.tried = {.1, 1.};
        grid.expand([](double) { return true; });
        const auto low = grid.nextPoint({0., 2.}, {1., 27.}, {}, true);
        expectTrue(low && grid.pending.size() == 2, "three interior airflow candidates");
        expectNear(low->ratio, std::pow(.1, .75), 1e-12, "first low-flow candidate");
        expectNear(grid.pending[0], std::sqrt(.1), 1e-12, "geometric mean airflow");
        expectNear(grid.pending[1] * low->ratio, .1, 1e-12, "equal relative spacing");

        AirflowSearch screened;
        screened.minimumRatio = .1;
        screened.expand([](double speed) { return speed > .3 && speed < .4; });
        expectTrue(screened.pending.size() == 2 && screened.pending.front() == .1,
                   "keep minimum and only potentially wet interior speed");
        AirflowSearch tie;
        tie.enqueue(.6);
        const auto load = tie.nextPoint({0., 0.}, {1., 25.}, {}, false);
        expectTrue(load && !tie.nextPoint({0., .05}, *load, {}, true) && !tie.restoring,
                   "feasible demand command takes precedence over reference");

        // Compare the same fan speed at a warmer command only when the
        // candidate is unnecessarily cold and dry, with no reheat.
        for (const bool warmMeetsTarget : {false, true}) {
            AirflowSearch search;
            const AirflowPoint cold{.3, 25., true, true, false, true};
            const Score coldDry{0., 0., std::nullopt, 2., 1.};
            const auto warm = search.nextPoint(coldDry, cold, cold, true, std::nullopt, 27.);
            expectTrue(warm && warm->ratio == cold.ratio && warm->setpoint == 27. &&
                       !warm->humidityHold && !warm->fanTrialDone, "retry same flow with fresh warm command");
            const Score warmScore{0., warmMeetsTarget ? 0. : 1., std::nullopt, 0., 0.};
            const auto selected = search.nextPoint(warmScore, *warm, cold, true, std::nullopt, 27.);
            expectTrue(warmMeetsTarget ? !selected : (selected && search.restoring &&
                       selected->ratio == cold.ratio && selected->setpoint == cold.setpoint &&
                       selected->humidityHold && selected->fanTrialDone), "keep feasible point on warm retry");
        }
        // A cold start still visits the demand point. An inferior alternative
        // must restore the entire command, including a stopped fan.
        AirflowSearch cold;
        cold.enqueue(.6);
        const AirflowPoint first{.9, 23., false, true, true, true};
        const AirflowPoint trial{1., 25., true, false, false, false};
        const auto demand = cold.nextPoint({0., 0.}, first, trial, false);
        expectTrue(demand && demand->ratio == .6 && demand->on && !cold.restoring, "demand before grid");
        const auto saved = cold.nextPoint({0., 4.}, trial, trial, true);
        expectTrue(saved && cold.restoring && saved->ratio == first.ratio && !saved->on &&
                   saved->setpoint == 23. && saved->humidityHold && saved->capacityLimited &&
                   saved->fanTrialDone, "restore all stored airflow controls");
        for (const bool dry : {false, true}) {
            AirflowSearch fan;
            fan.enqueue(.3);
            const AirflowPoint rated{1., 25., true, true, false, true};
            const auto off = fan.nextPoint({0., 0.}, rated, trial, false, 26.);
            expectTrue(off && !off->on, "test OFF before reducing fan flow");
            const auto reduced = fan.nextPoint({0., 2.}, *off, trial, true);
            expectTrue(reduced && reduced->on && reduced->ratio == .3, "retain demand flow after OFF");
            const auto restore = fan.nextPoint({0., 0.}, *reduced, trial, true,
                                                dry ? std::optional<double>(26.) : std::nullopt);
            expectTrue(dry ? !restore : (restore && restore->on && restore->ratio == 1.),
                       "reduce fan flow only when it does not start the compressor");
        }
        for (const bool meetsTarget : {false, true}) {
            AirflowSearch fan;
            fan.enqueue(.3);
            fan.nextPoint({0., 0.}, trial, trial, false);
            const AirflowPoint mixing{.3, 25., true, true, false, true};
            const auto stop = fan.nextPoint({0., 0.}, mixing, trial, true, 26.);
            expectTrue(fan.stopTested && stop && !stop->on && stop->ratio == 0. && stop->setpoint == 26.,
                       "compare an actual stopped point at the requested temperature");
            const auto next = fan.nextPoint({0., meetsTarget ? 0. : 2.}, *stop, trial, true);
            if (meetsTarget)
                expectTrue(!next, "stop when the room needs no mixing");
            else
                expectTrue(next && fan.restoring && next->ratio == mixing.ratio &&
                           next->on && next->fanTrialDone && next->humidityHold,
                           "restore dry mixing when stopping reopens demand");
        }
    }
    testOppositeModeOutletAircon();
    // 正味流量: 正方向と逆方向の両方があれば direct - reverse
    {
        FlowRateMap flows;
        flows[{"IN", "AC"}] = 0.0;   // スケジュール0の正方向キー
        flows[{"AC", "IN"}] = 0.25;  // 逆向き表現の実流量
        expectNear(aircon::network_utils::getFlowRate(flows, "IN", "AC"), -0.25, 1e-12,
                   "net flow should be direct - reverse");
        expectNear(aircon::network_utils::getFlowRate(flows, "AC", "IN"), 0.25, 1e-12,
                   "opposite query should flip sign of net flow");
    }

    // 還気+吹出の双方向固定流量でも処理風量は還気枝の絶対値
    {
        FlowRateMap loop;
        loop[{"IN", "AC"}] = 0.2;
        loop[{"AC", "IN"}] = 0.2;
        expectNear(aircon::network_utils::getFlowRate(loop, "IN", "AC"), 0.0, 1e-12,
                   "recirculation net flow should cancel");
        expectNear(aircon::network_utils::getAirconProcessFlowRate(loop, "IN", "AC"), 0.2, 1e-12,
                   "process flow should keep return-duct magnitude");
    }

    TwoAirconFixture fixture;
    auto& thermal = fixture.thermal;
    auto& controller = fixture.controller;

    // DUCT_CENTRAL: 処理熱量に応じて風量を補正すること
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        auto& out = thermal.getNode("OUT");
        in.current_t = 20.0;
        b.current_t = 30.0;
        out.current_t = 7.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.outside_node = "OUT";
        b.set_node.clear();
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_requested_pre_temp = 20.0;
        b.current_pre_temp = 20.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}, {"cooling", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.2}}}, {"cooling", {{"dsgn", 0.2}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties e{};
        e.key = "vb_in_b";
        e.unique_id = "vb_in_b";
        e.type = "fixed_flow";
        e.source = "IN";
        e.target = "B";
        e.current_vol = 0.3;
        e.flow_rate = 0.3;
        (void)vg.addEdge(vIn, vB, e);

        FlowRateMap ductFlowRates;
        ductFlowRates[{"IN", "B"}] = 0.3;
        std::ostringstream logs;
        const bool adjusted = controller.checkAndAdjustDuctCentralAirflow(
            thermal, vent, ductFlowRates, logs);
        expectTrue(adjusted, "duct_central airflow should trigger adjustment when flow mismatches load");

        bool found = false;
        double adjustedFlow = 0.0;
        for (auto edge : vg.edges()) {
            const auto src = vg[vg.source(edge)].key;
            const auto dst = vg[vg.target(edge)].key;
            if (src == "IN" && dst == "B") {
                found = true;
                adjustedFlow = vg[edge].current_vol;
                break;
            }
        }
        expectTrue(found, "updated ventilation graph should contain IN->B edge");
        if (found) {
            const double qW = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * 0.3 * (30.0 - 20.0);
            const double targetFlow = 0.2 * std::clamp(qW / (7.2 * 1000.0), 0.0, 1.0);
            expectNear(adjustedFlow, targetFlow, 2e-4, "duct_central target flow should follow Q/Q_rtd * V_dsgn");
        }
    }

    // DUCT_CENTRAL: 吸込と吹出を同じ風量にする（in != out / in == out）
    {
        thermal.addNode(makeNode("SUPPLY", "normal", 22.0));
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 20.0;
        b.current_t = 30.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node.clear();
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_requested_pre_temp = 20.0;
        b.current_pre_temp = 20.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}, {"cooling", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.2}}}, {"cooling", {{"dsgn", 0.2}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        const auto vSupply = vg.addVertex(makeNode("SUPPLY", "normal", 22.0));

        auto addFixed = [&](const std::string& key, auto src, auto dst,
                            const std::string& source, const std::string& target, double vol) {
            EdgeProperties e{};
            e.key = key;
            e.unique_id = key;
            e.type = "fixed_flow";
            e.subtype = "aircon";
            e.source = source;
            e.target = target;
            e.current_vol = vol;
            e.flow_rate = vol;
            (void)vg.addEdge(src, dst, e);
        };
        addFixed("in_b", vIn, vB, "IN", "B", 0.3);
        addFixed("b_supply", vB, vSupply, "B", "SUPPLY", 0.3);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.3;
        std::ostringstream logs;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "duct circuit should adjust both intake and supply");

        double intake = 0.0;
        double supply = 0.0;
        for (auto edge : vg.edges()) {
            const auto src = vg[vg.source(edge)].key;
            const auto dst = vg[vg.target(edge)].key;
            if (src == "IN" && dst == "B") intake = vg[edge].current_vol;
            if (src == "B" && dst == "SUPPLY") supply = vg[edge].current_vol;
        }
        const double qW = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * 0.3 * (30.0 - 20.0);
        const double targetFlow = 0.2 * std::clamp(qW / (7.2 * 1000.0), 0.0, 1.0);
        expectNear(intake, targetFlow, 2e-4, "intake flow follows target");
        expectNear(supply, targetFlow, 2e-4, "supply flow matches intake");
        expectNear(supply, intake, 1e-12, "intake and supply share the same signed magnitude");

        // 吸込枝は目標のまま、吹出だけ戻しても吹出を再同期する
        for (auto edge : vg.edges()) {
            if (vg[vg.source(edge)].key == "B" && vg[vg.target(edge)].key == "SUPPLY") {
                vg[edge].current_vol = 0.3;
                vg[edge].flow_rate = 0.3;
            }
        }
        flows[{"IN", "B"}] = intake;
        std::ostringstream logsSupplyOnly;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsSupplyOnly),
                   "stale supply should still be corrected when intake already matches");
        double intakeAfter = 0.0;
        double supplyAfter = 0.0;
        for (auto edge : vg.edges()) {
            const auto src = vg[vg.source(edge)].key;
            const auto dst = vg[vg.target(edge)].key;
            if (src == "IN" && dst == "B") intakeAfter = vg[edge].current_vol;
            if (src == "B" && dst == "SUPPLY") supplyAfter = vg[edge].current_vol;
        }
        expectTrue(std::abs(supplyAfter - 0.3) > 1e-6, "stale supply must leave the original vol");
        expectNear(supplyAfter, intakeAfter, 1e-12, "stale supply resynced to intake");
    }

    // DUCT_CENTRAL: ファン枝があるときは vol を書かず、定格 PQ を λ と λ² で縮める
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 20.0;
        b.current_t = 30.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node.clear();
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_requested_pre_temp = 20.0;
        b.current_pre_temp = 20.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}, {"cooling", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.2}}}, {"cooling", {{"dsgn", 0.2}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        const auto vSupply = vg.addVertex(makeNode("SUPPLY", "normal", 22.0));

        EdgeProperties fan{};
        fan.key = "in_b";
        fan.unique_id = "in_b";
        fan.type = "fan";
        fan.subtype = "aircon";
        fan.source = "IN";
        fan.target = "B";
        fan.p_max = 80.0;
        fan.p1 = 40.0;
        fan.q1 = 0.1;
        fan.q_max = 0.2;
        fan.fan_curve_rated = true;
        fan.p_max_rated = 80.0;
        fan.p1_rated = 40.0;
        fan.q1_rated = 0.1;
        fan.q_max_rated = 0.2;
        (void)vg.addEdge(vIn, vB, fan);

        EdgeProperties loss{};
        loss.key = "b_supply";
        loss.unique_id = "b_supply";
        loss.type = "pressure_loss";
        loss.subtype = "aircon";
        loss.source = "B";
        loss.target = "SUPPLY";
        loss.area = 0.05;
        loss.k_total = 1.0;
        (void)vg.addEdge(vB, vSupply, loss);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.2;
        std::ostringstream logs;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "fan affinity should update when speed ratio is below 1");

        double qMax = -1.0;
        double pMax = -1.0;
        bool lossUnchanged = false;
        for (auto edge : vg.edges()) {
            const auto src = vg[vg.source(edge)].key;
            const auto dst = vg[vg.target(edge)].key;
            if (src == "IN" && dst == "B") {
                qMax = vg[edge].q_max;
                pMax = vg[edge].p_max;
                expectTrue(!vg[edge].has_prescribed_vol, "fan branch must not carry prescribed vol");
            }
            if (src == "B" && dst == "SUPPLY") {
                lossUnchanged = vg[edge].type == "pressure_loss" && vg[edge].k_total == 1.0;
            }
        }
        const double qW = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * 0.2 * (30.0 - 20.0);
        const double lambda = std::clamp((0.2 * std::clamp(qW / (7.2 * 1000.0), 0.0, 1.0)) / 0.2, 0.0, 1.0);
        const double appliedLambda = 0.5 * (1.0 + lambda);
        expectNear(qMax, 0.2 * appliedLambda, 1e-6, "fan q_max scales with damped speed ratio");
        expectNear(pMax, 80.0 * appliedLambda * appliedLambda, 1e-6, "fan pressure follows damped affinity square");
        expectTrue(lossUnchanged, "pressure_loss connector is not overwritten");

        // The pressure-network flow can match the target with a stale P-Q curve.
        b.set_node = "IN";
        b.required_heat_w = 7200.0;
        setenv("VTSIMNX_BETA_DUCT_NEWTON", "0", 1);
        expectTrue(!controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "opt-out preserves matched-flow shortcut");
        unsetenv("VTSIMNX_BETA_DUCT_NEWTON");
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "matched flow must still check the settled heating command");
        unsetenv("VTSIMNX_BETA_COUPLING");
        b.set_node.clear();
        b.required_heat_w = 0.0;
    }

    // A provisional heating solve may need more fan speed before inner convergence.
    {
        ThermalNetwork trial;
        trial.addNode(makeNode("ROOM", "normal", 20.0));
        expectTrue(trial.nodeGroups().aircons.empty(), "no units before aircon insertion");
        const auto ac = trial.addNode(makeNode("AC", "aircon", 150.0));
        auto& node = trial.getGraph()[ac];
        node.on = true;
        node.model = "DUCT_CENTRAL";
        node.current_mode = AirconRequestedMode::Heating;
        node.set_node = "ROOM";
        node.in_node = "ROOM";
        node.current_requested_pre_temp = 20.0;
        node.required_heat_w = 3600.0;
        node.aircon_control_state = AirconControlState::SetpointControlled;
        node.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.2}}}}},
        };
        node.ac_spec["Q"]["cooling"]["rtd"] = 6.0;
        node.ac_spec["V_inner"]["cooling"]["dsgn"] = 0.2;
        node.initializeAirconSpec();
        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        auto room = vg.addVertex(makeNode("ROOM", "normal", 20.0));
        auto supply = vg.addVertex(makeNode("AC", "aircon", 20.0));
        EdgeProperties fan{};
        fan.type = "fan";
        fan.subtype = "aircon";
        fan.fan_curve_rated = true;
        fan.p_max_rated = 80.0;
        fan.p1_rated = 40.0;
        fan.q1_rated = 0.1;
        fan.q_max_rated = 0.2;
        fan.p_max = 0.8;
        fan.p1 = 0.4;
        fan.q1 = 0.01;
        fan.q_max = 0.02;
        const auto edge = vg.addEdge(room, supply, fan);
        std::ostringstream logs;
        const auto update = [&]() {
            return aircon::airflow::increaseAirflowForCoupledSolve(vent, trial, logs, true);
        };
        const auto correctFan = [&](double requested, double ratioTol = aircon::airflow::kFanTrialRatioTol) {
            return aircon::airflow::updateDuctCentralFanAffinity(
                vent, node, OperationMode::Heating, 0.2 * requested,
                {ratioTol, aircon::airflow::kCircuitFlowTolM3s, aircon::airflow::FanSpeedUpdate::Damped});
        };
        setenv("VTSIMNX_BETA_DUCT_NEWTON", "0", 1);
        expectTrue(!correctFan(0.1009), "trial keeps the rated-curve tolerance");
        expectTrue(!correctFan(0.100005, aircon::airflow::kFanRatioTol),
                   "settled curve accepts a residual within final tolerance");
        expectTrue(correctFan(0.10009, aircon::airflow::kFanRatioTol),
                   "settled curve rejects a residual only within trial tolerance");
        vg[edge] = fan;
        unsetenv("VTSIMNX_BETA_DUCT_NEWTON");
        expectTrue(!correctFan(0.100005, aircon::airflow::kFanRatioTol), "default final tolerance");
        expectTrue(correctFan(0.1009), "default refines the low-speed curve");
        expectNear(vg[edge].p_max, 80 * 0.10045 * 0.10045, 1e-12, "default pressure affinity");
        vg[edge] = fan;
        for (const char* mode : {"sequential_hvac", "newton_hvac", "auto_hvac"}) {
            setenv("VTSIMNX_BETA_COUPLING", mode, 1);
            expectTrue(!correctFan(0.100005, aircon::airflow::kFanRatioTol),
                       "beta also accepts a residual within final tolerance");
            expectTrue(correctFan(0.10009, aircon::airflow::kFanRatioTol),
                       "beta also requires the stricter final curve match");
            vg[edge] = fan;
            expectTrue(!correctFan(0.10009), "small low-load trial residual is accepted");
            expectTrue(correctFan(0.1009), "large relative residual needs another solve");
            expectNear(vg[edge].q_max, 0.2 * 0.10045, 1e-12, "low-speed damping");
            expectNear(vg[edge].p_max, 80 * 0.10045 * 0.10045, 1e-12, "low-speed pressure affinity");
            vg[edge] = fan;
            node.current_pre_temp = node.current_requested_pre_temp;
            node.control_mode = AirconControlMode::TemperaturePriority;
            node.required_heat_w = 7200.0 * 0.1009;
            aircon::airflow::HeatSpeedTrial smallIncrease;
            expectTrue(smallIncrease.correct(vent, trial, nullptr), "small upward trial before outer solve");
            expectNear(vg[edge].q_max, 0.2 * 0.1009, 1e-12, "trial follows the load command");
            expectTrue(!smallIncrease.correct(vent, trial, nullptr), "same request needs no further trial");
            aircon::airflow::HeatSpeedTrial extra;
            extra.passes = 2;
            node.required_heat_w = 7200.0 * 0.1015;
            expectTrue(extra.correct(vent, trial, nullptr), "beta permits a third load correction");
            node.required_heat_w = 7200.0 * 0.1021;
            expectTrue(!extra.correct(vent, trial, nullptr), "no fourth correction");
            expectNear(vg[edge].q_max, 0.2 * 0.1015, 1e-12, "third curve retained");
            vg[edge] = fan;
            node.required_heat_w = 3600.0;
            aircon::airflow::HeatSpeedTrial largeIncrease;
            expectTrue(!largeIncrease.correct(vent, trial, nullptr), "large increase stays with predictor");

            // The flow residual alone passes at 0.8, but the pressure
            // residual is 0.00096036 of rated, above 0.0008006.
            expectTrue(update(), "predictor can raise the operating speed");
            node.required_heat_w = 7200.0 * 0.8;
            expectTrue(update(), "predictor raises the fan to 80 percent");
            node.required_heat_w = 7200.0 * 0.8006;
            expectTrue(!update(), "small increase stays below the predictor threshold");
            aircon::airflow::HeatSpeedTrial pressure;
            expectTrue(!pressure.correct(vent, trial, nullptr), "legacy speed tolerance unchanged");
            setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1", 1);
            expectTrue(pressure.correct(vent, trial, nullptr), "pressure residual requires a trial");
            expectNear(vg[edge].q_max, 0.2 * 0.8006, 1e-12, "fan free delivery");
            expectNear(vg[edge].q1, 0.1 * 0.8006, 1e-12, "fan knee flow");
            expectNear(vg[edge].p_max, 80 * 0.8006 * 0.8006, 1e-12, "fan shutoff pressure");
            expectNear(vg[edge].p1, 40 * 0.8006 * 0.8006, 1e-12, "fan knee pressure");
            expectTrue(!correctFan(0.8006), "outer control accepts the same fan curve");
            aircon::airflow::HeatSpeedTrial late;
            late.lateCorrection = true;
            node.required_heat_w = 7200.0 * 0.7;
            expectTrue(!late.correct(vent, trial, nullptr), "large late reduction stays with outer search");
            node.required_heat_w = 7200.0 * 0.798;
            expectTrue(late.correct(vent, trial, nullptr), "small late reduction follows heat balance");
            expectTrue(!correctFan(0.798), "reduced curve also satisfies outer control");
            unsetenv("VTSIMNX_BETA_HVAC_CONSTRAINTS");
            vg[edge] = fan;
        }
        unsetenv("VTSIMNX_BETA_COUPLING");
        aircon::airflow::HeatSpeedTrial ordinary;
        ordinary.passes = 2;
        node.required_heat_w = 7200.0 * 0.09;
        expectTrue(!ordinary.correct(vent, trial, nullptr), "default retains two corrections");
        node.required_heat_w = 3600.0;
        expectTrue(update(), "heating candidate increases stale minimum fan speed");
        expectNear(vg[edge].q_max, 0.1, 1e-12, "half rated load requests half fan speed");
        expectNear(vg[edge].p_max, 20.0, 1e-12, "fan pressure follows affinity square");
        expectNear(node.current_t, 150.0, 1e-12, "fan predictor does not clamp the thermal candidate");
        expectTrue(!update(), "unchanged fan must not request another retry");
        expectTrue(!aircon::airflow::retryCoolingFan(vent, trial), "leave heating trials alone");
        node.current_mode = AirconRequestedMode::Cooling;
        expectTrue(aircon::airflow::retryCoolingFan(vent, trial), "retry divergent cooling trial");
        expectNear(vg[edge].q_max, 0.15, 1e-12, "bisect remaining speed range");
        expectNear(vg[edge].p_max, 45, 1e-12, "preserve affinity law on retry");
        node.current_mode = AirconRequestedMode::Heating;
        node.required_heat_w = 2000.0;
        expectTrue(!update(), "inner predictor never reduces fan speed");
        node.required_heat_w = 72000.0;
        expectTrue(update(), "large demand can reach rated fan speed");
        expectNear(vg[edge].q_max, 0.2, 1e-12, "predictor never exceeds rated fan speed");

        vg[edge] = fan;
        node.required_heat_w = 3600.0;
        node.aircon_control_state = AirconControlState::CapacityLimited;
        expectTrue(!update(), "capacity bracket keeps its fan fixed");
        node.aircon_control_state = AirconControlState::Off;
        expectTrue(update(), "preset ON can precede the outer control state update");
        vg[edge] = fan;
        node.aircon_control_state = AirconControlState::SetpointControlled;
        node.on = false;
        expectTrue(!update(), "OFF unit does not increase fan");
        node.on = true;
        node.current_mode = AirconRequestedMode::Cooling;
        expectTrue(!update(), "cooling with a heating load is left to ON/OFF control");
        node.current_mode = AirconRequestedMode::Heating;
        node.required_heat_w = -3600.0;
        expectTrue(!update(), "opposite load sign is left to ON/OFF control");
        node.required_heat_w = std::numeric_limits<double>::quiet_NaN();
        expectTrue(!update(), "non-finite load does not change fan");
        node.current_mode = AirconRequestedMode::Auto;
        node.required_heat_w = -3600.0;
        expectTrue(update(), "AUTO negative load selects cooling");
        expectNear(vg[edge].q_max, 0.12, 1e-12, "AUTO uses cooling rating");
        vg[edge] = fan;
        node.required_heat_w = 3600.0;
        expectTrue(update(), "AUTO positive load selects heating");
        expectNear(vg[edge].q_max, 0.1, 1e-12, "AUTO uses heating rating");
        vg[edge] = fan;
        node.current_mode = AirconRequestedMode::Heating;
        node.required_heat_w = 3600.0;
        node.aircon_step.aircon_min_process_hold = true;
        expectTrue(update(), "ON/OFF hold must not freeze the fan below the required load");
        expectNear(vg[edge].q_max, 0.1, 1e-12, "held unit still follows increasing load");
        node.aircon_step.aircon_min_process_hold = false;
        // A load that falls as fan speed rises has a known fixed point.
        // Undamped updates have slope -1.25 and oscillate; damping must solve
        // the original equation, without accepting the smaller applied step.
        vg[edge] = fan;
        bool fanConverged = false;
        for (int iter = 0; iter < 100; ++iter) {
            const double ratio = vg[edge].q_max / fan.q_max_rated;
            const double targetFlow = 0.2 * (4500.0 - 9000.0 * ratio) / 7200.0;
            if (!aircon::airflow::updateDuctCentralFanAffinity(
                    vent, node, OperationMode::Heating, targetFlow,
                    {1e-3, aircon::airflow::kCircuitFlowTolM3s, aircon::airflow::FanSpeedUpdate::Damped})) {
                fanConverged = true;
                break;
            }
        }
        expectTrue(fanConverged, "fan/load feedback converges within its iteration budget");
        expectNear(vg[edge].q_max / fan.q_max_rated, 4500.0 / 16200.0, 1e-3,
                   "damped fan solves the unchanged load/flow fixed point");

        vg[edge] = fan;
        aircon::airflow::FanSpeedFixedPoint fixedPoint;
        int secantUpdates = 0;
        for (; secantUpdates < 100; ++secantUpdates) {
            const double ratio = vg[edge].q_max / fan.q_max_rated;
            const double targetFlow = 0.2 * (4500.0 - 9000.0 * ratio) / 7200.0;
            if (!aircon::airflow::updateDuctCentralFanAffinity(
                    vent, node, OperationMode::Heating, targetFlow,
                    {1e-3, aircon::airflow::kCircuitFlowTolM3s, aircon::airflow::FanSpeedUpdate::Damped, nullptr, &fixedPoint})) break;
        }
        expectTrue(secantUpdates <= 4, "secant updates settle within a few iterations");
        expectNear(vg[edge].q_max / fan.q_max_rated, 4500.0 / 16200.0, 1e-3,
                   "secant fan solves the same load/flow fixed point");

        aircon::airflow::HeatingFanSpeedSearch search;
        vg[edge] = fan;
        for (int i = 0; i < 6; ++i) {
            search.beginIteration();
            node.required_heat_w = 3600.0 + i * 72.0;
            expectTrue(aircon::airflow::increaseAirflowForCoupledSolve(vent, trial, logs, true, &search),
                       "predictor increases the fan before ownership transfers");
            expectTrue(aircon::airflow::updateDuctCentralFanAffinity(
                           vent, node, OperationMode::Heating, 0.04,
                           {1e-3, aircon::airflow::kCircuitFlowTolM3s, aircon::airflow::FanSpeedUpdate::Damped, &search}),
                       "outer correction reduces the fan");
        }
        expectTrue(search.ownsSpeed(), "opposing P-Q updates transfer speed ownership");
        expectNear(vg[edge].q_max, 0.04, 1e-12, "search applies the next fan speed without damping");
        search.beginIteration();
        node.required_heat_w = 7200.0;
        expectTrue(!aircon::airflow::increaseAirflowForCoupledSolve(vent, trial, logs, true, &search),
                   "predictor cannot overwrite the trial during the coupled solve");
        expectNear(vg[edge].q_max, 0.04, 1e-12, "trial P-Q curve survives the predictor");
        const auto retryOverheated = [&]() {
            return aircon::airflow::retryHeatingFan(vent, trial, 120.0, search, logs);
        };
        {
            VentilationNetwork ducts;
            auto& g = ducts.getGraph();
            auto unit = g.addVertex(makeNode("AC", "aircon", 48.32));
            auto out = g.addVertex(makeNode("OUT", "normal", 48.32));
            auto inlet = g.addVertex(makeNode("IN", "normal", 20.0));
            auto e = g.addEdge(inlet, unit, vg[edge]);
            EdgeProperties duct{};
            duct.type = "pressure_loss";
            duct.subtype = "aircon";
            auto link = g.addEdge(unit, out, duct);
            auto owned = search;
            node.current_t = 48.32;
            const auto retryDrift = [&](const std::string& key) {
                return aircon::airflow::retryHeatingFan(ducts, trial, 120.0, owned, logs, &key);
            };
            g[e].current_enabled = false;
            expectTrue(!retryDrift("OUT"), "ignore disabled fan");
            g[e].current_enabled = true;
            g[link].current_enabled = false;
            expectTrue(!retryDrift("OUT"), "ignore inactive outlet");
            g[link].current_enabled = true;
            expectTrue(!retryDrift("ROOM"), "an unrelated room cannot reject the trial");
            node.current_mode = AirconRequestedMode::Cooling;
            expectTrue(!retryDrift("OUT"), "no heating retry during cooling");
            node.current_mode = AirconRequestedMode::Heating;
            node.aircon_control_state = AirconControlState::CapacityLimited;
            expectTrue(!retryDrift("OUT"), "leave capacity search unchanged");
            node.aircon_control_state = AirconControlState::SetpointControlled;
            expectNear(g[e].q_max, 0.04, 1e-12, "ignored trials preserve the curve");
            expectTrue(retryDrift("OUT"), "retry a drifting heating outlet below the thermal limit");
            expectTrue(g[e].q_max > 0.04 && g[e].q_max < fan.q_max_rated, "bounded higher speed");
            expectNear(node.current_t, 48.32, 1e-12, "do not clamp outlet temperature");
        }
        node.current_t = 100.0;
        expectTrue(!retryOverheated(), "a valid-temperature trial stays with normal speed search");
        node.current_t = 150.0;
        node.aircon_control_state = AirconControlState::CapacityLimited;
        expectTrue(!retryOverheated(), "a capacity trial retains its fixed fan");
        node.aircon_control_state = AirconControlState::SetpointControlled;
        expectTrue(retryOverheated(), "an overheated owned trial retries at a higher fan speed");
        expectTrue(vg[edge].q_max > 0.04 && vg[edge].q_max < fan.q_max_rated &&
                   search.ownsSpeed(), "retry keeps the fan under the same bounded search");
        expectNear(node.current_t, 150.0, 1e-12, "retry cannot turn a rejected temperature into an accepted one");

        node.required_heat_w = 3600.0;
        vg[edge].type = "fixed_flow";
        vg[edge].current_vol = 0.02;
        expectTrue(update(), "fixed-flow equipment also retries a growing load");
        expectNear(vg[edge].current_vol, 0.1, 1e-12, "fixed-flow path follows the same target");
        expectTrue(!update(), "unchanged fixed flow needs no retry");
        node.current_mode = AirconRequestedMode::Cooling;
        node.required_heat_w = -3600.0;
        node.ac_spec["Q"]["cooling"] = node.ac_spec["Q"]["heating"];
        node.ac_spec["V_inner"]["cooling"] = node.ac_spec["V_inner"]["heating"];
        node.initializeAirconSpec();
        vg[edge].current_vol = 0.02;
        expectTrue(update(), "cooling fixed flow retries a growing negative load");
        expectNear(vg[edge].current_vol, 0.1, 1e-12, "cooling target uses load magnitude");
        vg[edge] = fan;
        expectTrue(aircon::airflow::retryCoolingFan(vent, trial), "one AC among normal nodes");
        trial.addNode(makeNode("OTHER", "aircon", 25.0));
        expectTrue(!aircon::airflow::retryCoolingFan(vent, trial), "second AC excludes single-unit retry");
        vg[edge] = fan;
        expectTrue(update(), "predictor still handles the active unit in a multi-unit network");
    }

    // DUCT_CENTRAL: in == out のループでも吹出を逆符号にしない
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 20.0;
        b.current_t = 30.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node.clear();
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}, {"cooling", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.2}}}, {"cooling", {{"dsgn", 0.2}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties ret{};
        ret.key = "in_b_loop";
        ret.unique_id = "in_b_loop";
        ret.type = "fixed_flow";
        ret.subtype = "aircon";
        ret.source = "IN";
        ret.target = "B";
        ret.current_vol = 0.3;
        ret.flow_rate = 0.3;
        (void)vg.addEdge(vIn, vB, ret);
        EdgeProperties sup{};
        sup.key = "b_in_loop";
        sup.unique_id = "b_in_loop";
        sup.type = "fixed_flow";
        sup.subtype = "aircon";
        sup.source = "B";
        sup.target = "IN";
        sup.current_vol = 0.3;
        sup.flow_rate = 0.3;
        (void)vg.addEdge(vB, vIn, sup);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.3;
        std::ostringstream logs;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "same-room duct loop should adjust");
        double intake = 0.0;
        double supply = 0.0;
        for (auto edge : vg.edges()) {
            const auto src = vg[vg.source(edge)].key;
            const auto dst = vg[vg.target(edge)].key;
            if (src == "IN" && dst == "B") intake = vg[edge].current_vol;
            if (src == "B" && dst == "IN") supply = vg[edge].current_vol;
        }
        expectTrue(intake > 0.0 && supply > 0.0, "loop intake and supply stay positive");
        expectNear(supply, intake, 1e-12, "same-room supply matches intake and is not negated");
    }

    // DUCT_CENTRAL + CapacityLimited: 計測熱が落ちても Q_max 基準の風量を維持（0 縮小防止）
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        auto& out = thermal.getNode("OUT");
        in.current_t = 20.0;
        // 風量を下げたあとに計測熱が小さく見える状況を模擬（ΔT はそのまま）
        b.current_t = 25.0;
        out.current_t = 7.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.outside_node = "OUT";
        b.set_node.clear();
        b.aircon_control_state = AirconControlState::CapacityLimited;
        b.current_pre_temp = 15.4;
        b.current_requested_pre_temp = 20.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}, {"max", 3.867}}}, {"cooling", {{"rtd", 7.2}, {"max", 3.867}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.28}}}, {"cooling", {{"dsgn", 0.28}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties e{};
        e.key = "vb_in_b_cap";
        e.unique_id = "vb_in_b_cap";
        e.type = "fixed_flow";
        e.source = "IN";
        e.target = "B";
        e.current_vol = 0.28;
        e.flow_rate = 0.28;
        (void)vg.addEdge(vIn, vB, e);

        FlowRateMap ductFlowRates;
        ductFlowRates[{"IN", "B"}] = 0.28;
        std::ostringstream logs1;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, ductFlowRates, logs1),
                   "capacity-limited duct flow should adjust once from Q_max");

        double flowAfterFirst = 0.0;
        for (auto edge : vg.edges()) {
            if (vg[vg.source(edge)].key == "IN" && vg[vg.target(edge)].key == "B") {
                flowAfterFirst = vg[edge].current_vol;
                break;
            }
        }
        const double expectedFromQmax = 0.28 * std::clamp(3867.0 / 7200.0, 0.0, 1.0);
        expectNear(flowAfterFirst, expectedFromQmax, 2e-4,
                   "capacity-limited duct flow should follow Q_max/Q_rtd * V_dsgn");

        // 再計算後に計測熱が減ったように見える（流量マップを縮小）しても、目標風量は変わらない
        ductFlowRates[{"IN", "B"}] = flowAfterFirst;
        b.current_t = 20.0 + (25.0 - 20.0) * (flowAfterFirst / 0.28);  // ΔT 維持気味でも Q∝V
        std::ostringstream logs2;
        const bool adjustedAgain =
            controller.checkAndAdjustDuctCentralAirflow(thermal, vent, ductFlowRates, logs2);
        expectTrue(!adjustedAgain,
                   "second duct adjust must not chase measured Q after capacity-limited target is set");

        double flowAfterSecond = flowAfterFirst;
        for (auto edge : vg.edges()) {
            if (vg[vg.source(edge)].key == "IN" && vg[vg.target(edge)].key == "B") {
                flowAfterSecond = vg[edge].current_vol;
                break;
            }
        }
        expectNear(flowAfterSecond, flowAfterFirst, 1e-12,
                   "duct flow must stay at Q_max-based target (no collapse toward 0)");
    }

    // 要求設定未達（CapacityLimited 解除後）でも Q_max 風量を維持する
    {
        thermal.addNode(makeNode("ROOM_UNMET", "normal", 16.0));
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        auto& out = thermal.getNode("OUT");
        auto& room = thermal.getNode("ROOM_UNMET");
        in.current_t = 16.0;
        b.current_t = 18.0;  // 小さいΔT → 計測熱は小さい
        out.current_t = 5.0;
        room.current_t = 16.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node = "ROOM_UNMET";
        b.outside_node = "OUT";
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_pre_temp = 20.0;
        b.current_requested_pre_temp = 20.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}, {"max", 3.867}}}, {"cooling", {{"rtd", 7.2}, {"max", 3.867}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.28}}}, {"cooling", {{"dsgn", 0.28}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties e{};
        e.key = "vb_unmet";
        e.unique_id = "vb_unmet";
        e.type = "fixed_flow";
        e.source = "IN";
        e.target = "B";
        e.current_vol = 0.01;
        e.flow_rate = 0.01;
        (void)vg.addEdge(vIn, vB, e);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.01;
        std::ostringstream logs;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "unmet setpoint should restore duct flow from Q_max");
        double adjustedFlow = 0.0;
        for (auto edge : vg.edges()) {
            if (vg[vg.source(edge)].key == "IN" && vg[vg.target(edge)].key == "B") {
                adjustedFlow = vg[edge].current_vol;
                break;
            }
        }
        const double expectedFromQmax = 0.28 * std::clamp(3867.0 / 7200.0, 0.0, 1.0);
        expectNear(adjustedFlow, expectedFromQmax, 2e-4,
                   "unmet room should use Q_max-based duct flow");
    }

    // ON+set_node で設定を保持できているときは室負荷で風量を決める。
    // 計測コイル熱で追従すると V∝Q∝V で縮小するので使わない。
    {
        thermal.addNode(makeNode("ROOM_FIXED", "normal", 20.0));
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        auto& out = thermal.getNode("OUT");
        auto& room = thermal.getNode("ROOM_FIXED");
        in.current_t = 20.0;
        b.current_t = 21.0;  // 小さいΔT → 計測熱は小さい
        out.current_t = 5.0;
        room.current_t = 20.0;  // fixed-row で設定どおり
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node = "ROOM_FIXED";
        b.outside_node = "OUT";
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_pre_temp = 20.0;
        b.current_requested_pre_temp = 20.0;
        b.required_heat_w = 1800.0;  // 部分負荷。計測熱より大きく、Q_max より小さい
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}, {"max", 3.867}}}, {"cooling", {{"rtd", 7.2}, {"max", 3.867}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.28}}}, {"cooling", {{"dsgn", 0.28}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties e{};
        e.key = "vb_fixed";
        e.unique_id = "vb_fixed";
        e.type = "fixed_flow";
        e.source = "IN";
        e.target = "B";
        e.current_vol = 0.28;
        e.flow_rate = 0.28;
        (void)vg.addEdge(vIn, vB, e);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.28;
        std::ostringstream logs1;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs1),
                   "setpoint-held duct flow should adjust from required heat");
        double flowAfterFirst = 0.0;
        for (auto edge : vg.edges()) {
            if (vg[vg.source(edge)].key == "IN" && vg[vg.target(edge)].key == "B") {
                flowAfterFirst = vg[edge].current_vol;
                break;
            }
        }
        const double expectedFromLoad = 0.28 * std::clamp(1800.0 / 7200.0, 0.0, 1.0);
        expectNear(flowAfterFirst, expectedFromLoad, 2e-4,
                   "setpoint-held duct flow should follow |Qreq|/Q_rtd * V_dsgn");

        flows[{"IN", "B"}] = flowAfterFirst;
        b.current_t = 20.0 + (21.0 - 20.0) * (flowAfterFirst / 0.28);
        std::ostringstream logs2;
        std::vector<AirconStateProposal> proposals;
        expectTrue(!controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs2, &proposals),
                   "setpoint-held duct must not chase measured Q on second call");
        expectTrue(proposals.empty(), "stable duct flow emits no recompute proposal");
    }

    // 室負荷が無い設定固定は Q_max に戻し、計測熱では縮小しない
    {
        thermal.addNode(makeNode("ROOM_FIXED_FALLBACK", "normal", 20.0));
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 20.0;
        b.current_t = 21.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node = "ROOM_FIXED_FALLBACK";
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_pre_temp = 20.0;
        b.current_requested_pre_temp = 20.0;
        b.required_heat_w = std::numeric_limits<double>::quiet_NaN();
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}, {"max", 3.867}}}, {"cooling", {{"rtd", 7.2}, {"max", 3.867}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.28}}}, {"cooling", {{"dsgn", 0.28}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties e{};
        e.key = "vb_fixed_fb";
        e.unique_id = "vb_fixed_fb";
        e.type = "fixed_flow";
        e.source = "IN";
        e.target = "B";
        e.current_vol = 0.28;
        e.flow_rate = 0.28;
        (void)vg.addEdge(vIn, vB, e);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.28;
        std::ostringstream logs;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "missing room load should fall back to Q_max");
        double adjustedFlow = 0.0;
        for (auto edge : vg.edges()) {
            if (vg[vg.source(edge)].key == "IN" && vg[vg.target(edge)].key == "B") {
                adjustedFlow = vg[edge].current_vol;
                break;
            }
        }
        const double expectedFromQmax = 0.28 * std::clamp(3867.0 / 7200.0, 0.0, 1.0);
        expectNear(adjustedFlow, expectedFromQmax, 2e-4,
                   "missing room load uses Q_max-based duct flow");
    }

    // 設定維持: 負荷0→風量0、定格以上→設計風量、冷房は絶対値、Q_max で頭打ち
    {
        thermal.addNode(makeNode("ROOM_ENDS", "normal", 22.0));
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        auto& room = thermal.getNode("ROOM_ENDS");
        in.current_t = 22.0;
        b.current_t = 24.0;
        room.current_t = 22.0;
        b.current_mode = AirconRequestedMode::Cooling;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node = "ROOM_ENDS";
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_pre_temp = 22.0;
        b.current_requested_pre_temp = 22.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}, {"max", 3.867}}}, {"cooling", {{"rtd", 7.2}, {"max", 3.867}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.28}}}, {"cooling", {{"dsgn", 0.28}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        const auto vSupply = vg.addVertex(makeNode("SUPPLY_ENDS", "normal", 18.0));
        auto addFixed = [&](const std::string& key, auto src, auto dst,
                            const std::string& source, const std::string& target, double vol) {
            EdgeProperties e{};
            e.key = key;
            e.unique_id = key;
            e.type = "fixed_flow";
            e.subtype = "aircon";
            e.source = source;
            e.target = target;
            e.current_vol = vol;
            e.flow_rate = vol;
            (void)vg.addEdge(src, dst, e);
        };
        addFixed("ends_in", vIn, vB, "IN", "B", 0.2);
        addFixed("ends_out", vB, vSupply, "B", "SUPPLY_ENDS", 0.2);

        auto readPair = [&](double& intake, double& supply) {
            intake = 0.0;
            supply = 0.0;
            for (auto edge : vg.edges()) {
                const auto src = vg[vg.source(edge)].key;
                const auto dst = vg[vg.target(edge)].key;
                if (src == "IN" && dst == "B") intake = vg[edge].current_vol;
                if (src == "B" && dst == "SUPPLY_ENDS") supply = vg[edge].current_vol;
            }
        };

        b.required_heat_w = 0.0;
        FlowRateMap flows;
        flows[{"IN", "B"}] = 0.2;
        std::ostringstream logsZero;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsZero),
                   "zero room load should zero duct flow");
        double intake = 0.0;
        double supply = 0.0;
        readPair(intake, supply);
        expectNear(intake, 0.0, 1e-12, "zero load intake is 0");
        expectNear(supply, 0.0, 1e-12, "zero load supply is 0");

        // 冷房の負号負荷は絶対値。Q_max が定格以上なら、定格以上の負荷は設計風量。
        b.ac_spec["Q"]["cooling"]["max"] = 9.0;
        b.initializeAirconSpec();
        b.required_heat_w = -9000.0;
        flows[{"IN", "B"}] = 0.0;
        std::ostringstream logsMax;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsMax),
                   "load at rating should raise duct flow to design");
        readPair(intake, supply);
        expectNear(intake, 0.28, 2e-4, "cooling |Qreq| at Q.rtd uses V_dsgn");
        expectNear(supply, 0.28, 2e-4, "design flow is applied to supply too");

        // Q_max が定格未満のとき、室負荷が上限を超えても Q_max/Q_rtd * V_dsgn で止める
        b.ac_spec["Q"]["cooling"]["max"] = 3.867;
        b.initializeAirconSpec();
        b.required_heat_w = -5000.0;
        flows[{"IN", "B"}] = 0.28;
        std::ostringstream logsCap;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsCap),
                   "room load above Q_max should clamp duct flow");
        readPair(intake, supply);
        const double expectedClamp = 0.28 * std::clamp(3867.0 / 7200.0, 0.0, 1.0);
        expectNear(intake, expectedClamp, 2e-4, "room load is clamped to Q_max");
        expectNear(supply, expectedClamp, 2e-4, "clamped flow matches on supply");

        // カタログ Q.min だけでは風量床をかけない。明示 min_process が無ければ既定 10% of Q.rtd。
        b.current_mode = AirconRequestedMode::Heating;
        b.vol_zero = 0.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"min", 2.7}, {"rtd", 7.2}}}, {"cooling", {{"min", 2.7}, {"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.36}}}, {"cooling", {{"dsgn", 0.36}}}}},
        };
        b.initializeAirconSpec();
        b.required_heat_w = 160.0;
        flows[{"IN", "B"}] = 0.16;
        std::ostringstream logsDefaultMin;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsDefaultMin),
                   "default min_process floor should apply without explicit min_process");
        readPair(intake, supply);
        const double expectedDefaultMin = 0.36 * 0.1;  // 10% of Q.rtd
        expectNear(intake, expectedDefaultMin, 2e-4, "small load floors at 10% of Q.rtd by default");
        expectNear(supply, expectedDefaultMin, 2e-4, "default min flow matches on supply");
        expectTrue(logsDefaultMin.str().find("最低風量維持") != std::string::npos,
                   "default min-flow hold should be logged");

        // 明示 min_process があるとき、その以下の負荷は最低能力相当風量。
        b.ac_spec["min_process"] = nlohmann::json{{"heating", 2.7}, {"cooling", 2.7}};
        b.initializeAirconSpec();
        b.required_heat_w = 160.0;
        flows[{"IN", "B"}] = expectedDefaultMin;
        std::ostringstream logsMin;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsMin),
                   "min_process should hold minimum duct flow");
        readPair(intake, supply);
        const double expectedMin = 0.36 * (2.7 / 7.2);
        expectNear(intake, expectedMin, 2e-4, "load below min_process holds V_dsgn * min_process/Q.rtd");
        expectNear(supply, expectedMin, 2e-4, "minimum flow matches on supply");
        expectTrue(logsMin.str().find("最低風量維持") != std::string::npos,
                   "min-flow hold should be logged");

        // 明示 min_process が勝つ（既定 10% ではなく明示値で床）。
        // 負荷が既定 10% を超える場合は線形（明示なし）。
        // 直前の小負荷でホールドが立っているので、タイムステップ先頭相当で落とす。
        b.aircon_step.aircon_min_process_hold = false;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}, {"cooling", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.36}}}, {"cooling", {{"dsgn", 0.36}}}}},
        };
        b.initializeAirconSpec();
        b.required_heat_w = 1200.0;  // 1.2 kW > 0.72 kW (10%)
        flows[{"IN", "B"}] = 0.05;
        std::ostringstream logsLinear;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsLinear),
                   "load above default 10% should stay linear");
        readPair(intake, supply);
        const double expectedLinear = 0.36 * (1200.0 / 7200.0);
        expectNear(intake, expectedLinear, 2e-4, "load above default min stays linear");
        expectNear(supply, expectedLinear, 2e-4, "linear flow matches on supply");
        expectTrue(logsLinear.str().find("最低風量維持") == std::string::npos,
                   "above-default load must not log min-flow hold");

        // Minimum flow is a continuous lower bound, independent of ON/OFF history.
        {
            VertexProperties specNode;
            specNode.model = "DUCT_CENTRAL";
            specNode.ac_spec = nlohmann::json{
                {"Q", {{"heating", {{"rtd", 7.73399}}}, {"cooling", {{"rtd", 7.73399}}}}},
                {"V_inner", {{"heating", {{"dsgn", 0.4}}}, {"cooling", {{"dsgn", 0.4}}}}},
            };
            specNode.initializeAirconSpec();
            const double minProcessW = 773.399;
            for (const auto mode : {OperationMode::Heating, OperationMode::Cooling}) {
                for (const bool wasHeld : {false, true}) {
                    specNode.aircon_step.aircon_min_process_hold = wasHeld;
                    double previous = 0.0;
                    for (const double heat : {771.815, minProcessW, minProcessW + 1e-5,
                                               844.34, 963.4, 1254.18}) {
                        bool held = false;
                        const auto flow = aircon::airflow::computeTargetFlowFromProcessedHeat(
                            specNode, mode, heat, 0.0, minProcessW, &held);
                        expectTrue(flow.has_value(), "positive load has a target flow");
                        expectTrue(*flow >= previous, "flow never decreases with required load");
                        expectTrue(held == (heat <= minProcessW), "only sub-minimum load uses floor");
                        expectNear(*flow, 0.4 * std::max(heat, minProcessW) / 7733.99, 1e-12,
                                   "ON/OFF history must not cap the fan at minimum speed");
                        previous = *flow;
                    }
                }
            }
        }

        // Equal mean humidity and ΔT give the same fan demand, even
        // when dehumidification pushes total cooling above the rating.
        {
            using thermal_moist_air::signedSensibleHeatW;
            const double qs = signedSensibleHeatW(27, .016, 17, .008, .1, true);
            const double qt = thermal_moist_air::signedProcessedHeatW(27, .016, 17, .008, .1, true);
            expectNear(qs, -.12 * (1006 + 1846 * .012) * 10, 1e-9, "wet coil sensible");
            expectNear(qt, qs - .12 * (2500800 + 1846 * 22) * .008, 1e-9, "enthalpy split");
            expectNear(qs, signedSensibleHeatW(27, .012, 17, .012, .1, true), 1e-9, "dry coil");
            expectNear(signedSensibleHeatW(27, .016, 27, .008, .1, true), 0, 0, "latent only");
            expectNear(signedSensibleHeatW(17, .008, 27, .016, .1, false), 1207.2, 1e-9, "dry heating");
            VertexProperties n;
            n.type = "aircon";
            n.on = true;
            n.current_requested_pre_temp = 27;
            n.aircon_control_state = AirconControlState::SetpointControlled;
            n.ac_spec = nlohmann::json{{"Q", {{"cooling", {{"rtd", 2.2}, {"max", 3.0}}}}}};
            n.initializeAirconSpec();
            const auto demand = [&] {
                return aircon::airflow::selectFlowHeatBasis(n, OperationMode::Cooling, -qs, 27).heatW;
            };
            expectNear(demand(), -qs, 1e-9, "local measured sensible heat");
            n.set_node = "ROOM";
            n.in_node = "RETURN";
            n.required_heat_w = qs;
            expectNear(demand(), -qs, 1e-9, "remote return fan demand");
            expectTrue(-qt > 3000 && -qs < 3000, "only total exceeds equipment capacity");
            n.aircon_control_state = AirconControlState::CapacityLimited;
            expectNear(demand(), 3000, 1e-9, "capacity-limited design airflow override");
        }

        // 未達 0.5 K 縁: 一度 Q_max に入ったら設定到達まで維持する。
        {
            VertexProperties node;
            node.type = "aircon";
            node.on = true;
            node.set_node = "ROOM";
            node.aircon_control_state = AirconControlState::SetpointControlled;
            node.current_requested_pre_temp = 20.0;
            node.current_pre_temp = 20.0;
            node.required_heat_w = 1800.0;
            node.ac_spec = nlohmann::json{
                {"Q", {{"heating", {{"rtd", 7.2}, {"max", 3.867}}}}},
            };
            node.initializeAirconSpec();
            const auto enter = aircon::airflow::selectFlowHeatBasis(
                node, OperationMode::Heating, 400.0, 19.4, /*previouslyUnmetBoost=*/false);
            expectTrue(enter.unmetBoost, "T=19.4 enters unmet Q_max boost");
            expectNear(enter.heatW, 3867.0, 1e-9, "enter unmet uses Q_max");

            const auto hold = aircon::airflow::selectFlowHeatBasis(
                node, OperationMode::Heating, 400.0, 19.7, /*previouslyUnmetBoost=*/true);
            expectTrue(hold.unmetBoost, "T=19.7 after unmet still holds Q_max");
            expectNear(hold.heatW, 3867.0, 1e-9, "hold unmet uses Q_max");

            const auto noEnter = aircon::airflow::selectFlowHeatBasis(
                node, OperationMode::Heating, 400.0, 19.7, /*previouslyUnmetBoost=*/false);
            expectTrue(!noEnter.unmetBoost, "T=19.7 without prior unmet does not enter");
            expectNear(noEnter.heatW, 1800.0, 1e-9, "inside 0.5K uses |Qreq|");

            const auto exitBoost = aircon::airflow::selectFlowHeatBasis(
                node, OperationMode::Heating, 400.0, 20.0, /*previouslyUnmetBoost=*/true);
            expectTrue(!exitBoost.unmetBoost, "T=setpoint exits unmet boost");
            expectNear(exitBoost.heatW, 1800.0, 1e-9, "exit unmet uses |Qreq|");
        }

        {
            using aircon::capacity::CapacityBand;
            using aircon::capacity::capacityBand;
            for (double rating : {0.1, 1.0, 400.0, 500.0, 7734.0}) {
                const double target = aircon::capacity::boundedSearchTargetW(rating);
                const double tol = aircon::capacity::capacityToleranceW(target);
                expectTrue(!aircon::capacity::physicalCapacityExceedsLimit(target + tol, rating),
                           "search band stays inside equipment rating");
                expectTrue(target - tol >= std::max(0., rating - (1. + .001*rating)) - 1e-10,
                           "search band cannot settle more than former tolerance below rating");
                expectTrue(aircon::capacity::physicalCapacityExceedsLimit(rating + .01, rating),
                           "physical rating rejects 0.01W excess");
                expectTrue(capacityBand(rating + .01, target) == CapacityBand::Exceeded,
                           "physical excess triggers another trial");
                expectTrue(capacityBand(rating, target) == CapacityBand::Within,
                           "a direct solution exactly at rating must not be rejected");
            }
            expectTrue(capacityBand(std::numeric_limits<double>::quiet_NaN(), 100.) ==
                       CapacityBand::Invalid, "nonfinite duty cannot settle");
            expectTrue(capacityBand(100., std::numeric_limits<double>::infinity()) ==
                       CapacityBand::Invalid, "nonfinite limit cannot settle");
            expectTrue(capacityBand(7734.5, 7734.0) == CapacityBand::Within,
                       "0.5W over capacity is within abs tol");
            expectTrue(capacityBand(7800.0, 7734.0) == CapacityBand::Exceeded,
                       "66W over capacity exceeds limit");
            expectTrue(capacityBand(7733.5, 7734.0) == CapacityBand::Within,
                       "0.5W under capacity is not well below");
            expectTrue(capacityBand(7700.0, 7734.0) == CapacityBand::Spare,
                       "34W under capacity is well below");
        }

        // 負荷 0 は既定で風量 0。vol_zero があればその風量。
        b.required_heat_w = 0.0;
        flows[{"IN", "B"}] = expectedMin;
        std::ostringstream logsZeroDefault;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsZeroDefault),
                   "zero load should return to zero flow by default");
        readPair(intake, supply);
        expectNear(intake, 0.0, 1e-12, "zero load without vol_zero is 0");
        expectNear(supply, 0.0, 1e-12, "zero load supply without vol_zero is 0");

        b.vol_zero = 0.05;
        flows[{"IN", "B"}] = 0.0;
        std::ostringstream logsVolZero;
        expectTrue(controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logsVolZero),
                   "zero load with vol_zero should keep ventilation flow");
        readPair(intake, supply);
        expectNear(intake, 0.05, 2e-4, "zero load uses vol_zero on intake");
        expectNear(supply, 0.05, 2e-4, "zero load uses vol_zero on supply");
    }

    // 極小風量同士の差では再計算しない（0.00→0.00 ループ防止）
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        auto& out = thermal.getNode("OUT");
        // 入口と吹出が同温なら処理熱≈0 → 目標は vol_zero（0）。
        // 現風量 5e-5 も 1e-4 未満で 0 扱いなので、再計算を要求しない。
        in.current_t = 20.0;
        b.current_t = 20.0;
        out.current_t = 7.0;
        b.current_mode = AirconRequestedMode::Heating;
        b.on = true;
        b.model = "DUCT_CENTRAL";
        b.in_node = "IN";
        b.set_node.clear();
        b.outside_node = "OUT";
        b.vol_zero = 0.0;
        b.aircon_control_state = AirconControlState::SetpointControlled;
        b.current_pre_temp = 20.0;
        b.current_requested_pre_temp = 20.0;
        b.required_heat_w = 0.0;
        b.ac_spec = nlohmann::json{
            {"Q", {{"heating", {{"rtd", 7.2}}}, {"cooling", {{"rtd", 7.2}}}}},
            {"V_inner", {{"heating", {{"dsgn", 0.28}}}, {"cooling", {{"dsgn", 0.28}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        auto& vg = vent.getGraph();
        const auto vIn = vg.addVertex(makeNode("IN", "normal", in.current_t));
        const auto vB = vg.addVertex(makeNode("B", "aircon", b.current_t));
        EdgeProperties e{};
        e.key = "vb_tiny";
        e.unique_id = "vb_tiny";
        e.type = "fixed_flow";
        e.source = "IN";
        e.target = "B";
        e.current_vol = 5e-5;
        e.flow_rate = 5e-5;
        (void)vg.addEdge(vIn, vB, e);

        FlowRateMap flows;
        flows[{"IN", "B"}] = 5e-5;
        std::ostringstream logs;
        expectTrue(!controller.checkAndAdjustDuctCentralAirflow(thermal, vent, flows, logs),
                   "tiny-to-tiny duct flow must not request recompute");
    }

    return finish();
}
