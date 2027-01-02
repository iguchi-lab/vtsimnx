#include "aircon/aircon_capacity.h"
#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_airflow.h"
// 空調コントローラ: 制御キー、ON/OFF 判定、プリセット、タイムステップ状態、必要熱量
#include "aircon_test_support.h"

using namespace aircon_test;

namespace {

void testMinimumDutyConsistency() {
    using namespace aircon;
    VertexProperties node{};
    auto& spec = node.aircon_spec.emplace();
    spec.Q.cooling.rtd = 4.;
    spec.Q.heating.max = 5.;
    for (const auto mode : {OperationMode::Heating, OperationMode::Cooling}) {
        auto& minimum = isHeating(mode) ? spec.min_process_heating : spec.min_process_cooling;
        const double fallback = isHeating(mode) ? 500. : 400.;
        const auto check = [&](double expected) {
            expectNear(airflow::minimumProcessHeatW(node, mode), expected, 1e-10, "fan minimum duty");
            const auto duct = capacity::ductRatings(spec, modeKey(mode));
            expectNear(duct.minimum, expected, 1e-10, "duct row minimum duty");
            const double demand = isHeating(mode) ? 50. : -50.;
            const auto plan = onoff::planMinProcess({}, AirconRequestedMode::Auto, demand,
                                                     spec.getMinProcess(modeKey(mode)), false);
            expectNear(plan.heatW, expected, 1e-10, "minimum duty for signed demand");
            expectTrue(plan.hold == (expected > 0.), "minimum hold uses a valid positive limit");
            if (!isHeating(mode)) {
                const auto cooling = onoff::planMinProcessForCoolingDemand(
                    -demand, spec.getMinProcess("cooling"), false);
                expectTrue(cooling.hold == plan.hold && cooling.heatW == plan.heatW,
                           "humidistat and temperature control share the same cooling floor");
            }
        };
        check(fallback);
        minimum = .3;
        check(300.);
        for (double invalid : {0., -.1, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::max()}) {
            minimum = invalid;
            check(0.);
        }
    }
}

void testTemperatureControlEligibility() {
    using aircon::airflow::remoteDuctTemperatureControl;
    using aircon::capacity::directRoomTemperatureControl;
    VertexProperties ac{};
    ac.control_mode = AirconControlMode::TemperaturePriority;
    ac.set_node = ac.in_node = "room";
    for (const auto* model : {"RAC", "CRIEPI"}) {
        ac.model = model;
        expectTrue(directRoomTemperatureControl(ac) && !remoteDuctTemperatureControl(ac),
                   "room return uses direct temperature control");
    }
    ac.model = "Duct_Central";
    expectTrue(!directRoomTemperatureControl(ac) && !remoteDuctTemperatureControl(ac),
               "a local duct return is not a remote control or RAC");
    ac.in_node = "return";
    expectTrue(remoteDuctTemperatureControl(ac), "remote duct temperature control");
    ac.control_mode = AirconControlMode::HumidityPriority;
    expectTrue(!remoteDuctTemperatureControl(ac), "humidistat retains its own duct trial");
    ac.model = "RAC";
    ac.in_node = "room";
    expectTrue(!directRoomTemperatureControl(ac) && aircon::capacity::directRoomUnit(ac),
               "a direct-return humidistat retains its physical equipment type");
}

void testReverseHoldUsesActiveControlMode() {
    // A humidity-priority configuration is still ordinary temperature
    // control during heating; reverse duty must not be kept by ON hold.
    for (bool moist : {false, true}) {
        ThermalNetwork net;
        net.addNode(makeNode("ROOM", "normal", 18.));
        auto ac = makeNode("AC", "aircon", 18.);
        ac.model = "IDEAL";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.in_node = ac.set_node = "ROOM";
        ac.current_pre_temp = ac.current_requested_pre_temp = 20.;
        ac.on = false;
        net.addNode(ac);
        AirconController controller;
        std::ostringstream logs;
        controller.initializeModels(net, logs, 0);
        controller.setMoistEnthalpyEnabled(moist);
        auto& unit = net.getNode("AC");
        unit.model = "RAC";
        unit.control_mode = AirconControlMode::HumidityPriority;
        FlowRateMap flows;
        flows[{"ROOM", "AC"}] = .1;
        (void)controller.controlAllAircons(net, .001, logs, nullptr, 1e-9, nullptr, &flows);
        expectTrue(unit.on, "heating demand starts ON");
        net.getNode("ROOM").current_t = 20.;
        unit.current_t = 19.98;
        unit.required_heat_w = -2.5;
        (void)controller.controlAllAircons(net, .001, logs, nullptr, 1e-9, nullptr, &flows);
        expectTrue(!unit.on, "reverse heating cannot be retained by ON hold");
    }
}

void testProcessFlowSnapshot() {
    TwoAirconFixture f;
    VentilationNetwork vent;
    const auto b = vent.addNode(f.thermal.getNode("B"));
    const auto a = vent.addNode(f.thermal.getNode("A"));
    const auto inlet = vent.addNode(f.thermal.getNode("IN"));
    const auto other = vent.addNode(f.thermal.getNode("OUT"));
    auto& graph = vent.getGraph();
    graph[graph.addEdge(inlet, other)].flow_rate = 2.;
    graph[graph.addEdge(inlet, a)].flow_rate = .125;
    const auto parallel = graph.addEdge(inlet, a);
    graph[parallel].flow_rate = -.125;
    graph[graph.addEdge(a, inlet)].flow_rate = .25;
    graph[graph.addEdge(b, inlet)].flow_rate = -.5;
    auto expected = vent.collectFlowRateMap();
    expected.erase({"IN", "OUT"});
    const auto initial = f.controller.collectProcessFlows(f.thermal, vent);
    expectTrue(initial == expected, "retain zero return, reverse-only supply and parallel flows");
    graph[parallel].flow_rate = .125;
    const auto changed = f.controller.collectProcessFlows(f.thermal, vent);
    expectTrue(changed.at({"IN", "A"}) == .25 && initial.at({"IN", "A"}) == 0.,
               "each control snapshot owns the current directed sums");
}

void testFixedCircuitSelection() {
    VentilationNetwork vent;
    auto& g = vent.getGraph();
    const auto in = g.addVertex(makeNode("IN", "normal", 20.));
    const auto ac = g.addVertex(makeNode("AC", "aircon", 20.));
    const auto out = g.addVertex(makeNode("OUT", "normal", 20.));
    EdgeProperties edge{};
    edge.type = "fixed_flow";
    const auto forward = g.addEdge(in,ac,edge);
    const auto reverse = g.addEdge(ac,in,edge);
    const auto supply = g.addEdge(out,ac,edge);
    auto apply = [&] { return aircon::airflow::updateDuctCentralCircuitFixedFlows(
        vent, "IN", "AC", .2, 1e-8); };
    expectTrue(apply() && g[forward].current_vol==.2 && g[reverse].current_vol==.2 &&
               g[supply].current_vol==-.2, "untagged loop and reversed supply");
    g[reverse].subtype = "aircon";
    g[forward].current_vol = g[supply].current_vol = .1;
    expectTrue(apply() && g[reverse].flow_rate==-.2 && g[forward].current_vol==.1 &&
               g[supply].current_vol==.1 && !apply(), "only tagged reverse intake participates");
}

void testDuctIntakeSelection() {
    using aircon::airflow::ratedIntakeIndex;
    Graph g;
    const auto other = g.addVertex(makeNode("OTHER", "normal", 22.));
    const auto inlet = g.addVertex(makeNode("IN", "normal", 20.));
    const auto unit = g.addVertex(makeNode("AC", "aircon", 20.));
    auto& ac = g[unit];
    ac.in_node = "IN";
    const auto fan = g.addEdge(inlet, unit);
    g[fan].type = "fan";
    g[fan].subtype = "aircon";
    g[fan].fan_curve_rated = true;
    g[fan].q_max_rated = .3;
    g[fan].p_max_rated = 100.;
    expectTrue(ratedIntakeIndex(g, ac) == 0, "first branch is a valid fan");
    g.addEdge(other, inlet); // changes graph traversal order while preserving edge ids
    g.addEdge(unit, other);
    const auto index = ratedIntakeIndex(g, ac);
    expectTrue(index == 1 && g.edges()[*index] == fan, "intake position in Newton flow vector");
    ac.in_node = "OTHER";
    expectTrue(!ratedIntakeIndex(g, ac), "different return node");
    ac.in_node = "IN";
    g[fan].fan_curve_rated = false;
    expectTrue(!ratedIntakeIndex(g, ac), "unrated fan");
    g[fan].fan_curve_rated = true;
    g.addEdge(inlet, unit);
    expectTrue(!ratedIntakeIndex(g, ac), "parallel intake precludes a single fan command");
}

void testFanRatingConsistency() {
    using namespace aircon;
    VertexProperties node{};
    auto& spec = node.aircon_spec.emplace();
    auto& design = spec.V_inner.emplace();
    design.cooling.dsgn = .4;
    design.heating.dsgn = .3;
    spec.Q.cooling.rtd = 4.;
    spec.Q.heating.rtd = 6.;
    for (const auto mode : {OperationMode::Heating, OperationMode::Cooling}) {
        const auto ratings = capacity::ductRatings(spec, modeKey(mode));
        const double v = isHeating(mode) ? .3 : .4;
        const auto command = [&](double q) {
            return airflow::computeTargetFlowFromProcessedHeat(node, mode, q, .01, ratings.minimum);
        };
        expectTrue(command(0.) == .01, "zero demand uses circulation flow");
        for (const double q : {ratings.minimum, .5 * ratings.rated, ratings.rated}) {
            const auto fan = airflow::projectRunningFan(q, ratings.minimum, ratings.rated);
            const auto flow = command(q);
            expectTrue(flow.has_value(), "typed specification supplies outer fan command");
            if (!flow) continue;
            expectNear(*flow, v * fan.load / ratings.rated, 1e-12, "PT(X) and outer fan flow");
            // At the limits Newton selects the constant side of the projection.
            const double h = q == ratings.minimum ? -.1 : .1;
            const auto shifted = command(q + h);
            expectTrue(shifted.has_value(), "nearby fan command");
            if (shifted)
                expectNear((*shifted - *flow) / h, v * fan.slope / ratings.rated,
                           1e-12, "one-sided derivative of commanded flow");
        }
        auto& q = isHeating(mode) ? spec.Q.heating : spec.Q.cooling;
        const auto valid = q.rtd;
        q.max = 8.;
        for (double invalid : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::max()}) {
            q.rtd = invalid;
            const auto bad = capacity::ductRatings(spec, modeKey(mode));
            expectTrue(!bad.validRange() && bad.maximum == 8000. && !command(500.),
                       "equipment maximum cannot replace a valid rated fan duty");
        }
        q.rtd = valid;
        auto& volume = isHeating(mode) ? design.heating : design.cooling;
        for (double invalid : {-1., 0., std::numeric_limits<double>::infinity()}) {
            volume.dsgn = invalid;
            expectTrue(!command(500.), "invalid design flow");
        }
        volume.dsgn = v;
    }
    node.current_mode = AirconRequestedMode::Off;
    expectTrue(network_utils::fanMode(node) == OperationMode::Cooling,
               "off circulation prefers cooling data when both modes exist");
    design.cooling.dsgn.reset();
    expectTrue(network_utils::fanMode(node) == OperationMode::Heating,
               "off circulation uses the heating-only specification");
    // The standalone flow API also accepts JSON without a parsed node.
    node.aircon_spec.reset();
    node.ac_spec = {{"Q", {{"cooling", {{"rtd", 4.}}}}},
                    {"V_inner", {{"cooling", {{"dsgn", .4}}}}}};
    const auto raw = [&] {
        return airflow::computeTargetFlowFromProcessedHeat(node, OperationMode::Cooling, 2000.);
    };
    expectTrue(raw() == .2, "standalone JSON fan command");
    node.ac_spec["Q"]["cooling"]["rtd"] = std::numeric_limits<double>::max();
    expectTrue(!raw(), "conversion to W must be finite");
}

void testTransitionBoundaries() {
    for (double q : {-10., 0., 199., 200., 201., 999., 1000., 1001.}) {
        const auto fan = aircon::airflow::projectRunningFan(q, 200., 1000.);
        expectNear(fan.load, std::clamp(q, 200., 1000.), 1e-12, "running fan load");
        expectTrue(fan.atMinimum == (q <= 200.), "running fan lower bound");
        expectTrue(fan.slope == (q > 200. && q < 1000. ? 1. : 0.), "fan speed derivative");
    }
    using namespace aircon::onoff;
    using Mode = AirconRequestedMode;
    for (auto mode : {Mode::Cooling, Mode::Heating, Mode::Auto}) {
        for (double d : {-1.25, -1., 0., 1., 1.25}) {
            const bool outside = std::abs(d) > 1.;
            const bool demand = mode == Mode::Cooling ? d > 1. :
                                mode == Mode::Heating ? d < -1. : outside;
            expectTrue(temperatureWouldRestart(mode, 20. + d, 20., 1.) == demand,
                       "restart excludes the exact boundary");
            for (bool on : {false, true}) {
                const auto result = decide(mode, on, 20. + d, 20., 0., false, 0., 1., 1.);
                expectTrue(result.shouldBeOn == (outside ? demand : on), "temperature hold and release");
                const auto load = decide(mode, on, 20., 20., 0., true, -d, 1., 1.);
                expectTrue(load.shouldBeOn == (on && demand), "signed demand only while running");
            }
        }
    }
    for (bool on : {false, true}) {
        for (bool proposed : {false, true}) {
            for (unsigned elapsed : {0u, 1u, 2u, 3u, 4u}) {
                OnOffDurationState state;
                state.stepsInCurrentState = elapsed;
                const auto result = applyMinOnOffDuration(proposed, on, state, 3, 2);
                const bool held = proposed != on && elapsed < (on ? 3u : 2u);
                expectTrue(result.held == held && result.shouldBeOn == (held ? on : proposed),
                           "duration guard applies to the departing state");
                const auto disabled = applyMinOnOffDuration(proposed, on, state, 0, 0);
                expectTrue(!disabled.held && disabled.shouldBeOn == proposed, "zero disables duration guard");
            }
        }
    }
    for (bool on : {false, true}) {
        for (unsigned minimum : {1u, 2u, 3u, 10u}) {
            OnOffDurationState state;
            beginTimestepDuration(state);
            expectTrue(!applyMinOnOffDuration(on, !on, state, minimum, minimum).held,
                       "bootstrap permits first transition");
            endTimestepDuration(state, !on, on);
            for (unsigned elapsed = 1; elapsed <= minimum; ++elapsed) {
                beginTimestepDuration(state);
                for (int trial = 0; trial < 3; ++trial) {
                    const auto guard = applyMinOnOffDuration(!on, on, state, minimum, minimum);
                    expectTrue(state.stepsInCurrentState == elapsed && guard.held == (elapsed < minimum),
                               "only completed intervals satisfy minimum duration");
                }
                endTimestepDuration(state, on, elapsed < minimum ? on : !on);
            }
            expectTrue(state.stepsInCurrentState == 1, "restart counts one accepted interval");
        }
    }
    bool invalid = false;
    try {
        (void)decide(Mode::Off, false, 20., 20., 0., false, 0., 1., 1.);
    } catch (const std::runtime_error&) {
        invalid = true;
    }
    expectTrue(invalid, "OFF is invalid for a finite temperature decision even inside the band");
}


void testAirconTimestepSearchInventory() {
    using aircon::airflow::HeatSpeedTrial;
    expectTrue(HeatSpeedTrial::allowOppositeFloor(true, 0, true, 1.0),
               "startup floor trial allowed at full speed");
    expectTrue(!HeatSpeedTrial::allowOppositeFloor(false, 0, true, 1.0) &&
               !HeatSpeedTrial::allowOppositeFloor(true, 1, true, 1.0) &&
               !HeatSpeedTrial::allowOppositeFloor(true, 0, false, 1.0) &&
               !HeatSpeedTrial::allowOppositeFloor(true, 0, true, 0.7),
               "no startup trial on steady operation, retry, variable target or partial speed");
    VertexProperties node{};
    node.aircon_step.aircon_min_process_hold = true;
    auto& bracket = node.aircon_step.humidity_search;
    bracket = {16., 22., -1., 2.};
    bracket = {18., 21.};
    expectTrue(bracket.low == 18. && bracket.high == 21. &&
               !std::isfinite(bracket.errorLow) && !std::isfinite(bracket.errorHigh),
               "new interval discards both endpoint errors");
    node.current_mode = AirconRequestedMode::Heating;
    node.on = true;
    node.resetAirconTimestepState();
    expectTrue(!node.aircon_step.aircon_min_process_hold, "timestep reset clears min-process hold");
    expectTrue(!std::isfinite(node.aircon_step.humidity_search.low), "timestep reset clears humidity bracket");
    expectTrue(node.current_mode == AirconRequestedMode::Heating && node.on, "reset does not clear schedule or ON");

    VertexProperties src{};
    src.current_mode = AirconRequestedMode::Cooling;
    src.on = true;
    src.aircon_step.aircon_min_process_hold = true;
    src.aircon_step.humidity_overcool_hold = true;
    VertexProperties dst{};
    dst.current_mode = AirconRequestedMode::Heating;
    copyAirconTimestepNodeState(src, dst);
    expectTrue(dst.current_mode == AirconRequestedMode::Cooling && dst.on && dst.aircon_step.aircon_min_process_hold &&
               dst.aircon_step.humidity_overcool_hold,
               "retry copy restores aircon timestep fields including mode");

    aircon::AirconTimestepSearches searches;
    searches.capacityFlowBoost.insert("AC");
    searches.humidityAirflowSearch["AC"].ratio = 0.4;
    Graph trialThermal, trialVent;
    searches.saveCandidate("AC", .4, trialThermal, trialVent);
    searches.capacityFlowBoost.clear();
    auto& search = searches.humidityAirflowSearch["AC"];
    search.ratio = 0.9;
    search.tried.push_back(0.4);
    search.pending.push_back(0.7);
    searches.humidityAirflowSearch["AC2"].ratio = 0.6;
    searches.candidate->restore(trialThermal, trialVent, searches);
    expectTrue(searches.capacityFlowBoost.count("AC") == 1, "trial restore puts boost back");
    expectTrue(searches.humidityAirflowSearch["AC"].ratio == 0.9,
               "humidity airflow search is not restored from the trial snapshot");
    const auto& retained = searches.humidityAirflowSearch.at("AC");
    expectTrue(retained.tried == std::vector<double>{0.4} &&
               retained.pending == std::vector<double>{0.7} &&
               searches.humidityAirflowSearch.at("AC2").ratio == 0.6,
               "rollback keeps rejected ratios, pending trials and other units");
    searches.capacityFlowBoost.insert("after-restore");
    searches.humidityAirflowSearch["AC"].ratio = 0.3;
    searches.clearTimestep();
    expectTrue(searches.capacityFlowBoost.empty() && searches.humidityAirflowSearch.empty(),
               "clearTimestep is default construction of the whole struct");
}

void testSupplyHumidityStep() {
    for (const std::string regime : {"bypass_factor", "rh95", "coil_wet"}) {
        aircon::SupplyHumidityStep history;
        expectTrue(!history.contracting(-.001, 26., .1, regime), "no history");
        history.relaxation(.012, -.001, 26., .1, regime, false);
        const std::string copy = regime;
        expectTrue(history.contracting(-.0008, 26., .1, copy), "shrinking fixed-flow defect");
        expectTrue(!history.contracting(.0008, 26., .1, regime) &&
                   !history.contracting(-.0011, 26., .1, regime) &&
                   !history.contracting(-.0008, 27., .1, regime) &&
                   !history.contracting(-.0008, 26., .2, regime) &&
                   !history.contracting(-.0008, 26., .1, "no_flow"), "reject changed point or oscillation");
        history.afterFanUpdate();
        expectTrue(!history.contracting(-.0008, 26., .1, regime), "fan update invalidates history");
    }
    aircon::SupplyHumidityStep crossing;
    crossing.relaxation(.013, .0001, 25., .1, "dry", true);
    auto moved = crossing;
    moved.afterFanUpdate();
    expectNear(crossing.relaxation(.014, -.002, 25., .1, "wet", true), .25, 1e-12,
               "wet trial bisects the interval before returning to a dry solution");
    expectNear(moved.relaxation(.014, -.002, 25., .1, "wet", true), 1., 1e-12,
               "fan update invalidates the previous dry point");
    aircon::SupplyHumidityStep rh95, normal, otherRegime;
    expectTrue(rh95.relaxation(.012, -.001, 26., .1, "rh95", false, true) == 1.,
               "try wet RH95 target on first observation");
    expectTrue(rh95.relaxation(.011, -.0001, 26., .2, "rh95", false, true) == .5,
               "flow changes retain damping on later observations");
    rh95.afterFanUpdate();
    expectTrue(rh95.relaxation(.011, -.0001, 26., .15, "rh95", false, true) == 1.,
               "refresh wet target after confirmed fan change");
    rh95.afterFanUpdate();
    expectTrue(rh95.relaxation(.011, -.0001, 26., .12, "rh95", false, true) == .5,
               "only one extra full step per timestep");
    aircon::SupplyHumidityStep limited;
    limited.relaxation(.012, -.001, 26., .1, "rh95", false, true);
    limited.afterFanUpdate();
    expectTrue(limited.relaxation(.011, -.0001, 26., .2, "rh95", false, false) == .5,
               "ineligible wet state retains damping");
    expectTrue(normal.relaxation(.012, -.001, 26., .1, "rh95", false) == .5 &&
               otherRegime.relaxation(.012, -.001, 26., .1, "coil_wet", false, true) == .5,
               "disabled or different coil retains old first step");
    // コイルの応答 g(x) = 0.002 + 0.75 x（解 0.008）。残差は毎回 0.75 倍にしか縮まない。
    auto settle = [](bool direct) {
        aircon::SupplyHumidityStep step;
        double x = 0.016;
        for (int n = 0; n < 60; ++n) {
            const double residual = 0.002 + 0.75 * x - x;
            if (std::abs(residual) <= 1e-9) {
                expectTrue(std::abs(x - 0.008) < 1e-7, "supply humidity reaches the same fixed point");
                return n;
            }
            x += step.relaxation(x, residual, 26.0, 0.1, "wet", direct) * residual;
        }
        return 60;
    };
    expectTrue(settle(true) <= 3, "humidity priority accelerates a slow geometric boundary");
    expectTrue(settle(false) <= 3, "simultaneous control accelerates a slow geometric boundary");

    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    aircon::SupplyHumidityStep step;
    expectTrue(near(step.relaxation(0.016, -0.002, 26.0, 0.1, "wet", false), 0.5), "first step is damped");
    // 傾き 0.75 → 残差の 4 倍まで進む
    expectTrue(near(step.relaxation(0.015, -0.00175, 26.0, 0.1, "wet", false), 4.0), "secant may exceed the residual");
    // 進めた直後に処理領域が変わった。同じ領域へ戻っても、以後は残差の幅まで。
    expectTrue(near(step.relaxation(0.008, 0.001, 26.0, 0.1, "dry", false), 0.5), "regime change restarts");
    step.relaxation(0.016, -0.002, 26.0, 0.1, "wet", false);
    expectTrue(near(step.relaxation(0.015, -0.00175, 26.0, 0.1, "wet", false), 1.0),
               "over-relaxation stays off after it crossed a regime boundary");

    aircon::SupplyHumidityStep other;
    other.relaxation(0.016, -0.002, 26.0, 0.1, "wet", true);
    expectTrue(near(other.relaxation(0.015, -0.00175, 25.0, 0.1, "wet", true), 1.0),
               "a new setpoint candidate does not reuse the slope");
}

}  // namespace

int main() {
    testMinimumDutyConsistency();
    testTemperatureControlEligibility();
    testReverseHoldUsesActiveControlMode();
    testProcessFlowSnapshot();
    testFixedCircuitSelection();
    testDuctIntakeSelection();
    testFanRatingConsistency();
    testTransitionBoundaries();
    testAirconTimestepSearchInventory();
    testSupplyHumidityStep();
    TwoAirconFixture fixture;
    auto& thermal = fixture.thermal;
    auto& controller = fixture.controller;

    // 逆順で登録しても、getAirconKeys() は昇順で返ること
    const auto& keys = controller.getAirconKeys();
    expectTrue(keys.size() == 2, "keys size");
    if (keys.size() == 2) {
        expectTrue(keys[0] == "A" && keys[1] == "B", "keys are sorted");
    }

    // 符号付き必要負荷: 暖房ONでも冷房需要ならOFFへ
    {
        VertexProperties ac;
        ac.key = "H1";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = true;
        ac.current_requested_pre_temp = 20.0;
        ac.current_pre_temp = 20.0;
        ac.required_heat_w = -120.0; // 冷房需要
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, /*currentTemp=*/20.0, /*targetTemp=*/20.0, 0.5, logs,
                                          /*useRequiredHeat=*/true, ac.required_heat_w, 1.0);
        expectTrue(r.stateChanged() && !r.on, "heating with cooling demand must turn OFF");
    }
    // 符号付き必要負荷: 冷房ONでも暖房需要ならOFFへ
    {
        VertexProperties ac;
        ac.key = "C1";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Cooling;
        ac.on = true;
        ac.required_heat_w = 80.0;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, 24.0, 24.0, 0.5, logs, true, ac.required_heat_w, 1.0);
        expectTrue(r.stateChanged() && !r.on, "cooling with heating demand must turn OFF");
    }
    // OFF中は室温で再起動判定（負荷未評価）
    {
        VertexProperties ac;
        ac.key = "H2";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = false;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, /*currentTemp=*/18.0, /*targetTemp=*/20.0, 0.5, logs,
                                          /*useRequiredHeat=*/false, 0.0, 1.0);
        expectTrue(r.stateChanged() && r.on, "cold free room should turn heating ON");
    }
    // 極小 thermal tol でも温度バンドは最低 0.01 K
    {
        VertexProperties ac;
        ac.key = "C_CHATTER";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Cooling;
        ac.on = false;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, /*currentTemp=*/27.003, /*targetTemp=*/27.0,
                                          /*tolerance=*/1e-6, logs, false, 0.0, 1.0);
        expectTrue(!r.stateChanged() && !r.on,
                   "cooling OFF must stay OFF for +0.003K drift when band floor is 0.01K");
    }
    {
        VertexProperties ac;
        ac.key = "H_CHATTER";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = false;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, /*currentTemp=*/19.29, /*targetTemp=*/20.0,
                                          /*tolerance=*/1e-6, logs, false, 0.0, 1.0);
        expectTrue(r.stateChanged() && r.on,
                   "heating OFF restarts at −0.71K with the 0.01 K default floor");
        auto stay = controller.controlAircon(ac, /*currentTemp=*/19.29, /*targetTemp=*/20.0,
                                            /*tolerance=*/1e-6, logs, false, 0.0, 1.0, 1.0);
        expectTrue(!stay.stateChanged() && !stay.on,
                   "heating OFF stays OFF at −0.71K when the floor is configured to 1 K");
    }
    {
        VertexProperties ac;
        ac.key = "H_NEED";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = false;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, /*currentTemp=*/18.5, /*targetTemp=*/20.0,
                                          /*tolerance=*/1e-6, logs, false, 0.0, 1.0);
        expectTrue(r.stateChanged() && r.on, "heating OFF must turn ON when clearly below the band");
    }
    {
        VertexProperties ac;
        ac.key = "C_NEED";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Cooling;
        ac.on = false;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, /*currentTemp=*/28.5, /*targetTemp=*/27.0,
                                          /*tolerance=*/1e-6, logs, false, 0.0, 1.0);
        expectTrue(r.stateChanged() && r.on, "cooling OFF must turn ON when clearly above the band");
    }

    // 同一 set_node を複数空調が制御すると fixed-row が頂点順依存になるため禁止する
    {
        ThermalNetwork t2;
        t2.addNode(makeNode("R", "normal", 20.0));
        auto a1 = makeNode("AC_A", "aircon", 20.0);
        a1.set_node = "R";
        a1.model = "IDEAL";
        auto a2 = makeNode("AC_B", "aircon", 20.0);
        a2.set_node = "R";
        a2.model = "IDEAL";
        t2.addNode(a1);
        t2.addNode(a2);
        AirconController c2;
        bool threw = false;
        try {
            std::ostringstream logs;
            c2.initializeModels(t2, logs, 0);
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("multiple aircons") != std::string::npos;
        }
        expectTrue(threw, "duplicate set_node must be rejected at initializeModels");
    }

    // 符号付き必要負荷: 暖房でも Qreq≈0 なら OFF（能力0Wで室温拘束を残さない）
    {
        VertexProperties ac;
        ac.key = "H0";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = true;
        ac.required_heat_w = 0.0;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, 20.0, 20.0, 0.5, logs, true, 0.0, 1.0);
        expectTrue(r.stateChanged() && !r.on, "heating with Qreq≈0 must turn OFF");
    }

    // ON/OFF は負荷デッドバンドのみ。小負荷でも |Q|>1 W なら継続、逆符号は停止。
    // min_process 上書きは controlAllAircons 側の責務。
    {
        VertexProperties ac;
        ac.key = "HMIN";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = true;
        ac.required_heat_w = 160.0;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, 20.0, 20.0, 0.5, logs, true, ac.required_heat_w, 1.0);
        expectTrue(!r.stateChanged() && r.on, "heating with Qreq>deadband stays ON");

        ac.required_heat_w = 2800.0;
        auto stay = controller.controlAircon(ac, 20.0, 20.0, 0.5, logs, true, ac.required_heat_w, 1.0);
        expectTrue(!stay.stateChanged() && stay.on, "heating with large Qreq stays ON");

        ac.required_heat_w = -65.9;
        auto neg = controller.controlAircon(ac, 20.0, 20.0, 0.5, logs, true, ac.required_heat_w, 1.0);
        expectTrue(neg.stateChanged() && !neg.on, "heating negative Qreq must turn OFF");
    }
    // RAC / CRIEPI / DUCT: カタログ Q.min だけでは最低能力停止しない。
    // 明示 min_process が無ければ Q.rtd の 10% を既定とし、小負荷はそれを処理する。
    {
        auto runMinProcess = [&](const std::string& key, const std::string& model,
                                 const nlohmann::json& spec, double qReq, bool expectHold,
                                 double expectedHoldW, const std::string& msg) {
            ThermalNetwork net;
            auto room = makeNode("ROOM", "normal", 20.0);
            auto ac = makeNode(key, "aircon", 22.0);
            ac.model = model;
            ac.current_mode = AirconRequestedMode::Heating;
            ac.on = true;
            ac.set_node = "ROOM";
            ac.in_node = "ROOM";
            ac.current_pre_temp = 20.0;
            ac.current_requested_pre_temp = 20.0;
            ac.required_heat_w = qReq;
            ac.ac_spec = spec;
            ac.initializeAirconSpec();
            net.addNode(room);
            net.addNode(ac);
            AirconController local;
            std::ostringstream logs;
            local.initializeModels(net, logs, 0);
            FlowRateMap flows;
            flows[{"ROOM", key}] = 0.1;
            (void)local.controlAllAircons(net, 0.5, logs, nullptr, 1e-9, nullptr, &flows);
            auto& held = net.getNode(key);
            if (expectHold) {
                expectTrue(held.on, msg + " stays ON");
                expectNear(held.required_heat_w, expectedHoldW, 1e-6, msg + " processes min_process");
                expectTrue(held.aircon_step.aircon_min_process_hold, msg + " sets min-process hold flag");
            } else {
                expectTrue(held.on, msg + " stays ON without min_process stop");
                expectNear(held.required_heat_w, qReq, 1e-6, msg + " keeps original Qreq");
            }
        };
        const auto racCatalogMinOnly = nlohmann::json{
            {"Q", {{"heating", {{"min", 0.7}, {"rtd", 2.5}, {"max", 5.4}}},
                   {"cooling", {{"min", 0.7}, {"rtd", 2.2}, {"max", 3.3}}}}},
            {"P", {{"heating", {{"min", 0.095}, {"rtd", 0.39}, {"max", 1.36}}},
                   {"cooling", {{"min", 0.095}, {"rtd", 0.395}, {"max", 0.78}}}}},
        };
        // 既定 10% of Q.rtd = 0.25 kW。カタログ Q.min=0.7 は使わない。
        runMinProcess("RAC1", "RAC", racCatalogMinOnly, 160.0, true, 250.0,
                      "RAC default min_process is 10% of Q.rtd");
        runMinProcess("RAC1A", "RAC", racCatalogMinOnly, 400.0, false, 0.0,
                      "RAC load above 1.2x default 10% keeps Qreq");

        const auto racWithMinProcess = nlohmann::json{
            {"Q", {{"heating", {{"min", 0.7}, {"rtd", 2.5}, {"max", 5.4}}},
                   {"cooling", {{"min", 0.7}, {"rtd", 2.2}, {"max", 3.3}}}}},
            {"P", {{"heating", {{"min", 0.095}, {"rtd", 0.39}, {"max", 1.36}}},
                   {"cooling", {{"min", 0.095}, {"rtd", 0.395}, {"max", 0.78}}}}},
            {"min_process", {{"heating", 0.7}, {"cooling", 0.7}}},
        };
        runMinProcess("RAC1B", "RAC", racWithMinProcess, 160.0, true, 700.0,
                      "RAC with min_process clamps small load");
        runMinProcess("RAC1C", "RAC", racWithMinProcess, 900.0, false, 0.0,
                      "RAC with min_process keeps load above 1.2x threshold");
        runMinProcess("RAC1D", "RAC", racWithMinProcess, 800.0, true, 700.0,
                      "RAC 1.14x min_process still holds minimum");

        // 暖房で負の Qreq（過昇温・日射など）は最低能力ホールドせず OFF。
        {
            ThermalNetwork net;
            auto room = makeNode("ROOM", "normal", 20.0);
            auto ac = makeNode("RAC_NEG", "aircon", 22.0);
            ac.model = "RAC";
            ac.current_mode = AirconRequestedMode::Heating;
            ac.on = true;
            ac.set_node = "ROOM";
            ac.in_node = "ROOM";
            ac.current_pre_temp = 20.0;
            ac.current_requested_pre_temp = 20.0;
            ac.required_heat_w = -65.9;
            ac.ac_spec = racWithMinProcess;
            ac.initializeAirconSpec();
            net.addNode(room);
            net.addNode(ac);
            AirconController local;
            std::ostringstream logs;
            local.initializeModels(net, logs, 0);
            FlowRateMap flows;
            flows[{"ROOM", "RAC_NEG"}] = 0.1;
            (void)local.controlAllAircons(net, 0.5, logs, nullptr, 1e-9, nullptr, &flows);
            auto& held = net.getNode("RAC_NEG");
            expectTrue(!held.on, "heating negative Qreq turns OFF (no abs min_process hold)");
            expectTrue(!held.aircon_step.aircon_min_process_hold,
                       "heating negative Qreq must clear min-process hold");
            expectTrue(!std::isfinite(held.required_heat_w),
                       "heating negative Qreq clears required heat on OFF");
        }

        // 冷房で正の Qreq も同様にホールドせず OFF。
        {
            ThermalNetwork net;
            auto room = makeNode("ROOM", "normal", 26.0);
            auto ac = makeNode("RAC_POS_COOL", "aircon", 22.0);
            ac.model = "RAC";
            ac.current_mode = AirconRequestedMode::Cooling;
            ac.on = true;
            ac.set_node = "ROOM";
            ac.in_node = "ROOM";
            ac.current_pre_temp = 26.0;
            ac.current_requested_pre_temp = 26.0;
            ac.required_heat_w = 65.9;
            ac.ac_spec = racWithMinProcess;
            ac.initializeAirconSpec();
            net.addNode(room);
            net.addNode(ac);
            AirconController local;
            std::ostringstream logs;
            local.initializeModels(net, logs, 0);
            FlowRateMap flows;
            flows[{"ROOM", "RAC_POS_COOL"}] = 0.1;
            (void)local.controlAllAircons(net, 0.5, logs, nullptr, 1e-9, nullptr, &flows);
            auto& held = net.getNode("RAC_POS_COOL");
            expectTrue(!held.on, "cooling positive Qreq turns OFF (no abs min_process hold)");
            expectTrue(!held.aircon_step.aircon_min_process_hold,
                       "cooling positive Qreq must clear min-process hold");
        }

        const auto criepi = nlohmann::json{
            {"Q", {{"heating", {{"min", 0.7}, {"rtd", 2.5}, {"max", 5.4}}},
                   {"cooling", {{"min", 0.7}, {"rtd", 2.2}, {"max", 3.3}}}}},
            {"P", {{"heating", {{"min", 0.095}, {"rtd", 0.39}, {"max", 1.36}}},
                   {"cooling", {{"min", 0.095}, {"rtd", 0.395}, {"max", 0.78}}}}},
            {"V_inner", {{"heating", {{"rtd", 0.2}}}, {"cooling", {{"rtd", 0.2}}}}},
            {"V_outer", {{"heating", {{"rtd", 0.4}}}, {"cooling", {{"rtd", 0.4}}}}},
            {"min_process", {{"heating", 0.7}, {"cooling", 0.7}}},
        };
        runMinProcess("CR1", "CRIEPI", criepi, 160.0, true, 700.0,
                      "CRIEPI with min_process clamps small load");
        runMinProcess("CR1B", "CRIEPI", criepi, 700.0, true, 700.0,
                      "CRIEPI at min_process still clamps to min_process");
    }

    // OFF 後は Qreq が残っていても温度バンド内なら再起動しない
    {
        VertexProperties ac;
        ac.key = "HMIN_OFF";
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = false;
        std::ostringstream logs;
        auto r = controller.controlAircon(ac, 19.2, 20.0, 0.5, logs, false, 160.0, 1.0, 1.0);
        expectTrue(!r.stateChanged() && !r.on, "OFF must not restart inside configured 1K band");
    }

    // 再起動ヒステリシス床: 既定 0.01 K、0なら ε のみ。OnOffPolicy も検証。
    {
        using aircon::onoff::restartBandK;
        using aircon::onoff::decide;
        using aircon::onoff::OnOffPolicy;
        expectNear(restartBandK(0.001), 0.01, 0.0, "default floor is 0.01 K");
        expectNear(restartBandK(0.001, 0.0), 0.001, 0.0, "floor 0 uses tolerance only");
        expectNear(restartBandK(0.5, 0.2), 0.5, 0.0, "tolerance above floor wins");
        expectNear(restartBandK(0.1, 0.5), 0.5, 0.0, "floor above tolerance wins");

        const auto ordinary = OnOffPolicy::make(false, 0.001, 0.25);
        expectNear(ordinary.restartBandFloorK, 0.25, 0.0, "ordinary policy uses configured floor");
        expectNear(ordinary.trustBandK, 1.0, 0.0, "trust band keeps 1 K floor");
        expectTrue(!ordinary.idealRoomLoad,
                   "ordinary policy allows flow trust and min_process");
        const auto ideal = OnOffPolicy::make(true, 0.001, 0.01);
        expectNear(ideal.restartBandFloorK, 0.01, 0.0, "ideal policy uses the same 0.01 K floor");
        expectTrue(ideal.idealRoomLoad,
                   "ideal policy disables flow trust and min_process");
        const auto idealWide = OnOffPolicy::make(true, 0.001, 1.0);
        expectNear(idealWide.restartBandFloorK, 1.0, 0.0, "ideal can still take a configured floor");

        using aircon::onoff::planMinProcess;
        using aircon::onoff::planMinProcessForCoolingDemand;
        const auto holdPlan = planMinProcess(ordinary, AirconRequestedMode::Heating, 160.0, 0.7, false);
        expectTrue(holdPlan.hold, "planMinProcess holds small heating load");
        expectNear(holdPlan.heatW, 700.0, 0.0, "planMinProcess converts kW to W");
        const auto coolPlan = planMinProcessForCoolingDemand(160.0, 0.7, false);
        expectTrue(coolPlan.hold && std::string(coolPlan.modeKey) == "cooling",
                   "cooling demand plan uses cooling mode key");
        const auto idealSkip = planMinProcess(ideal, AirconRequestedMode::Heating, 160.0, 0.7, false);
        expectTrue(!idealSkip.hold && idealSkip.heatW == 0.0,
                   "ideal planMinProcess leaves hold off");

        // 冷房・停止中: 設定+0.5 K は既定床では再起動しないが、床0では起動する。
        const auto stayOff = decide(AirconRequestedMode::Cooling, false, 27.5, 27.0, 0.001, false, 0.0, 1.0, 1.0);
        expectTrue(!stayOff.shouldBeOn, "0.5 K overshoot stays OFF with 1 K floor");
        const auto turnOn = decide(AirconRequestedMode::Cooling, false, 27.5, 27.0, 0.001, false, 0.0, 1.0, 0.0);
        expectTrue(turnOn.shouldBeOn, "0.5 K overshoot turns ON with floor 0");

        const auto nanKeep = decide(AirconRequestedMode::Auto, false, std::numeric_limits<double>::quiet_NaN(), 24.0,
                                    0.001, false, 0.0, 1.0, 0.0);
        expectTrue(!nanKeep.shouldBeOn, "NaN temperature must not force AUTO ON");

        using aircon::onoff::OnOffHoldState;
        using aircon::onoff::holdOscillatingOnOff;
        using aircon::onoff::commitOnOffHold;
        OnOffHoldState hold;
        const auto first = holdOscillatingOnOff(true, false, hold);
        expectTrue(first.shouldBeOn && !first.held, "first flip is allowed");
        commitOnOffHold(false, true, hold);
        const auto reverse = holdOscillatingOnOff(false, true, hold);
        expectTrue(reverse.shouldBeOn && reverse.held, "reverse flip freezes previous ON");
        expectTrue(hold.frozen && hold.frozenOn, "hold records frozen ON");
        const auto stayed = holdOscillatingOnOff(false, true, hold);
        expectTrue(stayed.shouldBeOn && stayed.held, "frozen state is kept");
        const auto physicalOff = holdOscillatingOnOff(false, true, hold, true);
        expectTrue(!physicalOff.shouldBeOn && physicalOff.held && !hold.frozenOn,
                   "physical stop can release an already frozen ON");
        OnOffHoldState secondFlip{true, false, false};
        const auto boundedOff = holdOscillatingOnOff(false, true, secondFlip, true);
        expectTrue(!boundedOff.shouldBeOn && boundedOff.held && secondFlip.frozen,
                   "physical stop freezes OFF instead of reversing duty");
        OnOffHoldState durationOn{true, false, false};
        const auto duration = holdOscillatingOnOff(true, true, durationOn, true);
        expectTrue(duration.shouldBeOn && !duration.held, "ordinary ON request retains duration guard");
        OnOffHoldState fresh{};
        const auto firstOff = holdOscillatingOnOff(false, true, fresh, true);
        expectTrue(!firstOff.shouldBeOn && !firstOff.held, "first OFF transition is not held");
    }

    {
        using aircon::onoff::OnOffDurationState;
        using aircon::onoff::applyMinOnOffDuration;
        using aircon::onoff::shouldThrottleOnOffControl;
        using aircon::onoff::OnOffTimingLimits;
        OnOffDurationState dur;
        const auto blockedOff = applyMinOnOffDuration(false, true, dur, 3, 0);
        expectTrue(blockedOff.held && blockedOff.shouldBeOn,
                   "min_on blocks OFF while steps below threshold");
        dur.stepsInCurrentState = 3;
        const auto allowOff = applyMinOnOffDuration(false, true, dur, 3, 0);
        expectTrue(!allowOff.held && !allowOff.shouldBeOn, "min_on allows OFF at threshold");
        dur.stepsInCurrentState = 1;
        const auto blockedOn = applyMinOnOffDuration(true, false, dur, 0, 2);
        expectTrue(blockedOn.held && !blockedOn.shouldBeOn,
                   "min_off blocks ON while steps below threshold");
        OnOffTimingLimits everyStep;
        everyStep.controlIntervalTimesteps = 0;
        everyStep.simulationTimestepIndex = 1;
        expectTrue(!shouldThrottleOnOffControl(everyStep), "interval 0 evaluates every step");
        OnOffTimingLimits skip2;
        skip2.controlIntervalTimesteps = 2;
        skip2.simulationTimestepIndex = 1;
        expectTrue(shouldThrottleOnOffControl(skip2), "interval 2 skips odd steps");
        skip2.simulationTimestepIndex = 2;
        expectTrue(!shouldThrottleOnOffControl(skip2), "interval 2 evaluates even steps");
    }

    // タイムステップ内の 2 回目の反転は適用せず、前回状態を保つ。
    {
        ThermalNetwork net;
        auto room = makeNode("ROOM", "normal", 20.0);
        auto ac = makeNode("AC_HOLD", "aircon", 20.0);
        ac.model = "IDEAL";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = true;
        ac.set_node = "ROOM";
        ac.in_node = "ROOM";
        ac.current_pre_temp = 20.0;
        ac.current_requested_pre_temp = 20.0;
        ac.required_heat_w = 0.5;
        net.addNode(room);
        net.addNode(ac);
        AirconController local;
        std::ostringstream logs;
        local.initializeModels(net, logs, 0);
        FlowRateMap flows;
        flows[{"ROOM", "AC_HOLD"}] = 0.1;
        expectTrue(!local.controlAllAircons(net, 0.001, logs, nullptr, 1e-9, nullptr, &flows),
                   "near-zero Qreq turns heating OFF");
        expectTrue(!net.getNode("AC_HOLD").on, "first flip to OFF is applied");

        net.getNode("ROOM").current_t = 19.9;
        net.getNode("AC_HOLD").required_heat_w = std::numeric_limits<double>::quiet_NaN();
        std::ostringstream logs2;
        expectTrue(local.controlAllAircons(net, 0.001, logs2, nullptr, 1e-9, nullptr, &flows),
                   "reverse restart is held");
        expectTrue(!net.getNode("AC_HOLD").on, "chatter keeps previous OFF");
        expectTrue(logs2.str().find("onoff_hold") != std::string::npos, "hold is logged");
    }

    // inMinProcessHoldBand の符号表（コントローラを通さない単体）。
    {
        using aircon::onoff::inMinProcessHoldBand;
        using aircon::onoff::signedMinProcessHeatW;
        using aircon::onoff::buildRequiredHeatTrust;
        using aircon::capacity::catalogueWatts;
        expectTrue(inMinProcessHoldBand("heating", 160.0, 773.4),
                   "heating small positive is in hold band");
        expectTrue(!inMinProcessHoldBand("heating", -65.9, 773.4),
                   "heating negative is outside hold band");
        expectTrue(!inMinProcessHoldBand("heating", 0.0, 773.4),
                   "heating zero is outside hold band");
        expectTrue(inMinProcessHoldBand("heating", 800.0, 773.4),
                   "heating 1.03x min_process stays in hold band");
        expectTrue(inMinProcessHoldBand("heating", 844.34, 773.4),
                   "heating 1.09x min_process stays in hold band");
        expectTrue(!inMinProcessHoldBand("heating", 1000.0, 773.4),
                   "heating above 1.2x min_process is outside hold band");
        expectTrue(inMinProcessHoldBand("heating", 963.4, 773.4, aircon::onoff::kLoadDeadbandW, true),
                   "heating 1.25x min_process stays in hold once entered");
        expectTrue(!inMinProcessHoldBand("heating", 963.4, 773.4),
                   "heating 1.25x min_process does not enter hold");
        expectTrue(inMinProcessHoldBand("heating", 1200.0, 773.4, aircon::onoff::kLoadDeadbandW, true),
                   "heating 1.55x min_process stays in hold until timestep end");
        expectTrue(inMinProcessHoldBand("heating", 1254.18, 773.4, aircon::onoff::kLoadDeadbandW, true),
                   "heating 1.62x min_process (year-run period-2) stays in hold");
        expectTrue(!inMinProcessHoldBand("heating", 1254.18, 773.4),
                   "heating 1.62x min_process does not enter hold");
        expectTrue(!inMinProcessHoldBand("heating", -65.9, 773.4, aircon::onoff::kLoadDeadbandW, true),
                   "heating opposite-sign Qreq exits hold even if previously held");
        expectTrue(inMinProcessHoldBand("cooling", -1254.18, 773.4, aircon::onoff::kLoadDeadbandW, true),
                   "cooling 1.62x min_process stays in hold once entered");
        expectTrue(inMinProcessHoldBand("cooling", -160.0, 773.4),
                   "cooling small negative is in hold band");
        expectTrue(!inMinProcessHoldBand("cooling", 65.9, 773.4),
                   "cooling positive is outside hold band");
        expectNear(signedMinProcessHeatW("heating", 773.4), 773.4, 1e-12,
                   "heating signed min is positive");
        expectNear(signedMinProcessHeatW("cooling", 773.4), -773.4, 1e-12,
                   "cooling signed min is negative");
        expectNear(catalogueWatts(0.7), 700.0, 1e-12,
                   "catalogueWatts converts kW to W");
        expectNear(catalogueWatts(std::nullopt), 0.0, 0.0,
                   "catalogueWatts nullopt is 0");
        const auto trustOk = buildRequiredHeatTrust(20.0, 20.0, 20.0, 1.0, false, 0.1);
        expectTrue(trustOk.nearEffectiveSetpoint && !trustOk.capacityLimited &&
                       !trustOk.effectiveDetunedFromRequest && !trustOk.processFlowTooLow,
                   "buildRequiredHeatTrust healthy case");
        const auto trustLowFlow = buildRequiredHeatTrust(20.0, 20.0, 20.0, 1.0, false, 1e-5);
        expectTrue(trustLowFlow.processFlowTooLow, "buildRequiredHeatTrust flags tiny flow");
        const auto trustNoFlow = buildRequiredHeatTrust(20.0, 20.0, 20.0, 1.0, true, std::nullopt);
        expectTrue(trustNoFlow.capacityLimited && !trustNoFlow.processFlowTooLow,
                   "buildRequiredHeatTrust skips flow check when nullopt");
    }
    {
        auto runHoldMin = [&](AirconRequestedMode mode, double freeTemp, double qReq,
                              bool expectHold, const std::string& msg, bool duct = false, bool ideal = false) {
            ThermalNetwork net;
            auto room = makeNode("ROOM", "normal", freeTemp);
            auto ac = makeNode("HOLD", "aircon", freeTemp);
            ac.model = "IDEAL";
            ac.current_mode = mode;
            ac.on = false;
            ac.set_node = "ROOM";
            ac.in_node = "ROOM";
            setRequestedAndEffective(ac, 20.0);
            ac.ac_spec = nlohmann::json{
                {"Q", {{"heating", {{"min", 2.7069}, {"rtd", 7.2}}},
                       {"cooling", {{"min", 2.7069}, {"rtd", 7.2}}}}},
                {"min_process", {{"heating", 2.7069}, {"cooling", 2.7069}}},
            };
            ac.initializeAirconSpec();
            net.addNode(room);
            net.addNode(ac);
            AirconController local;
            std::ostringstream logs;
            local.initializeModels(net, logs, 0);
            FlowRateMap flows;
            flows[{"ROOM", "HOLD"}] = 0.1;

            (void)local.controlAllAircons(net, 0.5, logs, nullptr, 1e-9, nullptr, &flows);

            net.getNode("ROOM").current_t = 20.0;
            auto& held = net.getNode("HOLD");
            held.on = true;
            held.required_heat_w = qReq;
            if (duct) held.model = "DUCT_CENTRAL";
            if (ideal) held.control_mode = AirconControlMode::IdealRoomLoad;
            setRequestedAndEffective(held, 20.0);
            std::ostringstream logs2;
            (void)local.controlAllAircons(net, 0.5, logs2, nullptr, 1e-9, nullptr, &flows);

            const double signedMin =
                (mode == AirconRequestedMode::Cooling) ? -2706.9 : 2706.9;
            if (expectHold) {
                expectTrue(held.on, msg + " stays ON");
                expectNear(held.required_heat_w, (duct || ideal) ? qReq : signedMin, 1e-6, msg + " processes signed min_process");
                expectTrue(held.aircon_step.aircon_min_process_hold == !ideal, msg + " minimum hold state");
            } else {
                // |Qreq| がデッドバンド以下なら OFF（min_process でも負荷0は止める）
                expectTrue(!held.on, msg + " turns OFF");
                expectTrue(!std::isfinite(held.required_heat_w), msg + " clears required heat");
            }
        };
        runHoldMin(AirconRequestedMode::Heating, 18.9, 160.0, true,
                   "heating below min_process processes minimum");
        runHoldMin(AirconRequestedMode::Heating, 18.9, 160.0, true, "duct preserves raw demand", true);
        runHoldMin(AirconRequestedMode::Heating, 18.9, 160.0, true, "ideal reports raw demand", false, true);
        runHoldMin(AirconRequestedMode::Heating, 19.5, 0.0, false,
                   "heating with near-zero load turns OFF");
        runHoldMin(AirconRequestedMode::Heating, 20.0, -65.9, false,
                   "heating with negative Qreq turns OFF (not abs hold)");
        runHoldMin(AirconRequestedMode::Cooling, 21.2, -160.0, true,
                   "cooling below min_process processes minimum");
        runHoldMin(AirconRequestedMode::Cooling, 20.0, 65.9, false,
                   "cooling with positive Qreq turns OFF (not abs hold)");
    }

    // AirconStateProposal: ON/OFF 変化で OnOffChanged が立つ
    {
        thermal.addNode(makeNode("ROOM2", "normal", 18.0));
        auto& room = thermal.getNode("ROOM2");
        auto& ac = thermal.getNode("B");
        ac.set_node = "ROOM2";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = false;
        setRequestedAndEffective(ac, 26.0);
        room.current_t = 18.0;
        std::ostringstream logs;
        std::vector<AirconStateProposal> proposals;
        (void)controller.controlAllAircons(thermal, 0.5, logs, nullptr, 1e-9, &proposals);
        expectTrue(ac.on, "cold room should turn heating ON");
        bool sawOnOff = false;
        for (const auto& p : proposals) {
            if (p.airconKey == "B" && hasReason(p.reasons, AirconRecomputeReason::OnOffChanged)) {
                sawOnOff = true;
                expectNear(p.requestedSetpoint, 26.0, 1e-12, "proposal requested");
                expectNear(p.effectiveSetpoint, 26.0, 1e-12, "proposal effective after ON");
            }
        }
        expectTrue(sawOnOff, "ON transition should set OnOffChanged in proposal");
    }

    // ON/OFF は要求設定温度を参照し、能力補正後の実効設定には引きずられない
    {
        thermal.addNode(makeNode("ROOM", "normal", 21.0));
        auto& room = thermal.getNode("ROOM");
        auto& ac = thermal.getNode("B");
        ac.set_node = "ROOM";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = true;
        ac.current_requested_pre_temp = 26.0;
        ac.current_pre_temp = 22.0;  // 能力制限後の実効値を模擬
        ac.aircon_control_state = AirconControlState::CapacityLimited;
        room.current_t = 21.0;
        std::ostringstream logs;
        (void)controller.controlAllAircons(thermal, 0.5, logs);
        expectTrue(ac.on, "heating below requested setpoint should stay ON");
        expectNear(ac.current_requested_pre_temp, 26.0, 1e-12, "requested unchanged by control");
        // CapacityLimited 中は実効設定を維持
        expectNear(ac.current_pre_temp, 22.0, 1e-12, "effective setpoint kept while CapacityLimited");
    }

    // 能力制限中に Qreq が負でも OFF しない（実効設定を下げた拘束の反転負荷）
    {
        thermal.addNode(makeNode("ROOM_CAP", "normal", 18.0));
        auto& room = thermal.getNode("ROOM_CAP");
        auto& ac = thermal.getNode("B");
        ac.set_node = "ROOM_CAP";
        ac.current_mode = AirconRequestedMode::Heating;
        ac.on = true;
        ac.current_requested_pre_temp = 23.0;
        ac.current_pre_temp = 18.0;
        ac.aircon_control_state = AirconControlState::CapacityLimited;
        ac.required_heat_w = -3203.4;  // 実効18℃拘束では除熱側に見える
        room.current_t = 18.0;
        std::ostringstream logs;
        (void)controller.controlAllAircons(thermal, 0.5, logs);
        expectTrue(ac.on, "CapacityLimited heating must not OFF on negative Qreq");
        expectNear(ac.current_pre_temp, 18.0, 1e-12, "effective setpoint kept after Qreq skip");
    }

    // 異常系: set_node が存在しない場合は黙って 0℃ にせず例外
    {
        auto& b = thermal.getNode("B");
        b.on = true;
        b.current_mode = AirconRequestedMode::Cooling;
        b.in_node = "IN";
        b.set_node = "NO_SUCH_SET";
        bool threw = false;
        try {
            (void)controller.controlAllAircons(thermal, 0.5, std::cout);
        } catch (const std::exception&) {
            threw = true;
        }
        expectTrue(threw, "missing set_node should throw");
        b.set_node.clear();
    }

    // IDEAL（モデルなし）も制御キーに入る
    {
        ThermalNetwork tIdeal;
        tIdeal.addNode(makeNode("R", "normal", 20.0));
        auto ac = makeNode("AC_IDEAL", "aircon", 20.0);
        ac.set_node = "R";
        ac.model = "IDEAL";
        tIdeal.addNode(ac);
        AirconController cIdeal;
        std::ostringstream logs;
        cIdeal.initializeModels(tIdeal, logs, 0);
        const auto& keys = cIdeal.getAirconKeys();
        expectTrue(keys.size() == 1 && keys[0] == "AC_IDEAL", "IDEAL aircon must be in getAirconKeys");
        expectTrue(cIdeal.getModel("AC_IDEAL") == nullptr, "IDEAL has no COP model");
    }

    // applyPreset: モード継続時は前ステップの ON/OFF を維持
    {
        ThermalNetwork tP;
        tP.addNode(makeNode("R", "normal", 20.0));
        auto ac = makeNode("AC_P", "aircon", 20.0);
        ac.set_node = "R";
        ac.model = "IDEAL";
        ac.current_mode = AirconRequestedMode::Heating;
        tP.addNode(ac);
        AirconController cP;
        std::ostringstream logs;
        cP.initializeModels(tP, logs, 0);
        cP.applyPreset(tP, logs);
        expectTrue(tP.getNode("AC_P").on, "first preset starts ON");
        expectTrue(tP.getNode("AC_P").aircon_control_state == AirconControlState::SetpointControlled,
                   "preset state: first preset starts ON");
        tP.getNode("AC_P").on = false;
        cP.applyPreset(tP, logs);
        expectTrue(!tP.getNode("AC_P").on, "continued HEATING keeps previous OFF");
        expectTrue(tP.getNode("AC_P").aircon_control_state == AirconControlState::Off,
                   "preset state: continued HEATING keeps previous OFF");
        tP.getNode("AC_P").current_mode = AirconRequestedMode::Cooling;
        cP.applyPreset(tP, logs);
        expectTrue(tP.getNode("AC_P").on, "mode switch HEATING→COOLING restarts ON");
        expectTrue(tP.getNode("AC_P").aircon_control_state == AirconControlState::SetpointControlled,
                   "preset state: mode switch HEATING→COOLING restarts ON");
    }

    // スケジュール起動: 室温が設定を満たしていれば OFF から解き始め、要否は再起動幅なしで判定
    {
        const auto start = [](AirconRequestedMode mode, double room, bool predict,
                              const std::string& model = "RAC", std::optional<std::uint32_t> minOff = std::nullopt,
                              std::uint32_t defaultOff = 0) {
            ThermalNetwork net;
            net.addNode(makeNode("R", "normal", room));
            auto ac = makeNode("AC", "aircon", room);
            ac.set_node = ac.in_node = "R";
            ac.model = "IDEAL";  // モデル生成は不要。判定に使う機種名は初期化後に入れる
            ac.current_mode = AirconRequestedMode::Off;
            net.addNode(ac);
            AirconController c;
            std::ostringstream logs;
            c.initializeModels(net, logs, 0);
            auto& unit = net.getNode("AC");
            unit.model = model;
            unit.current_pre_temp = unit.current_requested_pre_temp = 20.0;
            unit.min_off_timesteps = minOff;
            // Start ON for the lockout case. An already stopped unit has completed its initial wait.
            unit.on = defaultOff > 0;
            c.beginOnOffDurationTimestep(net);
            c.applyPreset(net, logs, predict);
            c.endOnOffDurationTimestep(net);
            c.beginOnOffDurationTimestep(net);
            unit.current_mode = mode;
            c.applyPreset(net, logs, predict, defaultOff);
            const bool startedOn = unit.on;
            // 解いた結果、室温が設定をわずかに割った状態（再起動幅 0.1 K の内側）を模擬する。
            net.getNode("R").current_t = mode == AirconRequestedMode::Cooling ? 20.05 : 19.95;
            std::vector<AirconStateProposal> proposals;
            c.controlAllAircons(net, 0.001, logs, nullptr, 0.0, &proposals, nullptr, 0.01, 0.1);
            return std::make_pair(startedOn, unit.on);
        };
        const auto H = AirconRequestedMode::Heating;
        const auto C = AirconRequestedMode::Cooling;
        expectTrue(start(H, 21.0, true) == std::make_pair(false, true),
                   "satisfied heating start: solve OFF first, then start inside the restart band");
        expectTrue(start(C, 19.0, true) == std::make_pair(false, true),
                   "satisfied cooling start: solve OFF first, then start inside the restart band");
        expectTrue(start(H, 19.0, true).first && start(C, 21.0, true).first,
                   "demand at schedule start keeps the ON trial");
        expectTrue(start(H, 19.0, false, "RAC", 0, 2).first &&
                   !start(H, 19.0, false, "RAC", std::nullopt, 2).first,
                   "zero duration permits restart after one interval while two intervals lock it out");
        expectTrue(start(H, 21.0, false).first, "prediction disabled keeps the ON trial");
        expectTrue(start(H, 21.0, true, "DUCT_CENTRAL").first, "duct unit keeps the ON trial");
        expectTrue(start(H, 21.0, true, "RAC", 2).first, "minimum OFF time keeps the ON trial");
    }

    // 熱ソルバが required_heat_w を符号付き処理熱量として書く
    {
        auto makeSolveConstants = []() {
            SimulationConstants c{};
            c.temperatureCalc = true;
            c.thermalTolerance = 1e-3;
            c.thermalBalanceToleranceW = 1.0;
            c.timestep = 3600;
            return c;
        };

        auto addAirconLoop = [](ThermalNetwork& net, const std::string& roomKey,
                                const std::string& acKey, const std::string& outKey,
                                double flow, bool acBeforeRoom) {
            VertexProperties out{};
            out.key = outKey;
            out.type = "normal";
            out.calc_t = false;
            out.current_t = 0.0;
            VertexProperties room{};
            room.key = roomKey;
            room.type = "normal";
            room.calc_t = true;
            room.current_t = 20.0;
            VertexProperties ac{};
            ac.key = acKey;
            ac.type = "aircon";
            ac.calc_t = true;
            ac.on = true;
            ac.set_node = roomKey;
            ac.in_node = roomKey;
            ac.current_pre_temp = 20.0;
            ac.current_requested_pre_temp = 20.0;
            ac.current_t = 20.0;
            ac.current_mode = AirconRequestedMode::Heating;
            if (acBeforeRoom) {
                net.addNode(ac);
                net.addNode(room);
            } else {
                net.addNode(room);
                net.addNode(ac);
            }
            net.addNode(out);

            EdgeProperties cond{};
            cond.key = "cond_" + roomKey;
            cond.unique_id = cond.key;
            cond.type = "conductance";
            cond.subtype = "conduction";
            cond.source = roomKey;
            cond.target = outKey;
            cond.conductance = 50.0; // 外気 0℃・設定 20℃ → 約 1000W 暖房需要
            net.addEdge(cond);

            EdgeProperties ret{};
            ret.key = "ret_" + acKey;
            ret.unique_id = ret.key;
            ret.type = "advection";
            ret.source = roomKey;
            ret.target = acKey;
            ret.flow_rate = flow;
            ret.is_aircon_inflow = true;
            net.addEdge(ret);

            EdgeProperties sup{};
            sup.key = "sup_" + acKey;
            sup.unique_id = sup.key;
            sup.type = "advection";
            sup.source = acKey;
            sup.target = roomKey;
            sup.flow_rate = flow;
            net.addEdge(sup);
        };

        // 暖房需要: required_heat_w > 0
        {
            ThermalNetwork net;
            addAirconLoop(net, "ROOM", "AC", "OUT", 0.2, /*acBeforeRoom=*/false);
            std::ostringstream logs;
            ThermalSolverLinearDirect::resetDirectTSolverContext();
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, makeSolveConstants(), logs);
            const double q = net.getNode("AC").required_heat_w;
            expectTrue(std::isfinite(q) && q > 100.0, "heating load case: required_heat_w > 0");
            // 外気0℃・設定20℃・conductance=50 → 約1000W の暖房負荷（容量過渡を含む）
            expectTrue(q > 800.0, "heating load roughly matches UA*dT scale");
        }
        // 頂点順を逆にしても同じ
        {
            ThermalNetwork net;
            addAirconLoop(net, "ROOM2", "AC2", "OUT2", 0.2, /*acBeforeRoom=*/true);
            std::ostringstream logs;
            ThermalSolverLinearDirect::resetDirectTSolverContext();
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, makeSolveConstants(), logs);
            const double q = net.getNode("AC2").required_heat_w;
            expectTrue(std::isfinite(q) && q > 100.0, "vertex-order independent heating Qreq > 0");
        }
        // 冷房需要: 外気高温・設定低め
        {
            ThermalNetwork net;
            addAirconLoop(net, "ROOMC", "ACC", "OUTC", 0.2, false);
            net.getNode("OUTC").current_t = 35.0;
            net.getNode("ACC").current_pre_temp = 24.0;
            net.getNode("ACC").current_requested_pre_temp = 24.0;
            net.getNode("ACC").current_mode = AirconRequestedMode::Cooling;
            net.getNode("ROOMC").current_t = 24.0;
            std::ostringstream logs;
            ThermalSolverLinearDirect::resetDirectTSolverContext();
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, makeSolveConstants(), logs);
            const double q = net.getNode("ACC").required_heat_w;
            expectTrue(std::isfinite(q) && q < -100.0, "cooling load case: required_heat_w < 0");
        }
        // 負荷なしに近い: 外気=設定、伝導のみ → Q≈0
        {
            ThermalNetwork net;
            addAirconLoop(net, "ROOM0", "AC0", "OUT0", 0.2, false);
            net.getNode("OUT0").current_t = 20.0;
            std::ostringstream logs;
            ThermalSolverLinearDirect::resetDirectTSolverContext();
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, makeSolveConstants(), logs);
            const double q = net.getNode("AC0").required_heat_w;
            expectTrue(std::isfinite(q) && std::abs(q) < 5.0, "no-load case: required_heat_w ≈ 0");
        }
        // 遠隔 set: set=LDK, in/out=階間（AC↔set 直結なし）。階間→LDK の伝導で間接制御。
        {
            ThermalNetwork net;
            VertexProperties out{};
            out.key = "OUT_R";
            out.type = "normal";
            out.calc_t = false;
            out.current_t = 0.0;
            VertexProperties ldk{};
            ldk.key = "LDK";
            ldk.type = "normal";
            ldk.calc_t = true;
            ldk.current_t = 20.0;
            VertexProperties zone{};
            zone.key = "ZONE";
            zone.type = "normal";
            zone.calc_t = true;
            zone.current_t = 20.0;
            VertexProperties ac{};
            ac.key = "AC_R";
            ac.type = "aircon";
            ac.calc_t = true;
            ac.on = true;
            ac.set_node = "LDK";
            ac.in_node = "ZONE";
            ac.current_pre_temp = 20.0;
            ac.current_requested_pre_temp = 20.0;
            ac.current_t = 20.0;
            ac.current_mode = AirconRequestedMode::Heating;
            net.addNode(ldk);
            net.addNode(zone);
            net.addNode(ac);
            net.addNode(out);

            EdgeProperties loss{};
            loss.key = "loss_ldk";
            loss.unique_id = loss.key;
            loss.type = "conductance";
            loss.subtype = "conduction";
            loss.source = "LDK";
            loss.target = "OUT_R";
            loss.conductance = 50.0;
            net.addEdge(loss);

            EdgeProperties couple{};
            couple.key = "zone_ldk";
            couple.unique_id = couple.key;
            couple.type = "conductance";
            couple.subtype = "conduction";
            couple.source = "ZONE";
            couple.target = "LDK";
            couple.conductance = 200.0;
            net.addEdge(couple);

            EdgeProperties ret{};
            ret.key = "ret_remote";
            ret.unique_id = ret.key;
            ret.type = "advection";
            ret.source = "ZONE";
            ret.target = "AC_R";
            ret.flow_rate = 0.2;
            ret.is_aircon_inflow = true;
            net.addEdge(ret);

            EdgeProperties sup{};
            sup.key = "sup_remote";
            sup.unique_id = sup.key;
            sup.type = "advection";
            sup.source = "AC_R";
            sup.target = "ZONE";
            sup.flow_rate = 0.2;
            net.addEdge(sup);

            std::ostringstream logs;
            ThermalSolverLinearDirect::resetDirectTSolverContext();
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, makeSolveConstants(), logs);
            const double q = net.getNode("AC_R").required_heat_w;
            expectTrue(std::isfinite(q) && q > 100.0,
                       "remote-set heating: required_heat_w > 0 (coil fallback)");
            expectNear(net.getNode("LDK").current_t, 20.0, 1e-3,
                       "remote-set heating: LDK held at setpoint");
        }
    }

    return finish();
}
