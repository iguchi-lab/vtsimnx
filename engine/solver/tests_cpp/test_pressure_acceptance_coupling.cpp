#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <streambuf>
#include <vector>

#include <boost/range/iterator_range.hpp>

#include "core/thermal/thermal_solver.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/ventilation/pressure_solver.h"
#include "core/ventilation/passive_dead_end_reduction.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_coupled_step.h"
#include "simulation_error.h"
#include "simulation_metrics.h"
#include "types/common_types.h"
#include "vtsimnx_solver_timing.h"

namespace {

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        throw std::runtime_error(msg + " actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
    }
}

VertexProperties makeVentNode(const std::string& key, bool calcP, double p0) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_p = calcP;
    v.current_p = p0;
    v.current_t = 20.0;
    v.v = 100.0;
    return v;
}

VertexProperties makeThermalNode(const std::string& key, bool calcT, double t0) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_t = calcT;
    v.current_t = t0;
    v.v = 100.0;
    return v;
}

EdgeProperties makeFixedFlow(const std::string& key,
                             const std::string& s,
                             const std::string& t,
                             double q) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "fixed_flow";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.flow_rate = q;
    e.current_vol = q;
    e.vol = {q};
    return e;
}

EdgeProperties makeOpening(const std::string& key,
                           const std::string& s,
                           const std::string& t) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "simple_opening";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.alpha = 0.65;
    e.area = 1.0;
    e.h_from = 0.0;
    e.h_to = 0.0;
    return e;
}

void testFloatingPressureReduction() {
    Graph graph;
    const auto a = boost::add_vertex(makeVentNode("a",true,7.),graph);
    const auto b = boost::add_vertex(makeVentNode("b",true,-4.),graph);
    const auto e = boost::add_edge(a,b,makeOpening("a->b","a","b"),graph).first;
    for (double error : {0.,0.01}) {
        ventilation::PassiveDeadEndReduction reduction(graph,true);
        PressureSolveResult trial;
        trial.accepted = true;
        trial.pressures = {{"a",7.},{"b",-4.}};
        trial.balances = {{"a",error},{"b",0.}};
        reduction.expand(trial,1e-9);
        expectTrue(graph[a].calc_p && graph[b].calc_p && graph[e].current_enabled,
                   "restore the complete pressure graph");
        expectNear(trial.pressures.at("b"),7.,1e-12,"floating component uses initial reference");
        expectTrue(trial.accepted == (error == 0.),"reference must satisfy mass balance");
    }
}

SimulationConstants baseConstants() {
    SimulationConstants c{};
    c.logVerbosity = 0;
    c.pressureCalc = true;
    c.temperatureCalc = false;
    c.humidityCalc = false;
    c.ventilationMassBalance = false; // 受理・ファン再起動の体積流量ケース
    c.ventilationTolerance = 1e-8;
    c.timestep = 3600;
    return c;
}

// 不採用圧力を apply せず PressureNotConverged で止まり、熱も汚染しない
void testRejectedPressureNotAppliedAndNoThermal(bool refine = false) {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    // The single-field entry must reject joint calculations before mutating either graph.
    constants.temperatureCalc = true;
    constants.pressureCalc = true;

    // ROOM へ流入のみ・流出なし → 質量収支不能
    auto room = makeVentNode("ROOM", true, 0.0);
    auto ext = makeVentNode("EXT", false, 10.0);
    std::vector<VertexProperties> nodes = {room, ext};
    std::vector<EdgeProperties> vent = {makeFixedFlow("EXT->ROOM", "EXT", "ROOM", 0.1)};

    VentilationNetwork ventNet;
    ThermalNetwork thermal;
    ventNet.buildFromData(nodes, vent, constants, logs);

    auto roomT = makeThermalNode("ROOM", true, 25.0);
    auto extT = makeThermalNode("EXT", false, 0.0);
    std::vector<VertexProperties> tNodes = {roomT, extT};
    std::vector<EdgeProperties> th;
    thermal.buildFromData(tNodes, th, vent, constants, logs);

    const double pRoomBefore = ventNet.getGraph()[ventNet.getKeyToVertex().at("ROOM")].current_p;
    const double tRoomBefore = thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_t;

    bool blocked = false;
    try {
        (void)performCoupledStepCalculation(ventNet, thermal, constants, logs, timings, "joint");
    } catch (const std::runtime_error& e) {
        blocked = std::string(e.what()).find("sequential_entry") != std::string::npos;
    }
    expectTrue(blocked, "joint solve cannot enter sequential path");
    constants.temperatureCalc = false;
    bool threw = false;
    try {
        (void)performCoupledStepCalculation(ventNet, thermal, constants, logs, timings, "rej", nullptr, refine);
    } catch (const simulation::Error& e) {
        threw = true;
        expectTrue(e.code() == simulation::ErrorCode::PressureNotConverged,
                   "coupled: PressureNotConverged");
        expectTrue(std::string(simulation::toErrorCodeString(e.code())) == "pressure_not_converged",
                   "coupled: api string");
    }
    expectTrue(threw, "coupled must throw on rejected pressure");
    expectNear(ventNet.getGraph()[ventNet.getKeyToVertex().at("ROOM")].current_p,
               pRoomBefore, 0.0, "pressure graph unchanged");
    expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_t,
               tRoomBefore, 0.0, "thermal not polluted");
    expectTrue(!ventNet.getLastPressureConverged(), "lastPressureConverged false");
}

// 弱い隙間では体積流量収支の合格だけでは圧力の数値精度が足りない場合がある。
void testCouplingRefinesAnAlreadyAcceptedWeakGapSolution() {
    std::ostringstream logs;
    TimingList timings;
    auto c = baseConstants();
    c.ventilationTolerance = 1e-6;
    std::vector<VertexProperties> nodes = {
        makeVentNode("HIGH", false, 10.0),
        makeVentNode("ROOM", true, 4.9),
        makeVentNode("LOW", false, 0.0),
    };
    auto inlet = makeOpening("HIGH->ROOM", "HIGH", "ROOM");
    auto outlet = makeOpening("ROOM->LOW", "ROOM", "LOW");
    for (auto* e : {&inlet, &outlet}) {
        e->type = "gap";
        e->a = 1e-6;
        e->n = 1.81;
    }
    VentilationNetwork ventNet;
    ThermalNetwork thermal;
    ventNet.buildFromData(nodes, {inlet, outlet}, c, logs);
    const auto ordinary = ventNet.solvePressureDetailed(c, logs);
    expectTrue(ordinary.accepted, "weak gap already satisfies physical flow tolerance");
    expectTrue(std::abs(ordinary.pressures.at("ROOM") - 5.0) > 1e-4,
               "accepted weak flow can still have pressure error");
    simulation::TimestepSolveMetrics metrics;
    const auto refined = performCoupledStepCalculation(ventNet, thermal, c, logs, timings,
                                                       "refine", &metrics, true);
    expectTrue(metrics.pressureCeresCalls == 0 && metrics.pressureCeresRefinement == 0 &&
               metrics.pressureCeresAfterNewton == 0 && metrics.pressureCeresOther == 0,
               "weak-gap coupling refinement uses the common Newton path");
    expectTrue(metrics.toJson().at("pressure_ceres_calls") == metrics.pressureCeresCalls,
               "Ceres dispatches exported");
    expectNear(refined.pressureMap.at("ROOM"), 5.0, 1e-7,
               "explicit coupling request reaches symmetric known pressure");
    const auto repeat = performCoupledStepCalculation(ventNet, thermal, c, logs, timings,
                                                      "repeat", nullptr, true);
    expectNear(repeat.pressureMap.at("ROOM"), refined.pressureMap.at("ROOM"), 1e-7,
               "refined pressure is stationary on repeated solve");
    expectTrue(ventNet.getLastPressureConverged(), "refined solution remains physically accepted");
}

// 全固定圧: 圧力求解スキップで流量評価し accepted
void testFixedPressureOnlyAccepted() {
    std::ostringstream logs;
    auto constants = baseConstants();
    auto a = makeVentNode("A", false, 20.0);
    auto b = makeVentNode("B", false, 0.0);
    std::vector<VertexProperties> nodes = {a, b};
    std::vector<EdgeProperties> vent = {makeFixedFlow("A->B", "A", "B", 0.25)};

    VentilationNetwork ventNet;
    ventNet.buildFromData(nodes, vent, constants, logs);
    for (auto e : boost::make_iterator_range(boost::edges(ventNet.getGraph()))) {
        ventNet.getGraph()[e].current_vol = 0.25;
        ventNet.getGraph()[e].type = "fixed_flow";
        ventNet.getGraph()[e].current_enabled = true;
    }

    PressureSolver solver(ventNet, logs);
    auto result = solver.solveDetailed(constants);
    expectTrue(result.accepted, "fixed-pressure: accepted");
    expectTrue(result.ceresCalls == 0, "fixed pressure bypasses Ceres");
    expectTrue(result.method == "fixed_pressure", "fixed-pressure: method");
    expectTrue(ventNet.getLastPressureConverged(), "fixed-pressure: flag");
    expectNear(result.flows.at({"A", "B"}), 0.25, 1e-12, "fixed-pressure: flow");
}

// 空の熱問題: 収束状態を明示設定
void testThermalNoActiveNodeState() {
    std::ostringstream logs;
    auto constants = baseConstants();
    constants.pressureCalc = false;
    constants.temperatureCalc = true;

    auto a = makeThermalNode("A", false, 18.0);
    auto b = makeThermalNode("B", false, 20.0);
    std::vector<VertexProperties> nodes = {a, b};
    std::vector<EdgeProperties> th;
    std::vector<EdgeProperties> vent;

    ThermalNetwork thermal;
    thermal.buildFromData(nodes, th, vent, constants, logs);
    // 汚染: 以前の失敗状態を擬似的に残す
    thermal.setLastThermalConvergence(false, 9.0, 9.0, "stale");
    thermal.solveTemperature(constants, logs);
    expectTrue(thermal.getLastThermalConverged(), "no-active: converged");
    expectNear(thermal.getLastThermalRmseBalance(), 0.0, 0.0, "no-active: rmse");
    expectTrue(thermal.getLastThermalMethod() == "DirectT(no-active-node)", "no-active: method");
}

// 通常の開口既知解が accepted のまま連成適用できる
void testAcceptedPressureAppliedInCoupledStep() {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    constants.temperatureCalc = false;

    auto outH = makeVentNode("OUT_H", false, 100.0);
    auto room = makeVentNode("ROOM", true, 0.0);
    auto outL = makeVentNode("OUT_L", false, 0.0);
    std::vector<VertexProperties> nodes = {outH, room, outL};
    std::vector<EdgeProperties> vent = {
        makeOpening("OUT_H->ROOM", "OUT_H", "ROOM"),
        makeOpening("ROOM->OUT_L", "ROOM", "OUT_L"),
    };

    VentilationNetwork ventNet;
    ThermalNetwork thermal;
    ventNet.buildFromData(nodes, vent, constants, logs);
    thermal.buildFromData(nodes, {}, vent, constants, logs);

    auto step = performCoupledStepCalculation(ventNet, thermal, constants, logs, timings, "ok");
    expectNear(step.pressureMap.at("ROOM"), 50.0, 1e-3, "coupled apply: room P");
    expectNear(ventNet.getGraph()[ventNet.getKeyToVertex().at("ROOM")].current_p,
               50.0, 1e-3, "graph updated");
    expectTrue(ventNet.getLastPressureConverged(), "accepted flag");
}

void testOrdinaryAcceptedDoesNotUseWindContinuation() {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    auto outH = makeVentNode("OUT_H", false, 100.0);
    auto room = makeVentNode("ROOM", true, 0.0);
    auto outL = makeVentNode("OUT_L", false, 0.0);
    VentilationNetwork ventNet;
    ThermalNetwork thermal;
    ventNet.buildFromData({outH, room, outL},
                          {makeOpening("OUT_H->ROOM", "OUT_H", "ROOM"),
                           makeOpening("ROOM->OUT_L", "ROOM", "OUT_L")},
                          constants, logs);
    simulation::TimestepSolveMetrics metrics;
    auto step = performCoupledStepCalculation(ventNet, thermal, constants, logs, timings,
                                              "id", &metrics);
    expectNear(step.pressureMap.at("ROOM"), 50.0, 1e-3, "identity room");
    expectTrue(metrics.pressureSolveCalls == 1, "identity: one pressure solve");
    expectTrue(metrics.pressureWindContinuationAttempts == 0, "identity: no continuation");
    expectTrue(logs.str().find("風圧継続: 開始") == std::string::npos, "identity: no log");
}

void testDeadEndRoundoffAndSmallPrescribedFlow() {
    for (bool prescribed : {false, true}) {
        std::ostringstream logs;
        TimingList timings;
        auto constants = baseConstants();
        auto ext = makeVentNode("EXT", false, 0.0);
        auto end = makeVentNode("END", !prescribed, 1e-5);
        auto edge = prescribed ? makeFixedFlow("EXT->END", "EXT", "END", 1e-13)
                               : makeOpening("EXT->END", "EXT", "END");
        // Pressure residual is already below its absolute tolerance, while a
        // massless mixing node still requires an exactly conservative row.
        if (!prescribed) edge.area = 1e-8;
        VentilationNetwork vent;
        ThermalNetwork thermal;
        vent.buildFromData({ext, end}, {edge}, constants, logs);
        thermal.buildFromData({ext, end}, {}, {edge}, constants, logs);
        auto step = performCoupledStepCalculation(vent, thermal, constants, logs, timings, "zero-flow");
        const double expected = prescribed ? 1e-13 : 0.0;
        expectNear(step.flowRates.at({"EXT", "END"}), expected, 0.0, "consistent transport flow");
        for (auto e : boost::make_iterator_range(boost::edges(vent.getGraph())))
            expectNear(vent.getGraph()[e].flow_rate, expected, 0.0, "authoritative branch flow");
    }
}

void testDeadEndTreeHydrostaticsAndFanRestart() {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    auto high = makeVentNode("HIGH", false, 100.0);
    auto low = makeVentNode("LOW", false, 0.0);
    auto room = makeVentNode("ROOM", true, -1000.0);
    auto duct = makeVentNode("DUCT", true, 3000.0);
    auto end = makeVentNode("END", true, -5000.0);
    duct.current_t = 10.0;
    end.current_t = 35.0;
    auto first = makeOpening("ROOM->DUCT", "ROOM", "DUCT");
    first.h_from = 1.0;
    first.h_to = 2.0;
    auto last = makeOpening("END->DUCT", "END", "DUCT");
    last.h_from = 3.0;
    last.h_to = 4.0;
    auto fan = makeFixedFlow("LOW->END", "LOW", "END", 0.0);
    fan.type = "fan"; // Prescribed flow takes precedence over a zero PQ curve.
    fan.q_max = fan.q1 = 0.0;
    std::vector<VertexProperties> nodes = {high, low, room, duct, end};
    std::vector<EdgeProperties> edges = {
        makeOpening("HIGH->ROOM", "HIGH", "ROOM"),
        makeOpening("ROOM->LOW", "ROOM", "LOW"), first, last,
        fan,
    };
    VentilationNetwork vent;
    ThermalNetwork thermal;
    vent.buildFromData(nodes, edges, constants, logs);
    auto step = performCoupledStepCalculation(vent, thermal, constants, logs, timings, "tree");
    expectNear(step.pressureMap.at("ROOM"), 50.0, 1e-6, "remaining network solution");
    auto& graph = vent.getGraph();
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        if (graph[e].key != first.key && graph[e].key != last.key) continue;
        const auto& s = graph[boost::source(e, graph)];
        const auto& t = graph[boost::target(e, graph)];
        const double ps = s.current_p - calculateDensity(s.current_t) * archenv::GRAVITY * graph[e].h_from;
        const double pt = t.current_p - calculateDensity(t.current_t) * archenv::GRAVITY * graph[e].h_to;
        expectNear(ps, pt, 1e-12, "recovered hydrostatic pressure");
        expectNear(graph[e].flow_rate, 0.0, 0.0, "exact structural zero");
        expectTrue(graph[e].current_enabled && s.calc_p && t.calc_p, "topology restored");
    }
    // The next solve must see a newly active prescribed fan and retain both
    // passive branches. No persistent zero-flow mask may suppress circulation.
    for (auto e : boost::make_iterator_range(boost::edges(graph)))
        if (graph[e].key == "LOW->END") graph[e].current_vol = 0.02;
    step = performCoupledStepCalculation(vent, thermal, constants, logs, timings, "restart");
    expectNear(step.flowRates.at({"END", "DUCT"}), 0.02, constants.ventilationTolerance, "fan restart end");
    expectNear(step.flowRates.at({"ROOM", "DUCT"}), -0.02, constants.ventilationTolerance, "fan restart duct");
}


void testStoppedFanPassiveCycleAndRestart() {
    std::ostringstream logs;
    TimingList timings;
    auto constants=baseConstants();
    std::vector<VertexProperties> nodes={
        makeVentNode("ROOM",false,8.),makeVentNode("R2",true,-20.),
        makeVentNode("RETURN",true,100.),makeVentNode("SUPPLY",true,-100.)
    };
    auto fan=makeFixedFlow("RETURN->SUPPLY","RETURN","SUPPLY",0.);
    fan.type="fan";
    fan.q_max=fan.q1=0.;
    std::vector<EdgeProperties> edges={
        makeOpening("ROOM->RETURN","ROOM","RETURN"),
        makeOpening("R2->RETURN","R2","RETURN"),
        makeOpening("SUPPLY->ROOM","SUPPLY","ROOM"),
        makeOpening("SUPPLY->R2","SUPPLY","R2"),
        fan
    };
    VentilationNetwork vent;
    ThermalNetwork thermal;
    vent.buildFromData(nodes,edges,constants,logs);
    auto step=performCoupledStepCalculation(vent,thermal,constants,logs,timings,"stopped-cycle");
    for (auto key : {"R2","RETURN","SUPPLY"}) {
        expectNear(step.pressureMap.at(key),8.,0.,"uniform pressure in head-free stopped loop");
        expectTrue(vent.getNode(key).calc_p,"pressure unknown restored");
    }
    auto& graph=vent.getGraph();
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        expectNear(graph[e].flow_rate,0.,0.,"zero flow in head-free loop");
        expectTrue(graph[e].current_enabled,"edge restored");
        if (graph[e].key==fan.key) graph[e].current_vol=.02;
    }
    step=performCoupledStepCalculation(vent,thermal,constants,logs,timings,"restart-cycle");
    expectNear(step.flowRates.at({"RETURN","SUPPLY"}),.02,1e-9,"prescribed restart retained");
    expectNear(step.flowRates.at({"SUPPLY","ROOM"})+step.flowRates.at({"SUPPLY","R2"}),
               .02,constants.ventilationTolerance,"restart supply balance");
    expectTrue(step.flowRates.at({"SUPPLY","R2"})>0.,"restored parallel loop");

    // A nonzero elevation head can drive flow even with the fan off.
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        if (graph[e].key==fan.key) graph[e].current_vol=0.;
        if (graph[e].key=="SUPPLY->R2") graph[e].h_to=1.;
    }
    step=performCoupledStepCalculation(vent,thermal,constants,logs,timings,"head-driven-cycle");
    expectTrue(std::abs(step.flowRates.at({"SUPPLY","R2"}))>1e-5,"head-driven flow not suppressed");
}

void testFailedReducedSolveRestoresTopologyAndState() {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    std::vector<VertexProperties> nodes = {
        makeVentNode("EXT", false, 0.0), makeVentNode("ROOM", true, 1.0),
        makeVentNode("END", true, 123.0),
    };
    std::vector<EdgeProperties> edges = {
        makeFixedFlow("EXT->ROOM", "EXT", "ROOM", 0.1),
        makeOpening("ROOM->END", "ROOM", "END"),
    };
    VentilationNetwork vent;
    ThermalNetwork thermal;
    vent.buildFromData(nodes, edges, constants, logs);
    bool threw = false;
    try {
        (void)performCoupledStepCalculation(vent, thermal, constants, logs, timings, "rejected-tree");
    } catch (const simulation::Error& e) {
        threw = e.code() == simulation::ErrorCode::PressureNotConverged;
    }
    expectTrue(threw, "dead end cannot dispose of a prescribed inflow");
    expectTrue(!vent.getLastPressureConverged(), "rejected solve flag");
    expectNear(vent.getNode("ROOM").current_p, 1.0, 0.0, "rejected room pressure unchanged");
    expectNear(vent.getNode("END").current_p, 123.0, 0.0, "rejected leaf pressure unchanged");
    expectTrue(vent.getNode("END").calc_p, "rejected leaf flag restored");
    for (auto e : boost::make_iterator_range(boost::edges(vent.getGraph())))
        expectTrue(vent.getGraph()[e].current_enabled, "rejected edge flag restored");
}

// 2つの ThermalNetwork で DirectT キャッシュ統計が独立
void testDirectTContextsIndependentAcrossNetworks() {
    std::ostringstream logs;
    auto constants = baseConstants();
    constants.pressureCalc = false;
    constants.temperatureCalc = true;

    auto makeNet = [&](ThermalNetwork& thermal, double wallT) {
        auto wall = makeThermalNode("WALL", false, wallT);
        auto room = makeThermalNode("ROOM", true, 0.0);
        std::vector<VertexProperties> nodes = {wall, room};
        EdgeProperties cond{};
        cond.key = "WALL->ROOM";
        cond.unique_id = "WALL->ROOM";
        cond.type = "conductance";
        cond.source = "WALL";
        cond.target = "ROOM";
        cond.conductance = 2.0;
        cond.current_enabled = true;
        thermal.buildFromData(nodes, {cond}, {}, constants, logs);
    };

    ThermalNetwork netA;
    ThermalNetwork netB;
    makeNet(netA, 20.0);
    makeNet(netB, 10.0);

    ThermalSolver solverA(netA, logs);
    ThermalSolver solverB(netB, logs);

    solverA.solveTemperatures(constants);
    solverA.solveTemperatures(constants);
    solverB.solveTemperatures(constants);

    const auto statsA = ThermalSolverLinearDirect::getDirectTCacheStats(netA.directTContext());
    const auto statsB = ThermalSolverLinearDirect::getDirectTCacheStats(netB.directTContext());
    expectTrue(statsA.calls == 2, "netA calls == 2");
    expectTrue(statsB.calls == 1, "netB calls == 1");
    expectTrue(statsA.calls != statsB.calls, "contexts not shared");

    // A をさらに回しても B は増えない
    solverA.solveTemperatures(constants);
    const auto statsA2 = ThermalSolverLinearDirect::getDirectTCacheStats(netA.directTContext());
    const auto statsB2 = ThermalSolverLinearDirect::getDirectTCacheStats(netB.directTContext());
    expectTrue(statsA2.calls == 3, "netA calls == 3 after extra solve");
    expectTrue(statsB2.calls == 1, "netB unchanged");
}

void testPressureIndependentBalance() {
    std::ostringstream logs;
    auto c = baseConstants();
    VentilationNetwork net;
    net.buildFromData({makeVentNode("EXT", false, 10.0), makeVentNode("ROOM", true, 4.9),
                       makeVentNode("LOW", false, 0.0)},
                      {makeFixedFlow("in", "EXT", "ROOM", 0.1),
                       makeFixedFlow("out", "ROOM", "LOW", 0.1)}, c, logs);
    for (bool refine : {false, true}) {
        for (bool balanced : {true, false, true}) {
            for (auto edge : boost::make_iterator_range(boost::edges(net.getGraph()))) {
                auto& branch = net.getGraph()[edge];
                branch.current_vol = branch.key == "out" && !balanced ? 0.0 : 0.1;
            }
            const auto r = net.solvePressureDetailed(c, logs, refine);
            expectTrue(r.accepted == balanced && net.getLastPressureConverged() == balanced,
                       "prescribed flows still require a fresh physical balance");
            expectTrue(!r.newtonAttempted && r.ceresCalls == 0 && !r.usedFallback,
                       "no adjustable pressure: no numerical solve");
            expectNear(r.pressures.at("ROOM"), 4.9, 0.0, "preserve existing pressure");
            expectNear(r.balances.at("ROOM"), balanced ? 0.0 : 0.1, 1e-12, "physical residual");
            expectNear(r.flows.at({"EXT", "ROOM"}), 0.1, 1e-12, "inlet flow preserved");
        }
    }
}

void testNumericalStopDoesNotDecideFinalAcceptance() {
    std::ostringstream logs;
    auto c = baseConstants();
    c.logVerbosity = 1;
    const auto ext = makeVentNode("EXT", false, 10.0);
    const auto room = makeVentNode("ROOM", true, 4.9);
    VentilationNetwork net;
    // Keep an adjustable pressure in a separate branch to exercise native search.
    net.buildFromData({ext, room, makeVentNode("OTHER", true, 10.0)},
                      {makeFixedFlow("EXT->ROOM", "EXT", "ROOM", 0.1),
                       makeOpening("EXT->OTHER", "EXT", "OTHER")}, c, logs);
    const auto rejected = net.solvePressureDetailed(c, logs);
    expectTrue(rejected.ceresCalls == 0 && logs.str().find("physical_accepted=0") != std::string::npos,
               "native search reports the independent physical rejection");
    expectTrue(!rejected.accepted && !net.getLastPressureConverged(),
               "numerically converged candidate is rejected by flow balance");
    expectNear(rejected.balances.at("ROOM"), 0.1, 1e-12,
               "rejected result retains the evaluated candidate residual");

    logs.str("");
    logs.clear();
    c.maxInnerIterations = 0;
    c.ventilationTolerance = 1e-6;
    auto inlet = makeOpening("EXT->ROOM", "EXT", "ROOM");
    auto outlet = makeOpening("ROOM->LOW", "ROOM", "LOW");
    for (auto* edge : {&inlet, &outlet}) {
        edge->type = "gap";
        edge->a = 1e-6;
        edge->n = 1.81;
    }
    net.buildFromData({ext, room, makeVentNode("LOW", false, 0.0)}, {inlet, outlet}, c, logs);
    const auto accepted = net.solvePressureDetailed(c, logs);
    // 反復 0 回でも物理収支で受理される。数値側の終了状態（自前 Newton は初期点が
    // 残差目標内なら CONVERGENCE、Ceres は NO_CONVERGENCE）は合否に使わない。
    expectTrue(logs.str().find("| iter=0") != std::string::npos,
               "zero numerical iterations reach the physical check");
    expectTrue(accepted.accepted && accepted.method == "primary" && net.getLastPressureConverged(),
               "physically balanced final candidate is independently accepted");
    expectTrue(std::abs(accepted.balances.at("ROOM")) <= c.ventilationTolerance,
               "accepted result contains the checked balance");
    expectNear(accepted.flows.at({"EXT", "ROOM"}) - accepted.flows.at({"ROOM", "LOW"}),
               accepted.balances.at("ROOM"), 1e-15, "accepted flows match the checked balance");
}

struct FallbackTestAbort {};

class FallbackLogObserver : public std::streambuf {
public:
    explicit FallbackLogObserver(std::function<void(const std::string&)> onLine)
        : onLine_(std::move(onLine)) {}

protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
        const char c = traits_type::to_char_type(ch);
        if (c == '\n') {
            onLine_(line_);
            line_.clear();
        } else {
            line_.push_back(c);
        }
        return ch;
    }

private:
    std::function<void(const std::string&)> onLine_;
    std::string line_;
};

void testSupernodeRestoresEdgesAtEachStage() {
    struct Checkpoint {
        const char* label;
        bool frozen;
    };
    const Checkpoint checkpoints[] = {
        {"[集約] スーパーノード代表圧フェーズ開始", false},
        {"[界面] 固定流量化ブランチ=", true},
        {"[全節点] 界面流量固定のうえ全節点を再解", true},
        {"全節点ソルバ LM/仮物理未達", true},
        {"restored mass_maxAbs=", false},
        {"通常ソルバーを再実行します", false},
    };
    const auto checkpointCount = static_cast<int>(sizeof(checkpoints) / sizeof(checkpoints[0]));
    for (int abortAt = -1; abortAt < checkpointCount; ++abortAt) {
        VentilationNetwork net;
        auto& graph = net.getGraph();
        std::map<std::string, EdgeProperties> original;
        auto checkEdges = [&](bool frozen) {
            std::size_t changed = 0;
            for (auto e : boost::make_iterator_range(boost::edges(graph))) {
                const auto& branch = graph[e];
                const auto& old = original.at(branch.unique_id);
                expectTrue(branch.current_enabled == old.current_enabled,
                           branch.unique_id + ": enable state preserved");
                if (frozen && branch.type == "fixed_flow" && old.type != "fixed_flow") {
                    ++changed;
                    if (!old.current_enabled) {
                        expectNear(branch.current_vol, 0.0, 0.0, "disabled frozen branch has zero flow");
                    }
                } else {
                    expectTrue(branch.type == old.type, branch.unique_id + ": branch type restored");
                    expectNear(branch.current_vol, old.current_vol, 0.0,
                               branch.unique_id + ": original fixed volume restored");
                }
            }
            if (frozen) expectTrue(changed > 0, "temporary fixed branches really exist");
        };
        std::vector<bool> observed(checkpointCount, false);
        FallbackLogObserver observer([&](const std::string& line) {
            for (int i = 0; i < checkpointCount; ++i) {
                if (line.find(checkpoints[i].label) == std::string::npos) continue;
                checkEdges(checkpoints[i].frozen);
                observed[i] = true;
                if (i == abortAt) throw FallbackTestAbort{};
            }
        });
        std::ostream logs(&observer);
        logs.exceptions(std::ios::badbit);
        auto c = baseConstants();
        c.logVerbosity = 1;
        c.ventilationTolerance = 1e-9;
        auto gap = [&](const std::string& key, const std::string& a, const std::string& b,
                       double conductance) {
            auto edge = makeOpening(key, a, b);
            edge.type = "gap";
            edge.a = conductance;
            edge.n = 1.0;
            edge.current_vol = 0.015; // Inactive for a gap, but must survive freezing.
            return edge;
        };
        // At about 100 Pa, balancing the prescribed A->B flow would need a
        // pressure difference across the strong gap smaller than a double ULP.
        // The grouped problem can balance; the restored full problem cannot.
        auto disabled = gap("disabled", "A", "C", 0.02);
        disabled.current_enabled = false;
        net.buildFromData({makeVentNode("EXT", false, 100.0),
                           makeVentNode("A", true, 100.0),
                           makeVentNode("B", true, 100.0),
                           makeVentNode("C", true, 100.0)},
                          {gap("strong", "A", "B", 1e16), gap("weak", "B", "C", 0.01),
                           gap("to-exterior", "C", "EXT", 0.01),
                           gap("boundary", "A", "EXT", 0.01), disabled,
                           makeFixedFlow("prescribed", "A", "B", 0.125)}, c, logs);
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            original.emplace(graph[e].unique_id, graph[e]);
        }
        bool interrupted = false;
        try {
            const auto result = net.solvePressureDetailed(c, logs);
            expectTrue(!result.accepted, "normal fallback exit rejects the unbalanced candidate");
        } catch (const FallbackTestAbort&) {
            interrupted = true;
        }
        expectTrue(interrupted == (abortAt != -1), "test reached the requested checkpoint");
        if (abortAt == -1) {
            for (bool seen : observed) expectTrue(seen, "normal run reached all stages");
        } else {
            expectTrue(observed[abortAt], "exception interrupted a real fallback stage");
        }
        checkEdges(false);
    }
}

// 不採用圧力→フォールバック時、Ceres CONVERGENCE を UNKNOWN と出さない
void testFallbackLogsConvergenceNotUnknown() {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    constants.logVerbosity = 1;
    constants.temperatureCalc = false;

    auto room = makeVentNode("ROOM", true, 0.0);
    auto ext = makeVentNode("EXT", false, 10.0);
    // Two fixed boundaries keep OTHER out of passive dead-end reduction.
    std::vector<VertexProperties> nodes = {room, ext, makeVentNode("OTHER", true, 10.0),
                                           makeVentNode("OUT", false, 10.0)};
    std::vector<EdgeProperties> vent = {makeFixedFlow("EXT->ROOM", "EXT", "ROOM", 0.1),
                                        makeOpening("EXT->OTHER", "EXT", "OTHER"),
                                        makeOpening("OTHER->OUT", "OTHER", "OUT")};

    VentilationNetwork ventNet;
    ThermalNetwork thermal;
    ventNet.buildFromData(nodes, vent, constants, logs);
    thermal.buildFromData(nodes, {}, vent, constants, logs);

    simulation::TimestepSolveMetrics metrics;
    try {
        (void)performCoupledStepCalculation(ventNet, thermal, constants, logs, timings, "log", &metrics);
    } catch (const simulation::Error&) {
        // expected
    }
    const std::string text = logs.str();
    expectTrue(metrics.pressureNewtonToCeres == 0 && metrics.pressureCeresCalls == 0,
               "failed native solve does not count a Ceres transition");
    expectTrue(text.find("UNKNOWN (0)") == std::string::npos,
               "fallback log must not say UNKNOWN (0) for CONVERGENCE");
    // CONVERGENCE または NO_CONVERGENCE のどちらかが明示されていればよい
    expectTrue(text.find("CONVERGENCE") != std::string::npos ||
                   text.find("NO_CONVERGENCE") != std::string::npos,
               "fallback log names a known native termination");
}

} // namespace

int main() {
    try {
        testFloatingPressureReduction();
        testRejectedPressureNotAppliedAndNoThermal();
        testRejectedPressureNotAppliedAndNoThermal(true);
        testCouplingRefinesAnAlreadyAcceptedWeakGapSolution();
        testFixedPressureOnlyAccepted();
        testThermalNoActiveNodeState();
        testAcceptedPressureAppliedInCoupledStep();
        testOrdinaryAcceptedDoesNotUseWindContinuation();
        testDeadEndRoundoffAndSmallPrescribedFlow();
        testDeadEndTreeHydrostaticsAndFanRestart();
        testStoppedFanPassiveCycleAndRestart();
        testFailedReducedSolveRestoresTopologyAndState();
        testDirectTContextsIndependentAcrossNetworks();
        testPressureIndependentBalance();
        testNumericalStopDoesNotDecideFinalAcceptance();
        testSupernodeRestoresEdgesAtEachStage();
        testFallbackLogsConvergenceNotUnknown();
        std::cout << "[OK] all tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}
