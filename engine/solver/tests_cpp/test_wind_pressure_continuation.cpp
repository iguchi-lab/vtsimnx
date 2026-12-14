#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/range/iterator_range.hpp>
#include <nlohmann/json.hpp>

#include "core/ventilation/wind_pressure_continuation.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "parser/sim_constants_parser.h"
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

double windAt(const VentilationNetwork& net, const ventilation::WindPressures& wind,
              const std::string& key) {
    const Vertex vertex = net.getKeyToVertex().at(key);
    for (const auto& [v, p] : wind) {
        if (v == vertex) return p;
    }
    throw std::out_of_range("wind pressure missing: " + key);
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
    return e;
}

SimulationConstants baseConstants() {
    SimulationConstants c{};
    c.logVerbosity = 0;
    c.pressureCalc = true;
    c.temperatureCalc = false;
    c.humidityCalc = false;
    c.ventilationTolerance = 1e-8;
    c.timestep = 3600;
    return c;
}

VentilationNetwork makeTwoNodeNet(double extP, double roomP, std::ostream& logs) {
    auto ext = makeVentNode("EXT", false, extP);
    auto room = makeVentNode("ROOM", true, roomP);
    VentilationNetwork net;
    net.buildFromData({ext, room}, {makeOpening("EXT->ROOM", "EXT", "ROOM")},
                      baseConstants(), logs);
    return net;
}

PressureSolveResult fakeResult(const Graph& graph, bool accepted, double residual) {
    PressureSolveResult r;
    r.accepted = accepted;
    r.method = accepted ? "primary" : "";
    r.metrics.maxAbs = std::abs(residual);
    r.metrics.nodeCount = 1;
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        r.pressures[graph[v].key] = graph[v].current_p;
        if (graph[v].calc_p) r.balances[graph[v].key] = residual;
    }
    if (accepted && r.pressures.count("ROOM") && r.pressures.count("EXT")) {
        r.pressures["ROOM"] = 0.5 * r.pressures["EXT"];
    }
    return r;
}

void testIdentifyConfiguredAndAuto() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(10.0, 0.0, logs);
    const auto& graph = net.getGraph();
    const auto autoKeys =
        ventilation::identifyWindPressureNodes(graph, std::nullopt, logs);
    expectTrue(autoKeys.size() == 1 && autoKeys.front() == "EXT", "auto: EXT only");

    const std::optional<std::vector<std::string>> empty{std::vector<std::string>{}};
    expectTrue(ventilation::identifyWindPressureNodes(graph, empty, logs).empty(),
               "empty config disables");

    const std::optional<std::vector<std::string>> named{std::vector<std::string>{"EXT"}};
    const auto configured = ventilation::identifyWindPressureNodes(graph, named, logs);
    expectTrue(configured.size() == 1 && configured.front() == "EXT", "configured EXT");

    const std::optional<std::vector<std::string>> unknown{std::vector<std::string>{"東"}};
    expectTrue(ventilation::identifyWindPressureNodes(graph, unknown, logs).empty(),
               "missing configured key skipped");
}

void testHistoryCommitOnlyAfterAcceptedTarget() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(1.0, 0.0, logs);
    auto& history = net.windPressureHistory();
    const auto keys = ventilation::identifyWindPressureNodes(
        net.getGraph(), std::nullopt, logs);
    expectTrue(!history.prepare(net.getGraph(), net.getKeyToVertex(), keys),
               "no history: not eligible");
    history.commitAcceptedTarget();
    expectNear(windAt(net, history.accepted(), "EXT"), 1.0, 0.0, "first accept stores target");

    net.getNode("EXT").current_p = 9.0;
    expectTrue(history.prepare(net.getGraph(), net.getKeyToVertex(), keys),
               "wind jump eligible");
    expectNear(windAt(net, history.start(), "EXT"), 1.0, 0.0, "start frozen at last accepted");
    expectNear(windAt(net, history.target(), "EXT"), 9.0, 0.0, "target is current wind");
    expectNear(windAt(net, history.accepted(), "EXT"), 1.0, 0.0, "accepted unchanged before commit");
}

void testContinuationWalksN8AndCommits() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(0.0, 0.0, logs);
    auto& history = net.windPressureHistory();
    const auto keys = std::vector<std::string>{"EXT"};
    net.getNode("EXT").current_p = 0.0;
    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);
    history.commitAcceptedTarget();

    net.getNode("EXT").current_p = 8.0;
    net.getNode("ROOM").current_p = 0.25;
    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);
    expectTrue(history.eligible(), "jump eligible");

    std::vector<std::pair<bool, double>> calls;
    double lastOk = 0.0;
    simulation::TimestepSolveMetrics metrics;
    auto result = ventilation::runWindPressureContinuation(
        net.getGraph(), net.getKeyToVertex(), history, logs, true,
        [&](bool refine) {
            const double wind = net.getNode("EXT").current_p;
            calls.emplace_back(refine, wind);
            const bool ok = std::abs(wind - lastOk) <= 1.0 + 1e-12;
            auto r = fakeResult(net.getGraph(), ok, ok ? 0.0 : 1.0);
            r.balances["EXT"] = -100.0; // A fixed boundary is not a pressure unknown.
            if (ok) lastOk = wind;
            return r;
        },
        &metrics);

    expectTrue(result.accepted, "N=8 homotopy accepted");
    expectNear(windAt(net, history.accepted(), "EXT"), 8.0, 0.0, "commit after target accept");
    expectTrue(metrics.pressureWindContinuationAttempts == 1, "one attempt");
    expectTrue(metrics.pressureWindContinuationAccepted == 1, "one success");
    expectTrue(metrics.pressureSolveCalls == 1 + 9, "ordinary + N=8 inclusive");
    expectTrue(calls.front().first, "ordinary uses caller refine");
    expectTrue(!calls[1].first, "i=0 does not refine");
    expectTrue(calls.back().first, "i=N refines");
    expectNear(calls.back().second, 8.0, 0.0, "final wind is target");
    expectNear(result.pressures.at("ROOM"), 4.0, 1e-12, "accepted room from final wind");
    const auto& events = metrics.pressureDiagnostics.events;
    expectTrue(events.size() == 10 && events[0].at("worst_residual").at("node") == "ROOM" &&
               events[1].at("kind") == "wind_continuation" &&
               events[1].at("at_target") == false && events[1].at("accepted") == true &&
               events.back().at("divisions") == 8 && events.back().at("segment") == 8 &&
               events.back().at("at_target") == true, "wind diagnostic distinguishes seeds and final solve");
}

void testRestoreOnFailureDoesNotCommit() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(2.0, 1.5, logs);
    auto& history = net.windPressureHistory();
    const auto keys = std::vector<std::string>{"EXT"};
    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);
    history.commitAcceptedTarget();

    net.getNode("EXT").current_p = 10.0;
    net.getNode("ROOM").current_p = 1.5;
    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);

    simulation::TimestepSolveMetrics metrics;
    auto result = ventilation::runWindPressureContinuation(
        net.getGraph(), net.getKeyToVertex(), history, logs, false,
        [&](bool) { return fakeResult(net.getGraph(), false, 0.4); },
        &metrics);

    expectTrue(!result.accepted, "all stages rejected");
    expectNear(windAt(net, history.accepted(), "EXT"), 2.0, 0.0, "history stays at last accept");
    expectNear(net.getNode("EXT").current_p, 10.0, 0.0, "wind restored to target");
    expectNear(net.getNode("ROOM").current_p, 1.5, 0.0, "room IC restored");
    expectTrue(metrics.pressureWindContinuationAttempts == 1, "attempted");
    expectTrue(metrics.pressureWindContinuationAccepted == 0, "not accepted");
    const std::string text = logs.str();
    expectTrue(text.find("風圧継続: 開始") != std::string::npos, "attempt logged");
    expectTrue(text.find("残差最大の未知圧ノード=ROOM") != std::string::npos,
               "worst node logged");
}

void testSkipWithoutHistoryOrUnchangedWind() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(3.0, 1.0, logs);
    auto& history = net.windPressureHistory();
    const auto keys = std::vector<std::string>{"EXT"};
    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);
    simulation::TimestepSolveMetrics metrics;
    auto first = ventilation::runWindPressureContinuation(
        net.getGraph(), net.getKeyToVertex(), history, logs, false,
        [&](bool) { return fakeResult(net.getGraph(), false, 0.2); },
        &metrics);
    expectTrue(!first.accepted, "no-history reject");
    expectTrue(metrics.pressureWindContinuationAttempts == 0, "no attempt without history");
    expectTrue(metrics.pressureSolveCalls == 1, "ordinary only");
    expectTrue(logs.str().find("風圧継続: 開始") == std::string::npos,
               "no continuation without history");
    expectNear(net.getNode("ROOM").current_p, 1.0, 0.0, "no-history restore");

    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);
    history.commitAcceptedTarget();
    logs.str("");
    logs.clear();
    metrics.reset();
    auto same = ventilation::runWindPressureContinuation(
        net.getGraph(), net.getKeyToVertex(), history, logs, false,
        [&](bool) { return fakeResult(net.getGraph(), false, 0.2); },
        &metrics);
    expectTrue(!same.accepted, "same-wind reject");
    expectTrue(metrics.pressureWindContinuationAttempts == 0, "no attempt when wind unchanged");
    expectTrue(logs.str().find("風圧継続: 開始") == std::string::npos,
               "unchanged wind does not continue");
}

void testFixedWindRetryUsesMidpointWithoutChangingBoundary() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(3.0, 1.0, logs);
    auto& history = net.windPressureHistory();
    history.prepare(net.getGraph(), net.getKeyToVertex(), {"EXT"});
    history.commitAcceptedTarget();
    simulation::TimestepSolveMetrics metrics;
    const double expectedSeeds[] = {1.0, 5.0, 3.0};
    std::size_t calls = 0;
    auto result = ventilation::runWindPressureContinuation(
        net.getGraph(), net.getKeyToVertex(), history, logs, false,
        [&](bool refine) {
            expectTrue(calls < 3, "unexpected fixed-wind attempt");
            expectNear(net.getNode("EXT").current_p, 3.0, 0.0, "fixed boundary");
            expectNear(net.getNode("ROOM").current_p, expectedSeeds[calls], 0.0, "retry seed");
            expectTrue(refine == (calls != 0), "retry refinement");
            auto trial = fakeResult(net.getGraph(), ++calls == 3, 0.0);
            if (!trial.accepted) trial.pressures["ROOM"] = 5.0;
            // Even a candidate with a wrong fixed pressure must not alter it.
            trial.pressures["EXT"] = 99.0;
            return trial;
        }, &metrics);
    expectTrue(result.accepted && calls == 3, "midpoint retry accepted");
    expectTrue(metrics.pressureSolveCalls == 3, "all solves counted");
    expectTrue(metrics.pressureWindContinuationAttempts == 0, "no wind interpolation");
    expectNear(net.getNode("EXT").current_p, 3.0, 0.0, "accepted boundary");
    const auto diagnostics = metrics.pressureDiagnostics.toJson();
    const auto& events = diagnostics.at("events");
    expectTrue(events.size() == 3 &&
               events[0].at("kind") == "initial_rejection" &&
               events[0].at("worst_residual").at("node") == "ROOM" &&
               events[1].at("seed") == "candidate" && events[1].at("accepted") == false &&
               events[2].at("seed") == "midpoint" && events[2].at("accepted") == true,
               "structured diagnostics capture node and outcome without reading the log");
}

void testPressureDiagnosticsKeepLastEventWhenTruncated() {
    simulation::PressureDiagnostics step;
    simulation::PressureDiagnostics run;
    for (std::size_t i = 0; i < step.eventLimit + 2; ++i) {
        step.record({{"kind", "wind_continuation"}, {"segment", i}});
    }
    run.appendTimestep(step, 4);
    simulation::PressureDiagnostics failure;
    failure.record({{"kind", "final_rejection"}, {"accepted", false}});
    run.appendTimestep(failure, 9);
    const auto payload = run.toJson();
    expectTrue(payload.at("event_count") == step.eventLimit + 3 &&
               payload.at("omitted_event_count") == 3 &&
               payload.at("events").size() == step.eventLimit &&
               payload.at("events")[0].at("timestep") == 4 &&
               payload.at("last_event").at("timestep") == 9 &&
               payload.at("last_event").at("kind") == "final_rejection",
               "bounded report retains the final failure and its timestep");
}

void testRetryExceptionRestoresGraph() {
    for (double target : {3.0, 7.0}) {
        std::ostringstream logs;
        auto net = makeTwoNodeNet(3.0, 1.0, logs);
        auto& history = net.windPressureHistory();
        history.prepare(net.getGraph(), net.getKeyToVertex(), {"EXT"});
        history.commitAcceptedTarget();
        net.getNode("EXT").current_p = target;
        history.prepare(net.getGraph(), net.getKeyToVertex(), {"EXT"});
        int calls = 0;
        bool threw = false;
        try {
            (void)ventilation::runWindPressureContinuation(
                net.getGraph(), net.getKeyToVertex(), history, logs, false,
                [&](bool) {
                    if (++calls == 2) {
                        net.getNode("ROOM").current_p = 99.0;
                        throw std::runtime_error("test retry exception");
                    }
                    return fakeResult(net.getGraph(), false, 0.2);
                });
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()) == "test retry exception";
        }
        expectTrue(threw && calls == 2, "retry exception propagated");
        expectNear(net.getNode("EXT").current_p, target, 0.0, "restored boundary");
        expectNear(net.getNode("ROOM").current_p, 1.0, 0.0, "restored unknown pressure");
        expectNear(windAt(net, history.accepted(), "EXT"), 3.0, 0.0, "history unchanged");
    }
}

void testHistoryTargetSortedByKeyWithoutDuplicates() {
    std::ostringstream logs;
    VentilationNetwork net;
    net.buildFromData({makeVentNode("OUT_L", false, 1.0), makeVentNode("ROOM", true, 0.0),
                       makeVentNode("OUT_H", false, 2.0)},
                      {makeOpening("OUT_H->ROOM", "OUT_H", "ROOM"),
                       makeOpening("ROOM->OUT_L", "ROOM", "OUT_L")},
                      baseConstants(), logs);
    auto& history = net.windPressureHistory();
    const std::vector<std::string> keys{"OUT_L", "OUT_H", "OUT_L", "missing"};
    history.prepare(net.getGraph(), net.getKeyToVertex(), keys);
    const auto& target = history.target();
    expectTrue(target.size() == 2, "target: unique known keys");
    expectTrue(target[0].first == net.getKeyToVertex().at("OUT_H") &&
                   target[1].first == net.getKeyToVertex().at("OUT_L"),
               "target: key order");
    expectNear(windAt(net, target, "OUT_H"), 2.0, 0.0, "target OUT_H");
    expectNear(windAt(net, target, "OUT_L"), 1.0, 0.0, "target OUT_L");

    history.commitAcceptedTarget();
    net.getNode("OUT_H").current_p = 3.0;
    expectTrue(history.prepare(net.getGraph(), net.getKeyToVertex(), {"OUT_H", "OUT_L"}),
               "same key set in other order stays eligible");
    expectTrue(!history.prepare(net.getGraph(), net.getKeyToVertex(), {"OUT_H"}),
               "changed key set drops history");
    expectTrue(history.accepted().empty(), "changed key set clears accepted");
}

void testSeparateInstancesDoNotShareHistory() {
    std::ostringstream logs;
    auto netA = makeTwoNodeNet(1.0, 0.0, logs);
    auto netB = makeTwoNodeNet(1.0, 0.0, logs);
    const auto keys = std::vector<std::string>{"EXT"};
    netA.windPressureHistory().prepare(netA.getGraph(), netA.getKeyToVertex(), keys);
    netA.windPressureHistory().commitAcceptedTarget();
    netA.getNode("EXT").current_p = 5.0;
    netB.getNode("EXT").current_p = 5.0;
    netA.windPressureHistory().prepare(netA.getGraph(), netA.getKeyToVertex(), keys);
    netB.windPressureHistory().prepare(netB.getGraph(), netB.getKeyToVertex(), keys);
    expectTrue(netA.windPressureHistory().eligible(), "A has history");
    expectTrue(!netB.windPressureHistory().eligible(), "B has empty history");
}

void testRebuildClearsHistory() {
    std::ostringstream logs;
    auto net = makeTwoNodeNet(4.0, 0.0, logs);
    const auto keys = std::vector<std::string>{"EXT"};
    net.windPressureHistory().prepare(net.getGraph(), net.getKeyToVertex(), keys);
    net.windPressureHistory().commitAcceptedTarget();
    expectTrue(!net.windPressureHistory().accepted().empty(), "history present");
    net = makeTwoNodeNet(4.0, 0.0, logs);
    expectTrue(net.windPressureHistory().accepted().empty(), "rebuild/move-from-new is empty");
}

void testCoupledOrdinaryIdentityAndJumpRestore() {
    std::ostringstream logs;
    TimingList timings;
    auto constants = baseConstants();
    constants.logVerbosity = 1;
    auto high = makeVentNode("OUT_H", false, 10.0);
    auto room = makeVentNode("ROOM", true, 0.0);
    auto low = makeVentNode("OUT_L", false, 0.0);
    VentilationNetwork vent;
    ThermalNetwork thermal;
    vent.buildFromData({high, room, low},
                       {makeOpening("OUT_H->ROOM", "OUT_H", "ROOM"),
                        makeOpening("ROOM->OUT_L", "ROOM", "OUT_L")},
                       constants, logs);
    simulation::TimestepSolveMetrics metrics;
    auto step = performCoupledStepCalculation(vent, thermal, constants, logs, timings,
                                              "id", &metrics);
    expectNear(step.pressureMap.at("ROOM"), 5.0, 1e-3, "ordinary identity");
    expectTrue(metrics.pressureSolveCalls == 1, "no extra ordinary solves");
    expectTrue(metrics.pressureWindContinuationAttempts == 0, "no continuation");

    vent.getNode("OUT_H").current_p = 40.0;
    for (auto e : boost::make_iterator_range(boost::edges(vent.getGraph()))) {
        auto& ep = vent.getGraph()[e];
        if (ep.key == "OUT_H->ROOM") {
            ep.type = "fixed_flow";
            ep.current_vol = 0.1;
            ep.has_prescribed_vol = true;
            ep.vol = {0.1};
        } else if (ep.key == "ROOM->OUT_L") {
            ep.current_enabled = false;
        }
    }
    logs.str("");
    logs.clear();
    bool threw = false;
    try {
        (void)performCoupledStepCalculation(vent, thermal, constants, logs, timings, "jump");
    } catch (const simulation::Error& e) {
        threw = e.code() == simulation::ErrorCode::PressureNotConverged;
    }
    expectTrue(threw, "unbalanced jump still PressureNotConverged");
    expectTrue(logs.str().find("風圧継続: 開始") != std::string::npos,
               "wind jump uses continuation");
    expectNear(vent.getNode("OUT_H").current_p, 40.0, 0.0, "target wind kept");
    expectNear(vent.getNode("ROOM").current_p, 5.0, 1e-3, "room IC restored");
    expectTrue(!vent.getLastPressureConverged(), "rejected flag");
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

void testParserWindPressureNodes() {
    std::ostringstream logs;
    {
        const auto c = parseSimulationConstants(minimalSimJson(), logs);
        expectTrue(!c.windPressureNodes.has_value(), "parser: default unset");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["wind_pressure_nodes"] = nlohmann::json::array({"東", "南"});
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.windPressureNodes.has_value(), "parser: set");
        expectTrue(c.windPressureNodes->size() == 2, "parser: two keys");
        expectTrue(c.windPressureNodes->at(0) == "東", "parser: 東");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["wind_pressure_nodes"] = nlohmann::json::array();
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.windPressureNodes.has_value() && c.windPressureNodes->empty(),
                   "parser: empty disables");
    }
    {
        auto j = minimalSimJson();
        j["simulation"]["wind_pressure_nodes"] = "東";
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("wind_pressure_nodes") != std::string::npos;
        }
        expectTrue(threw, "parser: non-array rejected");
    }
}

} // namespace

int main() {
    try {
        testIdentifyConfiguredAndAuto();
        testHistoryCommitOnlyAfterAcceptedTarget();
        testContinuationWalksN8AndCommits();
        testRestoreOnFailureDoesNotCommit();
        testSkipWithoutHistoryOrUnchangedWind();
        testFixedWindRetryUsesMidpointWithoutChangingBoundary();
        testPressureDiagnosticsKeepLastEventWhenTruncated();
        testRetryExceptionRestoresGraph();
        testHistoryTargetSortedByKeyWithoutDuplicates();
        testSeparateInstancesDoNotShareHistory();
        testRebuildClearsHistory();
        testCoupledOrdinaryIdentityAndJumpRestore();
        testParserWindPressureNodes();
        std::cout << "[OK] all tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}
