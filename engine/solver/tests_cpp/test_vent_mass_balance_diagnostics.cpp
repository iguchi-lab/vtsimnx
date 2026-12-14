#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "core/ventilation/mass_balance_diagnostics.h"
#include "core/ventilation/pressure_solver.h"
#include "network/ventilation_network.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    const double diff = std::abs(actual - expected);
    if (!(diff <= tol)) {
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) +
             ", diff=" + std::to_string(diff) + ", tol=" + std::to_string(tol) + ")");
    }
}

VertexProperties makeNode(const std::string& key, bool calcP, double t) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_p = calcP;
    v.current_p = 0.0;
    v.current_t = t;
    return v;
}

EdgeProperties makeGap(const std::string& id, const std::string& s, const std::string& t, double h) {
    EdgeProperties e{};
    e.key = id;
    e.unique_id = id;
    e.type = "gap";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.a = 1e-3;
    e.n = 1.5;
    e.h_from = h;
    e.h_to = h;
    return e;
}

// 両端温度 T_out, T_in のとき、体積収支が閉じた単室の相対質量不釣合い 2(T_in−T_out)/(T_in+T_out)。
double singleZoneRelative(double tOut, double tIn) {
    return 2.0 * std::abs(tIn - tOut) / ((tIn + 273.15) + (tOut + 273.15));
}

void testUpwindDensityPerBranch() {
    Graph graph;
    const auto out = boost::add_vertex(graph);
    const auto room = boost::add_vertex(graph);
    graph[out] = makeNode("OUT", false, 0.0);
    graph[room] = makeNode("ROOM", true, 40.0);
    // 同じノード対で上下逆向きの並列枝。ノード対の合計で風上を決めると誤る。
    const auto lowEdge = boost::add_edge(out, room, graph).first;
    const auto highEdge = boost::add_edge(out, room, graph).first;
    graph[lowEdge].unique_id = "low";
    graph[highEdge].unique_id = "high";

    const double q = 0.02;
    const auto d = ventilation::computeUpwindMassBalanceDiagnostics(
        graph, {{"low", q}, {"high", -q}});
    const double rhoOut = calculateDensity(0.0);
    const double rhoIn = calculateDensity(40.0);
    expectTrue(d.complete && d.finite && d.nodeCount == 1, "one complete calc_p node");
    expectNear(d.volumeBalances.at("ROOM"), 0.0, 0.0, "volume balance closes");
    expectNear(d.massBalances.at("ROOM"), (rhoOut - rhoIn) * q, 1e-15, "upwind density per branch");
    expectNear(d.maxAbsVolumeEquivalent, (rhoOut - rhoIn) * q / rhoIn, 1e-15, "volume-equivalent uses node density");
    expectNear(d.maxRelative, singleZoneRelative(0.0, 40.0), 1e-12, "relative mass imbalance");
    expectTrue(d.maxRelativeNode == "ROOM", "worst node reported");
    expectTrue(d.massBalances.count("OUT") == 0, "fixed-pressure boundary excluded");

    const auto missing = ventilation::computeUpwindMassBalanceDiagnostics(graph, {{"low", q}});
    expectTrue(!missing.complete, "missing branch flow is reported");
}

void testSolvedStackEffectSingleZone(double tOut, double tIn) {
    std::ostringstream logs;
    SimulationConstants constants{};
    constants.pressureCalc = true;
    constants.ventilationMassBalance = false; // 体積解での質量不釣合いを測る（既定は mass）
    constants.ventilationTolerance = 1e-10;
    std::vector<VertexProperties> nodes{makeNode("OUT", false, tOut), makeNode("ROOM", true, tIn)};
    std::vector<EdgeProperties> edges{makeGap("low", "OUT", "ROOM", 0.5),
                                      makeGap("high", "ROOM", "OUT", 5.5)};
    VentilationNetwork net;
    net.buildFromData(nodes, edges, constants, logs);
    const auto result = net.solvePressureDetailed(constants, logs);
    const std::string label = "dT=" + std::to_string(tIn - tOut) + ": ";
    expectTrue(result.accepted, label + "pressure accepted");

    const auto d = ventilation::computeUpwindMassBalanceDiagnostics(net.getGraph(), result.branchFlows);
    expectTrue(d.complete && d.finite, label + "diagnostics complete");
    expectNear(d.maxAbsVolume, result.metrics.maxAbs, 1e-15, label + "volume residual matches solver metric");
    expectTrue(d.maxAbsVolume <= constants.ventilationTolerance, label + "volume balance within tolerance");
    const double q = std::abs(result.branchFlows.at("low"));
    const double expected = singleZoneRelative(tOut, tIn);
    expectNear(d.maxRelative, expected, 4.0 * constants.ventilationTolerance / q,
               label + "mass imbalance equals 2dT/(T_in+T_out) at volume solution");
    expectNear(net.getGraph()[net.getKeyToVertex().at("ROOM")].current_p, 0.0, 0.0,
               label + "diagnostics do not apply pressures");
}

} // namespace

int main() {
    testUpwindDensityPerBranch();
    testSolvedStackEffectSingleZone(20.0, 20.0);
    testSolvedStackEffectSingleZone(0.0, 20.0);
    testSolvedStackEffectSingleZone(0.0, 40.0);
    testSolvedStackEffectSingleZone(35.0, 26.0);
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}
