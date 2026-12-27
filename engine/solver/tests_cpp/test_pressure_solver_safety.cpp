#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/ventilation/edge_mutation_guard.h"
#include "core/ventilation/pressure_balance.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "vtsim_solver.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

void expectNear(double a, double b, double tol, const std::string& msg) {
    if (!(std::abs(a - b) <= tol)) {
        fail(msg + " (a=" + std::to_string(a) + ", b=" + std::to_string(b) + ")");
    }
}

void testBalanceMetricsIndependentOfNodeCount() {
    FlowBalanceMap small{{"A", 1e-4}, {"B", -1e-4}};
    FlowBalanceMap large = small;
    for (int i = 0; i < 50; ++i) {
        large["N" + std::to_string(i)] = 1e-4 * ((i % 2 == 0) ? 1.0 : -1.0);
    }
    // 追加ノードも |r|=1e-4 なので maxAbs は同じ
    const auto ms = ventilation::computeBalanceMetrics(small);
    const auto ml = ventilation::computeBalanceMetrics(large);
    expectNear(ms.maxAbs, 1e-4, 1e-15, "small maxAbs");
    expectNear(ml.maxAbs, 1e-4, 1e-15, "large maxAbs same local residual");
    expectTrue(ventilation::acceptMassBalance(ms, 1e-4), "accept at boundary");
    expectTrue(!ventilation::acceptMassBalance(ms, 1e-5), "reject below maxAbs");
}

void testAcceptMassBalanceBoundary() {
    FlowBalanceMap bal{{"A", 2e-3}, {"B", -1e-3}};
    const auto m = ventilation::computeBalanceMetrics(bal);
    expectNear(m.maxAbs, 2e-3, 1e-15, "maxAbs");
    expectTrue(ventilation::acceptMassBalance(m, 2e-3), "equal tol accepts");
    expectTrue(!ventilation::acceptMassBalance(m, 1.999e-3), "strictly below rejects");
    expectTrue(!ventilation::acceptMassBalance(m, 0.0), "non-positive tol rejects");
}

void testEdgeMutationGuardRestoreNormalAndException() {
    Graph g;
    Vertex a = g.addVertex();
    Vertex b = g.addVertex();
    g[a].key = "A";
    g[b].key = "B";
    EdgeProperties ep{};
    ep.type = "gap";
    ep.unique_id = "e1";
    ep.current_vol = 1.25;
    ep.current_enabled = false;
    const Edge e = g.addEdge(a, b, ep);

    {
        ventilation::EdgeMutationGuard guard(g);
        guard.convertToFixedFlow(e, 9.0);
        expectTrue(g[e].type == "fixed_flow", "mutated type");
        expectNear(g[e].current_vol, 9.0, 1e-15, "mutated vol");
    }
    expectTrue(g[e].type == "gap", "restored type after scope");
    expectNear(g[e].current_vol, 1.25, 1e-15, "restored vol after scope");

    try {
        ventilation::EdgeMutationGuard guard(g);
        guard.convertToFixedFlow(e, -3.0);
        g[e].current_enabled = true;
        guard.convertToFixedFlow(e, 4.0);
        expectTrue(g[e].type == "fixed_flow", "mutated before throw");
        throw std::runtime_error("boom");
    } catch (const std::runtime_error&) {
        // expected
    }
    expectTrue(g[e].type == "gap", "restored type after exception");
    expectNear(g[e].current_vol, 1.25, 1e-15, "restored vol after exception");
    expectTrue(!g[e].current_enabled, "restored enable state after repeated conversion and exception");
}

void testFixedPressureBoundaryExcludedFromAcceptance() {
    // outside(fixed) --q--> room(calc_p) --q--> outside2(fixed)
    // room balance = 0, outside balances = ±q. 全ノード maxAbs は |q| だが
    // 計算ノードのみなら合格する。
    Graph g;
    Vertex out1 = g.addVertex();
    Vertex room = g.addVertex();
    Vertex out2 = g.addVertex();
    g[out1].key = "outside";
    g[out1].calc_p = false;
    g[room].key = "room";
    g[room].calc_p = true;
    g[out2].key = "outside2";
    g[out2].calc_p = false;

    const double q = 0.05;
    FlowBalanceMap bal{
        {"outside", -q},
        {"room", 0.0},
        {"outside2", +q},
    };

    const auto allMetrics = ventilation::computeBalanceMetrics(bal);
    const auto solvedMetrics = ventilation::computePressureUnknownBalanceMetrics(bal, g);
    expectNear(allMetrics.maxAbs, q, 1e-15, "all-node maxAbs includes boundary");
    expectNear(solvedMetrics.maxAbs, 0.0, 1e-15, "solved-node maxAbs ignores boundary");
    expectTrue(solvedMetrics.nodeCount == 1, "only room counted");
    expectTrue(!ventilation::acceptMassBalance(allMetrics, 1e-6), "all-node would reject");
    expectTrue(ventilation::acceptMassBalance(solvedMetrics, 1e-6), "solved-node accepts");
}

void testMissingCalcPBalanceRejected() {
    Graph g;
    Vertex room = g.addVertex();
    Vertex out = g.addVertex();
    g[room].key = "room";
    g[room].calc_p = true;
    g[out].key = "outside";
    g[out].calc_p = false;

    // calc_p の room が balance に無い → complete=false / 不合格
    FlowBalanceMap bal{{"outside", -0.1}};
    const auto m = ventilation::computePressureUnknownBalanceMetrics(bal, g);
    expectTrue(!m.complete, "missing calc_p entry marks incomplete");
    expectTrue(m.nodeCount == 0, "missing node not counted");
    expectTrue(!ventilation::acceptMassBalance(m, 1e-6), "missing calc_p balance rejects");
}

void testNonFiniteBalanceRejected() {
    Graph g;
    Vertex room = g.addVertex();
    g[room].key = "room";
    g[room].calc_p = true;

    FlowBalanceMap balNan{{"room", std::numeric_limits<double>::quiet_NaN()}};
    const auto mNan = ventilation::computePressureUnknownBalanceMetrics(balNan, g);
    expectTrue(!mNan.finite, "NaN marks non-finite");
    expectTrue(!ventilation::acceptMassBalance(mNan, 1e-6), "NaN balance rejects");

    FlowBalanceMap balInf{{"room", std::numeric_limits<double>::infinity()}};
    const auto mInf = ventilation::computePressureUnknownBalanceMetrics(balInf, g);
    expectTrue(!mInf.finite, "Inf marks non-finite");
    expectTrue(!ventilation::acceptMassBalance(mInf, 1e-6), "Inf balance rejects");

    // 全ノード集計側も同様
    const auto allNan = ventilation::computeBalanceMetrics(balNan);
    expectTrue(!allNan.finite, "all-node NaN non-finite");
    expectTrue(!ventilation::acceptMassBalance(allNan, 1.0), "all-node NaN rejects");
}

void testMakeTolerancesUsesVentilationTolerance() {
    SimulationConstants c{};
    c.ventilationTolerance = 3.5e-4;
    const auto t = ventilation::makePressureSolverTolerances(c);
    expectNear(t.massBalanceMaxAbs, 3.5e-4, 0.0, "massBalanceMaxAbs from ventilationTolerance");
    c.ventilationBalanceRelativeTolerance = 0.01;
    expectNear(ventilation::makePressureSolverTolerances(c).massBalanceRelative, 0.01, 0.0,
               "massBalanceRelative from ventilationBalanceRelativeTolerance");
}

void testPressureUnknowns() {
    Graph graph;
    const auto a = graph.addVertex(), fixed = graph.addVertex(), b = graph.addVertex();
    graph[a].key = "z";
    graph[b].key = "a";
    graph[a].calc_p = graph[b].calc_p = true;
    graph[fixed].calc_p = false;
    graph[b].current_p = 4.;
    graph[fixed].current_p = -2.;
    const PressureMap seed{{"z", -3.}};
    PressureSolverSetup setup;
    setup.initializeUnknowns(graph, &seed);
    expectTrue(setup.unknowns == std::vector<Vertex>{a,b} &&
               setup.vertexToParameterIndexVec == std::vector<int>{0,-1,1}, "pressure unknown order");
    expectTrue(setup.pressures == std::vector<double>{-3.,4.}, "partial seed retains unseeded pressure");
    const auto* storage = setup.pressures.data();
    graph[a].current_p = 1.;
    setup.refreshPressures(graph);
    expectTrue(setup.pressures.data() == storage && setup.pressures == std::vector<double>{1.,4.},
               "refresh preserves Newton storage and graph order");
    expectTrue(ventilation::snapshotPressures(graph) == VertexPressures{1.,-2.,4.},
               "pressure snapshot includes the prescribed boundary");
}

} // namespace

int main() {
    testPressureUnknowns();
    testBalanceMetricsIndependentOfNodeCount();
    testAcceptMassBalanceBoundary();
    testEdgeMutationGuardRestoreNormalAndException();
    testFixedPressureBoundaryExcludedFromAcceptance();
    testMissingCalcPBalanceRejected();
    testNonFiniteBalanceRejected();
    testMakeTolerancesUsesVentilationTolerance();

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[DONE] failures=" << g_failures << "\n";
    return 1;
}
