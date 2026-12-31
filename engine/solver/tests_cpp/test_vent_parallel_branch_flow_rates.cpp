#include "core/ventilation/pressure_newton.h"
#include "core/ventilation/flow_aggregation.h"
#include "core/ventilation/newton_branches.h"
#include <limits>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
 
#include "core/ventilation/passive_dead_end_reduction.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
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
 
VertexProperties makeNode(const std::string& key) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_p = true;
    v.current_p = 0.0;
    v.current_t = 20.0; // ℃（density計算が temperature + 273.15 を仮定）
    return v;
}
 
EdgeProperties makeGapEdge(const std::string& key,
                           const std::string& unique_id,
                           const std::string& s,
                           const std::string& t,
                           double a,
                           double n) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = unique_id;
    e.type = "gap";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.a = a;
    e.n = n;
    e.h_from = 0.0;
    e.h_to = 0.0;
    return e;
}
 
void testAcceptedBranchesReachHeatAndHumidity() {
    std::ostringstream logs;
    SimulationConstants constants{};
    constants.pressureCalc = true;
    constants.temperatureCalc = true;
    constants.ventilationMassBalance = false; // 体積流量の枝集計を検証
    constants.ventilationTolerance = 1e-8;
    auto low = makeNode("LOW");
    auto high = makeNode("HIGH");
    low.calc_p = high.calc_p = false;
    high.current_p = 5.0;
    std::vector<VertexProperties> nodes{low, high};
    auto disabled = makeGapEdge("disabled", "disabled", "LOW", "HIGH", 0.4, 1.0);
    disabled.current_enabled = false;
    auto prescribed = makeGapEdge("prescribed", "prescribed", "LOW", "HIGH", 0.2, 1.0);
    prescribed.has_prescribed_vol = true;
    prescribed.vol = {0.03};
    prescribed.current_vol = 0.03;
    std::vector<EdgeProperties> edges{
        makeGapEdge("small", "small", "LOW", "HIGH", 0.01, 1.0),
        makeGapEdge("large", "large", "LOW", "HIGH", 0.02, 1.0),
        disabled, prescribed,
    };
    VentilationNetwork net;
    ThermalNetwork thermal;
    net.buildFromData(nodes, edges, constants, logs);
    thermal.buildFromData(nodes, {}, edges, constants, logs);
    const auto result = net.solvePressureDetailed(constants, logs);
    expectTrue(result.accepted, "fixed boundaries have a valid evaluated flow");
    expectNear(result.branchFlows.at("small"), -0.05, 1e-15, "small branch reverses");
    expectNear(result.branchFlows.at("large"), -0.10, 1e-15, "large branch reverses separately");
    expectNear(result.branchFlows.at("disabled"), 0.0, 0.0, "disabled branch is recorded as zero");
    expectNear(result.branchFlows.at("prescribed"), 0.03, 0.0, "prescribed flow takes precedence");
    expectNear(result.flows.at({"LOW", "HIGH"}), -0.12, 1e-15, "legacy pair sum");
    expectNear(result.balances.at("LOW"), 0.12, 1e-15, "balance uses the evaluated branch values");

    auto incomplete = result;
    incomplete.branchFlows.erase("large");
    incomplete.pressures.at("LOW") = 99.0;
    bool rejected = false;
    try {
        net.applySolveResults(incomplete);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    expectTrue(rejected, "incomplete snapshot must be rejected");
    expectNear(net.getNode("LOW").current_p, 0.0, 0.0, "no partial pressure update");

    // Force a recomputation to give a different answer. Commit must still use
    // the evaluated snapshot even if the graph's resistances are edited meanwhile.
    auto& graph = net.getGraph();
    for (auto edge : graph.edges()) graph[edge].a = 0.0;
    net.applySolveResults(result);
    thermal.syncFlowRatesFromVentilationNetwork(net);
    const auto& heatGraph = thermal.getGraph();
    for (auto edge : graph.edges()) {
        const auto& ep = graph[edge];
        expectNear(ep.flow_rate, result.branchFlows.at(ep.unique_id), 0.0, ep.unique_id + " accepted flow");
        const std::string heatId = "advection_" + ep.unique_id;
        bool found = false;
        for (auto he : heatGraph.edges()) {
            if (heatGraph[he].unique_id != heatId) continue;
            expectNear(heatGraph[he].flow_rate, ep.flow_rate, 0.0, heatId + " not recomputed");
            found = true;
        }
        expectTrue(found, heatId + " exists");
    }

    HumidityNetwork humidity;
    HumidityNetworkTerms terms;
    humidity.buildTerms({heatGraph, thermal.getKeyToVertex()}, net, terms);
    const auto lowIndex = thermal.getKeyToVertex().at("LOW");
    const auto highIndex = thermal.getKeyToVertex().at("HIGH");
    const auto& incoming = terms.inflow.at(lowIndex);
    expectTrue(incoming.size() == 1 && incoming.front().first == highIndex,
               "humidity uses HIGH as the upstream node for reverse branches");
    if (!incoming.empty()) {
        expectNear(incoming.front().second, 0.15 * PhysicalConstants::DENSITY_DRY_AIR, 1e-15,
                   "humidity sums both reverse branches and excludes the disabled branch");
    }
    expectNear(terms.outSum.at(lowIndex), 0.03 * PhysicalConstants::DENSITY_DRY_AIR, 1e-15,
               "humidity keeps the forward fixed-flow branch separate");
}

void testRestoredDeadEndKeepsEvaluatedZero() {
    std::ostringstream logs;
    SimulationConstants constants{};
    constants.pressureCalc = true;
    constants.ventilationMassBalance = false;
    constants.ventilationTolerance = 1e-8;
    auto boundary = makeNode("EXT");
    boundary.calc_p = false;
    boundary.current_p = 10.0;
    auto end = makeNode("END");
    end.current_t = 30.0;
    auto branch = makeGapEdge("leaf", "leaf", "EXT", "END", 0.01, 1.0);
    branch.h_from = 1.0;
    branch.h_to = 2.0;
    VentilationNetwork net;
    net.buildFromData({boundary, end}, {branch}, constants, logs);
    ventilation::PassiveDeadEndReduction reduction(net.getGraph());
    auto result = net.solvePressureDetailed(constants, logs);
    expectNear(result.branchFlows.at("leaf"), 0.0, 0.0, "reduced branch evaluated as zero");
    reduction.expand(result, constants.ventilationTolerance);
    expectTrue(result.accepted && net.getNode("END").calc_p, "restored topology accepts the solution");
    expectNear(result.balances.at("END"), 0.0, 0.0, "restored leaf balance");
    net.applySolveResults(result);
    const auto& graph = net.getGraph();
    const auto edge = *graph.edges().begin();
    expectTrue(graph[edge].current_enabled, "leaf is enabled after restoration");
    expectNear(graph[edge].flow_rate, result.branchFlows.at("leaf"), 0.0, "restored leaf uses the same zero");
}

void testRecoverCandidatePressureUsesCandidateDensity() {
    std::ostringstream logs;
    SimulationConstants c{};
    c.pressureCalc=true;
    c.ventilationTolerance=1e-8;
    auto boundary=makeNode("EXT");
    boundary.calc_p=false;
    auto end=makeNode("END");
    auto branch=makeGapEdge("leaf","leaf","EXT","END",.01,1.);
    branch.h_from=1.;
    branch.h_to=2.;
    VentilationNetwork net;
    net.buildFromData({boundary,end},{branch},c,logs);
    auto& graph=net.getGraph();
    const Vertex ext=net.getKeyToVertex().at("EXT"), leaf=net.getKeyToVertex().at("END");
    const double oldP=graph[leaf].current_p;
    const auto oldT=graph[leaf].current_t;
    ventilation::PassiveDeadEndReduction reduction(graph);
    expectTrue(!reduction.empty() && !graph[leaf].calc_p,"candidate leaf is eliminated");
    PressureMap state{{"EXT",10.},{"END",oldP}};
    const auto density=[&](Vertex v) { return v==ext ? 1.1 : 1.3; };
    expectTrue(reduction.expandPressures(state,c.ventilationTolerance,density),
               "candidate pressure recovers an exact zero-flow branch");
    const double expected=10.-ventilation::hydrostaticHead(1.1,1.)+
                          ventilation::hydrostaticHead(1.3,2.);
    expectNear(state.at("END"),expected,1e-13,"back substitution uses candidate density");
    expectNear(graph[leaf].current_p,oldP,0.,"recovery does not publish trial pressure");
    expectNear(graph[leaf].current_t,oldT,0.,"recovery does not publish trial temperature");
    expectTrue(graph[leaf].calc_p && graph[graph.edges().front()].current_enabled,
               "topology is restored before commit");
}

// Switch nonzeros without changing matrix size or nnz.
struct SwitchLaw final {
    bool swap = false;
    double scale = 1.0;
    bool Evaluate(double const* const* p, double* r, double** j) const {
        r[0] = scale * p[swap ? 1 : 0][0] - 2.0;
        r[1] = scale * p[swap ? 0 : 1][0] - 4.0;
        if (j) {
            for (int col = 0; col < 2; ++col) {
                if (!j[col]) continue;
                j[col][0] = (col == 0) != swap ? scale : 0.0;
                j[col][1] = (col == 1) != swap ? scale : 0.0;
            }
        }
        return true;
    }
};

class TrialBalance final : public ventilation::NewtonBalance {
public:
    double target = 1.0;
    mutable std::vector<double> points;
    bool badDerivative = false;

    std::vector<int> bindBranches(ventilation::BranchRegistry&,
                                  const std::vector<double*>&) const override { return {}; }
    bool Evaluate(double const* const* p, double* r, double** j) const {
        const double x = p[0][0];
        r[0] = x * x - target;
        if (j && j[0]) j[0][0] = badDerivative && x == 1.25
            ? std::numeric_limits<double>::quiet_NaN() : 2.0 * x;
        return true;
    }
    bool evaluateNewton(double const* const* p, double* r, double** j,
                        const int*, ventilation::BranchValue*) const override {
        points.push_back(p[0][0]);
        return Evaluate(p, r, j);
    }
};

void testAcceptedTrial() {
    double x = 0.1;
    TrialBalance law;
    ventilation::PressureNewtonProblem problem;
    problem.parameters = {{&x}};
    problem.residuals.push_back({1, {&x},
        [&law](double const* const* p, double* r, double** j) { return law.Evaluate(p, r, j); },
        &law, false});
    ventilation::PressureNewtonCache cache(problem);
    ventilation::PressureNewtonOptions opt;
    opt.residualTol = 1e-12;
    const auto first = cache.solve(opt);
    expectTrue(first.finished && std::abs(x - 1.0) < 1e-11, "backtracked solve");
    expectTrue(law.points.size() > static_cast<size_t>(first.iterations + 1), "backtracking exercised");
    for (size_t i = 1; i < law.points.size(); ++i)
        expectTrue(law.points[i] != law.points[i-1], "accepted point evaluated just once");
    law.target = 4;
    expectTrue(cache.solve(opt).finished && std::abs(x - 2.0) < 1e-11, "new solve refreshes trial data");

    // x = 2 gives an exact first trial at 1.25. An unused derivative
    // must not change acceptance, but a required invalid one must fail.
    law.badDerivative = true;
    law.target = 1;
    x = 2;
    opt.residualTol = 0.6;
    expectTrue(cache.solve(opt).finished && x == 1.25, "terminal residual alone determines convergence");
    x = 2;
    opt.residualTol = 1e-12;
    expectTrue(!cache.solve(opt).finished && x == 2, "invalid required derivative restores input");
    law.badDerivative = false;
    expectTrue(cache.solve(opt).finished, "retry after invalid derivative");
}

void testNewtonCoefficientChanges() {
    double x = 0, y = 0;
    SwitchLaw law;
    ventilation::PressureNewtonProblem problem;
    problem.parameters = {{&x}, {&y}};
    problem.residuals.push_back({2, {&x, &y},
        [&law](double const* const* p, double* r, double** j) { return law.Evaluate(p, r, j); },
        nullptr, false});
    ventilation::PressureNewtonCache cache(problem);
    ventilation::PressureNewtonOptions opt;
    opt.residualTol = 1e-12;
    for (double scale : {1.0, 1.25, -1.0, 2.0}) {
        law.scale = scale;
        const auto result = cache.solve(opt);
        expectTrue(result.finished && std::abs(x - 2.0 / scale) < 1e-11 &&
                   std::abs(y - 4.0 / scale) < 1e-11, "current Jacobian after coefficient change");
    }
    x = 0.0;
    expectTrue(cache.solve(opt).finished && std::abs(x - 1.0) < 1e-11,
               "solve from changed initial pressure");
}

void testNewtonCache() {
    double x = 0, y = 0;
    SwitchLaw law;
    ventilation::PressureNewtonProblem problem;
    problem.parameters = {{&x}, {&y}};
    problem.residuals.push_back({2, {&x, &y},
        [&law](double const* const* p, double* r, double** j) { return law.Evaluate(p, r, j); },
        nullptr, false});
    ventilation::PressureNewtonCache cache(problem);
    ventilation::PressureNewtonOptions options;
    options.residualTol = 1e-12;
    for (int pass = 0; pass < 4; ++pass) {
        law.scale = pass == 0 ? 1.0 : 2.0;
        law.swap = pass >= 2;
        x = y = 0;
        auto result = cache.solve(options);
        expectTrue(result.finished && result.reusedLayout == (pass > 0), "layout reuse");
        expectTrue(result.patternAnalyses == (pass % 2 == 0) && result.factorizations == 1,
                   "reuse only identical patterns, always factorize");
        expectTrue(result.valueUpdates == pass % 2, "refill only for unchanged coordinates");
        const double savedX = x, savedY = y;
        x = y = 0;
        auto fresh = ventilation::solvePressureNewton(problem, options);
        expectTrue(fresh.finished && x == savedX && y == savedY, "same as fresh QR");
    }
    law.scale = 0;
    x = 1; y = 3;
    expectTrue(!cache.solve(options).finished && x == 1 && y == 3, "singular step restores inputs");
    law.scale = 1;
    const auto recovered = cache.solve(options);
    expectTrue(recovered.finished && recovered.valueUpdates == 0, "empty matrix clears cached slots");
}

void testArrayAggregationOrderAndReset() {
    ventilation::FlowAggregation sums;
    const std::vector<std::string> keys{"Z", "B", "A", "unused"};
    for (int pass = 0; pass < 3; ++pass) {
        // Same counts, changed endpoints on the last pass.
        const std::vector<std::pair<int, int>> edges{
            {0, 1}, {2, 0}, {0, 1}, {1, 0}, {pass == 2 ? 2 : 1, 2}};
        const double q[] = {1e16, 1e16, -1e16, 1.0, -0.25};
        const bool mass = pass == 1;
        sums.begin(keys.size(), edges.size());
        for (std::size_t i = 0; i < keys.size(); ++i) sums.node(i, keys[i]);
        for (std::size_t i = 0; i < edges.size(); ++i)
            sums.edge(i, edges[i].first, edges[i].second);
        sums.reset();
        FlowRateMap volume, weighted, actual;
        for (std::size_t i = 0; i < edges.size(); ++i) {
            const auto key = std::make_pair(keys[edges[i].first], keys[edges[i].second]);
            const double m = q[i] * (i == 0 ? 1.25 : 0.75);
            volume[key] += q[i];
            weighted[key] += m;
            sums.add(i, q[i], m);
        }
        FlowBalanceMap reference, balance;
        for (const auto& key : keys) reference[key] = 0;
        for (const auto& [pair, value] : (mass ? weighted : volume)) {
            if (value == 0.0) continue;
            reference[pair.first] -= value;
            reference[pair.second] += value;
        }
        sums.finish(mass, actual, balance);
        expectTrue(actual == volume && balance == reference, "exact pair totals and balances");
    }
}

} // namespace

int main() {
    testAcceptedTrial();
    testNewtonCoefficientChanges();
    testNewtonCache();
    testArrayAggregationOrderAndReset();
    testAcceptedBranchesReachHeatAndHumidity();
    testRestoredDeadEndKeepsEvaluatedZero();
    testRecoverCandidatePressureUsesCandidateDensity();
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}
