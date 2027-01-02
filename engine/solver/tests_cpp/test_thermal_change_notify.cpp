#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>

#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/thermal_network.h"
#include "simulation_timestep_state.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

void expectEqU64(std::uint64_t actual, std::uint64_t expected, const std::string& msg) {
    if (actual != expected) {
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
    }
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
    }
}

SimulationConstants makeConstants() {
    SimulationConstants constants{};
    constants.timestep = 1;
    constants.length = 1;
    constants.ventilationTolerance = 1e-9;
    constants.thermalTolerance = 1e-6;
    constants.convergenceTolerance = 1e-9;
    constants.maxInnerIterations = 50;
    constants.pressureCalc = false;
    constants.temperatureCalc = true;
    constants.logVerbosity = 0;
    return constants;
}

// N (未知) を固定温度 K に conductance と advection でつなぐ。advection で非対称にして LU 経路にする。
ThermalNetwork buildNetwork() {
    ThermalNetwork net;

    VertexProperties n{};
    n.key = "N";
    n.type = "normal";
    n.calc_t = true;
    n.current_t = 25.0;
    net.addNode(n);

    VertexProperties k{};
    k.key = "K";
    k.type = "normal";
    k.calc_t = false;
    k.current_t = 20.0;
    net.addNode(k);

    VertexProperties m{};
    m.key = "M";
    m.type = "normal";
    m.calc_t = true;
    m.current_t = 25.0;
    net.addNode(m);

    EdgeProperties cond{};
    cond.key = "cond";
    cond.unique_id = "cond";
    cond.type = "conductance";
    cond.subtype = "conduction";
    cond.source = "N";
    cond.target = "K";
    cond.conductance = 1.0;
    net.addEdge(cond);

    EdgeProperties cond2{};
    cond2.key = "cond2";
    cond2.unique_id = "cond2";
    cond2.type = "conductance";
    cond2.subtype = "conduction";
    cond2.source = "N";
    cond2.target = "M";
    cond2.conductance = 2.0;
    net.addEdge(cond2);

    EdgeProperties adv{};
    adv.key = "adv";
    adv.unique_id = "adv";
    adv.type = "advection";
    adv.source = "K";
    adv.target = "N";
    adv.flow_rate = 0.01;
    net.addEdge(adv);

    return net;
}

double temperatureOf(ThermalNetwork& net, const std::string& key) {
    return net.getGraph()[net.getKeyToVertex().at(key)].current_t;
}

void solve(ThermalNetwork& net, const SimulationConstants& constants) {
    std::ostringstream log;
    // ネットワーク固有の DirectT コンテキストを使う（notifyChanged と同じ実体）。
    ThermalSolverLinearDirect::solveTemperaturesLinearDirect(
        net, constants, log, net.directTContext());
}

void setKnownTemperature(ThermalNetwork& net, double t) {
    net.getGraph()[net.getKeyToVertex().at("K")].current_t = t;
}

} // namespace

static void testAcceptedTemperatureHistory() {
    const auto constants = makeConstants();
    ThermalNetwork thermal;
    VentilationNetwork vent;
    std::ostringstream logs;
    {
        VertexProperties room{};
        room.key = "room";
        room.type = "normal";
        room.t = {20., 23., 26.};
        thermal.addNode(room);
        VertexProperties storage{};
        storage.type = "capacity";
        storage.ref_node = room.key;
        storage.key = "storage";
        thermal.addNode(storage);
        room.key = "second";
        room.t = {17., 18., 19.};
        thermal.addNode(room);
        storage.key = "second_storage";
        storage.ref_node = room.key;
        thermal.addNode(storage);
        storage.key = "duplicate";
        storage.ref_node = "room";
        thermal.addNode(storage);
    }
    simulation::TimestepStateUpdater state(thermal, constants);
    state.applyTimestepInputs(vent, thermal, 0, logs, false);
    expectNear(temperatureOf(thermal, "room"), 20., 0., "graph owns schedule");
    state.retainTemperatures(thermal);
    state.applyTimestepInputs(vent, thermal, 1, logs, false);
    thermal.getNode("room").current_t = 99.;  // rejected trial
    state.applyTimestepInputs(vent, thermal, 1, logs, false);
    expectNear(temperatureOf(thermal, "room"), 23., 0., "same step restores schedule");
    expectNear(temperatureOf(thermal, "storage"), 20., 0., "retry does not advance history");
    state.retainTemperatures(thermal);
    state.applyTimestepInputs(vent, thermal, 2, logs, false);
    expectNear(temperatureOf(thermal, "second_storage"), 18., 0., "independent reference retains its own history");
    expectNear(temperatureOf(thermal, "duplicate"), 23., 0., "shared reference advances both capacities");
    expectNear(temperatureOf(thermal, "storage"), 23., 0., "accepted temperature advances once");
}

int main() {
    testAcceptedTemperatureHistory();
    const SimulationConstants constants = makeConstants();
    const double kTol = 1e-6;
    using ThermalSolverLinearDirect::detail::DirectTSolverContext;

    ThermalNetwork net = buildNetwork();
    DirectTSolverContext& ctx = net.directTContext();

    solve(net, constants);
    expectNear(temperatureOf(net, "N"), 20.0, kTol, "initial solve: N follows K");
    expectTrue(ctx.sparseLu.analyzed || ctx.chol.analyzed, "initial solve analyzes the pattern");
    expectTrue(ctx.sparseLu.factorized || ctx.chol.ready(), "initial solve factorizes");
    expectTrue(ctx.solutionReuse.valid, "initial solve stores the solution for reuse");
    const std::uint64_t pattern0 = ctx.stats.patternRebuild;
    const std::uint64_t factor0 = ctx.stats.luFactorize + ctx.stats.cholFactorize;
    const bool hadLu = ctx.sparseLu.factorized;
    const bool hadChol = ctx.chol.ready();

    // ------------------------------------------------------------
    // RhsOnly: 解の再利用だけを捨て、記号解析と因子は残す
    // ------------------------------------------------------------
    setKnownTemperature(net, 30.0);
    net.notifyChanged(ThermalChange::RhsOnly);
    expectTrue(!ctx.solutionReuse.valid, "RhsOnly drops solution reuse");
    expectTrue(!ctx.postprocessReuse.valid, "RhsOnly drops postprocess reuse");
    expectEqU64(ctx.topology.rhsCoeffSig, 0, "RhsOnly drops RHS precompute");
    expectTrue(ctx.sparseLu.analyzed || ctx.chol.analyzed, "RhsOnly keeps the symbolic analysis");
    expectTrue(ctx.sparseLu.factorized == hadLu && ctx.chol.ready() == hadChol,
               "RhsOnly keeps the factorization");
    solve(net, constants);
    expectNear(temperatureOf(net, "N"), 30.0, kTol, "RhsOnly: solve sees the new RHS");
    expectEqU64(ctx.stats.patternRebuild, pattern0, "RhsOnly: no pattern rebuild");
    expectEqU64(ctx.stats.luFactorize + ctx.stats.cholFactorize, factor0, "RhsOnly: no refactorization");

    // ------------------------------------------------------------
    // Values: 因子も捨てるが記号解析は残す
    // ------------------------------------------------------------
    net.notifyChanged(ThermalChange::Values);
    expectTrue(!ctx.solutionReuse.valid, "Values drops solution reuse");
    expectTrue(ctx.sparseLu.analyzed || ctx.chol.analyzed, "Values keeps the symbolic analysis");
    expectTrue(!ctx.sparseLu.factorized, "Values drops the LU factors");
    expectTrue(!ctx.chol.ready(), "Values drops the Cholesky factors");
    expectEqU64(ctx.lastCoeffSig, 0, "Values drops the last coefficient signature");
    solve(net, constants);
    expectNear(temperatureOf(net, "N"), 30.0, kTol, "Values: solve is unchanged");
    expectEqU64(ctx.stats.patternRebuild, pattern0, "Values: no pattern rebuild");
    expectTrue(ctx.stats.luFactorize + ctx.stats.cholFactorize > factor0, "Values: refactorizes");
    const std::uint64_t factor1 = ctx.stats.luFactorize + ctx.stats.cholFactorize;

    // ------------------------------------------------------------
    // Pattern: 記号解析まで捨てる（トポロジは残す）
    // ------------------------------------------------------------
    const std::uint64_t topo0 = ctx.stats.topoRebuild;
    setKnownTemperature(net, 15.0);
    net.notifyChanged(ThermalChange::Pattern);
    expectTrue(!ctx.solutionReuse.valid, "Pattern drops solution reuse");
    expectTrue(!ctx.sparseLu.analyzed, "Pattern drops the symbolic analysis");
    expectTrue(!ctx.chol.analyzed, "Pattern drops the Cholesky analysis");
    expectTrue(!ctx.sparseLu.factorized && !ctx.chol.ready(), "Pattern drops the factors");
    expectTrue(ctx.topology.initialized, "Pattern keeps the topology cache");
    solve(net, constants);
    expectNear(temperatureOf(net, "N"), 15.0, kTol, "Pattern: solve sees the new RHS");
    expectTrue(ctx.stats.patternRebuild > pattern0, "Pattern: rebuilds the pattern");
    expectTrue(ctx.stats.luFactorize + ctx.stats.cholFactorize > factor1, "Pattern: refactorizes");
    expectEqU64(ctx.stats.topoRebuild, topo0, "Pattern: no topology rebuild");

    if (g_failures != 0) {
        std::cerr << "[FAILED] " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[OK] thermal_change_notify\n";
    return 0;
}
