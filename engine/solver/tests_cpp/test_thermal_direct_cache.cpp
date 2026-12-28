#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>

#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/thermal/thermal_direct_internal.h"
#include "network/thermal_network.h"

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

EdgeProperties* findEdgeByUniqueId(Graph& g, const std::string& uid) {
    for (auto e : g.edges()) {
        if (g[e].unique_id == uid) return &g[e];
    }
    return nullptr;
}

} // namespace

int main() {
    // ------------------------------------------------------------
    // DirectT: 係数シグネチャが同一なら rhsOnlyBuild/solveCached に入ること
    // ------------------------------------------------------------
    ThermalSolverLinearDirect::resetDirectTCacheStats();

    ThermalNetwork net;

    // unknown (calc_t): 1ノードだけにして、常に可解な（固定温度）行にする
    VertexProperties n{};
    n.key = "N";
    n.type = "normal";
    n.calc_t = true;
    n.current_t = 25.0;
    net.addNode(n);

    // known node (calc_t=false): advection の相手
    VertexProperties k{};
    k.key = "K";
    k.type = "normal";
    k.calc_t = false;
    k.current_t = 20.0;
    net.addNode(k);

    VertexProperties ac{};
    ac.key = "AC";
    ac.type = "aircon";
    ac.calc_t = false;       // aircon 自体は未知数に含めない（N 行を固定温度化するための装置）
    ac.set_node = "N";       // N 行を fixed row にする
    ac.on = true;
    ac.current_pre_temp = 22.0;
    ac.current_t = 20.0;
    net.addNode(ac);

    // aircon を OFF にしても可解になるよう、N-K 間に conductance を入れておく
    EdgeProperties cond{};
    cond.key = "cond";
    cond.unique_id = "cond";
    cond.type = "conductance";
    cond.subtype = "conduction";
    cond.source = "N";
    cond.target = "K";
    cond.conductance = 1.0;
    net.addEdge(cond);

    EdgeProperties adv{};
    adv.key = "adv";
    adv.unique_id = "adv";
    adv.type = "advection";
    adv.source = "N";
    adv.target = "K";
    adv.flow_rate = 0.01; // 非対称 → LU 因子分解を初回から使用
    net.addEdge(adv);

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

    std::ostringstream log;

    const auto solve = [&](const std::string& step) {
        try {
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log);
            return true;
        } catch (const std::exception& e) {
            fail("DirectT: " + step + " threw exception: " + e.what());
            std::cerr << "[LOG]\n" << log.str() << "\n";
            return false;
        }
    };
    const auto s0 = ThermalSolverLinearDirect::getDirectTCacheStats();
    if (!solve("first solve")) return 1;
    const auto s1 = ThermalSolverLinearDirect::getDirectTCacheStats();

    expectEqU64(s1.calls, s0.calls + 1, "DirectT: calls increments");
    expectEqU64(s1.fullBuild, s0.fullBuild + 1, "DirectT: first call uses fullBuild");
    expectEqU64(s1.solveFull, s0.solveFull + 1, "DirectT: first call uses solveFull");
    expectEqU64(s1.rhsPrecomputeRebuild, s0.rhsPrecomputeRebuild,
                "DirectT: fullBuild does not prepare rhs-only terms");

    if (!solve("second solve")) return 1;
    const auto s2 = ThermalSolverLinearDirect::getDirectTCacheStats();
    expectEqU64(s2.calls, s1.calls + 1, "DirectT: calls increments (2)");
    expectEqU64(s2.rhsOnlyBuild, s1.rhsOnlyBuild + 1, "DirectT: second call uses rhsOnlyBuild (cached)");
    expectEqU64(s2.solveCached, s1.solveCached + 1, "DirectT: second call uses solveCached (cached)");
    expectEqU64(s2.rhsPrecomputeRebuild, s1.rhsPrecomputeRebuild + 1,
                "DirectT: rhs-only path prepares rhs terms once");

    // ------------------------------------------------------------
    // coeffSig を変える（aircon on/off）→ fullBuild に戻る
    // ------------------------------------------------------------
    // aircon OFF
    net.getGraph()[net.getKeyToVertex().at("AC")].on = false;
    if (!solve("third solve (aircon off)")) return 1;
    const auto s3 = ThermalSolverLinearDirect::getDirectTCacheStats();
    expectEqU64(s3.calls, s2.calls + 1, "DirectT: calls increments (3)");
    expectEqU64(s3.fullBuild, s2.fullBuild + 1, "DirectT: aircon toggle -> fullBuild");
    expectEqU64(s3.solveFull, s2.solveFull + 1, "DirectT: aircon toggle -> solveFull entry");
    expectEqU64(s3.rhsPrecomputeRebuild, s2.rhsPrecomputeRebuild,
                "DirectT: coeff change skips unused rhs precompute");

    // もう一回（状態不変: aircon off）→ rhsOnlyBuild に戻る
    if (!solve("fourth solve (aircon off cached)")) return 1;
    const auto s4 = ThermalSolverLinearDirect::getDirectTCacheStats();
    expectEqU64(s4.calls, s3.calls + 1, "DirectT: calls increments (4)");
    expectEqU64(s4.rhsOnlyBuild, s3.rhsOnlyBuild + 1, "DirectT: fourth call uses rhsOnlyBuild (cached)");
    expectEqU64(s4.solveCached, s3.solveCached + 1, "DirectT: fourth call uses solveCached (cached)");
    expectEqU64(s4.rhsPrecomputeRebuild, s3.rhsPrecomputeRebuild + 1,
                "DirectT: reused factorization rebuilds rhs terms");

    // ------------------------------------------------------------
    // coeffSig を変える（advection flow_rate を閾値以上に変化）→ fullBuild に戻る
    // ------------------------------------------------------------
    EdgeProperties* advPtr = findEdgeByUniqueId(net.getGraph(), "adv");
    expectTrue(advPtr != nullptr, "DirectT: advection edge exists");
    if (advPtr) {
        advPtr->flow_rate = 0.05; // FLOW_RATE_MIN を超える想定
    }
    if (!solve("fifth solve (flow changed)")) return 1;
    const auto s5 = ThermalSolverLinearDirect::getDirectTCacheStats();
    expectEqU64(s5.calls, s4.calls + 1, "DirectT: calls increments (5)");
    expectEqU64(s5.fullBuild, s4.fullBuild + 1, "DirectT: flow change -> fullBuild");
    expectEqU64(s5.solveFull, s4.solveFull + 1, "DirectT: flow change -> solveFull");
    expectEqU64(s5.rhsPrecomputeRebuild, s4.rhsPrecomputeRebuild,
                "DirectT: flow change skips unused rhs precompute");

    // ON, ON, OFF, OFF, changed flow. Only the two repeats may reuse both results.
    const auto& details = ThermalSolverLinearDirect::detail::defaultDirectTContext().stats;
    expectEqU64(details.rhsSolutionReuse, 2, "only identical matrix and RHS reuse temperatures");
    expectEqU64(details.postprocessReuse, 2, "mode and flow changes invalidate cached balances");
    expectEqU64(details.coeffSigAirconOnChanged, 1, "one change to active unit");
    expectEqU64(details.coeffSigSetNodeChanged, 1, "one change to fixed row");
    expectEqU64(details.coeffSigFlowChanged, 1, "one flow change");

    // A stopped zero-volume mixing node has no energy equation. Its gauge
    // must survive RHS-only reuse, but must never hide an applied heat source.
    {
        ThermalNetwork isolated;
        VertexProperties plenum{};
        plenum.key = "plenum";
        plenum.type = "normal";
        plenum.calc_t = true;
        plenum.current_t = 22.0;
        isolated.addNode(plenum);
        ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(isolated);
        for (int i = 0; i < 2; ++i) {
            isolated.getNode("plenum").current_t = -25.0; // discarded ON candidate
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(isolated, constants, log, isolated.directTContext());
            expectTrue(isolated.getLastThermalConverged(), "isolated zero-source node remains solvable");
            expectTrue(std::abs(isolated.getNode("plenum").current_t - 22.0) < 1e-10,
                       "isolated temperature gauge retained through cache reuse");
        }
        isolated.getNode("plenum").heat_source = 10.0;
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(isolated, constants, log, isolated.directTContext());
        expectTrue(!isolated.getLastThermalConverged(), "isolated heat source cannot be accepted");
    }
    {
        // A late invalid column must not leave a mixture of forcing and
        // temperature columns, even when the first source is admissible.
        ThermalNetwork mixed;
        mixed.addNode(n);
        mixed.addNode(k);
        mixed.addEdge(cond);
        auto freeNode = n;
        freeNode.key = "free";
        mixed.addNode(freeNode);
        auto& ctx = mixed.directTContext();
        ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(mixed);
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(mixed, constants, log, ctx);
        const auto& rows = ctx.topology.vertexToParameterIndex;
        const auto& keys = mixed.getKeyToVertex();
        Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(2, 3);
        rhs(rows[keys.at("N")], 0) = -2.;
        rhs(rows[keys.at("free")], 2) = 1.e-15;
        const auto original = rhs;
        expectTrue(!ThermalSolverLinearDirect::detail::solveTemperatureResponse(
                       mixed.getGraph(), ctx, constants, rhs) && rhs == original,
                   "reject any forcing of a free row before solving the first column");
    }
    // The setpoint moves the room balance to the AC row, including the
    // node source. A change of source alone must also work with cached A.
    {
        ThermalNetwork controlled;
        n.heat_source = 1.0;
        controlled.addNode(n);
        controlled.addNode(k);
        ac.calc_t = true;
        ac.on = true;
        controlled.addNode(ac);
        controlled.addEdge(cond);
        adv.source = "AC";
        adv.target = "N";
        adv.flow_rate = 0.1;
        controlled.addEdge(adv);
        const auto before = ThermalSolverLinearDirect::getDirectTCacheStats(controlled.directTContext());
        for (double source : {1., -3., 0.}) {
            controlled.getNode("N").heat_source = source;
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(
                controlled, constants, log, controlled.directTContext());
            const double room = controlled.getNode("N").current_t;
            const double supply = controlled.getNode("AC").current_t;
            expectTrue(controlled.getLastThermalConverged(), "controlled room heat balance");
            expectTrue(std::abs(room - 22.) < 1e-9, "room remains at setpoint");
            expectTrue(std::abs(1.2 * 0.1 * 1006. * (supply - room) + source - 2.) < 1e-8,
                       "supply heat plus node source equals 2 W wall loss");
        }
        const auto after = ThermalSolverLinearDirect::getDirectTCacheStats(controlled.directTContext());
        expectTrue(after.rhsOnlyBuild >= before.rhsOnlyBuild + 2, "node source uses cached RHS");
        controlled.getNode("AC").current_pre_temp = 23.;
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(
            controlled, constants, log, controlled.directTContext());
        const auto changed = ThermalSolverLinearDirect::getDirectTCacheStats(controlled.directTContext());
        expectEqU64(changed.rhsOnlyBuild, after.rhsOnlyBuild + 1, "new setpoint uses cached matrix");
        expectTrue(std::abs(controlled.getNode("N").current_t - 23.) < 1e-9, "new setpoint is applied");
        expectTrue(std::abs(1.2 * 0.1 * 1006. * (controlled.getNode("AC").current_t - 23.) - 3.) < 1e-8,
                   "new supply temperature balances 3 W wall loss");

        // A cached linear solution still has to satisfy the setpoint in K.
        auto& ctx = controlled.directTContext();
        const auto row = ctx.topology.vertexToParameterIndex[controlled.getKeyToVertex().at("N")];
        const auto hits = ctx.stats.rhsSolutionReuse;
        ctx.solutionReuse.temperatures.at(row) = 24.;
        bool rejected = false;
        try {
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(controlled, constants, log, ctx);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()).find("thermal setpoint constraint violated: node=N") == 0;
        }
        expectEqU64(ctx.stats.rhsSolutionReuse, hits + 1, "test exercised the cached solution");
        expectTrue(rejected && !ctx.solutionReuse.valid && !ctx.postprocessReuse.valid,
                   "bad cached setpoint invalidates both caches");
        expectTrue(std::abs(controlled.getNode("N").current_t - 23.) < 1e-9, "never commit rejected temperatures");
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(controlled, constants, log, ctx);
        expectTrue(ThermalSolverLinearDirect::validateCurrentState(controlled, constants, 1e-6, log),
                   "fresh solution passes the same constraint");
        controlled.getNode("AC").current_pre_temp = 24.;
        expectTrue(!ThermalSolverLinearDirect::validateCurrentState(controlled, constants, 1e-6, log) &&
                   controlled.getLastThermalConverged(), "balanced room still fails a changed setpoint");
    }
    {
        // A -> room -> B. Reverse both paths at equal flow magnitude.
        // The upstream boundary changes even though total throughflow does not.
        ThermalNetwork cross;
        n.heat_source = 0.;
        cross.addNode(n);
        k.key = "A";
        k.current_t = 12.;
        cross.addNode(k);
        k.key = "B";
        k.current_t = 32.;
        cross.addNode(k);
        adv.key = adv.unique_id = "left";
        adv.source = "A";
        adv.target = "N";
        cross.addEdge(adv);
        adv.key = adv.unique_id = "right";
        adv.source = "N";
        adv.target = "B";
        cross.addEdge(adv);
        auto& ctx = cross.directTContext();
        for (double flow : {.1, -.1, .1}) {
            for (auto edge : cross.getGraph().edges())
                cross.getGraph()[edge].flow_rate = flow;
            const auto before = ThermalSolverLinearDirect::getDirectTCacheStats(ctx);
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(cross, constants, log, ctx);
            const auto after = ThermalSolverLinearDirect::getDirectTCacheStats(ctx);
            expectEqU64(after.fullBuild, before.fullBuild + 1, "flow reversal rebuilds coefficients");
            const auto upstream = flow > 0. ? "A" : "B";
            expectTrue(std::abs(cross.getNode("N").current_t - cross.getNode(upstream).current_t) < 1e-9,
                       "room follows upstream temperature");
            cross.getNode(upstream).current_t += 1.;
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(cross, constants, log, ctx);
            const auto reused = ThermalSolverLinearDirect::getDirectTCacheStats(ctx);
            expectEqU64(reused.rhsOnlyBuild, after.rhsOnlyBuild + 1, "inlet temperature changes RHS only");
            expectTrue(std::abs(cross.getNode("N").current_t - cross.getNode(upstream).current_t) < 1e-9,
                       "cached solve uses updated upstream temperature");
        }
    }
    {
        // The same sign change can occur on both entries of the RHS.
        // Keep the factorization but recompute the solution.
        ThermalNetwork pair;
        k.key = "zero";
        k.current_t = 0.;
        pair.addNode(k);
        for (const auto key : {"P", "Q"}) {
            n.key = key;
            pair.addNode(n);
            cond.key = cond.unique_id = key;
            cond.source = key;
            cond.target = "zero";
            pair.addEdge(cond);
        }
        auto& ctx = pair.directTContext();
        for (double q : {2., -2., 2.}) {
            pair.getNode("P").heat_source = q;
            pair.getNode("Q").heat_source = -q;
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(pair, constants, log, ctx);
            expectTrue(std::abs(pair.getNode("P").current_t - q) < 1e-9 &&
                       std::abs(pair.getNode("Q").current_t + q) < 1e-9,
                       "opposite heat sources follow the new RHS");
        }
    }
    for (bool condensed : {false, true}) {
        // Two nodes have 2 W/K each to the outside and 10 W/K between
        // them. A unit heat source at either site must warm both nodes.
        ThermalNetwork pair;
        pair.addNode(k);
        for (const auto key : {"air", "wall"}) {
            n.key = key;
            n.type = n.key == "wall" ? "layer" : "normal";
            pair.addNode(n);
            cond.key = cond.unique_id = cond.source = key;
            cond.target = k.key;
            cond.conductance = 2.;
            pair.addEdge(cond);
        }
        cond.key = cond.unique_id = "link";
        cond.source = "air";
        cond.target = "wall";
        cond.conductance = 10.;
        pair.addEdge(cond);
        pair.getNode("air").heat_source = 44.;
        auto& ctx = pair.directTContext();
        constants.useCondensedThermal = condensed;
        for (int pass = 0; pass < 2; ++pass) {
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(pair, constants, log, ctx);
            expectTrue(!condensed || ctx.solutionReuse.method == "Schur", "exercise wall reduction");
            if (pass) ctx.invalidateFor(ThermalChange::AirconValues);
            // Include a signed combination, a zero column and a repeated
            // wall source. No column may reuse the preceding wall load.
            Eigen::MatrixXd loads(2, 5);
            loads << 1., 0., 2., 0., 0.,
                     0., 1., -3., 0., 1.;
            Eigen::MatrixXd rhs = -loads;
            Eigen::Matrix2d expected;
            expected << 12., 10., 10., 12.;
            expectTrue(ThermalSolverLinearDirect::detail::solveTemperatureResponse(
                           pair.getGraph(), ctx, constants, rhs) && rhs.isApprox(expected * loads / 44., 1e-12),
                       "thermal response includes both cross derivatives");
            expectTrue(std::abs(pair.getNode("air").current_t - 12.) < 1e-9 &&
                       std::abs(pair.getNode("wall").current_t - 10.) < 1e-9,
                       "response preserves physical temperatures");
        }
    }
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


