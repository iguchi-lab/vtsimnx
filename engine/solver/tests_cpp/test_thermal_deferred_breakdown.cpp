#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range.hpp>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/thermal_network.h"

// 熱流の内訳（heat_rate / current_q_*）を採用状態でだけ確定する（#201）:
//  - setDeferHeatBreakdown(true) の熱計算は、熱収支（rmse/max）と required_heat_w を
//    通常（内訳も更新）の熱計算と完全に同じ値で返し、edge の内訳は更新しない。
//  - validateCurrentState（採用状態の検査）が内訳を確定し、通常の熱計算と bit 一致する。

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

bool bitEqual(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

void expectBitEqual(double actual, double expected, const std::string& msg) {
    if (!bitEqual(actual, expected)) {
        std::ostringstream oss;
        oss << msg << " (actual=" << actual << ", expected=" << expected << ")";
        fail(oss.str());
    }
}

constexpr double kSentinel = -987654.5;

VertexProperties makeNode(const std::string& key, bool calcT, double t) {
    VertexProperties n{};
    n.key = key;
    n.type = "normal";
    n.calc_t = calcT;
    n.current_t = t;
    return n;
}

// 室（set）と空調（還気/吹出が室に直結）、外気への伝導・放射、隣室、応答係数壁を持つ網。
void buildNetwork(ThermalNetwork& net) {
    VertexProperties out = makeNode("OUT", false, 0.0);
    VertexProperties room = makeNode("ROOM", true, 20.0);
    room.heat_source = 35.0;
    VertexProperties next = makeNode("NEXT", true, 18.0);
    VertexProperties wallOut = makeNode("WOUT", false, 5.0);
    VertexProperties wallIn = makeNode("WIN", true, 15.0);

    VertexProperties ac{};
    ac.key = "AC";
    ac.type = "aircon";
    ac.calc_t = true;
    ac.on = true;
    ac.set_node = "ROOM";
    ac.in_node = "ROOM";
    ac.current_pre_temp = 22.0;
    ac.current_requested_pre_temp = 22.0;
    ac.current_t = 22.0;
    ac.current_mode = AirconRequestedMode::Heating;

    net.addNode(out);
    net.addNode(room);
    net.addNode(next);
    net.addNode(wallOut);
    net.addNode(wallIn);
    net.addNode(ac);

    auto addConductance = [&](const std::string& key, const std::string& subtype,
                              const std::string& s, const std::string& t, double g) {
        EdgeProperties e{};
        e.key = key;
        e.unique_id = key;
        e.type = "conductance";
        e.subtype = subtype;
        e.source = s;
        e.target = t;
        e.conductance = g;
        net.addEdge(e);
    };
    addConductance("conv", "convection", "ROOM", "OUT", 12.0);
    addConductance("rad", "radiation", "ROOM", "NEXT", 4.0);
    addConductance("cond", "conduction", "NEXT", "OUT", 7.0);

    EdgeProperties ret{};
    ret.key = "ret";
    ret.unique_id = "ret";
    ret.type = "advection";
    ret.source = "ROOM";
    ret.target = "AC";
    ret.flow_rate = 0.15;
    ret.is_aircon_inflow = true;
    net.addEdge(ret);

    EdgeProperties sup{};
    sup.key = "sup";
    sup.unique_id = "sup";
    sup.type = "advection";
    sup.source = "AC";
    sup.target = "ROOM";
    sup.flow_rate = 0.15;
    net.addEdge(sup);

    EdgeProperties wall{};
    wall.key = "wall";
    wall.unique_id = "wall";
    wall.type = "response_conduction";
    wall.source = "WOUT";
    wall.target = "WIN";
    wall.area = 1.0;
    wall.current_enabled = true;
    wall.resp_a_src = {2.0, 0.5};
    wall.resp_b_src = {-1.0};
    wall.resp_a_tgt = {2.0, 0.5};
    wall.resp_b_tgt = {-1.0};
    net.addEdge(wall);

    EdgeProperties wallRoom{};
    wallRoom.key = "wall_room";
    wallRoom.unique_id = "wall_room";
    wallRoom.type = "conductance";
    wallRoom.subtype = "convection";
    wallRoom.source = "WIN";
    wallRoom.target = "NEXT";
    wallRoom.conductance = 3.0;
    net.addEdge(wallRoom);

    auto& g = net.getGraph();
    for (auto e : boost::make_iterator_range(boost::edges(g))) {
        auto& ep = g[e];
        ep.heat_rate = kSentinel;
        if (ep.getTypeCode() != EdgeProperties::TypeCode::ResponseConduction) continue;
        ep.hist_t_src.assign(1, 0.0);
        ep.hist_t_tgt.assign(1, 0.0);
        ep.response_initialized = true;
        ep.current_q_src = kSentinel;
        ep.current_q_tgt = kSentinel;
    }
}

SimulationConstants makeConstants() {
    SimulationConstants c{};
    c.timestep = 3600;
    c.length = 1;
    c.thermalTolerance = 1e-6;
    c.convergenceTolerance = 1e-6;
    c.thermalBalanceToleranceW = 1.0;
    c.pressureCalc = false;
    c.temperatureCalc = true;
    c.logVerbosity = 0;
    return c;
}

void checkEdgesEqual(const ThermalNetwork& a, const ThermalNetwork& b, const std::string& tag) {
    const auto& ga = a.getGraph();
    const auto& gb = b.getGraph();
    expectTrue(boost::num_edges(ga) == boost::num_edges(gb), tag + ": edge count");
    auto ea = boost::edges(ga);
    auto eb = boost::edges(gb);
    for (; ea.first != ea.second && eb.first != eb.second; ++ea.first, ++eb.first) {
        const auto& pa = ga[*ea.first];
        const auto& pb = gb[*eb.first];
        expectBitEqual(pb.heat_rate, pa.heat_rate, tag + ": heat_rate " + pa.key);
        expectBitEqual(pb.current_q_src, pa.current_q_src, tag + ": q_src " + pa.key);
        expectBitEqual(pb.current_q_tgt, pa.current_q_tgt, tag + ": q_tgt " + pa.key);
    }
}

} // namespace

int main() {
    const SimulationConstants constants = makeConstants();
    std::ostringstream log;
    const double tolK = 1e-3;

    ThermalNetwork full;   // 従来どおり、熱計算ごとに内訳を更新
    ThermalNetwork lazy;   // 内訳を採用状態まで遅らせる
    buildNetwork(full);
    buildNetwork(lazy);
    lazy.setDeferHeatBreakdown(true);
    expectTrue(!full.deferHeatBreakdown(), "defer flag defaults to false");
    expectTrue(lazy.deferHeatBreakdown(), "defer flag set");

    try {
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(full, constants, log, full.directTContext());
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(lazy, constants, log, lazy.directTContext());
    } catch (const std::exception& e) {
        fail(std::string("solve threw: ") + e.what());
        return 1;
    }

    // 収支・空調の必要熱量は反復中も同じ値で得られる。
    expectBitEqual(lazy.getLastThermalRmseBalance(), full.getLastThermalRmseBalance(), "rmse");
    expectBitEqual(lazy.getLastThermalMaxBalance(), full.getLastThermalMaxBalance(), "max balance");
    expectTrue(lazy.getLastThermalConverged() == full.getLastThermalConverged(), "converged flag");
    expectTrue(std::isfinite(full.getNode("AC").required_heat_w), "required_heat_w is computed");
    expectBitEqual(lazy.getNode("AC").required_heat_w, full.getNode("AC").required_heat_w,
                   "required_heat_w during iteration");
    for (const char* key : {"ROOM", "NEXT", "WIN", "AC"}) {
        expectBitEqual(lazy.getNode(key).current_t, full.getNode(key).current_t,
                       std::string("temperature ") + key);
    }

    // 反復中は内訳に触れない。
    {
        const auto& g = lazy.getGraph();
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            expectBitEqual(g[e].heat_rate, kSentinel, "deferred: heat_rate untouched " + g[e].key);
        }
    }

    // 採用状態の検査で内訳を確定する。通常の熱計算の内訳と bit 一致する。
    double defectFull = -1.0, defectLazy = -1.0;
    expectTrue(ThermalSolverLinearDirect::validateCurrentState(full, constants, tolK, log, &defectFull),
               "full: accepted");
    expectTrue(ThermalSolverLinearDirect::validateCurrentState(lazy, constants, tolK, log, &defectLazy),
               "lazy: accepted");
    expectBitEqual(defectLazy, defectFull, "acceptance defect");
    expectBitEqual(lazy.getLastThermalMaxBalance(), full.getLastThermalMaxBalance(), "max balance after accept");
    expectBitEqual(lazy.getNode("AC").required_heat_w, full.getNode("AC").required_heat_w,
                   "required_heat_w after accept");
    checkEdgesEqual(full, lazy, "accepted breakdown");
    {
        const auto& g = lazy.getGraph();
        bool anyNonZero = false;
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            expectTrue(g[e].heat_rate != kSentinel, "accepted: heat_rate written " + g[e].key);
            anyNonZero = anyNonZero || g[e].heat_rate != 0.0;
        }
        expectTrue(anyNonZero, "accepted breakdown has non-zero heat flows");
    }

    if (g_failures == 0) {
        std::cout << "[OK] test_thermal_deferred_breakdown\n";
        return 0;
    }
    std::cerr << "[LOG]\n" << log.str() << "\n";
    return 1;
}
