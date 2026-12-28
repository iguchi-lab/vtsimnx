// 係数が一定の行の組立を省いても、毎回すべての行を組み立てた場合と同じ行列・右辺・解になること。
#include <algorithm>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/thermal_network.h"
#include "aircon/aircon_capacity.h"

namespace {

using ThermalSolverLinearDirect::detail::DirectTSolverContext;

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

void addNode(ThermalNetwork& net, const std::string& key, bool calcT, double t, double volume = 0.0) {
    VertexProperties v{};
    v.key = key;
    v.type = (key == "W1" || key == "W2" || key == "W3") ? "layer" : "normal";
    v.calc_t = calcT;
    v.current_t = t;
    v.current_x = 0.008;
    v.v = volume;
    net.addNode(v);
}

EdgeProperties edge(const std::string& id, const std::string& type, const std::string& s, const std::string& t) {
    EdgeProperties e{};
    e.key = e.unique_id = id;
    e.type = type;
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    return e;
}

void addConductance(ThermalNetwork& net, const std::string& id, const std::string& s, const std::string& t,
                    double k, const std::string& subtype = "conduction") {
    auto e = edge(id, "conductance", s, t);
    e.conductance = k;
    e.subtype = subtype;
    net.addEdge(e);
}

void build(ThermalNetwork& net) {
    addNode(net, "R1", true, 20.0, 30.0);
    addNode(net, "R2", true, 18.0, 25.0);
    addNode(net, "W1", true, 15.0);
    addNode(net, "W2", true, 12.0);
    addNode(net, "W3", true, 10.0);
    addNode(net, "W1_c", false, 14.0);
    addNode(net, "R1_c", false, 19.0);
    addNode(net, "OUT", false, 3.0);
    VertexProperties ac{};
    ac.key = "AC";
    ac.type = "aircon";
    ac.calc_t = true;
    ac.set_node = "R1";
    ac.in_node = "R1";
    ac.on = true;
    ac.current_pre_temp = 22.0;
    ac.current_t = 25.0;
    ac.current_x = 0.008;
    net.addNode(ac);

    addConductance(net, "R1-W1", "R1", "W1", 12.0, "convection");
    addConductance(net, "W1-W2", "W1", "W2", 7.0);
    addConductance(net, "W2-OUT", "W2", "OUT", 3.3);
    addConductance(net, "W2-W3", "W2", "W3", 1.7);
    addConductance(net, "R2-W3", "R2", "W3", 9.0, "convection");
    addConductance(net, "W1_c-W1", "W1_c", "W1", 40.0, "capacity");
    addConductance(net, "R1_c-R1", "R1_c", "R1", 10.0, "capacity");
    auto gain = edge("solar", "heat_generation", "OUT", "W2");
    gain.current_heat_generation = 0.0;
    net.addEdge(gain);
    // Interleave a second boundary term with a scheduled gain. Cached
    // builds must follow the full assembly order even for parallel edges.
    addConductance(net, "W2-OUT-b", "W2", "OUT", 1.1);
    addConductance(net, "W3-W1", "W3", "W1", 1.2);
    for (const auto& [id, s, t, q] : std::vector<std::tuple<std::string, std::string, std::string, double>>{
             {"a1", "OUT", "R1", 0.01}, {"a2", "R1", "R2", 0.02}, {"a3", "R2", "OUT", 0.01},
             {"a4", "R1", "AC", 0.1}, {"a5", "AC", "R1", 0.1}}) {
        auto e = edge(id, "advection", s, t);
        e.flow_rate = q;
        net.addEdge(e);
    }
}

EdgeProperties& edgeById(ThermalNetwork& net, const std::string& id) {
    auto& g = net.getGraph();
    for (auto e : g.edges())
        if (g[e].unique_id == id) return g[e];
    throw std::runtime_error("edge not found: " + id);
}

void checkTopology() {
    ThermalNetwork net;
    build(net);
    const auto& keys = net.getKeyToVertex();
    const auto room = keys.at("R1"), other = keys.at("R2"), ac = keys.at("AC");
    auto& graph = net.getGraph();
    graph[room].calc_x = graph[other].calc_x = true;
    DirectTSolverContext ctx;
    ThermalSolverLinearDirect::detail::ensureThermalTopology(net, ctx);
    const auto& topo = ctx.topology;
    expectTrue(topo.airCapacityEdges.size() == 1 && topo.airCapacityEdges.front().first == room,
               "R1 has a separate capacity edge");
    expectTrue(topo.vapourOnlyVertices.size() == 1 && topo.vapourOnlyVertices.front() == other,
               "only R2 needs lumped vapour storage");
    const auto& cols = topo.rowColsPattern.at(topo.vertexToParameterIndex.at(ac));
    std::vector<int> expected;
    for (auto v : {room, other, keys.at("W1"), ac}) expected.push_back(topo.vertexToParameterIndex.at(v));
    std::sort(expected.begin(), expected.end());
    expectTrue(cols == expected, "outlet pattern includes room neighbors exactly once");
    expectTrue(topo.advectionEdges.size() == 5 && topo.enableSigEdges.size() == 10,
               "parallel conductances and heat gain all contribute to the enable signature");
}

void run(bool moist, bool condensed = false) {
    const std::string mode = moist ? "moist: " : "dry: ";
    ThermalNetwork net;
    build(net);
    net.setDeferHeatBreakdown(true);
    SimulationConstants constants{};
    constants.timestep = 3600;
    constants.temperatureCalc = true;
    constants.moistEnthalpyEnabled = moist;
    constants.thermalTolerance = 1e-6;
    auto& g = net.getGraph();
    auto node = [&](const std::string& key) -> VertexProperties& { return g[net.getKeyToVertex().at(key)]; };

    DirectTSolverContext reused;
    std::ostringstream log;
    const std::vector<std::pair<std::string, std::function<void()>>> steps = {
        {"first", [] {}},
        {"gain zero", [&] {
            node("OUT").current_t = 3.27;
            node("AC").current_pre_temp = 23.1;
            edgeById(net, "solar").current_heat_generation = 0.; }},
        {"gain restored", [&] {
            node("OUT").current_t = 10.4;
            edgeById(net, "solar").current_heat_generation = 93.7; }},
        {"flow", [&] { edgeById(net, "a1").flow_rate = 0.013; edgeById(net, "a3").flow_rate = 0.013; }},
        {"reverse flow", [&] { edgeById(net, "a2").flow_rate = -0.004; }},
        {"known temperatures and gains", [&] {
            node("OUT").current_t = -1.5;
            node("W1_c").current_t = 16.2;
            node("W2").heat_source = 12.0;
            edgeById(net, "solar").current_heat_generation = 80.0;
            edgeById(net, "a1").flow_rate = 0.02; }},
        {"conduction edge disabled", [&] { edgeById(net, "W2-W3").current_enabled = false; }},
        {"flow after disabling", [&] { edgeById(net, "a1").flow_rate = 0.017; }},
        {"advection edge disabled", [&] { edgeById(net, "a2").current_enabled = false; }},
        {"conduction edge enabled again", [&] { edgeById(net, "W2-W3").current_enabled = true; }},
        {"aircon off", [&] { node("AC").on = false;
            reused.invalidateFor(ThermalChange::AirconValues); }},
        {"off gain", [&] {
            node("R1").heat_source = 55.;
            node("R1_c").current_t = 19.65; }},
        {"advection edge enabled, humidity", [&] {
            edgeById(net, "a2").current_enabled = true;
            node("R1").current_x = 0.011; }},
        {"aircon on", [&] { node("AC").on = true;
            reused.invalidateFor(ThermalChange::AirconValues); }},
        {"conductance changed with notice", [&] {
            edgeById(net, "W1-W2").conductance = 4.0;
            reused.invalidateFor(ThermalChange::Values); }},
    };
    for (const auto& [label, change] : steps) {
        const auto oldSchur = reused.schur;
        const auto oldRhs = reused.stats.rhsOnlyBuild;
        change();
        constants.useCondensedThermal = condensed;
        std::vector<double> before;
        for (auto v : g.vertices()) before.push_back(g[v].current_t);
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log, reused);
        expectTrue((net.getLastThermalMethod() == "Schur") == condensed, mode + label + ": method");
        if (!condensed && (label == "gain zero" || label == "gain restored" || label == "off gain"))
            expectTrue(reused.stats.rhsOnlyBuild == oldRhs + 1, mode + label + ": reused factorization");
        if (condensed && (label == "aircon off" || label == "aircon on"))
            expectTrue(oldSchur && reused.schur == oldSchur, mode + label + ": wall factors retained");
        if (condensed && label == "conductance changed with notice")
            expectTrue(oldSchur && reused.schur != oldSchur, mode + label + ": wall factors rebuilt");
        constants.useCondensedThermal = false;
        std::vector<double> t;
        for (auto v : g.vertices()) t.push_back(g[v].current_t);
        const double required = node("AC").required_heat_w;
        const double maxBalance = net.getLastThermalMaxBalance();

        for (std::size_t i = 0; i < before.size(); ++i) g[i].current_t = before[i];
        DirectTSolverContext fresh;
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log, fresh);
        expectTrue(reused.system.A == fresh.system.A, mode + label + ": matrix is identical");
        expectTrue(reused.system.b == fresh.system.b, mode + label + ": right-hand side is identical");
        for (std::size_t i = 0; i < t.size(); ++i)
            expectTrue(std::abs(t[i] - g[i].current_t) < 1e-10, mode + label + ": temperature of " + g[i].key);
        expectTrue(std::isnan(required) == std::isnan(node("AC").required_heat_w) &&
                       (std::isnan(required) || std::abs(required - node("AC").required_heat_w) < 1e-7),
                   mode + label + ": required heat");
        expectTrue(maxBalance < 1e-7 && net.getLastThermalMaxBalance() < 1e-7, mode + label + ": heat balance");
    }
    if (condensed) {
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log, reused);
        expectTrue(net.getLastThermalMethod().find("Schur") == std::string::npos, "back to direct");
        constants.useCondensedThermal = true;
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log, reused);
        expectTrue(net.getLastThermalMethod() == "Schur", "back to condensed");
    }
    // 壁体の行（W1〜W3）だけが一定として控えられる。
    std::size_t count = 0;
    for (auto flag : reused.system.constantRows.isConstant) count += flag;
    expectTrue(count == 3, mode + "only the wall rows are constant (count=" + std::to_string(count) + ")");
}

} // namespace

void checkRacOutlet(bool heating, bool condensed) {
    ThermalNetwork net;
    const double initial = heating ? 15. : 32.;
    const double target = heating ? 20. : 27.;
    const double bound = heating ? 60. : 5.;
    addNode(net, "room", true, initial);
    addNode(net, "mass", false, initial);
    const double k = 811377. / 60.;
    addConductance(net, "storage", "room", "mass", k);
    VertexProperties ac{};
    ac.key = "AC";
    ac.type = "aircon";
    ac.model = "RAC";
    ac.calc_t = ac.on = true;
    ac.set_node = ac.in_node = "room";
    ac.current_mode = heating ? AirconRequestedMode::Heating : AirconRequestedMode::Cooling;
    ac.current_pre_temp = ac.current_requested_pre_temp = target;
    net.addNode(ac);
    for (auto e : {edge("in", "advection", "room", "AC"), edge("out", "advection", "AC", "room")}) {
        e.flow_rate = 0.1;
        net.addEdge(e);
    }
    SimulationConstants c{};
    c.timestep = 60;
    c.temperatureCalc = true;
    c.thermalTolerance = 1e-6;
    c.useCondensedThermal = condensed;
    std::ostringstream log;
    auto solve = [&] {
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, c, log, net.directTContext());
    };
    auto& unit = net.getNode("AC");
    auto& room = net.getNode("room");
    for (int pass = 0; pass < 2; ++pass) {
        solve();
        expectTrue(net.getLastThermalConverged(), "bounded solve converged");
        expectTrue(std::abs(unit.current_t-bound) < 1e-7, "outlet bound");
        expectTrue(unit.current_requested_pre_temp == target &&
                   unit.aircon_control_state == AirconControlState::CapacityLimited, "preserve request");
        expectTrue((room.current_t-initial)*(target-room.current_t) > 0, "partial recovery");
        expectTrue(std::abs(k*(room.current_t-initial)-unit.required_heat_w) < 1e-5, "room balance");
    }
    net.getNode("mass").current_t = target + (heating ? -0.01 : 0.01);
    unit.current_pre_temp = target;
    unit.aircon_control_state = AirconControlState::SetpointControlled;
    solve();
    expectTrue(std::abs(room.current_t-target) < 1e-7 && unit.current_t > 5. && unit.current_t < 60.,
               "release when request becomes feasible");
}

int main() {
    for (bool condensed : {false, true}) {
        checkRacOutlet(true, condensed);
        checkRacOutlet(false, condensed);
    }
    {
        ThermalNetwork net;
        addNode(net, "room", true, 17.);
        addNode(net, "outside", false, 5.);
        addConductance(net, "loss", "room", "outside", 10.);
        SimulationConstants c{};
        c.timestep = 3600;
        c.temperatureCalc = true;
        c.thermalTolerance = 1e-6;
        c.useCondensedThermal = true;
        DirectTSolverContext ctx;
        std::ostringstream log;
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, c, log, ctx);
        expectTrue(net.getLastThermalMethod().find("Schur-fallback/") == 0, "no wall fallback");
        expectTrue(std::abs(net.getGraph()[net.getKeyToVertex().at("room")].current_t - 5.) < 1e-10,
                   "fallback temperature");
    }
    {
        ThermalNetwork net;
        build(net);
        SimulationConstants c{};
        c.timestep = 3600;
        c.temperatureCalc = true;
        c.thermalTolerance = 1e-6;
        c.useCondensedThermal = true;
        std::ostringstream log;
        auto solve = [&] {
            ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, c, log, net.directTContext());
            return net.getNode("AC").current_t - net.getNode("R1").current_t;
        };
        const double base = solve();
        const auto rhs = net.directTContext().system.b;
        auto response = ThermalSolverLinearDirect::heatingLiftResponse(net, "AC", c);
        expectTrue(response && *response > 0, "positive heating response");
        expectTrue(rhs == net.directTContext().system.b, "response leaves live RHS intact");
        net.getNode("AC").current_pre_temp -= 0.5;
        const double adjusted = solve();
        expectTrue(response && std::abs(adjusted - base + 0.5 * *response) < 1e-8,
                   "response agrees with independent constrained solve");
        c.useCondensedThermal = false;
        solve();
        expectTrue(!ThermalSolverLinearDirect::heatingLiftResponse(net, "AC", c),
                   "direct solver uses unchanged capacity search");
    }
    {
        using namespace aircon::capacity;
        expectTrue(heatingResponseEnabled(1), "single running unit may use heating response");
        expectTrue(!heatingResponseEnabled(0) && !heatingResponseEnabled(2) && !heatingResponseEnabled(3),
                   "heating response requires exactly one running unit");
        VertexProperties ac{};
        ac.current_pre_temp = 20.;
        ac.set_node = ac.in_node = "R1";
        CapacityBracketMap brackets;
        bool changed = false;
        std::ostringstream log;
        changed = CapacityAdjustment{
            "AC", ac, OperationMode::Heating, 20., 0.28, 2400., 3025., brackets, log}.exceeded(18.5);
        expectTrue(changed && ac.current_pre_temp == 18.5, "keep interior matrix trial");
        changed = false;
        changed = CapacityAdjustment{
            "AC", ac, OperationMode::Heating, 18.5, 0.28, 2400., 2388., brackets, log}.spare();
        expectTrue(changed && std::abs(ac.current_pre_temp - (18.5 + 1.5 * 12. / 637.)) < 1e-10 &&
                   !brackets.at("AC").responsePending, "one guarded local secant");
    }
    checkTopology();
    run(false);
    run(true);
    run(false, true);
    run(true, true);
    if (g_failures == 0) {
        std::cout << "[OK] test_thermal_constant_rows\n";
        return 0;
    }
    return 1;
}
