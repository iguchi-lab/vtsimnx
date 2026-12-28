#include "core/ventilation/pressure_native_constraints.h"
// simulation.ventilation_balance="mass"（#155 第3段）の圧力収支・受理と移流の質量流量。
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/humidity/humidity_solver.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "core/ventilation/pressure_solver.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "parser/sim_constants_parser.h"
#include "vtsimnx_solver_timing.h"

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
        std::ostringstream oss;
        oss << msg << " (actual=" << actual << ", expected=" << expected << ", diff=" << diff
            << ", tol=" << tol << ")";
        fail(oss.str());
    }
}

constexpr double kRho0 = archenv::DENSITY_DRY_AIR;

VertexProperties makeNode(const std::string& key, bool calcP, double t) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_p = calcP;
    v.current_p = 0.0;
    v.current_t = t;
    return v;
}

EdgeProperties makeEdge(const std::string& id, const std::string& type, const std::string& s,
                        const std::string& t, double h) {
    EdgeProperties e{};
    e.key = id;
    e.unique_id = id;
    e.type = type;
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.h_from = h;
    e.h_to = h;
    return e;
}

EdgeProperties makeOpening(const std::string& id, const std::string& s, const std::string& t, double h) {
    auto e = makeEdge(id, "simple_opening", s, t, h);
    e.alpha = 0.65;
    e.area = 0.05;
    return e;
}

EdgeProperties makeGap(const std::string& id, const std::string& s, const std::string& t, double h,
                       double a = 1e-3) {
    auto e = makeEdge(id, "gap", s, t, h);
    e.a = a;
    e.n = 1.5;
    return e;
}

EdgeProperties makeFixed(const std::string& id, const std::string& s, const std::string& t, double vol) {
    auto e = makeEdge(id, "fixed_flow", s, t, 0.0);
    e.vol = {vol};
    e.current_vol = vol;
    return e;
}

SimulationConstants massConstants(bool rho0Opening = false) {
    SimulationConstants c{};
    c.logVerbosity = 0;
    c.pressureCalc = true;
    c.ventilationTolerance = 1e-12;
    c.ventilationMassBalance = true;
    c.ventilationOpeningDensityRho0 = rho0Opening;
    return c;
}

// 第1段の単室・外気窓2枚（下端0.5 m・上端5.5 m）。外部の p=0。
struct TwoWindowRoom {
    double tOut;
    double tIn;

    double rhoOut() const { return calculateDensity(tOut); }
    double rhoIn() const { return calculateDensity(tIn); }

    // 第1段 measure_vent_mass_balance.py の流量式。mass=false は体積収支（現行）。
    // 戻り値は室への流入を正とした Σ w·Q（w は mass なら風上 ρ、体積なら 1）。
    double residual(double p, bool mass, bool upwindCoefficient) const {
        const double g = archenv::GRAVITY;
        const double alphaArea = 0.65 * 0.05;
        auto branch = [&](double rhoS, double rhoT, double pS, double pT, double h) {
            const double dp = (pS - rhoS * g * h) - (pT - rhoT * g * h);
            const double rhoUp = dp >= 0.0 ? rhoS : rhoT;
            const double k = alphaArea * std::sqrt(2.0 / (upwindCoefficient ? rhoUp : kRho0));
            const double q = (dp >= 0.0 ? 1.0 : -1.0) * k * std::sqrt(std::abs(dp));
            return (mass ? rhoUp : 1.0) * q;
        };
        const double low = branch(rhoOut(), rhoIn(), 0.0, p, 0.5);   // 外部 -> 室
        const double high = branch(rhoIn(), rhoOut(), p, 0.0, 5.5);  // 室 -> 外部
        return low - high;
    }

    double solveReference(bool mass, bool upwindCoefficient) const {
        double lo = -20.0, hi = 20.0;  // residual は p に対して単調減少
        for (int i = 0; i < 200; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (residual(mid, mass, upwindCoefficient) > 0.0) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    PressureSolveResult solve(const SimulationConstants& c, VentilationNetwork& net) const {
        std::ostringstream logs;
        std::vector<VertexProperties> nodes{makeNode("OUT", false, tOut), makeNode("ROOM", true, tIn)};
        std::vector<EdgeProperties> edges{makeOpening("low", "OUT", "ROOM", 0.5),
                                          makeOpening("high", "ROOM", "OUT", 5.5)};
        net.buildFromData(nodes, edges, c, logs);
        return net.solvePressureDetailed(c, logs);
    }
};

void testExteriorOpeningsMatchStage1(double tOut, double tIn) {
    const TwoWindowRoom room{tOut, tIn};
    const std::string label = "dT=" + std::to_string(tIn - tOut) + ": ";
    const double pVolume = room.solveReference(false, false);
    const double pM1 = room.solveReference(true, false);
    const double pM2 = room.solveReference(true, true);
    expectTrue(std::abs(pM1 - pVolume) > 1e-3 && std::abs(pM2 - pM1) > 1e-3,
               label + "references are distinguishable");

    struct Case {
        const char* name;
        SimulationConstants constants;
        double expected;
    };
    auto volume = massConstants();
    volume.ventilationMassBalance = false;
    const Case cases[] = {
        {"volume", volume, pVolume},
        {"mass+rho0 (M1)", massConstants(true), pM1},
        {"mass+upwind (M2)", massConstants(false), pM2},
    };
    for (const auto& item : cases) {
        VentilationNetwork net;
        const auto result = room.solve(item.constants, net);
        const std::string name = label + item.name + ": ";
        expectTrue(result.accepted, name + "accepted");
        expectNear(result.pressures.at("ROOM"), item.expected, 1e-9, name + "pressure matches reference");
        // 受理に使う収支は r̃ = Σṁ/ρ0（体積収支では Σ Q）。
        const bool mass = item.constants.ventilationMassBalance;
        const bool upwind = mass && !item.constants.ventilationOpeningDensityRho0;
        const double expectedBalance =
            room.residual(result.pressures.at("ROOM"), mass, upwind) / (mass ? kRho0 : 1.0);
        expectNear(result.balances.at("ROOM"), expectedBalance, 1e-14, name + "balance is the solver residual");
        expectTrue(std::abs(result.balances.at("ROOM")) <= item.constants.ventilationTolerance,
                   name + "balance within tolerance");
        // vent_flow_rate は体積流量のまま。質量収支では流入と流出の体積が一致しない。
        const double qLow = result.branchFlows.at("low");
        const double qHigh = result.branchFlows.at("high");
        if (mass) {
            const double mLow = (qLow >= 0.0 ? room.rhoOut() : room.rhoIn()) * qLow;
            const double mHigh = (qHigh >= 0.0 ? room.rhoIn() : room.rhoOut()) * qHigh;
            expectNear(mHigh, mLow, kRho0 * 1e-12, name + "upwind mass flows balance");
            expectTrue(std::abs(qHigh - qLow) > 1e-4, name + "volume flows differ by thermal expansion");
        } else {
            expectNear(qHigh, qLow, 1e-12, name + "volume closes");
        }
    }
}

// 指定風量は ρ0·vol。外気->室->外気の固定風量だけなら、温度差があっても質量が閉じ、
// 発湿のない室の絶対湿度は外気と同じになる（第2段 B の見かけの加湿が出ない）。
void testFixedFlowKeepsOutdoorHumidity(bool withGaps) {
    const std::string label = withGaps ? "fixed+gap: " : "fixed only: ";
    std::ostringstream logs;
    TimingList timings;
    auto constants = massConstants();
    constants.humidityCalc = true;
    constants.timestep = 3600;
    constants.ventilationTolerance = 1e-10;
    auto out = makeNode("OUT", false, 0.0);
    auto room = makeNode("ROOM", true, 20.0);
    out.current_x = 0.003;
    room.current_x = 0.003;
    room.calc_x = true;
    room.v = 50.0;
    std::vector<VertexProperties> nodes{out, room};
    std::vector<EdgeProperties> edges{
        makeFixed("supply", "OUT", "ROOM", 0.05),
        makeFixed("exhaust", "ROOM", "OUT", 0.05),
    };
    if (withGaps) {
        edges.push_back(makeGap("low", "OUT", "ROOM", 0.5));
        edges.push_back(makeGap("high", "ROOM", "OUT", 5.5));
    }
    VentilationNetwork vent;
    ThermalNetwork thermal;
    HumidityNetwork humidity;
    vent.buildFromData(nodes, edges, constants, logs);
    thermal.buildFromData(nodes, {}, edges, constants, logs);
    vent.updatePropertiesForTimestep(nodes, edges, 0);
    const auto result = vent.solvePressureDetailed(constants, logs);
    expectTrue(result.accepted, label + "accepted");
    vent.applySolveResults(result);
    thermal.syncFlowRatesFromVentilationNetwork(vent);

    std::map<std::string, double> ratio;
    for (auto e : vent.getGraph().edges()) {
        ratio[vent.getGraph()[e].unique_id] = vent.getGraph()[e].advection_density_ratio;
    }
    expectNear(ratio.at("supply"), 1.0, 0.0, label + "fixed supply counts rho0*vol");
    expectNear(ratio.at("exhaust"), 1.0, 0.0, label + "fixed exhaust counts rho0*vol");
    if (withGaps) {
        expectNear(ratio.at("low"), calculateDensity(0.0) / kRho0, 1e-15, label + "gap inflow uses outdoor density");
        expectNear(ratio.at("high"), calculateDensity(20.0) / kRho0, 1e-15, label + "gap outflow uses room density");
    }

    HumidityNetworkTerms terms;
    humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(), vent, terms);
    const auto roomV = thermal.getKeyToVertex().at("ROOM");
    double inflow = 0.0;
    for (const auto& item : terms.inflow.at(roomV)) inflow += item.second;
    expectNear(inflow, terms.outSum.at(roomV), kRho0 * constants.ventilationTolerance * 1.0001,
               label + "humidity terms: room mass closes within acceptance");

    const auto view = static_cast<const ThermalNetwork&>(thermal).nodeStateView();
    for (int step = 0; step < 24; ++step) {
        (void)core::humidity::updateHumidityIfEnabled(constants, vent, thermal.getGraph(), view, humidity, timings, "test");
    }
    const double x = thermal.getGraph()[roomV].current_x;
    expectNear(x, 0.003, 0.003 * 1e-6, label + "no apparent humidification without moisture generation");
}

// 圧力と移流が同じ ṁ を使うので、移流側の節点質量収支は受理許容の範囲で閉じる。
void testAdvectionMassClosesWithinAcceptance() {
    std::ostringstream logs;
    auto constants = massConstants();
    constants.temperatureCalc = true;
    constants.ventilationTolerance = 1e-10;
    std::vector<VertexProperties> nodes{makeNode("OUT", false, -5.0), makeNode("A", true, 20.0),
                                        makeNode("B", true, 26.0)};
    std::vector<EdgeProperties> edges{
        makeGap("a_low", "OUT", "A", 0.3),          makeGap("a_high", "A", "OUT", 5.0, 5e-4),
        makeGap("b_low", "OUT", "B", 0.3, 2e-3),    makeGap("b_high", "B", "OUT", 5.5, 8e-4),
        makeOpening("door", "A", "B", 1.0),         makeFixed("supply", "OUT", "A", 0.02),
        makeFixed("exhaust", "B", "OUT", 0.03),
    };
    VentilationNetwork vent;
    ThermalNetwork thermal;
    vent.buildFromData(nodes, edges, constants, logs);
    thermal.buildFromData(nodes, {}, edges, constants, logs);
    vent.updatePropertiesForTimestep(nodes, edges, 0);
    const auto result = vent.solvePressureDetailed(constants, logs);
    expectTrue(result.accepted, "multi-room: accepted");
    vent.applySolveResults(result);
    thermal.syncFlowRatesFromVentilationNetwork(vent);

    const auto& tGraph = thermal.getGraph();
    std::map<std::string, double> massBalance;
    std::map<std::string, double> volumeBalance;
    for (auto e : tGraph.edges()) {
        const auto& ep = tGraph[e];
        if (ep.getTypeCode() != EdgeProperties::TypeCode::Advection) continue;
        const double m = kRho0 * ep.flow_rate * ep.advection_density_ratio;
        massBalance[tGraph[tGraph.source(e)].key] -= m;
        massBalance[tGraph[tGraph.target(e)].key] += m;
        volumeBalance[tGraph[tGraph.source(e)].key] -= ep.flow_rate;
        volumeBalance[tGraph[tGraph.target(e)].key] += ep.flow_rate;
    }
    for (const char* key : {"A", "B"}) {
        expectTrue(std::abs(massBalance[key]) <= kRho0 * constants.ventilationTolerance * 1.0001,
                   std::string(key) + ": advection mass balance within rho0*tolerance");
        expectNear(massBalance[key] / kRho0, result.balances.at(key), 1e-15,
                   std::string(key) + ": advection uses the accepted mass flows");
        expectTrue(std::abs(volumeBalance[key]) > 1e-5,
                   std::string(key) + ": volume does not close (thermal expansion)");
    }
    const auto massValues = vent.collectMassFlowRateValues();
    const auto volumeValues = vent.collectFlowRateValues();
    expectTrue(massValues.size() == volumeValues.size(), "mass flow output has flow_rate keys");

    // 体積収支では比は常に 1 で、移流は ρ0·Q。
    auto volume = constants;
    volume.ventilationMassBalance = false;
    VentilationNetwork ventVolume;
    ventVolume.buildFromData(nodes, edges, volume, logs);
    ventVolume.updatePropertiesForTimestep(nodes, edges, 0);
    const auto resultVolume = ventVolume.solvePressureDetailed(volume, logs);
    expectTrue(resultVolume.accepted, "multi-room volume: accepted");
    ventVolume.applySolveResults(resultVolume);
    for (auto e : ventVolume.getGraph().edges()) {
        expectTrue(ventVolume.getGraph()[e].advection_density_ratio == 1.0, "volume keeps ratio 1");
    }
    expectTrue(std::abs(resultVolume.pressures.at("A") - result.pressures.at("A")) > 1e-4,
               "mass and volume solutions differ");
}

// 解析ヤコビアン（∂Q/∂p に ṁ/(ρ0·Q) を掛けたもの）が r̃ の差分と一致する。
void testMassResidualJacobian() {
    Graph g;
    std::unordered_map<std::string, Vertex> keyToVertex;
    auto addNode = [&](const VertexProperties& node) {
        const auto v = g.addVertex(node);
        keyToVertex[node.key] = v;
        return v;
    };
    const auto out = addNode(makeNode("OUT", false, 0.0));
    const auto a = addNode(makeNode("A", true, 20.0));
    const auto b = addNode(makeNode("B", true, 30.0));
    auto addEdge = [&](Vertex s, Vertex t, EdgeProperties ep) { g.addEdge(s, t, ep); };
    addEdge(out, a, makeGap("gap_in", "OUT", "A", 0.5));
    addEdge(a, b, makeOpening("door", "A", "B", 1.0));
    addEdge(b, a, makeGap("gap_back", "B", "A", 2.5, 3e-3));
    auto duct = makeEdge("duct", "pressure_loss", "B", "OUT", 4.0);
    duct.area = 0.01;
    duct.k_total = 2.0;
    addEdge(b, out, duct);
    auto fan = makeEdge("fan", "fan", "OUT", "B", 1.0);
    fan.p_max = 50.0;
    fan.p1 = 20.0;
    fan.q1 = 0.02;
    fan.q_max = 0.04;
    addEdge(out, b, fan);
    addEdge(out, b, makeFixed("supply", "OUT", "B", 0.01));

    std::vector<int> vToParam(g.vertexCount(), -1);
    vToParam[a] = 0;
    vToParam[b] = 1;
    std::vector<std::vector<Edge>> incident(g.vertexCount());
    for (auto e : g.edges()) {
        incident[g.source(e)].push_back(e);
        incident[g.target(e)].push_back(e);
    }
    std::ostringstream log;
    for (bool rho0Opening : {false, true}) {
        ventilation::flow_curve::applySimulationTuning(massConstants(rho0Opening));
        for (const char* node : {"A", "B"}) {
            ventilation::native_pressure::FlowBalanceCore cost(
                {keyToVertex.at(node)}, true, g, vToParam, incident, nullptr, 2);
            auto evaluate = [&](const std::vector<double>& p, double* jac) {
                const double* params[] = {&p[0], &p[1]};
                double r = 0.0;
                double* jacobians[] = {jac, jac ? jac + 1 : nullptr};
                expectTrue(cost.evaluate(params, &r, jac ? jacobians : nullptr), "evaluate");
                return r;
            };
            // 正逆どちらの流れも含む点（差圧 0 付近は避ける）
            for (const auto& p0 : {std::vector<double>{-3.0, -1.0}, std::vector<double>{2.0, -4.0},
                                   std::vector<double>{-1.0, 3.0}}) {
                double jac[2] = {0.0, 0.0};
                (void)evaluate(p0, jac);
                for (int i = 0; i < 2; ++i) {
                    const double h = 1e-6;
                    auto plus = p0, minus = p0;
                    plus[i] += h;
                    minus[i] -= h;
                    const double numeric = (evaluate(plus, nullptr) - evaluate(minus, nullptr)) / (2.0 * h);
                    expectNear(jac[i], numeric, 1e-6 * std::max(1.0, std::abs(numeric)),
                               std::string("mass jacobian node=") + node + " i=" + std::to_string(i) +
                                   (rho0Opening ? " rho0" : " upwind"));
                }
            }
        }
    }
    ventilation::flow_curve::resetRuntimeTuningToDefaults();
}

nlohmann::json simulationJson() {
    return nlohmann::json::parse(R"({
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00", "end": "2025-01-01T01:00:00", "timestep": 3600, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": true, "t": false, "x": false, "c": false},
            "log": {"verbosity": 0}
        }
    })");
}

void testParserKeys() {
    std::ostringstream logs;
    {
        const auto c = parseSimulationConstants(simulationJson(), logs);
        expectTrue(c.ventilationMassBalance && !c.ventilationOpeningDensityRho0, "default is mass");
    }
    auto withKeys = [](std::function<void(nlohmann::json&)> edit) {
        auto j = simulationJson();
        edit(j["simulation"]);
        return j;
    };
    {
        const auto c = parseSimulationConstants(
            withKeys([](auto& s) { s["ventilation_balance"] = "volume"; }), logs);
        expectTrue(!c.ventilationMassBalance, "explicit volume");
    }
    {
        const auto c = parseSimulationConstants(withKeys([](auto& s) {
            s["ventilation_balance"] = "mass";
            s["ventilation_opening_density"] = "rho0";
        }), logs);
        expectTrue(c.ventilationMassBalance && c.ventilationOpeningDensityRho0, "mass + rho0");
    }
    {
        const auto c = parseSimulationConstants(
            withKeys([](auto& s) { s["ventilation_balance"] = "mass"; }), logs);
        expectTrue(c.ventilationMassBalance && !c.ventilationOpeningDensityRho0, "mass defaults to upwind");
    }
    {
        // キー省略＝mass なので opening_density 単独も有効
        const auto c = parseSimulationConstants(
            withKeys([](auto& s) { s["ventilation_opening_density"] = "rho0"; }), logs);
        expectTrue(c.ventilationMassBalance && c.ventilationOpeningDensityRho0,
                   "opening density alone implies mass");
    }
    {
        const auto defaults = parseSimulationConstants(simulationJson(), logs);
        const auto c = parseSimulationConstants(withKeys([](auto& s) {
            for (auto key : {"ventilation_balance", "ventilation_opening_density",
                             "ventilation_density", "concentration_basis"}) s[key] = nullptr;
        }), logs);
        expectTrue(c.ventilationMassBalance == defaults.ventilationMassBalance &&
                   c.ventilationOpeningDensityRho0 == defaults.ventilationOpeningDensityRho0 &&
                   c.ventilationMoistDensity == defaults.ventilationMoistDensity &&
                   c.concentrationMixingRatio == defaults.concentrationMixingRatio, "null retains defaults");
    }
    {
        const auto c = parseSimulationConstants(withKeys([](auto& s) {
            s["concentration_basis"] = "mixing_ratio";
            s["ventilation_density"] = "dry";
        }), logs);
        expectTrue(c.concentrationMixingRatio && !c.ventilationMoistDensity, "independent transport options");
    }
    const std::vector<std::pair<std::string, std::function<void(nlohmann::json&)>>> invalid{
        {"empty concentration basis", [](auto& s) { s["concentration_basis"] = ""; }},
        {"non-string density", [](auto& s) { s["ventilation_density"] = 0; }},
        {"moist with rho0", [](auto& s) {
            s["ventilation_opening_density"] = "rho0";
            s["ventilation_density"] = "moist";
        }},
        {"unknown balance", [](auto& s) { s["ventilation_balance"] = "Mass"; }},
        {"non-string balance", [](auto& s) { s["ventilation_balance"] = true; }},
        {"opening density with volume",
         [](auto& s) {
             s["ventilation_balance"] = "volume";
             s["ventilation_opening_density"] = "rho0";
         }},
        {"unknown opening density",
         [](auto& s) {
             s["ventilation_balance"] = "mass";
             s["ventilation_opening_density"] = "node";
         }},
    };
    for (const auto& [name, edit] : invalid) {
        bool threw = false;
        try {
            (void)parseSimulationConstants(withKeys(edit), logs);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expectTrue(threw, "parser rejects " + name);
    }
}

} // namespace

int main() {
    testExteriorOpeningsMatchStage1(0.0, 20.0);
    testExteriorOpeningsMatchStage1(-20.0, 20.0);
    testExteriorOpeningsMatchStage1(35.0, 26.0);
    testFixedFlowKeepsOutdoorHumidity(false);
    testFixedFlowKeepsOutdoorHumidity(true);
    testAdvectionMassClosesWithinAcceptance();
    testMassResidualJacobian();
    testParserKeys();
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}
