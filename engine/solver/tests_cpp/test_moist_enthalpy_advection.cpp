#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "aircon/aircon_latent.h"
#include "aircon/aircon_operation_mode.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/humidity_solver.h"
#include "core/thermal/heat_calculation.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/thermal_moist_air.h"
#include "core/thermal/thermal_solver.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "parser/sim_constants_parser.h"
#include "simulation_aircon_iteration.h"
#include "types/common_types.h"
#include "vtsimnx_solver_timing.h"

namespace {

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual)) {
        throw std::runtime_error(msg + " (actual is not finite)");
    }
    const double diff = std::abs(actual - expected);
    if (diff > tol) {
        std::ostringstream oss;
        oss << msg << " actual=" << actual << " expected=" << expected
            << " diff=" << diff << " tol=" << tol;
        throw std::runtime_error(oss.str());
    }
}

VertexProperties makeAir(const std::string& key, bool calcT, double t, double v, double x) {
    VertexProperties n{};
    n.key = key;
    n.type = "normal";
    n.calc_t = calcT;
    n.calc_x = true;
    n.current_t = t;
    n.current_x = x;
    n.v = v;
    n.heat_source = 0.0;
    return n;
}

VertexProperties makeCapacity(const std::string& key, const std::string& ref, double t) {
    VertexProperties n{};
    n.key = key;
    n.type = "capacity";
    n.calc_t = false;
    n.ref_node = ref;
    n.current_t = t;
    return n;
}

nlohmann::json minimalSimJson(bool humidityCalc) {
    return nlohmann::json{
        {"simulation",
         {{"index", {{"start", "0"}, {"end", "1"}, {"timestep", 1}, {"length", 1}}},
          {"tolerance",
           {{"ventilation", 1e-6}, {"thermal", 1e-6}, {"convergence", 1e-6}}},
          {"calc_flag",
           {{"p", false}, {"t", true}, {"x", humidityCalc}, {"c", false}}}}},
    };
}

void testHelperDiagnostics() {
    for (double t : {-10., 0., 35.}) {
        const double dhdx = (archenv::total_enthalpy_from_x(t,.012) -
                             archenv::total_enthalpy_from_x(t,.008)) / .004;
        expectNear(archenv::vapor_enthalpy(t), dhdx, 1e-7, "vapour enthalpy matches dh/dx");
        expectNear(archenv::vapor_enthalpy(t)-archenv::vapor_latent_heat(t),
                   (archenv::SPECIFIC_HEAT_WATER_VAPOR + archenv::LATENT_HEAT_VAPORIZATION_T_COEFF)*t,
                   1e-8, "drain enthalpy");
    }
    // x=0: h ≈ cp_dry * T
    expectNear(thermal_moist_air::moistAirEnthalpy(20.0, 0.0),
               archenv::SPECIFIC_HEAT_AIR * 20.0, 1e-9, "h(x=0)");
    expectNear(thermal_moist_air::moistAirCp(0.0), archenv::SPECIFIC_HEAT_AIR, 1e-12, "cp(x=0)");

    const double Q = 0.05; // m3/s
    const double Hdot =
        thermal_moist_air::advectionEnthalpyFluxW(20.0, 0.010, 20.0, 0.005, Q);
    const double Qsens = thermal_moist_air::advectionSensibleFluxW(20.0, 20.0, Q);
    expectNear(Qsens, 0.0, 1e-12, "same-T sensible=0");
    expectTrue(std::abs(Hdot) > 1.0, "same-T different-x => H_dot != 0");

    const double HdotX0 =
        thermal_moist_air::advectionEnthalpyFluxW(25.0, 0.0, 20.0, 0.0, Q);
    const double QsensDT = thermal_moist_air::advectionSensibleFluxW(25.0, 20.0, Q);
    expectNear(HdotX0, QsensDT, 1e-9, "x=0 enthalpy flux == sensible");
}

void testParserMoistEnthalpyFlag() {
    std::ostringstream logs;
    {
        auto j = minimalSimJson(true);
        auto enabled = [&]() { return parseSimulationConstants(j, logs).moistEnthalpyEnabled; };
        expectTrue(!enabled(), "enthalpy requires opt-in");
        auto& cp = j["simulation"]["coupling"];
        cp = {{"moisture_enabled", true}};
        expectTrue(!enabled(), "omitted flag with coupling block");
        cp["moist_enthalpy_enabled"] = false;
        expectTrue(!enabled(), "explicit sensible mode");
        cp = {{"moisture_enabled", false}};
        expectTrue(!enabled(), "decoupled humidity");
        for (int mode : {0, 2}) {
            cp = {{"latent_coupling_mode", mode}};
            expectTrue(!enabled(), "preserve separate latent coupling");
        }
        cp = nlohmann::json::object();
        j["simulation"]["calc_flag"]["t"] = false;
        expectTrue(!enabled(), "humidity only");
        j = minimalSimJson(false);
        expectTrue(!enabled(), "temperature only");
    }
    {
        auto j = minimalSimJson(true);
        j["simulation"]["coupling"] = {
            {"moist_enthalpy_enabled", true},
            {"moisture_enabled", true},
        };
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.moistEnthalpyEnabled, "parser: moist_enthalpy_enabled true");
    }
    {
        auto j = minimalSimJson(false);
        j["simulation"]["coupling"] = {{"moist_enthalpy_enabled", true}};
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("calc_flag.x") != std::string::npos,
                       "parser: moist without x message");
        }
        expectTrue(threw, "parser: moist without x throws");
    }
    {
        auto j = minimalSimJson(true);
        j["simulation"]["calc_flag"]["t"] = false;
        j["simulation"]["coupling"] = {
            {"moist_enthalpy_enabled", true},
            {"moisture_enabled", true},
        };
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("calc_flag.t") != std::string::npos,
                       "parser: moist without t message");
        }
        expectTrue(threw, "parser: moist without t throws");
    }
    {
        auto j = minimalSimJson(true);
        j["simulation"]["coupling"] = {
            {"moist_enthalpy_enabled", true},
            {"moisture_enabled", false},
        };
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("moisture_enabled") != std::string::npos,
                       "parser: moist without coupling message");
        }
        expectTrue(threw, "parser: moist without moisture coupling throws");
    }
    {
        auto j = minimalSimJson(true);
        j["simulation"]["coupling"] = {
            {"moist_enthalpy_enabled", true},
            {"latent_coupling_mode", "from_humidity_change"},
            {"moisture_enabled", true},
        };
        bool threw = false;
        try {
            (void)parseSimulationConstants(j, logs);
        } catch (const std::runtime_error& e) {
            threw = true;
            expectTrue(std::string(e.what()).find("from_humidity_change") != std::string::npos,
                       "parser: moist+from_humidity_change message");
        }
        expectTrue(threw, "parser: moist+from_humidity_change throws");
    }
    {
        auto j = minimalSimJson(true);
        j["simulation"]["coupling"] = {
            {"moist_enthalpy_enabled", true},
            {"latent_coupling_mode", "from_phase_change"},
            {"moisture_enabled", true},
        };
        const auto c = parseSimulationConstants(j, logs);
        expectTrue(c.moistEnthalpyEnabled && c.latentCouplingMode == 2,
                   "parser: explicit paired phase exchange");
    }
}

SimulationConstants makeThermalConstants(bool moist) {
    SimulationConstants c{};
    c.timestep = 60;
    c.thermalTolerance = 1e-9;
    c.thermalBalanceToleranceW = 1e-6;
    c.thermalLinearResidualRelativeTolerance = 1e-10;
    c.logVerbosity = 0;
    c.temperatureCalc = true;
    c.humidityCalc = true;
    c.pressureCalc = false;
    c.moistEnthalpyEnabled = moist;
    return c;
}

// 2室換気 + 空気 capacity。moist ON/OFF 比較用。
struct TwoRoomNet {
    ThermalNetwork net;
    Vertex vA = 0;
    Vertex vB = 0;
    Vertex vAc = 0;
    Vertex vBc = 0;
};

TwoRoomNet buildTwoRoom(double tA,
                        double tB,
                        double xA,
                        double xB,
                        double flowAB,
                        double thermalMass) {
    TwoRoomNet out;
    const double dt = 60.0;
    auto A = makeAir("A", true, tA, 50.0, xA);
    auto B = makeAir("B", true, tB, 50.0, xB);
    auto Ac = makeCapacity("A_c", "A", tA);
    auto Bc = makeCapacity("B_c", "B", tB);
    out.net.addNode(A);
    out.net.addNode(B);
    out.net.addNode(Ac);
    out.net.addNode(Bc);
    const auto& map = out.net.getKeyToVertex();
    out.vA = map.at("A");
    out.vB = map.at("B");
    out.vAc = map.at("A_c");
    out.vBc = map.at("B_c");

    EdgeProperties capA{};
    capA.key = "A_c->A";
    capA.unique_id = "A_c->A";
    capA.type = "conductance";
    capA.subtype = "capacity";
    capA.source = "A_c";
    capA.target = "A";
    capA.conductance = thermalMass / dt;
    out.net.addEdge(capA);

    EdgeProperties capB{};
    capB.key = "B_c->B";
    capB.unique_id = "B_c->B";
    capB.type = "conductance";
    capB.subtype = "capacity";
    capB.source = "B_c";
    capB.target = "B";
    capB.conductance = thermalMass / dt;
    out.net.addEdge(capB);

    EdgeProperties adv{};
    adv.key = "adv";
    adv.unique_id = "adv";
    adv.type = "advection";
    adv.source = "A";
    adv.target = "B";
    adv.flow_rate = flowAB;
    out.net.addEdge(adv);

    // 戻り換気（質量保存の簡易対称）
    EdgeProperties advRet{};
    advRet.key = "adv_ret";
    advRet.unique_id = "adv_ret";
    advRet.type = "advection";
    advRet.source = "B";
    advRet.target = "A";
    advRet.flow_rate = flowAB;
    out.net.addEdge(advRet);

    return out;
}

void syncXnFromCurrent(ThermalNetwork& net) {
    auto& g = net.getGraph();
    std::vector<double> xn(g.vertexCount(), 0.0);
    for (auto v : g.vertices()) {
        xn[static_cast<size_t>(v)] = g[v].current_x;
    }
    net.setMoistEnthalpyHumidityXn(std::move(xn));
}

void testX0MatchesSensible() {
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    const double tA = 25.0, tB = 20.0, x = 0.0, Q = 0.02;
    const double C = archenv::DENSITY_DRY_AIR * 50.0 * archenv::SPECIFIC_HEAT_AIR;

    auto off = buildTwoRoom(tA, tB, x, x, Q, C);
    auto on = buildTwoRoom(tA, tB, x, x, Q, C);
    syncXnFromCurrent(off.net);
    syncXnFromCurrent(on.net);

    std::ostringstream logs;
    auto cOff = makeThermalConstants(false);
    auto cOn = makeThermalConstants(true);
    ThermalSolver sOff(off.net, logs);
    ThermalSolver sOn(on.net, logs);
    sOff.solveTemperatures(cOff);
    sOn.solveTemperatures(cOn);

    expectNear(on.net.getGraph()[on.vA].current_t, off.net.getGraph()[off.vA].current_t, 1e-6,
               "x=0 moist A matches dry");
    expectNear(on.net.getGraph()[on.vB].current_t, off.net.getGraph()[off.vB].current_t, 1e-6,
               "x=0 moist B matches dry");
}

void testSameTDifferentX() {
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    // 外気(固定) → 室: 同温度・高湿度の外気が入っても室温が下がらないこと
    const double T = 20.0;
    const double C = archenv::DENSITY_DRY_AIR * 50.0 * archenv::SPECIFIC_HEAT_AIR;
    const double dt = 60.0;

    ThermalNetwork net;
    auto OUT = makeAir("OUT", false, T, 0.0, 0.015);
    auto ROOM = makeAir("ROOM", true, T, 50.0, 0.005);
    auto Rc = makeCapacity("ROOM_c", "ROOM", T);
    net.addNode(OUT);
    net.addNode(ROOM);
    net.addNode(Rc);
    const auto& map = net.getKeyToVertex();

    EdgeProperties cap{};
    cap.key = "ROOM_c->ROOM";
    cap.unique_id = "ROOM_c->ROOM";
    cap.type = "conductance";
    cap.subtype = "capacity";
    cap.source = "ROOM_c";
    cap.target = "ROOM";
    cap.conductance = C / dt;
    net.addEdge(cap);

    EdgeProperties adv{};
    adv.key = "adv";
    adv.unique_id = "adv";
    adv.type = "advection";
    adv.source = "OUT";
    adv.target = "ROOM";
    adv.flow_rate = 0.05;
    net.addEdge(adv);

    syncXnFromCurrent(net);
    std::ostringstream logs;
    ThermalSolver solver(net, logs);
    solver.solveTemperatures(makeThermalConstants(true));

    const double tRoom = net.getGraph()[map.at("ROOM")].current_t;
    expectTrue(tRoom >= T - 1e-6, "humid outdoor same-T: room must not cool");
    expectTrue(tRoom > T + 0.01, "humid outdoor same-T: room enthalpy gain raises T");

    // OFF だと同Tで移流熱=0のまま
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    ThermalNetwork netOff;
    netOff.addNode(OUT);
    netOff.addNode(ROOM);
    netOff.addNode(Rc);
    netOff.addEdge(cap);
    netOff.addEdge(adv);
    syncXnFromCurrent(netOff);
    ThermalSolver solverOff(netOff, logs);
    solverOff.solveTemperatures(makeThermalConstants(false));
    expectNear(netOff.getGraph()[netOff.getKeyToVertex().at("ROOM")].current_t, T, 1e-6,
               "OFF same-T: no temperature change");
}

void testSameXDifferentTNearSensible() {
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    const double x = 0.008;
    const double C = archenv::DENSITY_DRY_AIR * 50.0 * archenv::SPECIFIC_HEAT_AIR;
    auto off = buildTwoRoom(25.0, 20.0, x, x, 0.03, C);
    auto on = buildTwoRoom(25.0, 20.0, x, x, 0.03, C);
    syncXnFromCurrent(off.net);
    syncXnFromCurrent(on.net);

    std::ostringstream logs;
    ThermalSolver sOff(off.net, logs);
    ThermalSolver sOn(on.net, logs);
    sOff.solveTemperatures(makeThermalConstants(false));
    sOn.solveTemperatures(makeThermalConstants(true));

    // 同湿度なら cp(x) 補正のみで近い（潜熱項は打ち消し）
    expectNear(on.net.getGraph()[on.vA].current_t, off.net.getGraph()[off.vA].current_t, 0.05,
               "same-x different-T A near dry");
    expectNear(on.net.getGraph()[on.vB].current_t, off.net.getGraph()[off.vB].current_t, 0.05,
               "same-x different-T B near dry");
}

void testClosedSystemMixingEnthalpy() {
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    // 閉鎖系対称換気・同T異x: 湿り側はエンタルピーを輸出し温度が下がるが、
    // 乾き側は上がり、2室平均温度はほぼ初期のまま（系エネルギー保存の近似）
    const double T = 22.0;
    const double C = 5.0e5;
    auto net = buildTwoRoom(T, T, 0.015, 0.005, 0.1, C);
    syncXnFromCurrent(net.net);
    std::ostringstream logs;
    ThermalSolver solver(net.net, logs);
    solver.solveTemperatures(makeThermalConstants(true));
    const double tA = net.net.getGraph()[net.vA].current_t;
    const double tB = net.net.getGraph()[net.vB].current_t;
    expectNear(0.5 * (tA + tB), T, 0.15, "closed mix: mean T conserved");
    expectTrue(tA < T && tB > T, "closed mix: wet cools, dry warms");
}

void testFlagOffRegression() {
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    const double C = archenv::DENSITY_DRY_AIR * 50.0 * archenv::SPECIFIC_HEAT_AIR;
    auto a = buildTwoRoom(24.0, 18.0, 0.01, 0.006, 0.04, C);
    auto b = buildTwoRoom(24.0, 18.0, 0.01, 0.006, 0.04, C);
    // moist flag off: humidity must not affect
    std::ostringstream logs;
    ThermalSolver sA(a.net, logs);
    ThermalSolver sB(b.net, logs);
    sA.solveTemperatures(makeThermalConstants(false));
    // change x but keep moist off
    b.net.getGraph()[b.vA].current_x = 0.020;
    b.net.getGraph()[b.vB].current_x = 0.001;
    sB.solveTemperatures(makeThermalConstants(false));
    expectNear(a.net.getGraph()[a.vA].current_t, b.net.getGraph()[b.vA].current_t, 1e-9,
               "OFF: x change does not affect T");
    expectNear(a.net.getGraph()[a.vB].current_t, b.net.getGraph()[b.vB].current_t, 1e-9,
               "OFF: x change does not affect T B");
}

void testFurnitureCapacityDoesNotInflateVaporStorage() {
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    // 家具付き capacity: 潜熱蓄積は ρV 基準。T は k*(ΔT)≈ρV/dt*Lv*Δx で下がる（家具 k が大きいほど ΔT は小さい）。
    // 旧換算 (k/cp を ρV/dt 扱い) だと ΔT≈Lv*Δx/cp となり家具と無関係に大きく下がる。
    const double V = 50.0;
    const double dt = 60.0;
    const double airMass = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * V;
    const double furniture = 5.0e5;
    const double T = 20.0;
    const double xN = 0.005;
    const double xNp1 = 0.015;
    const double k = (airMass + furniture) / dt;
    const double rhoV_dt = archenv::DENSITY_DRY_AIR * V / dt;
    const double dx = xNp1 - xN;

    ThermalNetwork net;
    auto room = makeAir("ROOM", true, T, V, xNp1);
    auto cap = makeCapacity("ROOM_c", "ROOM", T);
    net.addNode(room);
    net.addNode(cap);
    EdgeProperties ep{};
    ep.key = "ROOM_c->ROOM";
    ep.unique_id = "ROOM_c->ROOM";
    ep.type = "conductance";
    ep.subtype = "capacity";
    ep.source = "ROOM_c";
    ep.target = "ROOM";
    ep.conductance = k;
    net.addEdge(ep);

    std::vector<double> xn(net.getGraph().vertexCount(), xN);
    net.setMoistEnthalpyHumidityXn(xn);

    auto c = makeThermalConstants(true);
    c.timestep = static_cast<int>(dt);
    std::ostringstream logs;
    ThermalSolver solver(net, logs);
    solver.solveTemperatures(c);

    const double tRoom = net.getGraph()[net.getKeyToVertex().at("ROOM")].current_t;
    // 1次近似: k(T - Troom) ≈ ρV/dt * Lv * dx （cpv 項は小さい）
    const double dTApprox =
        rhoV_dt * archenv::LATENT_HEAT_VAPORIZATION * dx / k;
    expectNear(T - tRoom, dTApprox, 0.5, "furniture: ΔT follows rho*V latent / k");
    const double dTWrongLegacy =
        archenv::LATENT_HEAT_VAPORIZATION * dx / archenv::SPECIFIC_HEAT_AIR;
    expectTrue(T - tRoom < 0.5 * dTWrongLegacy,
               "must not use conductance/cp as vapor storage mass");

    // 固定同温度で後処理 heat_rate が ρV 基準であることも確認
    Graph& g = net.getGraph();
    g[net.getKeyToVertex().at("ROOM")].current_t = T;
    g[net.getKeyToVertex().at("ROOM_c")].current_t = T;
    thermal_moist_air::MoistAssembleContext moist{};
    moist.enabled = true;
    moist.dt = dt;
    moist.humidityXnByVertex = net.moistEnthalpyHumidityXn();
    std::vector<double> bal(g.vertexCount(), 0.0);
    for (auto e : g.edges()) {
        thermal_edge_physics::accumulatePostprocess(g, e, bal, &moist);
    }
    double qCap = 0.0;
    for (auto e : g.edges()) {
        if (g[e].subtype == "capacity") qCap = g[e].heat_rate;
    }
    const double expectedQ =
        rhoV_dt * ((xN - xNp1) * archenv::SPECIFIC_HEAT_WATER_VAPOR * T +
                   archenv::LATENT_HEAT_VAPORIZATION * (xN - xNp1));
    expectNear(qCap, expectedQ, std::abs(expectedQ) * 1e-6 + 1e-6,
               "same-T postprocess: vapor storage uses rho*V not k/cp");
}

void testMoistureTransferTypePhaseChangeOnly() {
    SimulationConstants constants{};
    constants.timestep = 60;
    constants.humidityCalc = true;
    constants.temperatureCalc = false;
    constants.pressureCalc = false;
    constants.logVerbosity = 0;
    constants.humiditySolverTolerance = 1e-12;
    std::ostringstream logs;

    auto ROOM = makeAir("ROOM", false, 20.0, 100.0, 0.010);
    ROOM.calc_x = true;
    auto MAT = makeAir("MAT", false, 20.0, 0.0, 0.002);
    MAT.calc_x = true;
    MAT.v = 0.0;
    MAT.moisture_capacity = 50.0;

    EdgeProperties phase{};
    phase.key = "MAT->ROOM";
    phase.unique_id = "MAT->ROOM";
    phase.type = "conductance";
    phase.source = "MAT";
    phase.target = "ROOM";
    phase.moisture_conductance = 0.002;
    phase.moisture_transfer_type = "phase_change";

    EdgeProperties diff{};
    diff.key = "MAT2->ROOM";
    diff.unique_id = "MAT2->ROOM";
    diff.type = "conductance";
    diff.source = "MAT";
    diff.target = "ROOM";
    diff.moisture_conductance = 0.010; // 大きいが phase_change ではない
    diff.moisture_transfer_type = "vapor_diffusion";

    VentilationNetwork vent;
    vent.addNode(ROOM);
    vent.addNode(MAT);

    ThermalNetwork thermal;
    thermal.addNode(ROOM);
    thermal.addNode(MAT);
    thermal.addEdge(phase);
    thermal.addEdge(diff);

    HumidityNetwork humidity;
    HumidityNetworkTerms terms;
    humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(), vent, terms);
    const auto& g = thermal.getGraph();
    const auto vRoom = thermal.getKeyToVertex().at("ROOM");
    const size_t iRoom = static_cast<size_t>(vRoom);
    expectTrue(terms.moistureLinks[iRoom].size() == 2, "both links in humidity solve");
    expectTrue(terms.phaseChangeLinks[iRoom].size() == 1, "only phase_change in latent links");

    std::vector<double> xN(g.vertexCount(), 0.0);
    for (auto v : g.vertices()) {
        xN[static_cast<size_t>(v)] = g[v].current_x;
    }
    MoistureBalanceTerms bal;
    core::humidity::evaluateMoistureBalanceTerms(g, terms, xN, 60.0, bal);
    // phase_change のみ: k=0.002。diffusion k=0.010 は materialPhaseChange に入らない
    const double xR = g[vRoom].current_x;
    const double xM = g[thermal.getKeyToVertex().at("MAT")].current_x;
    const double expectedPhase = 0.002 * (xM - xR);
    const double expectedTransport = (0.002 + 0.010) * (xM - xR);
    expectNear(bal.materialPhaseChange[iRoom], expectedPhase, 1e-9,
               "materialPhaseChange uses phase_change link only");
    expectNear(bal.materialTransport[iRoom], expectedTransport, 1e-9,
               "materialTransport includes all moisture links");
    expectNear(bal.residual[iRoom],
               bal.storage[iRoom] - (bal.ventilationTransport[iRoom] + bal.vaporGeneration[iRoom] +
                                     bal.materialTransport[iRoom]),
               1e-12, "residual uses materialTransport");
    (void)logs;
}

void testIdealSetNodeExcludedFromMaxAbsResidual() {
    auto ROOM = makeAir("ROOM", false, 24.0, 50.0, 0.012);
    ROOM.calc_x = true;
    auto OTHER = makeAir("OTHER", false, 24.0, 50.0, 0.010);
    OTHER.calc_x = true;
    auto AC = makeAir("AC", false, 14.0, 0.0, 0.008);
    AC.type = "aircon";
    AC.calc_x = false;
    AC.on = true;
    AC.current_mode = AirconRequestedMode::Cooling;
    AC.control_mode = AirconControlMode::IdealRoomLoad;
    AC.set_node = "ROOM";
    AC.current_pre_temp = 24.0;
    AC.current_pre_rh = 50.0;

    ThermalNetwork thermal;
    thermal.addNode(ROOM);
    thermal.addNode(OTHER);
    thermal.addNode(AC);
    VentilationNetwork vent;
    vent.addNode(ROOM);
    vent.addNode(OTHER);
    vent.addNode(AC);

    HumidityNetwork humidity;
    HumidityNetworkTerms terms;
    humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(), vent, terms);
    Graph& g = thermal.getGraph();
    const auto vRoom = thermal.getKeyToVertex().at("ROOM");
    terms.genByVertex[vRoom] = 0.001; // 空調シンクとして残る残差

    std::vector<double> xN(g.vertexCount(), 0.0);
    for (auto v : g.vertices()) {
        xN[static_cast<size_t>(v)] = g[v].current_x;
    }
    MoistureBalanceTerms bal;
    core::humidity::evaluateMoistureBalanceTerms(g, terms, xN, 60.0, bal);
    const size_t iRoom = static_cast<size_t>(vRoom);
    expectTrue(std::abs(bal.residual[iRoom]) > 1e-6, "set-node residual is the AC sink");
    expectTrue(bal.maxAbsResidual + 1e-12 < std::abs(bal.residual[iRoom]),
               "ideal set-node residual is not an unsolved moisture defect");
}

void testCoupledOutdoorHumidInflow() {
    // 熱⇔湿度の簡易連成: 同T湿潤外気の流入で室 x・エンタルピーが上昇する
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    SimulationConstants c = makeThermalConstants(true);
    c.timestep = 60;
    std::ostringstream logs;
    TimingList timings;

    const double T = 20.0;
    const double V = 50.0;
    const double C = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * V;

    auto OUT = makeAir("OUT", false, T, 0.0, 0.015);
    OUT.calc_x = false;
    auto ROOM = makeAir("ROOM", true, T, V, 0.005);
    ROOM.calc_x = true;
    auto Rc = makeCapacity("ROOM_c", "ROOM", T);

    ThermalNetwork thermal;
    thermal.addNode(OUT);
    thermal.addNode(ROOM);
    thermal.addNode(Rc);

    EdgeProperties cap{};
    cap.key = "ROOM_c->ROOM";
    cap.unique_id = "ROOM_c->ROOM";
    cap.type = "conductance";
    cap.subtype = "capacity";
    cap.source = "ROOM_c";
    cap.target = "ROOM";
    cap.conductance = C / 60.0;
    thermal.addEdge(cap);

    EdgeProperties adv{};
    adv.key = "OUT->ROOM";
    adv.unique_id = "OUT->ROOM";
    adv.type = "advection";
    adv.source = "OUT";
    adv.target = "ROOM";
    adv.flow_rate = 0.05;
    thermal.addEdge(adv);

    VentilationNetwork vent;
    vent.addNode(OUT);
    vent.addNode(ROOM);
    EdgeProperties ventE{};
    ventE.key = "OUT->ROOM";
    ventE.unique_id = "OUT->ROOM";
    ventE.type = "fixed_flow";
    ventE.source = "OUT";
    ventE.target = "ROOM";
    ventE.flow_rate = 0.05;
    ventE.vol = {0.05};
    ventE.current_vol = 0.05;
    ventE.has_prescribed_vol = true;
    vent.addEdge(ventE);

    HumidityNetwork humidity;
    const auto vR = thermal.getKeyToVertex().at("ROOM");
    const double x0 = thermal.getGraph()[vR].current_x;
    const double h0 = thermal_moist_air::moistAirEnthalpy(T, x0);

    std::vector<double> xn(thermal.getGraph().vertexCount(), 0.0);
    for (auto v : thermal.getGraph().vertices()) {
        xn[static_cast<size_t>(v)] = thermal.getGraph()[v].current_x;
    }
    thermal.setMoistEnthalpyHumidityXn(xn);

    for (int iter = 0; iter < 4; ++iter) {
        ThermalSolverLinearDirect::resetDirectTSolverContext();
        ThermalSolver solver(thermal, logs);
        solver.solveTemperatures(c);
        (void)core::humidity::updateHumidityIfEnabled(
            c, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
            timings, "coup");
    }

    const auto& g = thermal.getGraph();
    expectTrue(g[vR].current_x > x0 + 1e-4, "coupled: room humidity rises");
    const double h1 = thermal_moist_air::moistAirEnthalpy(g[vR].current_t, g[vR].current_x);
    expectTrue(h1 > h0, "coupled: room moist enthalpy increases");
}

void testCoolingSupplyHumiditySameTimestepPropagation() {
    // 冷房開始相当: 吹出湿度を適用したあと外側再計算相当で湿度を解き直し、
    // 同一タイムステップ内で室湿度へ伝播することを確認する。
    SimulationConstants c{};
    c.timestep = 60;
    c.humidityCalc = true;
    c.temperatureCalc = false;
    c.pressureCalc = false;
    c.logVerbosity = 0;
    c.humiditySolverTolerance = 1e-12;
    std::ostringstream logs;
    TimingList timings;

    const double xInit = 0.012;
    const double supplyX = 0.008;
    const double flow = 0.05;

    auto ROOM = makeAir("ROOM", false, 27.0, 100.0, xInit);
    ROOM.calc_x = true;
    auto AC = makeAir("AC", false, 14.0, 0.0, xInit);
    AC.calc_x = false;
    AC.type = "aircon";
    AC.on = true;
    AC.current_mode = AirconRequestedMode::Cooling;

    ThermalNetwork thermal;
    thermal.addNode(ROOM);
    thermal.addNode(AC);

    VentilationNetwork vent;
    vent.addNode(ROOM);
    vent.addNode(AC);
    EdgeProperties supply{};
    supply.key = "AC->ROOM";
    supply.unique_id = "AC->ROOM";
    supply.type = "fixed_flow";
    supply.source = "AC";
    supply.target = "ROOM";
    supply.flow_rate = flow;
    supply.vol = {flow};
    supply.current_vol = flow;
    supply.has_prescribed_vol = true;
    vent.addEdge(supply);
    EdgeProperties ret{};
    ret.key = "ROOM->AC";
    ret.unique_id = "ROOM->AC";
    ret.type = "fixed_flow";
    ret.source = "ROOM";
    ret.target = "AC";
    ret.flow_rate = flow;
    ret.vol = {flow};
    ret.current_vol = flow;
    ret.has_prescribed_vol = true;
    vent.addEdge(ret);

    HumidityNetwork humidity;

    // 1) 旧吹出湿度(=室内)のまま湿度更新 → 室湿度はほぼ不変
    (void)core::humidity::updateHumidityIfEnabled(
        c, vent, thermal.getGraph(),
        static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
        timings, "stale");
    const double xAfterStale =
        thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
    expectNear(xAfterStale, xInit, 1e-6, "stale supplyX: room x unchanged");

    // 2) supplyX 適用（能力調整なしでも変化を検出）
    aircon::latent::LatentProcessResult loads{};
    loads.supplyX = supplyX;
    loads.condensationRateKgPerS =
        archenv::DENSITY_DRY_AIR * flow * std::max(0.0, xInit - supplyX);
    const bool changed =
        aircon::latent::applySupplyHumidityToAirconNode(thermal, "AC", loads);
    expectTrue(changed, "supplyX apply reports change");
    expectTrue(simulation::decideAirconIterationAction(
                   changed ? AirconRecomputeReason::SupplyHumidityChanged : AirconRecomputeReason::None) ==
                   AirconRecomputeReason::SupplyHumidityChanged,
               "outer loop requests recompute for supply humidity");

    // 3) 再計算相当の湿度更新 → 同一ステップで室湿度が低下
    (void)core::humidity::updateHumidityIfEnabled(
        c, vent, thermal.getGraph(),
        static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
        timings, "fresh");
    const double xAfterFresh =
        thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
    const double acceptedBoundary = thermal.getNode("AC").current_x;
    const double storage = archenv::DENSITY_DRY_AIR * 100.0 / c.timestep;
    const double transport = archenv::DENSITY_DRY_AIR * flow;
    const double expectedX = (storage * xInit + transport * acceptedBoundary) / (storage + transport);
    expectNear(xAfterFresh, expectedX, 1e-12, "same-timestep humidity obeys implicit water balance");
    expectTrue(xAfterFresh < xInit, "same-timestep: room humidity falls toward supplyX");
    expectTrue(xAfterFresh > supplyX - 1e-6, "room x stays above supply boundary");

    auto& unit = thermal.getNode("AC");
    unit.current_pre_rh = 60.;
    const auto checkStep = [&](AirconControlMode mode, bool contracting, double fraction) {
        unit.current_x = xInit;
        unit.control_mode = mode;
        expectTrue(aircon::latent::applySupplyHumidityToAirconNode(
            thermal, "AC", loads, 1e-9, 2.0, true, contracting), "wet trial needs a new solve");
        expectNear(unit.current_x, xInit + fraction * (supplyX - xInit), 1e-12, "wet trial damping");
    };
    checkStep(AirconControlMode::TemperaturePriority, false, 0.25);
    checkStep(AirconControlMode::TemperaturePriority, true, 0.5);
    checkStep(AirconControlMode::HumidityPriority, false, 0.25);
    checkStep(AirconControlMode::HumidityPriority, true, 1.0);
    checkStep(AirconControlMode::TemperatureHumidity, false, 0.75);
}

void testApplySupplyHumidityChangeDetectionIgnoresRemovalOnly() {
    ThermalNetwork thermal;
    auto ac = makeAir("AC", false, 14.0, 0.0, 0.008);
    ac.type = "aircon";
    ac.on = true;
    ac.current_mode = AirconRequestedMode::Cooling;
    ac.aircon_moisture_removal_kg_s = 0.001;
    thermal.addNode(ac);

    aircon::latent::LatentProcessResult loads{};
    loads.supplyX = 0.008;
    loads.condensationRateKgPerS = 0.002;
    // supplyX 同一・除湿量のみ変化 → 再計算不要
    expectTrue(!aircon::latent::applySupplyHumidityToAirconNode(thermal, "AC", loads, 1e-9),
               "removal-only change must not request recompute");
    expectNear(thermal.getNode("AC").aircon_moisture_removal_kg_s, 0.002, 1e-15,
               "removal still updated");

    loads.supplyX = 0.010;
    expectTrue(aircon::latent::applySupplyHumidityToAirconNode(thermal, "AC", loads, 1e-9),
               "supplyX change requests recompute");
}

void testPassthroughHumidityOnOffClearsDrySupply() {
    ThermalNetwork thermal;
    auto IN = makeAir("IN", false, 27.0, 50.0, 0.012);
    auto AC = makeAir("AC", false, 14.0, 0.0, 0.008);
    AC.type = "aircon";
    AC.on = false;
    AC.in_node = "IN";
    AC.aircon_moisture_removal_kg_s = 0.001;
    thermal.addNode(IN);
    thermal.addNode(AC);

    const bool boundaryChanged = aircon::latent::applyPassthroughHumidityToAirconNode(thermal.getNode("AC"));
    expectTrue(!boundaryChanged, "OFF has no fixed humidity boundary to change");
    expectNear(thermal.getNode("AC").current_x, 0.008, 0.0, "OFF humidity is left to the mixing solve");
    expectNear(thermal.getNode("AC").aircon_moisture_removal_kg_s, 0.0, 0.0, "OFF clears removal");
    expectTrue(simulation::decideAirconIterationAction(
                   boundaryChanged ? AirconRecomputeReason::SupplyHumidityChanged : AirconRecomputeReason::None) ==
                   AirconRecomputeReason::None,
               "OFF mixing adds no fixed supply humidity retry");

    thermal.getNode("IN").current_x = 0.012 + 5e-5;
    expectTrue(!aircon::latent::applyPassthroughHumidityToAirconNode(thermal.getNode("AC")),
               "sub-floor passthrough drift must not request recompute");
    expectNear(thermal.getNode("AC").current_x, 0.008, 0.0,
               "passthrough never overwrites solved humidity with inlet drift");
}

// Check both equation assembly and the independent output ledger when an
// operating coil owns the incoming heat. Vapour injection stays at target.
void testSharedAdvectionDestination() {
    for (bool moist : {false, true}) {
        for (double flow : {-0.09, 0., 0.09}) {
            for (bool sourceOn : {false, true}) {
                for (bool targetOn : {false, true}) {
                    for (bool inlet : {false, true}) {
                        Graph g;
                        const Vertex a=g.addVertex(), b=g.addVertex();
                        g[a].type="aircon"; g[a].on=sourceOn;
                        g[b].type="aircon"; g[b].on=targetOn;
                        g[a].current_t=28.; g[b].current_t=16.;
                        g[a].current_x=.013; g[b].current_x=.007;
                        const Edge e=g.addEdge(a, b);
                        g[e].type="advection";
                        g[e].flow_rate=flow; g[e].advection_density_ratio=1.07;
                        g[e].is_aircon_inflow=inlet;
                        g[e].current_humidity_generation=2e-5;
                        g[e].humidity_source_type="vapor_injection";
                        thermal_moist_air::MoistAssembleContext ctx;
                        ctx.enabled=moist;
                        const auto result=thermal_edge_physics::evaluatePostprocess(g,e,&ctx);
                        const double dh=moist ? archenv::total_enthalpy_from_x(28.,.013) -
                            archenv::total_enthalpy_from_x(16.,.007) : archenv::SPECIFIC_HEAT_AIR*12.;
                        const bool blocked=flow>0. ? inlet && targetOn : sourceOn;
                        const double adv=blocked ? 0. : archenv::DENSITY_DRY_AIR*flow*1.07*dh;
                        const double injection=moist ? 2e-5*(archenv::LATENT_HEAT_VAPORIZATION +
                            archenv::SPECIFIC_HEAT_WATER_VAPOR*16.) : 0.;
                        expectNear(result.heatRate,adv,1e-9,"advection output");
                        expectNear(result.addSrc,flow>0. ? 0. : adv,1e-9,"source ledger");
                        expectNear(result.addTgt,(flow>0. ? adv : 0.)+injection,1e-9,"target ledger");
                        for (Vertex v : {a,b}) {
                            double residual=0.;
                            thermal_edge_physics::assembleEdgeAtNode(g,e,v,1.,
                                [&](Vertex col,double coefficient) {residual-=coefficient*g[col].current_t;},
                                [&](double rhs) {residual+=rhs;},&ctx);
                            expectNear(residual,-(v==a ? result.addSrc : result.addTgt),1e-9,
                                       "assembled receiving row");
                        }
                    }
                }
            }
        }
    }
}

void testAirconProcessedEnthalpyHelper() {
    const double Q = 0.1;
    const double tIn = 27.0, tOut = 14.0;
    const double xIn = 0.012, xOut = 0.008;
    const double qCool = thermal_moist_air::processedEnthalpyHeatW(tIn, xIn, tOut, xOut, Q, false);
    const double qHeatWrong =
        thermal_moist_air::processedEnthalpyHeatW(tIn, xIn, tOut, xOut, Q, true);
    expectTrue(qCool > 0.0, "cooling enthalpy heat > 0");
    expectNear(qHeatWrong, 0.0, 1e-12, "heating with cooling delta => 0");

    // x=0: equals dry sensible
    const double qSens =
        archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * Q * (tIn - tOut);
    const double qX0 =
        thermal_moist_air::processedEnthalpyHeatW(tIn, 0.0, tOut, 0.0, Q, false);
    expectNear(qX0, qSens, 1e-6, "aircon x=0 enthalpy == dry sensible");

    // same T, dehumidify: still positive cooling load
    const double qLatOnly =
        thermal_moist_air::processedEnthalpyHeatW(20.0, 0.012, 20.0, 0.008, Q, false);
    expectTrue(qLatOnly > 100.0, "same-T dehumidify => positive enthalpy heat");
}

void testAirconLatentProcessMoistTotal() {
    AirconValidationData vd{};
    vd.indoorTemp = 27.0;
    vd.airconTemp = 14.0;
    vd.indoorX = 0.012;
    vd.outdoorTemp = 35.0;
    vd.outdoorX = 0.020;
    vd.setTemp = 26.0;

    VertexProperties node{};
    node.key = "AC";
    node.type = "aircon";
    node.ac_spec = nlohmann::json::object();
    node.ac_spec["latent_method"] = "rh95";

    const double flow = 0.05;
    const double qsDry =
        archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * flow * (27.0 - 14.0);
    const auto off = aircon::latent::estimateLatentProcess(
        vd, OperationMode::Cooling, qsDry, flow, node, /*moistEnthalpyEnabled=*/false);
    const auto on = aircon::latent::estimateLatentProcess(
        vd, OperationMode::Cooling, qsDry, flow, node, /*moistEnthalpyEnabled=*/true);

    const double qEnth = thermal_moist_air::processedEnthalpyHeatW(
        vd.indoorTemp, vd.indoorX, vd.airconTemp, on.supplyX, flow, /*heating=*/false);
    expectNear(aircon::latent::totalHeatCapacity(on), qEnth, 1e-3, "moist ON: total == mDot*|Δh|");
    expectTrue(aircon::latent::totalHeatCapacity(on) + 1e-6 >=
                   aircon::latent::totalHeatCapacity(off),
               "moist ON total >= OFF");
    expectNear(on.sensibleHeatCapacity + on.latentHeatCapacity,
               aircon::latent::totalHeatCapacity(on), 1e-9, "Qs+Ql == total");
    expectNear(on.condensationRateKgPerS,
               archenv::DENSITY_DRY_AIR * flow * std::max(0.0, vd.indoorX - on.supplyX), 1e-12,
               "condensation = mDot*(xIn-xSupply)");
}

} // namespace

int main() {
    try {
        testHelperDiagnostics();
        testParserMoistEnthalpyFlag();
        testX0MatchesSensible();
        testSameTDifferentX();
        testSameXDifferentTNearSensible();
        testClosedSystemMixingEnthalpy();
        testFlagOffRegression();
        testFurnitureCapacityDoesNotInflateVaporStorage();
        testMoistureTransferTypePhaseChangeOnly();
        testIdealSetNodeExcludedFromMaxAbsResidual();
        testCoupledOutdoorHumidInflow();
        testCoolingSupplyHumiditySameTimestepPropagation();
        testApplySupplyHumidityChangeDetectionIgnoresRemovalOnly();
        testPassthroughHumidityOnOffClearsDrySupply();
        testSharedAdvectionDestination();
        testAirconProcessedEnthalpyHelper();
        testAirconLatentProcessMoistTotal();
        std::cout << "OK moist enthalpy advection/storage\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
