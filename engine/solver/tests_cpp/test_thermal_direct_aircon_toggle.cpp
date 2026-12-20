#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_solver_linear_direct.h"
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

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > tol) {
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

ThermalNetwork buildAirconToggleNetwork(bool airconOn) {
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

    VertexProperties ac{};
    ac.key = "AC";
    ac.type = "aircon";
    ac.calc_t = false;
    ac.set_node = "N";
    ac.on = airconOn;
    ac.current_pre_temp = 22.0;
    ac.current_t = 20.0;
    net.addNode(ac);

    EdgeProperties cond{};
    cond.key = "cond";
    cond.unique_id = "cond";
    cond.type = "conductance";
    cond.subtype = "conduction";
    cond.source = "N";
    cond.target = "K";
    cond.conductance = 1.0;
    net.addEdge(cond);

    // 非対称係数で LU 経路を強制する
    EdgeProperties adv{};
    adv.key = "adv";
    adv.unique_id = "adv";
    adv.type = "advection";
    adv.source = "N";
    adv.target = "K";
    adv.flow_rate = 0.01;
    net.addEdge(adv);

    return net;
}

double solveTemperatureAtN(ThermalNetwork& net, const SimulationConstants& constants) {
    std::ostringstream log;
    ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log);
    return net.getGraph()[net.getKeyToVertex().at("N")].current_t;
}

} // namespace

int main() {
    const SimulationConstants constants = makeConstants();
    const double kTol = 1e-9;

    ThermalNetwork baseOn = buildAirconToggleNetwork(true);
    std::ostringstream logRef;
    ThermalSolverLinearDirect::solveTemperaturesLinearDirect(baseOn, constants, logRef);
    const double tOnRef = solveTemperatureAtN(baseOn, constants);

    ThermalSolverLinearDirect::resetDirectTSolverContext();
    ThermalNetwork fullRef = buildAirconToggleNetwork(true);
    ThermalSolverLinearDirect::solveTemperaturesLinearDirect(fullRef, constants, logRef);
    fullRef.getGraph()[fullRef.getKeyToVertex().at("AC")].on = false;
    ThermalSolverLinearDirect::resetDirectTSolverContext();
    const double tOffFull = solveTemperatureAtN(fullRef, constants);

    expectTrue(std::isfinite(tOnRef), "ON state reference is finite");

    ThermalSolverLinearDirect::resetDirectTSolverContext();
    ThermalNetwork flowCase = buildAirconToggleNetwork(true);
    ThermalSolverLinearDirect::solveTemperaturesLinearDirect(flowCase, constants, logRef);
    flowCase.getGraph()[flowCase.getKeyToVertex().at("AC")].on = false;
    const double tOff = solveTemperatureAtN(flowCase, constants);
    expectNear(tOff, tOffFull, kTol, "aircon OFF matches fresh factorization");
    const auto stats = ThermalSolverLinearDirect::getDirectTCacheStats();

    const auto solveFullBeforeFlow = stats.solveFull;
    EdgeProperties* adv = nullptr;
    for (auto e : boost::make_iterator_range(boost::edges(flowCase.getGraph()))) {
        if (flowCase.getGraph()[e].unique_id == "adv") adv = &flowCase.getGraph()[e];
    }
    expectTrue(adv != nullptr, "advection edge found");
    if (adv) adv->flow_rate = 0.05;
    solveTemperatureAtN(flowCase, constants);
    const auto statsAfterFlow = ThermalSolverLinearDirect::getDirectTCacheStats();
    expectTrue(statsAfterFlow.solveFull > solveFullBeforeFlow,
               "flow coeff change uses full solve");

    if (g_failures == 0) {
        std::cout << "[OK] test_thermal_direct_aircon_toggle\n";
        return 0;
    }
    return 1;
}