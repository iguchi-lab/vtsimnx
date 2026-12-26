#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/thermal_network.h"

// 採用状態の熱収支の受理（validateCurrentState）:
// 熱収支残差 [W] を対角係数 [W/K] で割った温度欠損 [K] を、連成の温度許容で判定する。
// 熱計算の後に熱源（潜熱など）が少し動いても、温度にして許容以内なら受理する。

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
    if (!(std::abs(actual - expected) <= tol)) {
        std::ostringstream oss;
        oss << msg << " (actual=" << actual << ", expected=" << expected << ")";
        fail(oss.str());
    }
}

} // namespace

int main() {
    // N（未知）— K（既知 20 °C）を G = 10 W/K でつなぐ。対角は 10 W/K。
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

    EdgeProperties cond{};
    cond.key = "cond";
    cond.unique_id = "cond";
    cond.type = "conductance";
    cond.subtype = "conduction";
    cond.source = "N";
    cond.target = "K";
    cond.conductance = 10.0;
    net.addEdge(cond);

    SimulationConstants constants{};
    constants.timestep = 1;
    constants.length = 1;
    constants.thermalTolerance = 1e-6;
    constants.convergenceTolerance = 1e-6;
    constants.pressureCalc = false;
    constants.temperatureCalc = true;
    constants.logVerbosity = 0;

    std::ostringstream log;
    try {
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net, constants, log, net.directTContext());
    } catch (const std::exception& e) {
        fail(std::string("solve threw: ") + e.what());
        return 1;
    }
    auto& graph = net.getGraph();
    const auto vN = net.getKeyToVertex().at("N");
    expectNear(graph[vN].current_t, 20.0, 1e-12, "solved temperature");

    const double tolK = 1e-6;
    double defectK = -1.0;
    expectTrue(ThermalSolverLinearDirect::validateCurrentState(net, constants, tolK, log, &defectK),
               "solved state is accepted");
    expectTrue(defectK >= 0.0 && defectK <= 1e-12, "solved state defect is roundoff");

    // 熱計算の後に熱源が 5e-6 W 動いた: 5e-6 / 10 = 5e-7 K ≤ 1e-6 K → 受理。
    // （W の絶対値 1e-6 で判定していた従来は不合格）
    graph[vN].heat_source = 5e-6;
    expectTrue(ThermalSolverLinearDirect::validateCurrentState(net, constants, tolK, log, &defectK),
               "small post-solve source change within coupling temperature tolerance is accepted");
    expectNear(defectK, 5e-7, 1e-12, "defect is residual / diagonal");

    // 5e-5 W → 5e-6 K > 1e-6 K → 不合格
    graph[vN].heat_source = 5e-5;
    expectTrue(!ThermalSolverLinearDirect::validateCurrentState(net, constants, tolK, log, &defectK),
               "larger source change is rejected");
    expectNear(defectK, 5e-6, 1e-12, "rejected defect is reported");
    expectNear(net.getLastThermalMaxBalance(), 5e-5, 1e-12, "maximum remains in watts");
    expectNear(net.getLastThermalRmseBalance(), 5e-5, 1e-12, "single-row RMSE remains in watts");

    graph[vN].heat_source = std::numeric_limits<double>::quiet_NaN();
    expectTrue(!ThermalSolverLinearDirect::validateCurrentState(net, constants, tolK, log, &defectK),
               "non-finite heat balance is rejected");
    expectTrue(std::isinf(defectK), "non-finite row is reported as infinite defect");

    if (g_failures == 0) {
        std::cout << "[OK] test_thermal_acceptance_defect\n";
        return 0;
    }
    std::cerr << "[LOG]\n" << log.str() << "\n";
    return 1;
}
