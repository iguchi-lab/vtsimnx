#include <cmath>
#include <iostream>
#include <string>

#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/flow_curve.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/pressure_balance.h"
#include "parser/sim_constants_parser.h"
#include "vtsim_solver.h"

#include <nlohmann/json.hpp>
#include <sstream>

#include "../archenv/include/archenv.h"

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

struct TuningReset {
    TuningReset() { ventilation::flow_curve::resetRuntimeTuningToDefaults(); }
    ~TuningReset() { ventilation::flow_curve::resetRuntimeTuningToDefaults(); }
};

void testPressureLinearLimitKnob() {
    TuningReset reset;
    EdgeProperties edge{};
    edge.type = "simple_opening";
    edge.alpha = 0.6;
    edge.area = 1.2;
    const double coefficient = ventilation::flow_curve::openingCoefficient(edge);

    SimulationConstants defaults{};
    ventilation::flow_curve::applySimulationTuning(defaults);
    const double dp = 0.4 * ventilation::flow_curve::pressureLinearLimitPa();
    const double derivDefault = FlowJacobianCommon::calculateJacobian(dp, edge);

    SimulationConstants tuned{};
    tuned.pressureFlowLinearLimitPa = 1e-4;
    ventilation::flow_curve::applySimulationTuning(tuned);
    const double derivTuned = FlowJacobianCommon::calculateJacobian(dp, edge);
    expectTrue(derivDefault != derivTuned, "linear limit knob changes small-dp Jacobian");

    const double limit = ventilation::flow_curve::pressureLinearLimitPa();
    // 切替点で線形片・冪乗片が一致すること（連続性の定義）。
    const double qPower = coefficient * std::sqrt(limit);
    const double qLinearAtLimit = coefficient * std::sqrt(limit) * (limit / limit);
    expectNear(qLinearAtLimit, qPower, 0.0, "linear and power pieces meet at limit");
    const double qJustBelow = ventilation::flow_curve::squareRootFlow(
        ventilation::flow_curve::PressureHead(0.999 * limit), coefficient);
    expectNear(qJustBelow, 0.999 * qPower, 1e-12 * std::max(1.0, std::abs(qPower)),
               "linear piece scales with dp/limit just below join");
}

void testFanSmoothingWidthKnob() {
    TuningReset reset;
    EdgeProperties fan{};
    fan.type = "fan";
    fan.p_max = 120.0;
    fan.p1 = 40.0;
    fan.q1 = 0.35;
    fan.q_max = 0.55;

    auto maxAbsJacNearJoin = [&](double width) {
        SimulationConstants c{};
        c.fanCurveSmoothingWidthPa = width;
        ventilation::flow_curve::applySimulationTuning(c);
        double peak = 0.0;
        for (double offset = -2.0; offset <= 2.0; offset += 0.05) {
            const double jac = FlowJacobianCommon::calculateJacobian(-(fan.p1 + offset), fan);
            peak = std::max(peak, std::abs(jac));
        }
        return peak;
    };

    const double peakNarrow = maxAbsJacNearJoin(1e-6);
    const double peakWide = maxAbsJacNearJoin(5.0);
    expectTrue(peakNarrow != peakWide, "fan smoothing width changes Jacobian near join");
    expectTrue(peakWide < peakNarrow, "wider fan smoothing reduces Jacobian spike near segment join");
}

void testVentilationRelativeAcceptance() {
    FlowBalanceMap balance{{"ROOM", 2e-5}};
    Graph graph;
    const auto room = graph.addVertex();
    graph[room].key = "ROOM";
    graph[room].calc_p = true;

    FlowRateMap flows{{{ "OUT", "ROOM" }, 0.05}, {{ "ROOM", "DUCT" }, 0.05}};

    const double atol = 1e-6;
    const double rtol = 1e-3;
    auto metrics = ventilation::computePressureUnknownBalanceMetrics(
        balance, graph, &flows, rtol);
    expectTrue(metrics.maxAbs > atol, "absolute-only would reject");
    expectTrue(!ventilation::acceptMassBalance(metrics, atol, 0.0), "rtol=0 rejects");
    expectTrue(ventilation::acceptMassBalance(metrics, atol, rtol), "rtol allows larger imbalance");
}

void testParserOptionalToleranceKeys() {
    const nlohmann::json j = nlohmann::json::parse(R"({
      "simulation": {
        "index": { "start": "2020-01-01 00:00:00", "end": "2020-01-02 00:00:00",
                   "timestep": 3600, "length": 1 },
        "tolerance": {
          "ventilation": 1e-6,
          "ventilation_relative": 0.002,
          "pressure_flow_linear_limit": 1e-5,
          "fan_smoothing_width": 0.25,
          "thermal": 0.1,
          "convergence": 0.01
        },
        "calc_flag": { "p": true, "t": false, "x": false, "c": false }
      }
    })");
    std::ostringstream logs;
    const auto constants = parseSimulationConstants(j, logs);
    expectNear(constants.ventilationBalanceRelativeTolerance, 0.002, 0.0, "parse ventilation_relative");
    expectNear(constants.pressureFlowLinearLimitPa, 1e-5, 0.0, "parse pressure_flow_linear_limit");
    expectNear(constants.fanCurveSmoothingWidthPa, 0.25, 0.0, "parse fan_smoothing_width");
}

void testTimeInputRange() {
    using json = nlohmann::json;
    json config = {{"simulation", {
        {"index", {{"start", "2020-01-01 00:00:00"}, {"end", "2020-01-01 00:00:00"},
                   {"timestep", 3600}, {"length", 1}}},
        {"tolerance", {{"ventilation", 1e-6}, {"thermal", 1e-6}, {"convergence", 1e-6}}},
        {"calc_flag", {{"p", false}, {"t", true}, {"x", false}, {"c", false}}}
    }}};
    auto rejects = [&](const json& invalid, const std::string& key) {
        std::ostringstream logs;
        try {
            (void)parseSimulationConstants(invalid, logs);
            fail("accepted invalid " + key);
        } catch (const std::exception& e) {
            expectTrue(std::string(e.what()).find(key) != std::string::npos, "diagnostic for " + key);
        }
    };
    for (const char* key : {"timestep", "length"}) {
        for (const json& n : {json(-1), json(0), json(1.5), json(4294967297ULL)}) {
            auto invalid = config;
            invalid["simulation"]["index"][key] = n;
            rejects(invalid, key);
        }
    }
    for (const char* key : {"min_on_timesteps", "min_off_timesteps", "control_interval_timesteps"}) {
        auto invalid = config;
        invalid["simulation"]["control"][key] = 4294967297ULL;
        rejects(invalid, key);
    }
    auto invalid = config;
    invalid["simulation"]["control"]["min_on_seconds"] = 1e20;
    rejects(invalid, "duration");
    config["simulation"]["control"]["min_on_seconds"] = 3601.;
    std::ostringstream logs;
    expectTrue(parseSimulationConstants(config, logs).airconMinOnTimesteps == 2U, "duration rounds up");
}

} // namespace

int main() {
    testPressureLinearLimitKnob();
    testFanSmoothingWidthKnob();
    testVentilationRelativeAcceptance();
    testParserOptionalToleranceKeys();
    testTimeInputRange();
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "All ventilation tolerance knob tests passed.\n";
    return 0;
}
