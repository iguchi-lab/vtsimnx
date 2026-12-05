#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>

#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/flow_jacobian.h"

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

double numericDerivative(const EdgeProperties& e, double dp) {
    const double tol = archenv::TOLERANCE_MEDIUM;
    double h = 1e-6;
    if (tol > 0.0) {
        // スムージング幅の 0.1% 〜 5% に制限（しきい値近傍で跨ぎすぎない）
        h = std::max(1e-8, tol * 1e-3);
        h = std::min(h, tol * 0.05);
    }
    auto f = [&](double x) { return FlowCalculation::calculateUnifiedFlow(x, e); };
    return (f(dp + h) - f(dp - h)) / (2.0 * h);
}

void checkPassiveBranches() {
    const double eps = archenv::TOLERANCE_SMALL;
    EdgeProperties edge{};
    edge.current_enabled = true;
    edge.alpha = 0.65;
    edge.area = 0.02;
    edge.a = 0.004;
    edge.n = 1.8;
    edge.friction_factor = 0.02;
    edge.length = 8.0;
    edge.diameter = 0.1;
    edge.zeta_total = 0.4;
    for (const char* type : {"simple_opening", "gap", "pressure_loss"}) {
        edge.type = type;
        auto flow = [&](double dp) { return FlowCalculation::calculateUnifiedFlow(dp, edge); };
        auto derivative = [&](double dp) { return FlowJacobianCommon::calculateJacobian(dp, edge); };
        expectNear(flow(0.0), 0.0, 0.0, std::string(type) + ": zero pressure");
        for (double dp : {0.5 * eps, 2.0 * eps, 0.25, 1.0, 10.0}) {
            expectTrue(flow(dp) > 0.0, std::string(type) + ": positive pressure gives flow");
            expectNear(flow(-dp), -flow(dp), 0.0, std::string(type) + ": reverse flow");
            expectNear(derivative(-dp), derivative(dp), 0.0, std::string(type) + ": reverse slope");
            const double h = dp * 1e-4;
            const double finiteDifference = (flow(dp + h) - flow(dp - h)) / (2 * h);
            expectNear(derivative(dp), finiteDifference, std::abs(finiteDifference) * 1e-7,
                       std::string(type) + ": derivative matches flow on each side of splice");
        }
        // The curve is continuous at the splice; do not require equal slopes there.
        expectNear(flow(std::nextafter(eps, 0.0)), flow(eps), std::abs(flow(eps)) * 1e-14,
                   std::string(type) + ": continuous splice");
    }

    auto explicitLoss = edge;
    explicitLoss.k_total = edge.friction_factor * edge.length / edge.diameter + edge.zeta_total;
    expectNear(FlowCalculation::calculateUnifiedFlow(-5.0, edge),
               FlowCalculation::calculateUnifiedFlow(-5.0, explicitLoss), 0.0, "derived duct loss");
    expectNear(FlowJacobianCommon::calculateJacobian(-5.0, edge),
               FlowJacobianCommon::calculateJacobian(-5.0, explicitLoss), 0.0, "derived duct slope");
    edge.area = 0.0;
    expectNear(FlowCalculation::calculateUnifiedFlow(5.0, edge), 0.0, 0.0, "invalid duct flow");
    expectNear(FlowJacobianCommon::calculateJacobian(5.0, edge), 0.0, 0.0, "invalid duct slope");
    edge.type = "gap";
    edge.n = 0.0;
    expectNear(FlowCalculation::calculateUnifiedFlow(-2.0, edge), -2.0 * edge.a, 0.0, "default exponent");
    expectNear(FlowJacobianCommon::calculateJacobian(-2.0, edge), edge.a, 0.0, "default slope");
}

void checkFanDegeneratePoints() {
    EdgeProperties edge{};
    edge.type = "fan";
    edge.current_enabled = true;
    edge.p_max = 100.0;
    edge.q1 = 0.02;
    edge.q_max = 0.03;
    const double width = archenv::TOLERANCE_MEDIUM;
    for (double p1 : {0.0, edge.p_max}) {
        edge.p1 = p1;
        for (double dp : {-125.0, -100.0 + 0.3 * width, -50.0, -0.7 * width, 10.0}) {
            const double hi = dp + width * 1e-3;
            const double lo = dp - width * 1e-3;
            const double numeric = (FlowCalculation::calculateUnifiedFlow(hi, edge)
                                    - FlowCalculation::calculateUnifiedFlow(lo, edge)) / (hi - lo);
            expectNear(FlowJacobianCommon::calculateJacobian(dp, edge), numeric,
                       1e-6 + std::abs(numeric) * 2e-5, "fan degenerate transition");
        }
    }
}

} // namespace

int main() {
    checkPassiveBranches();
    checkFanDegeneratePoints();
    std::mt19937 rng(123456u);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    auto randIn = [&](double lo, double hi) {
        return lo + (hi - lo) * uni01(rng);
    };

    const double tol = archenv::TOLERANCE_MEDIUM;
    const int cases = 50;
    const int pointsPerCase = 12;

    for (int c = 0; c < cases; ++c) {
        EdgeProperties e{};
        e.type = "fan";

        e.p_max = randIn(50.0, 500.0);
        e.p1 = randIn(1.0, std::max(2.0, e.p_max - 1.0));
        if (e.p1 >= e.p_max) e.p1 = std::max(1.0, e.p_max * 0.5);

        e.q_max = randIn(0.2, 5.0);
        e.q1 = randIn(0.0, e.q_max);

        // しきい値近傍 + 広い範囲を混ぜて評価
        const double thr[] = {e.p_max, e.p1, 0.0};
        for (int i = 0; i < pointsPerCase; ++i) {
            double dp_fan = 0.0;
            if (i < 6) {
                const double t = thr[i % 3];
                const double w = (tol > 0.0) ? (3.0 * tol) : 1.0;
                dp_fan = t + randIn(-w, +w);
            } else {
                dp_fan = randIn(-1.5 * e.p_max, 1.5 * e.p_max);
            }
            const double dp = -dp_fan;

            const double d_ana = FlowJacobianCommon::calculateJacobian(dp, e);
            const double d_num = numericDerivative(e, dp);

            expectTrue(std::isfinite(d_ana), "fan sweep: analytic jacobian finite");
            expectTrue(std::isfinite(d_num), "fan sweep: numeric derivative finite");

            // しきい値付近は曲率が高いので少し広め
            expectNear(d_ana, d_num, 2e-3, "fan sweep: analytic matches numeric");
        }
    }

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


