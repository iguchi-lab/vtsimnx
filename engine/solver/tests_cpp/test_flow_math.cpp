#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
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

} // namespace

int main() {
    // -----------------------------
    // simple_opening: 偶奇性（符号）と連続性（eps境界）とヤコビアン整合
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "simple_opening";
        e.alpha = 0.6;
        e.area = 1.2;

        const double eps = archenv::TOLERANCE_SMALL;
        const double K = e.alpha * e.area * std::sqrt(2.0 / archenv::DENSITY_DRY_AIR);

        // odd symmetry
        const double dp = 12.3;
        const double q_pos = FlowCalculation::calculateUnifiedFlow(dp, e);
        const double q_neg = FlowCalculation::calculateUnifiedFlow(-dp, e);
        expectNear(q_neg, -q_pos, 1e-12, "simple_opening: Q(-dp) == -Q(dp)");

        // continuity at abs_dp == eps
        const double q_linear = K * std::sqrt(eps) * ((0.5 * eps) / eps);
        const double q_small = FlowCalculation::calculateUnifiedFlow(0.5 * eps, e);
        expectNear(q_small, q_linear, 1e-12, "simple_opening: small-dp linearization");

        // Jacobian matches numerical derivative (excluding fan)
        auto f = [&](double x) { return FlowCalculation::calculateUnifiedFlow(x, e); };
        const double h = 1e-8;
        const double d_num = (f(dp + h) - f(dp - h)) / (2.0 * h);
        const double d_ana = FlowJacobianCommon::calculateJacobian(dp, e);
        expectTrue(std::isfinite(d_ana), "simple_opening: Jacobian is finite");
        expectNear(d_ana, d_num, 1e-6, "simple_opening: Jacobian matches numeric derivative");
    }

    // -----------------------------
    // gap: odd symmetry + n=1 special + Jacobian
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "gap";
        e.a = 0.02;
        e.n = 1.0;

        const double dp = 5.0;
        const double q_pos = FlowCalculation::calculateUnifiedFlow(dp, e);
        const double q_neg = FlowCalculation::calculateUnifiedFlow(-dp, e);
        expectNear(q_neg, -q_pos, 1e-12, "gap: Q(-dp) == -Q(dp)");

        // n=1 => Q = a*dp (outside eps region too)
        expectNear(q_pos, e.a * dp, 1e-9, "gap: n=1 gives linear flow");

        auto f = [&](double x) { return FlowCalculation::calculateUnifiedFlow(x, e); };
        const double h = 1e-8;
        const double d_num = (f(dp + h) - f(dp - h)) / (2.0 * h);
        const double d_ana = FlowJacobianCommon::calculateJacobian(dp, e);
        expectTrue(std::isfinite(d_ana), "gap: Jacobian is finite");
        expectNear(d_ana, d_num, 1e-6, "gap: Jacobian matches numeric derivative");
    }

    // A non-reference coefficient density must use the same branch law in
    // the pressure residual, joint Newton evaluation and analytic derivative.
    {
        using FlowCalculation::FlowLaw;
        EdgeProperties e{};
        e.alpha = 0.65;
        e.area = 0.02;
        e.k_total = 3.0;
        const double eps = ventilation::flow_curve::pressureLinearLimitPa();
        for (const auto law : {FlowLaw::SimpleOpening, FlowLaw::PressureLoss}) {
            for (double rho : {0.9, 1.4}) {
                for (double dp : {-8.0, -0.5 * eps, 0.5 * eps, 8.0}) {
                    const auto value = FlowCalculation::evaluateFlow<true>(dp, e, law, rho);
                    auto flow = [&](double p) {
                        return FlowCalculation::calculateUnifiedFlow(p, e, law, rho);
                    };
                    expectTrue(value.flow == flow(dp), "joint flow equals residual-only flow");
                    const double h = std::abs(dp) * 1e-4;
                    const double numeric = (flow(dp + h) - flow(dp - h)) / (2.0 * h);
                    expectNear(value.derivative, numeric, std::abs(numeric) * 1e-7,
                               "joint pressure derivative at non-reference density");
                }
            }
        }
    }

    // -----------------------------
    // gap: precomputed GapLaw matches the per-call flow / Jacobian on both pieces
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "gap";
        e.a = 0.013;
        e.n = 1.6;
        const ventilation::flow_curve::GapLaw law(e);
        const double eps = ventilation::flow_curve::pressureLinearLimitPa();
        for (double dp : {-37.5, -2.0, -eps, -0.5 * eps, 0.0, 0.25 * eps, eps, 0.8, 12.3}) {
            const auto value = law.evaluate(dp);
            const std::string at = " at dp=" + std::to_string(dp);
            expectTrue(value.flow == FlowCalculation::calculateUnifiedFlow(dp, e),
                       "gap: GapLaw flow is bit-identical" + at);
            const double d = FlowJacobianCommon::calculateJacobian(dp, e);
            expectTrue(value.derivative == d, "gap: GapLaw derivative matches Jacobian" + at);
            if (std::abs(dp) >= eps) {
                const double legacy =
                    e.a * (1.0 / e.n) * std::pow(std::abs(dp), 1.0 / e.n - 1.0);
                expectNear(d, legacy, 1e-14 * std::abs(legacy),
                           "gap: (1/n)Q/|dp| equals a(1/n)|dp|^(1/n-1)" + at);
            }
        }
    }

    // -----------------------------
    // fixed_flow: Jacobian is 0
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "fixed_flow";
        e.current_vol = 1.23;

        const double dp = 10.0;
        expectNear(FlowCalculation::calculateUnifiedFlow(dp, e), e.current_vol, 0.0, "fixed_flow: Q is constant");
        expectNear(FlowJacobianCommon::calculateJacobian(dp, e), 0.0, 0.0, "fixed_flow: dQ/dp == 0");
    }

    // -----------------------------
    // pressure_loss: sqrt(dp) + Jacobian
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "pressure_loss";
        e.area = 0.1;
        e.k_total = 4.0;

        const double dp = 50.0;
        const double q_pos = FlowCalculation::calculateUnifiedFlow(dp, e);
        const double q_neg = FlowCalculation::calculateUnifiedFlow(-dp, e);
        expectNear(q_neg, -q_pos, 1e-12, "pressure_loss: Q(-dp) == -Q(dp)");

        auto f = [&](double x) { return FlowCalculation::calculateUnifiedFlow(x, e); };
        const double h = 1e-8;
        const double d_num = (f(dp + h) - f(dp - h)) / (2.0 * h);
        const double d_ana = FlowJacobianCommon::calculateJacobian(dp, e);
        expectTrue(std::isfinite(d_ana), "pressure_loss: Jacobian is finite");
        expectNear(d_ana, d_num, 1e-6, "pressure_loss: Jacobian matches numeric derivative");
    }

    // -----------------------------
    // fan: 解析ヤコビアンが数値微分と一致（スムージング込み）
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "fan";
        e.q_max = 1.0;
        e.p_max = 200.0;
        e.p1 = 100.0;
        e.q1 = 0.4;

        auto f = [&](double dp) { return FlowCalculation::calculateUnifiedFlow(dp, e); };
        auto dnum = [&](double dp) {
            // 中心差分（hはスムージング幅(tol)に比例させて、しきい値付近で過剰に跨がないようにする）
            const double tol = archenv::TOLERANCE_MEDIUM;
            double h = 1e-6;
            if (tol > 0.0) {
                h = std::max(1e-8, tol * 1e-3);
                h = std::min(h, tol * 0.05);
            }
            return (f(dp + h) - f(dp - h)) / (2.0 * h);
        };

        const double tol = archenv::TOLERANCE_MEDIUM;
        const double pmax = e.p_max;
        const double p1 = e.p1;

        // dp_fan = -dp のしきい値近傍も含めて複数点で確認
        const double testPoints[] = {
            -(pmax + (tol > 0.0 ? 2.0 * tol : 1.0)), // dp_fan > p_max 近傍（Q≈0）
            -(p1 + (tol > 0.0 ? 2.0 * tol : 1.0)),   // p1 近傍
            -((tol > 0.0 ? 2.0 * tol : 1.0)),        // 0 近傍（Q≈q_max）
            +50.0,                                    // dp_fan < 0（Q≈q_max）
            -150.0                                    // 中間域
        };

        for (double dp : testPoints) {
            const double d_ana = FlowJacobianCommon::calculateJacobian(dp, e);
            const double d_num = dnum(dp);
            expectTrue(std::isfinite(d_ana), "fan: Jacobian is finite");
            expectTrue(std::isfinite(d_num), "fan: numeric derivative is finite");
            // しきい値近傍はカーブが強く、数値微分誤差が出やすいのでやや広めに許容
            expectNear(d_ana, d_num, 1e-3, "fan: Jacobian matches numeric derivative");
        }
    }

    // -----------------------------
    // current_enabled=false: Q=0, Jacobian=0（圧力依存枝でも）
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "simple_opening";
        e.alpha = 0.65;
        e.area = 1.0;
        e.current_enabled = false;
        const double dp = 20.0;
        expectNear(FlowCalculation::calculateUnifiedFlow(dp, e), 0.0, 0.0, "disabled opening: Q == 0");
        expectNear(FlowJacobianCommon::calculateJacobian(dp, e), 0.0, 0.0, "disabled opening: dQ/dp == 0");
    }

    // -----------------------------
    // vol 指定枝: type が opening でも固定体積流量として扱う
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "simple_opening";
        e.alpha = 0.65;
        e.area = 1.0;
        e.has_prescribed_vol = true;
        e.current_vol = 0.42;
        // 配列が空でも has_prescribed_vol だけで固定扱いになること
        expectTrue(e.vol.empty(), "vol-specified: series may be empty");
        const double dp = 30.0;
        expectNear(FlowCalculation::calculateUnifiedFlow(dp, e), 0.42, 0.0, "vol-specified: Q == current_vol");
        expectNear(FlowJacobianCommon::calculateJacobian(dp, e), 0.0, 0.0, "vol-specified: dQ/dp == 0");
        e.current_enabled = false;
        expectNear(FlowCalculation::calculateUnifiedFlow(dp, e), 0.0, 0.0, "vol-specified disabled: Q == 0");
    }

    // -----------------------------
    // 後方互換: vol 系列のみ設定（has_prescribed_vol=false）でも固定扱い
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "gap";
        e.a = 0.01;
        e.n = 1.0;
        e.vol = {0.3};
        e.current_vol = 0.3;
        expectTrue(!e.has_prescribed_vol, "compat: flag may be unset");
        expectNear(FlowCalculation::calculateUnifiedFlow(10.0, e), 0.3, 0.0,
                   "compat vol series: Q == current_vol");
        expectNear(FlowJacobianCommon::calculateJacobian(10.0, e), 0.0, 0.0,
                   "compat vol series: dQ/dp == 0");
    }

    // -----------------------------
    // unknown type: fallback numerical derivative should return 0 (Q is 0)
    // -----------------------------
    {
        EdgeProperties e{};
        e.type = "unknown_type";
        const double dp = 10.0;
        expectNear(FlowCalculation::calculateUnifiedFlow(dp, e), 0.0, 0.0, "unknown: Q == 0");
        expectNear(FlowJacobianCommon::calculateJacobian(dp, e), 0.0, 0.0, "unknown: fallback Jacobian == 0");
    }

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


