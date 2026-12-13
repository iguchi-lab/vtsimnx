#include <cmath>
#include <iostream>
#include <random>
#include <string>

#include "transport/concentration_exponential.h"

// 濃度の指数積分（transport::concentration_exp）:
// 単室・二室の厳密解と一致し、Krylov 法が密行列の指数と一致すること。

namespace {

int g_failures = 0;

void expectNear(double actual, double expected, double relTol, const std::string& msg) {
    const double tol = relTol * std::max(1.0, std::abs(expected));
    if (!(std::abs(actual - expected) <= tol)) {
        ++g_failures;
        std::cerr << "[FAIL] " << msg << " actual=" << actual << " expected=" << expected << "\n";
    }
}

void testSingleRoom() {
    namespace ce = transport::concentration_exp;
    // V dc/dt = g + q c_out − (q + Vβ) c、V=100, q=0.02, β=1e-4, c_out=100, c0=0, Δt=3600
    const double V = 100.0, q = 0.02, beta = 1e-4, dt = 3600.0;
    Eigen::MatrixXd A(1, 1);
    A(0, 0) = -(q + V * beta) / V;
    Eigen::VectorXd b(1);
    b[0] = q * 100.0 / V;
    Eigen::VectorXd c0 = Eigen::VectorXd::Zero(1);
    const double k = -A(0, 0);
    const double exact = (b[0] / k) * (1.0 - std::exp(-k * dt));
    const auto E = ce::augmentedExponential(A, b, dt);
    expectNear(ce::applyAugmented(E, c0)[0], exact, 1e-12, "single room dense");
    Eigen::VectorXd out;
    if (!ce::advanceKrylov(A, b, c0, dt, out)) ++g_failures;
    expectNear(out[0], exact, 1e-10, "single room krylov");
}

void testClosedTwoRooms() {
    namespace ce = transport::concentration_exp;
    // A 50 m³（1000）、B 100 m³（0）、相互 50 m³/h、1 時間後の A は 1000/3 + 2000/3 e^{-1.5}
    const double q = 50.0 / 3600.0;
    Eigen::MatrixXd A(2, 2);
    A << -q / 50.0, q / 50.0, q / 100.0, -q / 100.0;
    Eigen::VectorXd b = Eigen::VectorXd::Zero(2);
    Eigen::VectorXd c0(2);
    c0 << 1000.0, 0.0;
    const auto c = ce::applyAugmented(ce::augmentedExponential(A, b, 3600.0), c0);
    expectNear(c[0], 1000.0 / 3.0 + 2000.0 / 3.0 * std::exp(-1.5), 1e-12, "two rooms A");
    expectNear(50.0 * c[0] + 100.0 * c[1], 50000.0, 1e-12, "two rooms conserve total");
}

void testKrylovMatchesDense(int n, unsigned seed) {
    namespace ce = transport::concentration_exp;
    // 換気回路網らしい Metzler 行列（非対角 ≥ 0、行の流出 ≥ 流入）
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd b(n), c0(n);
    for (int i = 0; i < n; ++i) {
        const double volume = 5.0 + 200.0 * u(rng);
        double outflow = 0.0;
        for (int k = 0; k < 3; ++k) {
            const int j = static_cast<int>(u(rng) * n) % n;
            if (j == i) continue;
            const double flow = 0.05 * u(rng);
            A(i, j) += flow / volume;
            outflow += flow;
        }
        A(i, i) -= (outflow + 0.01 * u(rng)) / volume;
        b[i] = 0.01 * u(rng);
        c0[i] = 1000.0 * u(rng);
    }
    const double dt = 3600.0;
    const auto dense = ce::applyAugmented(ce::augmentedExponential(A, b, dt), c0);
    Eigen::VectorXd krylov;
    if (!ce::advanceKrylov(A, b, c0, dt, krylov)) {
        ++g_failures;
        std::cerr << "[FAIL] krylov failed n=" << n << "\n";
        return;
    }
    const double rel = (krylov - dense).cwiseAbs().maxCoeff() / std::max(1.0, dense.cwiseAbs().maxCoeff());
    if (!(rel < 1e-9)) {
        ++g_failures;
        std::cerr << "[FAIL] krylov vs dense n=" << n << " rel=" << rel << "\n";
    }
    if (!((dense.array() >= -1e-9).all())) {
        ++g_failures;
        std::cerr << "[FAIL] dense result negative n=" << n << "\n";
    }
}

} // namespace

int main() {
    testSingleRoom();
    testClosedTwoRooms();
    testKrylovMatchesDense(40, 1u);
    testKrylovMatchesDense(200, 2u);
    if (g_failures == 0) {
        std::cout << "[OK] test_concentration_exponential\n";
        return 0;
    }
    return 1;
}
