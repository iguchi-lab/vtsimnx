#include <cmath>
#include <iostream>
#include <sstream>
#include <string>

#include "core/thermal/thermal_direct_internal.h"

// DirectT: Cholesky の解の残差が大きいとき、最初の求解でもキャッシュ再利用でも
// LUへ切り替えて解けること。
// Cholesky で解けた行列は LU を分解していないので、キャッシュ側でも分解から行う。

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
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
    }
}

bool startsWith(const std::string& s, const std::string& prefix) {
    return s.rfind(prefix, 0) == 0;
}

// 対称正定値 [[2,-1],[-1,2]] x = [1,1] → x = [1,1]
ThermalSolverLinearDirect::detail::LinearSystem makeSpdSystem() {
    ThermalSolverLinearDirect::detail::LinearSystem system;
    system.initWithPattern({{0, 1}, {0, 1}});
    system.A[0] = {2.0, -1.0};
    system.A[1] = {-1.0, 2.0};
    system.b = {1.0, 1.0};
    system.unconstrainedRows.assign(2, false);
    return system;
}

// キャッシュ中の Cholesky 因子を、同じパターンで値の違う行列の因子に差し替える。
// 以後の Cholesky(cached) 解は A x = b を満たさず、残差が大きくなる。
void corruptCholeskyFactors(ThermalSolverLinearDirect::detail::DirectTSolverContext& ctx) {
    Eigen::SparseMatrix<double> other = ctx.sparseLu.A;
    for (int k = 0; k < other.outerSize(); ++k) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(other, k); it; ++it) {
            if (it.row() == it.col()) it.valueRef() = 4.0;
        }
    }
    ctx.chol.llt.factorize(other);
    ctx.chol.ldlt.factorize(other);
}

void testCachedCholeskyFallsBackToLu() {
    using namespace ThermalSolverLinearDirect::detail;
    DirectTSolverContext ctx;
    std::ostringstream log;
    const auto system = makeSpdSystem();
    const double tolerance = 1e-9;

    std::vector<double> x(2, 0.0);
    std::string method;
    const bool fullOk = solveSparseDirect(ctx, system, x, tolerance, log, method);
    expectTrue(fullOk, "full solve succeeds");
    expectTrue(startsWith(method, "LLT"), "full solve uses Cholesky (method=" + method + ")");
    expectTrue(!ctx.sparseLu.factorized, "Cholesky success leaves LU unfactorized");

    corruptCholeskyFactors(ctx);

    Eigen::VectorXd b(2);
    b << 1.0, 1.0;
    std::vector<double> y(2, 0.0);
    std::string cachedMethod;
    const bool cachedOk = solveWithCachedFactorization(ctx, b, y, tolerance, log, cachedMethod);
    expectTrue(cachedOk, "cached solve falls back to LU instead of failing (log=" + log.str() + ")");
    expectTrue(cachedMethod == "LU(cached-fallback)",
               "cached fallback label (method=" + cachedMethod + ")");
    expectNear(y[0], 1.0, 1e-12, "cached fallback solution x0");
    expectNear(y[1], 1.0, 1e-12, "cached fallback solution x1");
    expectTrue(ctx.sparseLu.factorized, "LU factorized on demand by cached fallback");
}

void testFullCholeskyFallbackStillWorks() {
    using namespace ThermalSolverLinearDirect::detail;
    DirectTSolverContext ctx;
    std::ostringstream log;
    const auto system = makeSpdSystem();
    const double tolerance = 1e-9;

    std::vector<double> x(2, 0.0);
    std::string method;
    expectTrue(solveSparseDirect(ctx, system, x, tolerance, log, method), "first full solve");

    // 同じ値で Cholesky の因子だけ壊し、値ハッシュ一致のまま再度 full 経路を通す。
    corruptCholeskyFactors(ctx);
    std::vector<double> x2(2, 0.0);
    std::string method2;
    const bool ok = solveSparseDirect(ctx, system, x2, tolerance, log, method2);
    expectTrue(ok, "full solve falls back to LU (log=" + log.str() + ")");
    expectTrue(method2 == "LU(fallback)",
               "full fallback label (method=" + method2 + ")");
    expectNear(x2[0], 1.0, 1e-12, "full fallback solution x0");
    expectNear(x2[1], 1.0, 1e-12, "full fallback solution x1");
}

// 値だけ変わった非対称行列は記号解析を再利用し、数値分解を更新する。
void testLuValueUpdatesKeepAccuracy() {
    using namespace ThermalSolverLinearDirect::detail;
    DirectTSolverContext ctx;
    std::ostringstream log;
    LinearSystem system;
    system.initWithPattern({{0, 1}, {0, 1}});
    system.unconstrainedRows.assign(2, false);
    const auto solve = [&](double a, double b, double c, double d, const std::string& label) {
        system.A[0] = {a, b};
        system.A[1] = {c, d};
        system.b = {a + 2.0 * b, c + 2.0 * d};  // 解は [1, 2]
        std::vector<double> x(2, 0.0);
        std::string method;
        expectTrue(solveSparseDirect(ctx, system, x, 1e-9, log, method), label + " (log=" + log.str() + ")");
        expectNear(x[0], 1.0, 1e-12, label + " x0");
        expectNear(x[1], 2.0, 1e-12, label + " x1");
    };
    solve(4.0, 1.0, 2.0, 3.0, "first factorization");
    expectTrue(ctx.stats.patternRebuild == 1 && ctx.stats.luFactorize == 1, "first factorization");
    solve(5.0, 1.0, 2.0, 4.0, "well-conditioned update");
    expectTrue(ctx.stats.patternRebuild == 1 && ctx.stats.luFactorize == 2, "value-only update reuses symbolic analysis");
    solve(1e-17, 1.0, 2.0, 1.0, "update that makes the old pivot unusable");
    expectTrue(ctx.stats.patternRebuild == 1 && ctx.stats.luFactorize == 3, "near-zero initial pivot is handled");
}

void testEveryCachedResponseChecksResidual() {
    using namespace ThermalSolverLinearDirect::detail;
    DirectTSolverContext ctx;
    std::ostringstream log;
    auto system = makeSpdSystem();
    system.A[0][1] = 0.; // fixed-temperature row, nonsymmetric
    std::vector<double> x(2);
    std::string method;
    const auto original = system.b;
    Eigen::VectorXd b(2);
    b << 1., 0.;
    expectTrue(solveSparseDirect(ctx, system, x, 1e-9, log, method, &b), "initial LU response");
    expectTrue(original == system.b, "response leaves the thermal RHS unchanged");
    expectNear(x[1], .25, 1e-12, "private RHS used for first solve");
    expectTrue(solveWithCachedFactorization(ctx, b, x, 1e-9, log, method), "first response");
    expectNear(x[0], .5, 1e-12, "first response room");
    expectNear(x[1], .25, 1e-12, "first response outlet");
    expectTrue(ctx.stats.luFactorize == 1, "response columns share one factorization");
    // A stale factor must fail even on the second RHS in the same pass.
    ctx.sparseLu.A.coeffRef(1,1) = 4.;
    b << 0., 1.;
    expectTrue(!solveWithCachedFactorization(ctx, b, x, 1e-9, log, method),
               "reject a stale LU on every RHS");
    expectNear(x[1], .25, 1e-12, "do not publish rejected response");
}

void testNegativeDefiniteResponse() {
    using namespace ThermalSolverLinearDirect::detail;
    DirectTSolverContext ctx;
    std::ostringstream log;
    auto s = makeSpdSystem();
    s.A = {{-2., 1.},{1., -2.}};
    std::vector<double> x(2);
    std::string method;
    expectTrue(solveSparseDirect(ctx, s, x, 1e-9, log, method) && method == "LDLT", "negative definite heat row");
    const auto factors = ctx.stats.cholFactorize;
    Eigen::VectorXd b(2);
    b << 0., -3.;
    expectTrue(solveWithCachedFactorization(ctx,b,x,1e-9,log,method) && method == "LDLT(cached)",
               "reuse successful LDLT only");
    expectTrue(ctx.stats.cholFactorize == factors && !ctx.sparseLu.factorized, "no extra factorization");
    expectNear(x[0], 1., 1e-12, "cached LDLT first");
    expectNear(x[1], 2., 1e-12, "cached LDLT second");
}

} // namespace

int main() {
    testCachedCholeskyFallsBackToLu();
    testFullCholeskyFallbackStillWorks();
    testLuValueUpdatesKeepAccuracy();
    testEveryCachedResponseChecksResidual();
    testNegativeDefiniteResponse();
    if (g_failures == 0) {
        std::cout << "[OK] test_thermal_direct_lu_fallback\n";
        return 0;
    }
    return 1;
}
