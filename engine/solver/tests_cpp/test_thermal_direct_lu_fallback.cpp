#include <cmath>
#include <iostream>
#include <sstream>
#include <string>

#include "core/thermal/thermal_direct_internal.h"

// DirectT: Cholesky の解の残差が大きいとき、最初の求解でもキャッシュ再利用でも
// LU（KLU 有効時は KLU）へ切り替えて解けること。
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
    expectTrue(cachedMethod == "LU(cached-fallback)" || cachedMethod == "KLU(cached-fallback)",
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
    ctx.chol.factorized = true;
    std::vector<double> x2(2, 0.0);
    std::string method2;
    const bool ok = solveSparseDirect(ctx, system, x2, tolerance, log, method2);
    expectTrue(ok, "full solve falls back to LU (log=" + log.str() + ")");
    expectTrue(method2 == "LU(fallback)" || method2 == "KLU(fallback)",
               "full fallback label (method=" + method2 + ")");
    expectNear(x2[0], 1.0, 1e-12, "full fallback solution x0");
    expectNear(x2[1], 1.0, 1e-12, "full fallback solution x1");
}

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
// 値だけ変わった行列は前回のピボット順で分解し直す。その順序で条件が悪いときは、
// ピボット選択からやり直して正しい解を返す。
void testKluRefactorKeepsAccuracy() {
    using namespace ThermalSolverLinearDirect::detail;
    DirectTSolverContext ctx;
    ctx.luBackendState = 1;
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
    expectTrue(!ctx.klu.refactored, "first factorization selects pivots");
    solve(5.0, 1.0, 2.0, 4.0, "well-conditioned update");
    expectTrue(ctx.klu.refactored, "value-only update reuses the pivot order");
    solve(1e-17, 1.0, 2.0, 1.0, "update that makes the old pivot unusable");
    expectTrue(!ctx.klu.refactored, "unusable pivot order falls back to a fresh factorization");
}
#endif

} // namespace

int main() {
    testCachedCholeskyFallsBackToLu();
    testFullCholeskyFallbackStillWorks();
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
    testKluRefactorKeepsAccuracy();
#endif
    if (g_failures == 0) {
        std::cout << "[OK] test_thermal_direct_lu_fallback\n";
        return 0;
    }
    return 1;
}
