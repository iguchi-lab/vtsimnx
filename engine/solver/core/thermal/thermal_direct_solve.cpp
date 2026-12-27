#include "core/thermal/thermal_direct_internal.h"

namespace ThermalSolverLinearDirect::detail {

namespace {

using Factor = SparseCholeskyCache::Factor;

// A symmetric sparsity pattern does not imply A == A^T. Dirichlet/aircon
// constraint rows and directed advection commonly have asymmetric values.
// Cholesky reads only one triangle, so require exact coefficient symmetry;
// any roundoff asymmetry safely uses the general LU path.
bool hasSymmetricValues(const Eigen::SparseMatrix<double>& matrix) {
    for (int outer = 0; outer < matrix.outerSize(); ++outer) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(matrix, outer); it; ++it) {
            if (!std::isfinite(it.value()) || it.value() != matrix.coeff(it.col(), it.row())) {
                return false;
            }
        }
    }
    return true;
}

bool solveEigenLu(DirectTSolverContext& ctx, const Eigen::VectorXd& b, Eigen::VectorXd& sol,
                   std::ostream& logFile, const std::string& factorFailure,
                   const std::string& solveFailure) {
    auto& lu = ctx.sparseLu;
    if (!lu.analyzed) return false;
    if (!lu.factorized) {
        ++ctx.stats.luFactorize;
        lu.solver.factorize(lu.A);
        if (lu.solver.info() != Eigen::Success) {
            writeDomainLog(logFile, "熱", factorFailure);
            return false;
        }
        lu.factorized = true;
    }
    sol = lu.solver.solve(b);
    if (lu.solver.info() != Eigen::Success) {
        if (!solveFailure.empty()) writeDomainLog(logFile, "熱", solveFailure);
        return false;
    }
    return true;
}

// The solution and all response columns use the same residual check,
// including cached LU solves. Publish only a fully verified vector.
bool finishSolve(DirectTSolverContext& ctx, const Eigen::VectorXd& b, Eigen::VectorXd& sol,
                 std::vector<double>& x, double tolerance, std::ostream& log,
                 std::string& method, bool cholesky, bool cached) {
    if (!b.allFinite() || !sol.allFinite()) return false;
    const double limit = std::max(1., b.cwiseAbs().maxCoeff()) * tolerance * 10.;
    const auto residual = [&]() {
        const Eigen::VectorXd r = ctx.sparseLu.A * sol - b;
        return r.allFinite() ? r.cwiseAbs().maxCoeff() : std::numeric_limits<double>::infinity();
    };
    double error = residual();
    if (cholesky && std::isfinite(error) && error > limit) {
        writeDomainLog(log, "熱", "[WARN] DirectT: retry with LU due to large residual after Cholesky");
        ctx.chol.factor = Factor::None;
        if (!solveEigenLu(ctx, b, sol, log, "[ERROR] DirectT: LU retry factorization failed",
                         "[ERROR] DirectT: LU retry solve failed") || !sol.allFinite()) return false;
        method = cached ? "LU(cached-fallback)" : "LU(fallback)";
        error = residual();
    }
    if (!std::isfinite(error) || !(error <= limit)) {
        std::ostringstream message;
        message << "[ERROR] DirectT: residual too large: max|Ax-b|=" << std::scientific
                << std::setprecision(6) << error << " > tol=" << limit
                << " (thermalLinearResidualRelativeTolerance=" << tolerance << ", method=" << method << ")";
        writeDomainLog(log, "熱", message.str());
        return false;
    }
    x.assign(sol.data(), sol.data() + sol.size());
    return true;
}

bool mapSparseValues(SparseLUCache& sparseLu, const LinearSystem& system, size_t n) {
    // valuePtr mapping (row-wise)
    sparseLu.valuePtrIndexByRow.assign(n, {});
    std::vector<std::vector<std::pair<int, int>>> rowEntries(n);
    for (size_t r = 0; r < n; ++r) rowEntries[r].reserve(system.colIndices[r].size());
    double* base = sparseLu.A.valuePtr();
    for (int outer = 0; outer < sparseLu.A.outerSize(); ++outer) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(sparseLu.A, outer); it; ++it) {
            const int r = it.row();
            const int c = it.col();
            const int p = static_cast<int>(&it.valueRef() - base);
            if (r >= 0 && r < static_cast<int>(n)) rowEntries[static_cast<size_t>(r)].emplace_back(c, p);
        }
    }
    for (size_t r = 0; r < n; ++r) {
        auto& entries = rowEntries[r];
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        const auto& cols = system.colIndices[r];
        sparseLu.valuePtrIndexByRow[r].assign(cols.size(), -1);
        size_t j = 0;
        for (size_t k = 0; k < cols.size(); ++k) {
            const int col = cols[k];
            while (j < entries.size() && entries[j].first < col) ++j;
            if (j == entries.size() || entries[j].first != col) return false;
            sparseLu.valuePtrIndexByRow[r][k] = entries[j].second;
        }
    }
    return true;
}

bool solveCholesky(DirectTSolverContext& ctx, const Eigen::VectorXd& b, Eigen::VectorXd& sol,
                   std::string& methodLabel, bool refactor) {
    auto& chol = ctx.chol;
    auto attempt = [&](auto& solver, Factor kind, const char* label) {
        if (!refactor && chol.factor != kind) return false;
        if (refactor) {
            ++ctx.stats.cholFactorize;
            solver.factorize(ctx.sparseLu.A);
            if (solver.info() != Eigen::Success) return false;
        }
        sol = solver.solve(b);
        if (solver.info() != Eigen::Success) return false;
        chol.factor = kind;
        chol.valueHash = ctx.sparseLu.valueHash;
        methodLabel = label;
        if (!refactor) methodLabel += "(cached)";
        return true;
    };
    return attempt(chol.llt, Factor::LLT, "LLT") || attempt(chol.ldlt, Factor::LDLT, "LDLT");
}

} // namespace

bool solveSparseDirect(DirectTSolverContext& ctx,
                       const LinearSystem& system,
                       std::vector<double>& x,
                       double tolerance,
                       std::ostream& logFile,
                       std::string& methodLabel,
                       const Eigen::VectorXd* responseRhs) {
    using thermal_linear_utils::hashDoubleBits;
    using thermal_linear_utils::isSymmetricPatternByCols;

    auto& sparseLu = ctx.sparseLu;
    auto& chol = ctx.chol;
    auto& stats = ctx.stats;

    const size_t n = x.size();
    if (n == 0) return true;

    const size_t nnz = system.nnz;
    const std::uint64_t patternHash = system.patternHash;

    Eigen::VectorXd assembled;
    if (!responseRhs) assembled = Eigen::Map<const Eigen::VectorXd>(system.b.data(), system.b.size());
    const auto& b = responseRhs ? *responseRhs : assembled;
    if (b.size() != static_cast<Eigen::Index>(n)) return false;

    const bool needRebuildPattern = (!sparseLu.analyzed) ||
                                   (sparseLu.n != static_cast<int>(n)) ||
                                   (sparseLu.nnz != nnz) ||
                                   (sparseLu.patternHash != patternHash);

    if (needRebuildPattern) {
        ++stats.patternRebuild;
        sparseLu.analyzed = false;
        sparseLu.n = static_cast<int>(n);
        sparseLu.nnz = nnz;
        sparseLu.patternHash = patternHash;
        sparseLu.factorized = false;
        sparseLu.valueHash = 0;
        sparseLu.valuePtrIndexByRow.clear();
        sparseLu.A.resize(0, 0);

        sparseLu.solver.~SparseLU();
        new (&sparseLu.solver) Eigen::SparseLU<Eigen::SparseMatrix<double>>();

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(nnz);
        std::uint64_t valueHash = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto& cols = system.colIndices[i];
            const auto& vals = system.A[i];
            for (size_t k = 0; k < cols.size(); ++k) {
                triplets.emplace_back(static_cast<int>(i), cols[k], vals[k]);
                valueHash = hashDoubleBits(valueHash, vals[k]);
            }
        }
        sparseLu.A = Eigen::SparseMatrix<double>(static_cast<int>(n), static_cast<int>(n));
        sparseLu.A.setFromTriplets(triplets.begin(), triplets.end());
        sparseLu.A.makeCompressed();

        if (!mapSparseValues(sparseLu, system, n)) {
            writeDomainLog(logFile, "熱", "[ERROR] DirectT: valuePtrIndexByRow の構築に失敗（パターン不一致）。停止します。");
            sparseLu.analyzed = false;
            sparseLu.factorized = false;
            sparseLu.valueHash = 0;
            sparseLu.valuePtrIndexByRow.clear();
            chol.analyzed = false;
            chol.factor = Factor::None;
            return false;
        }

        sparseLu.solver.analyzePattern(sparseLu.A);
        sparseLu.analyzed = true;
        sparseLu.valueHash = valueHash;

        chol.analyzed = false;
        chol.factor = Factor::None;
        chol.patternSymmetric = isSymmetricPatternByCols(system.colIndices);
    } else {
        std::uint64_t valueHash = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto& vals = system.A[i];
            for (size_t k = 0; k < vals.size(); ++k) {
                const int p = sparseLu.valuePtrIndexByRow[i][k];
                if (p < 0) return false;
                sparseLu.A.valuePtr()[p] = vals[k];
                valueHash = hashDoubleBits(valueHash, vals[k]);
            }
        }
        if (sparseLu.valueHash != valueHash) {
            sparseLu.factorized = false;
            sparseLu.valueHash = valueHash;
            chol.factor = Factor::None;
        }
    }

    const bool symmetricCandidate = chol.patternSymmetric && hasSymmetricValues(sparseLu.A);
    Eigen::VectorXd sol;
    bool cholesky = false;

    if (symmetricCandidate) {
        const bool needAnalyze = (!chol.analyzed) ||
                                 (chol.n != static_cast<int>(n)) ||
                                 (chol.nnz != nnz) ||
                                 (chol.patternHash != patternHash);
        if (needAnalyze) {
            chol.analyzed = false;
            chol.n = static_cast<int>(n);
            chol.nnz = nnz;
            chol.patternHash = patternHash;
            chol.factor = Factor::None;
            chol.valueHash = 0;
            chol.llt.analyzePattern(sparseLu.A);
            chol.ldlt.analyzePattern(sparseLu.A);
            chol.analyzed = true;
        }

        cholesky = solveCholesky(ctx, b, sol, methodLabel,
                               !chol.ready() || chol.valueHash != sparseLu.valueHash);
    }

    if (!cholesky) {
        if (!solveEigenLu(ctx, b, sol, logFile,
                          "[ERROR] DirectT: LU 因子分解に失敗（特異/悪条件）",
                          "[ERROR] DirectT: LU solve に失敗")) {
            return false;
        }
        methodLabel = "LU";
    }

    return finishSolve(ctx, b, sol, x, tolerance, logFile, methodLabel, cholesky, false);
}

bool solveWithCachedFactorization(DirectTSolverContext& ctx,
                                  const Eigen::VectorXd& b,
                                  std::vector<double>& x,
                                  double tolerance,
                                  std::ostream& logFile,
                                  std::string& methodLabel) {
    auto& sparseLu = ctx.sparseLu;
    auto& chol = ctx.chol;
    const size_t n = x.size();
    if (n == 0) return true;

    Eigen::VectorXd sol;
    if (!sparseLu.analyzed || sparseLu.n != static_cast<int>(n) || b.size() != sparseLu.n)
        return false;
    const bool cholesky = chol.analyzed && chol.ready() && chol.patternSymmetric &&
                          solveCholesky(ctx, b, sol, methodLabel, false);
    if (!cholesky) {
        const bool reuse = sparseLu.factorized;
        if (!solveEigenLu(ctx, b, sol, logFile, "[WARN] DirectT cached: LU factorize failed",
                          "[WARN] DirectT cached: LU solve failed")) return false;
        methodLabel = reuse ? "LU(cached)" : "LU(cached-refactor)";
    }
    return finishSolve(ctx, b, sol, x, tolerance, logFile, methodLabel, cholesky, true);
}

} // namespace ThermalSolverLinearDirect::detail