#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_sparse_lu_backend.h"

namespace ThermalSolverLinearDirect::detail {

namespace {

constexpr const char* kDirectTScope = "DirectT";
constexpr const char* kDirectTCachedScope = "DirectT cached";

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

// 残差が大きい Cholesky 解を LU（KLU 有効時は KLU）で解き直し、残差を検査する。
// 最初の求解とキャッシュ再利用の両方がこれを使う。Cholesky で解けた行列は LU を
// 分解していないので、未分解ならここで分解する（キャッシュ側で分解を前提にしない）。
bool retrySolveWithLu(DirectTSolverContext& ctx,
                      const Eigen::VectorXd& b,
                      double scaledTol,
                      bool& useKluBackend,
                      Eigen::VectorXd& outSol,
                      std::ostream& logFile,
                      const std::string& scope) {
    auto& sparseLu = ctx.sparseLu;
    auto& stats = ctx.stats;
    if (!sparseLu.analyzed) return false;

    ThermalSparseLuBackend lu(ctx, logFile, useKluBackend);
    Eigen::VectorXd sol2;
    if (!sparseLu.factorized) {
        ++stats.luFactorize;
        if (!lu.factorize(sparseLu.A,
                          sparseLu.valueHash,
                          scope,
                          "[ERROR] " + scope + ": LU 因子分解に失敗（再試行）")) {
            return false;
        }
        sparseLu.factorized = true;
        captureSparseLuValuesAtFactorize(sparseLu);
    }
    if (!lu.solve(b,
                  sol2,
                  scope,
                  "[ERROR] " + scope + ": LU 因子分解に失敗（再試行フォールバック）",
                  "[ERROR] " + scope + ": LU solve に失敗（再試行）")) {
        return false;
    }
    Eigen::VectorXd r2 = sparseLu.A * sol2 - b;
    const double maxResidual2 = (r2.size() > 0) ? r2.cwiseAbs().maxCoeff() : 0.0;
    if (!std::isfinite(maxResidual2)) {
        writeDomainLog(logFile, "熱", "[ERROR] " + scope + ": LU 再試行残差が非有限");
        return false;
    }
    if (maxResidual2 > scaledTol) {
        std::ostringstream oss2;
        oss2 << "--------疎直接法(" << scope << "): LU retry residual still large: max|Ax-b|="
             << std::scientific << std::setprecision(6) << maxResidual2
             << " > tol=" << scaledTol;
        writeDomainLog(logFile, "熱", oss2.str());
        return false;
    }
    outSol = std::move(sol2);
    return true;
}

} // namespace

bool solveSparseDirect(DirectTSolverContext& ctx,
                       const LinearSystem& system,
                       std::vector<double>& x,
                       double tolerance,
                       std::ostream& logFile,
                       std::string& methodLabel) {
    using thermal_linear_utils::fnv1a64_update;
    using thermal_linear_utils::hashDoubleBits;
    using thermal_linear_utils::isSymmetricPatternByCols;

    auto& sparseLu = ctx.sparseLu;
    auto& chol = ctx.chol;
    auto& stats = ctx.stats;
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
    auto& klu = ctx.klu;
#endif

    const size_t n = x.size();
    if (n == 0) return true;

    size_t nnz = 0;
    for (size_t i = 0; i < n; ++i) nnz += system.colIndices[i].size();

    std::uint64_t patternHash = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& cols = system.colIndices[i];
        for (size_t k = 0; k < cols.size(); ++k) {
            patternHash = fnv1a64_update(patternHash,
                                         (static_cast<std::uint64_t>(i) << 32) ^ static_cast<std::uint64_t>(cols[k]));
        }
    }

    Eigen::VectorXd b(static_cast<int>(n));
    for (size_t i = 0; i < n; ++i) b[static_cast<int>(i)] = system.b[i];
    bool useKluBackend = resolveThermalLuBackendPreference(ctx, logFile);
    ThermalSparseLuBackend luBackend(ctx, logFile, useKluBackend);

    const bool needRebuildPattern = (!sparseLu.analyzed) ||
                                   (sparseLu.n != static_cast<int>(n)) ||
                                   (sparseLu.nnz != nnz) ||
                                   (sparseLu.patternHash != patternHash);

    if (needRebuildPattern) {
        ++stats.patternRebuild;
        sparseLu.analyzed = false;
        sparseLu.eigenAnalyzed = false;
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
                if (j < entries.size() && entries[j].first == col) sparseLu.valuePtrIndexByRow[r][k] = entries[j].second;
            }
        }
        bool mappingOk = true;
        for (size_t r = 0; r < n && mappingOk; ++r) {
            for (int p : sparseLu.valuePtrIndexByRow[r]) {
                if (p < 0) { mappingOk = false; break; }
            }
        }
        if (!mappingOk) {
            writeDomainLog(logFile, "熱", "[ERROR] DirectT: valuePtrIndexByRow の構築に失敗（パターン不一致）。停止します。");
            sparseLu.analyzed = false;
            sparseLu.eigenAnalyzed = false;
            sparseLu.factorized = false;
            sparseLu.valueHash = 0;
            sparseLu.valuePtrIndexByRow.clear();
            chol.analyzed = false;
            chol.factorized = false;
            return false;
        }

        if (useKluBackend) {
            if (!luBackend.analyze(sparseLu.A, static_cast<int>(n), nnz, patternHash, kDirectTScope)) {
                return false;
            }
        } else {
            luBackend.analyze(sparseLu.A, static_cast<int>(n), nnz, patternHash, kDirectTScope);
        }
        sparseLu.valueHash = valueHash;

        chol.analyzed = false;
        chol.factorized = false;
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
            sparseLu.woodburyActive = false;
            sparseLu.valuesAtFactorize.clear();
            chol.factorized = false;
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
            klu.factorized = false;
#endif
        }
    }

    const bool symmetricCandidate = chol.patternSymmetric && hasSymmetricValues(sparseLu.A);
    Eigen::VectorXd sol;
    bool solved = false;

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
            chol.factorized = false;
            chol.valueHash = 0;
            chol.llt.analyzePattern(sparseLu.A);
            chol.ldlt.analyzePattern(sparseLu.A);
            chol.analyzed = true;
        }

        if (!chol.factorized || chol.valueHash != sparseLu.valueHash) {
            ++stats.cholFactorize;
            chol.llt.factorize(sparseLu.A);
            if (chol.llt.info() == Eigen::Success) {
                chol.factorized = true;
                chol.valueHash = sparseLu.valueHash;
                sol = chol.llt.solve(b);
                if (chol.llt.info() == Eigen::Success) {
                    solved = true;
                    methodLabel = "LLT";
                }
            } else {
                writeDomainLog(logFile, "熱", "[ERROR] DirectT: LLT 因子分解に失敗（非SPD/悪条件）");
            }
            if (!solved) {
                ++stats.cholFactorize;
                chol.ldlt.factorize(sparseLu.A);
                if (chol.ldlt.info() == Eigen::Success) {
                    chol.factorized = true;
                    chol.valueHash = sparseLu.valueHash;
                    sol = chol.ldlt.solve(b);
                    if (chol.ldlt.info() == Eigen::Success) {
                        solved = true;
                        methodLabel = "LDLT";
                    }
                } else {
                    writeDomainLog(logFile, "熱", "[ERROR] DirectT: LDLT 因子分解に失敗（非SPD/不定/悪条件）");
                }
            }
            if (!solved) {
                chol.factorized = false;
                chol.patternSymmetric = false;
            }
        } else {
            sol = chol.llt.solve(b);
            if (chol.llt.info() == Eigen::Success) {
                solved = true;
                methodLabel = "LLT(cached)";
            } else {
                sol = chol.ldlt.solve(b);
                if (chol.ldlt.info() == Eigen::Success) {
                    solved = true;
                    methodLabel = "LDLT(cached)";
                }
            }
        }
    }

    if (!solved) {
        if (!sparseLu.factorized) {
            ++stats.luFactorize;
            if (!luBackend.factorize(sparseLu.A,
                                     sparseLu.valueHash,
                                     kDirectTScope,
                                     "[ERROR] DirectT: LU 因子分解に失敗（特異/悪条件）")) {
                return false;
            }
            sparseLu.factorized = true;
            captureSparseLuValuesAtFactorize(sparseLu);
        }
        if (!luBackend.solve(b,
                             sol,
                             kDirectTScope,
                             "[ERROR] DirectT: LU 因子分解に失敗（フォールバック経路）",
                             "[ERROR] DirectT: LU solve に失敗")) {
            return false;
        }
        methodLabel = luBackend.usingKlu() ? "KLU" : "LU";
    }

    // 残差チェック:
    // これまで max(|Ax-b|) を「絶対値」で判定していたが、
    // 系のスケール（b や A の係数）が大きい/小さいケースで過剰に厳しくなる。
    // tolerance は simulation.tolerance.thermal（収束判定にも使う）で、実務上は相対誤差が欲しい。
    // そこで b のスケール（max|b|）で正規化した閾値を併用する。
    Eigen::VectorXd r = sparseLu.A * sol - b;
    const double maxResidual = (r.size() > 0) ? r.cwiseAbs().maxCoeff() : 0.0;
    if (!std::isfinite(maxResidual)) {
        writeDomainLog(logFile, "熱", "[ERROR] DirectT: 残差が非有限");
        return false;
    }
    const double bScale = (b.size() > 0) ? b.cwiseAbs().maxCoeff() : 0.0;
    const double scaledTol = std::max(1.0, bScale) * tolerance * 10.0;
    if (maxResidual > scaledTol) {
        // 重要:
        // 対称候補として LLT/LDLT が「成功」しても、数値誤差で残差が大きいことがある。
        // その場合、より頑健な LU にフォールバックすると収束するケースがある（aircon無しで顕在化しやすい）。
        const bool usedCholesky =
            (methodLabel.rfind("LLT", 0) == 0) || (methodLabel.rfind("LDLT", 0) == 0);

        bool fallbackOk = false;
        if (usedCholesky) {
            writeDomainLog(logFile, "熱", "[WARN] DirectT: retry with LU due to large residual after Cholesky");
            Eigen::VectorXd sol2;
            fallbackOk = retrySolveWithLu(ctx, b, scaledTol, useKluBackend, sol2, logFile, kDirectTScope);
            if (fallbackOk) {
                sol = std::move(sol2);
                methodLabel = useKluBackend ? "KLU(fallback)" : "LU(fallback)";
            }
        }

        std::ostringstream oss;
        oss << "[ERROR] DirectT: residual too large: max|Ax-b|="
            << std::scientific << std::setprecision(6) << maxResidual
            << " > tol=" << scaledTol
            << " (thermalLinearResidualRelativeTolerance=" << tolerance
            << ", bScale=" << bScale
            << ", method=" << methodLabel << ")";
        writeDomainLog(logFile, "熱", oss.str());
        // LU で解き直せたときだけ継続する
        if (!fallbackOk) return false;
    }

    for (size_t i = 0; i < n; ++i) {
        const double v = sol[static_cast<int>(i)];
        if (!std::isfinite(v)) {
            writeDomainLog(logFile, "熱", "[ERROR] DirectT: 解に NaN/Inf を含む");
            return false;
        }
        x[i] = v;
    }
    return true;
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
    bool useKluBackend = resolveThermalLuBackendPreference(ctx, logFile);
    ThermalSparseLuBackend luBackend(ctx, logFile, useKluBackend);

    Eigen::VectorXd sol;
    bool ok = false;

    if (!sparseLu.woodburyActive && chol.analyzed && chol.factorized && chol.patternSymmetric) {
        sol = chol.llt.solve(b);
        if (chol.llt.info() == Eigen::Success) {
            ok = true;
            methodLabel = "LLT(cached)";
        } else {
            sol = chol.ldlt.solve(b);
            if (chol.ldlt.info() == Eigen::Success) {
                ok = true;
                methodLabel = "LDLT(cached)";
            }
        }
    }
    if (!ok && sparseLu.analyzed && sparseLu.factorized && sparseLu.woodburyActive) {
        ok = solveSparseLuWoodbury(ctx,
                                   ctx.system,
                                   b,
                                   sol,
                                   tolerance,
                                   logFile,
                                   kDirectTCachedScope,
                                   methodLabel);
        if (!ok) {
            // Woodbury 基準 LU は現行 A と一致しない。通常の cached LU solve は使えない。
            sparseLu.factorized = false;
            sparseLu.woodburyActive = false;
            sparseLu.valuesAtFactorize.clear();
            chol.factorized = false;
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
            ctx.klu.factorized = false;
#endif
        }
    }
    if (!ok && sparseLu.analyzed && sparseLu.factorized) {
        ok = luBackend.solve(b,
                             sol,
                             kDirectTCachedScope,
                             "[WARN] DirectT cached: LU factorize failed on fallback",
                             std::string());
        if (ok) {
            methodLabel = luBackend.usingKlu() ? "KLU(cached)" : "LU(cached)";
        }
    }
    if (!ok && sparseLu.analyzed && !sparseLu.factorized) {
        const double bScale = (b.size() > 0) ? b.cwiseAbs().maxCoeff() : 0.0;
        const double scaledTol = std::max(1.0, bScale) * tolerance * 10.0;
        ok = retrySolveWithLu(ctx, b, scaledTol, useKluBackend, sol, logFile, kDirectTCachedScope);
        if (ok) {
            methodLabel = useKluBackend ? "KLU(cached-refactor)" : "LU(cached-refactor)";
        }
    }
    if (!ok) return false;

    // cached 解の残差チェック:
    // 以前は間引いていたが、Cholesky系（LLT/LDLT）の cached 解が
    // timestep によって大残差になるケース（今回の再現）があるため、
    // LLT/LDLT の場合は毎回チェックして LU(cached) にフォールバックする。
    // LU(cached) の場合は従来どおり間引きでよい（性能優先）。
    const bool usedCholesky =
        (methodLabel.rfind("LLT", 0) == 0) || (methodLabel.rfind("LDLT", 0) == 0);
    const bool shouldCheckNow = usedCholesky || ((ctx.cachedResidualCheckCounter++ % 200) == 0);
    if (shouldCheckNow) {
        Eigen::VectorXd r = sparseLu.A * sol - b;
        const double maxResidual = (r.size() > 0) ? r.cwiseAbs().maxCoeff() : 0.0;
        if (!std::isfinite(maxResidual)) {
            writeDomainLog(logFile, "熱", "[WARN] DirectT cached: residual is not finite");
            return false;
        }
        const double bScale = (b.size() > 0) ? b.cwiseAbs().maxCoeff() : 0.0;
        const double scaledTol = std::max(1.0, bScale) * tolerance * 10.0;
        if (maxResidual > scaledTol) {
            bool fallbackOk = false;
            if (usedCholesky) {
                writeDomainLog(logFile, "熱", "[WARN] DirectT cached: retry with LU(cached) due to large residual after Cholesky");
                Eigen::VectorXd sol2;
                fallbackOk = retrySolveWithLu(ctx, b, scaledTol, useKluBackend, sol2, logFile, kDirectTCachedScope);
                if (fallbackOk) {
                    sol = std::move(sol2);
                    methodLabel = useKluBackend ? "KLU(cached-fallback)" : "LU(cached-fallback)";
                }
            }

            std::ostringstream oss;
            oss << "[ERROR] DirectT cached: residual too large: max|Ax-b|="
                << std::scientific << std::setprecision(6) << maxResidual
                << " > tol=" << scaledTol
                << " (thermalLinearResidualRelativeTolerance=" << tolerance
                << ", bScale=" << bScale
                << ", method=" << methodLabel << ")";
            writeDomainLog(logFile, "熱", oss.str());
            if (!fallbackOk) return false;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        const double v = sol[static_cast<int>(i)];
        if (!std::isfinite(v)) {
            writeDomainLog(logFile, "熱", "[WARN] DirectT cached: solution contains NaN/Inf");
            return false;
        }
        x[i] = v;
    }
    (void)logFile; // keep signature; log throttled by caller
    return true;
}

void resetOptionalDirectSolverCaches(DirectTSolverContext& ctx) {
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
    clearThermalKluCache(ctx.klu);
#else
    (void)ctx;
#endif
}

} // namespace ThermalSolverLinearDirect::detail