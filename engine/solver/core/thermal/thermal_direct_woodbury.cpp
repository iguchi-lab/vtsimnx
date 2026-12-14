#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_sparse_lu_backend.h"

#include <eigen3/Eigen/Cholesky>

#include <iomanip>
#include <sstream>

namespace ThermalSolverLinearDirect::detail {

namespace {

constexpr int kMaxWoodburyRank = 64;

using RowDelta = std::vector<std::pair<int, double>>;

bool collectChangedRows(const SparseLUCache& sparseLu,
                        const LinearSystem& system,
                        std::vector<int>& rowIndices,
                        std::vector<RowDelta>& deltasByRow) {
    rowIndices.clear();
    deltasByRow.clear();
    if (sparseLu.valuesAtFactorize.size() != static_cast<size_t>(sparseLu.A.nonZeros())) return false;

    const size_t n = static_cast<size_t>(sparseLu.n);
    if (system.colIndices.size() != n) return false;
    const double* base = sparseLu.A.valuePtr();
    for (size_t r = 0; r < n; ++r) {
        RowDelta delta;
        const auto& ptrIdx = sparseLu.valuePtrIndexByRow[r];
        const auto& cols = system.colIndices[r];
        if (ptrIdx.size() != cols.size()) return false;
        for (size_t ki = 0; ki < ptrIdx.size(); ++ki) {
            const int p = ptrIdx[ki];
            if (p < 0) return false;
            const double d = base[p] - sparseLu.valuesAtFactorize[static_cast<size_t>(p)];
            if (d != 0.0) delta.emplace_back(cols[ki], d);
        }
        if (!delta.empty()) {
            rowIndices.push_back(static_cast<int>(r));
            deltasByRow.push_back(std::move(delta));
        }
    }
    return true;
}

double dotRowDelta(const RowDelta& delta, const Eigen::VectorXd& v) {
    double acc = 0.0;
    for (const auto& e : delta) acc += e.second * v[e.first];
    return acc;
}

bool checkResidual(const Eigen::SparseMatrix<double>& A,
                   const Eigen::VectorXd& sol,
                   const Eigen::VectorXd& b,
                   double scaledTol,
                   std::ostream& logFile,
                   const std::string& scope,
                   const std::string& methodLabel) {
    Eigen::VectorXd r = A * sol - b;
    const double maxResidual = (r.size() > 0) ? r.cwiseAbs().maxCoeff() : 0.0;
    if (!std::isfinite(maxResidual)) {
        writeDomainLog(logFile, "熱", "[ERROR] " + scope + ": Woodbury 残差が非有限");
        return false;
    }
    if (maxResidual > scaledTol) {
        std::ostringstream oss;
        oss << "[ERROR] " << scope << ": Woodbury residual too large: max|Ax-b|="
            << std::scientific << std::setprecision(6) << maxResidual
            << " > tol=" << scaledTol << " (method=" << methodLabel << ")";
        writeDomainLog(logFile, "熱", oss.str());
        return false;
    }
    return true;
}

} // namespace

bool isAirconSetOnlyCoeffSigChange(const CoeffSignatureBreakdown& prev,
                                   const CoeffSignatureBreakdown& cur) {
    if (prev.flowSig != cur.flowSig) return false;
    if (prev.enableSig != cur.enableSig) return false;
    if (prev.humidityXSig != cur.humidityXSig) return false;
    if (prev.airconOnSig == cur.airconOnSig && prev.setNodeActiveSig == cur.setNodeActiveSig) return false;
    return true;
}

bool syncSparseMatrixValuesFromSystem(SparseLUCache& sparseLu, const LinearSystem& system) {
    // Woodbury 用: A だけ現行係数へ更新する。valueHash は LU 基準（A0）のまま残す。
    // 成功時に valueHash を現行へ進め、失敗時は hash 不一致でフル再因子化へ落とす。
    const size_t n = system.colIndices.size();
    if (!sparseLu.analyzed || sparseLu.n != static_cast<int>(n)) return false;
    if (sparseLu.valuePtrIndexByRow.size() != n) return false;

    for (size_t i = 0; i < n; ++i) {
        const auto& vals = system.A[i];
        for (size_t k = 0; k < vals.size(); ++k) {
            const int p = sparseLu.valuePtrIndexByRow[i][k];
            if (p < 0) return false;
            sparseLu.A.valuePtr()[p] = vals[k];
        }
    }
    return true;
}

bool ensureLuFactorizeBaseForWoodbury(DirectTSolverContext& ctx, std::ostream& logFile) {
    auto& sparseLu = ctx.sparseLu;
    if (!sparseLu.analyzed || sparseLu.factorized) return sparseLu.factorized;
    bool useKluBackend = resolveThermalLuBackendPreference(ctx, logFile);
    ThermalSparseLuBackend lu(ctx, logFile, useKluBackend);
    ++ctx.stats.luFactorize;
    if (!lu.factorize(sparseLu.A,
                      sparseLu.valueHash,
                      "DirectT",
                      "[ERROR] DirectT: Woodbury lazy LU base factorize failed")) {
        return false;
    }
    sparseLu.factorized = true;
    captureSparseLuValuesAtFactorize(sparseLu);
    return true;
}

void captureSparseLuValuesAtFactorize(SparseLUCache& sparseLu) {
    const double* base = sparseLu.A.valuePtr();
    const int nnz = sparseLu.A.nonZeros();
    sparseLu.valuesAtFactorize.assign(base, base + nnz);
    sparseLu.woodburyActive = false;
}

bool solveSparseLuWoodbury(DirectTSolverContext& ctx,
                           const LinearSystem& system,
                           const Eigen::VectorXd& b,
                           Eigen::VectorXd& sol,
                           double tolerance,
                           std::ostream& logFile,
                           const std::string& scope,
                           std::string& methodLabel) {
    auto& sparseLu = ctx.sparseLu;
    auto& stats = ctx.stats;
    if (!sparseLu.analyzed || !sparseLu.factorized) return false;
    if (sparseLu.valuesAtFactorize.empty()) return false;

    std::vector<int> changedRows;
    std::vector<RowDelta> deltasByRow;
    if (!collectChangedRows(sparseLu, system, changedRows, deltasByRow)) return false;
    const int k = static_cast<int>(changedRows.size());
    if (k == 0) {
        bool useKluBackend = resolveThermalLuBackendPreference(ctx, logFile);
        ThermalSparseLuBackend lu(ctx, logFile, useKluBackend);
        if (!lu.solve(b, sol, scope, std::string(), "[ERROR] " + scope + ": LU solve に失敗")) return false;
        methodLabel = lu.usingKlu() ? "KLU(cached)" : "LU(cached)";
        return true;
    }
    if (k > kMaxWoodburyRank) {
        ++stats.woodburyFallback;
        return false;
    }

    bool useKluBackend = resolveThermalLuBackendPreference(ctx, logFile);
    ThermalSparseLuBackend lu(ctx, logFile, useKluBackend);

    Eigen::VectorXd H;
    if (!lu.solve(b, H, scope, std::string(), "[ERROR] " + scope + ": Woodbury base solve に失敗")) return false;

    const int n = sparseLu.n;
    Eigen::MatrixXd G(n, k);
    for (int j = 0; j < k; ++j) {
        Eigen::VectorXd ej = Eigen::VectorXd::Zero(n);
        ej[changedRows[j]] = 1.0;
        Eigen::VectorXd col;
        if (!lu.solve(ej, col, scope, std::string(), "[ERROR] " + scope + ": Woodbury column solve に失敗")) {
            ++stats.woodburyFallback;
            return false;
        }
        G.col(j) = col;
    }

    Eigen::MatrixXd M = Eigen::MatrixXd::Identity(k, k);
    Eigen::VectorXd VtH(k);
    for (int a = 0; a < k; ++a) {
        VtH[a] = dotRowDelta(deltasByRow[static_cast<size_t>(a)], H);
        for (int bc = 0; bc < k; ++bc) {
            M(a, bc) += dotRowDelta(deltasByRow[static_cast<size_t>(a)], G.col(bc));
        }
    }

    Eigen::LDLT<Eigen::MatrixXd> ldlt(M);
    if (ldlt.info() != Eigen::Success) {
        ++stats.woodburyFallback;
        return false;
    }
    const Eigen::VectorXd y = ldlt.solve(VtH);
    if (ldlt.info() != Eigen::Success) {
        ++stats.woodburyFallback;
        return false;
    }

    sol = H - G * y;
    const double bScale = (b.size() > 0) ? b.cwiseAbs().maxCoeff() : 0.0;
    const double scaledTol = std::max(1.0, bScale) * tolerance * 10.0;
    methodLabel = useKluBackend ? "KLU(Woodbury)" : "LU(Woodbury)";
    if (!checkResidual(sparseLu.A, sol, b, scaledTol, logFile, scope, methodLabel)) {
        ++stats.woodburyFallback;
        return false;
    }
    using thermal_linear_utils::hashDoubleBits;
    std::uint64_t valueHash = 0;
    const size_t nRows = static_cast<size_t>(sparseLu.n);
    for (size_t i = 0; i < nRows; ++i) {
        const auto& vals = system.A[i];
        for (double v : vals) valueHash = hashDoubleBits(valueHash, v);
    }
    sparseLu.valueHash = valueHash;
    sparseLu.woodburyActive = true;
    ++stats.solveWoodbury;
    return true;
}

} // namespace ThermalSolverLinearDirect::detail