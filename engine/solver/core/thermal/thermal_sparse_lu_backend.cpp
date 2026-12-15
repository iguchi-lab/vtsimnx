#include "core/thermal/thermal_sparse_lu_backend.h"

#include "utils/utils.h"

#include <cstdlib>

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
#include <klu.h>
#endif

namespace ThermalSolverLinearDirect::detail {

namespace {

constexpr const char* kLuBackendEnv = "VTSIMNX_THERMAL_DIRECT_LU";

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
void clearKluNumeric(KluCache& klu) {
    if (klu.numeric != nullptr) {
        klu_free_numeric(&klu.numeric, &klu.common);
        klu.numeric = nullptr;
    }
    klu.factorized = false;
    klu.refactored = false;
}

bool ensureKluPattern(KluCache& klu,
                      const Eigen::SparseMatrix<double>& A,
                      int n,
                      size_t nnz,
                      std::uint64_t patternHash,
                      std::ostream& logFile) {
    const bool needAnalyze = (!klu.analyzed) || (klu.n != n) || (klu.nnz != nnz) ||
                             (klu.patternHash != patternHash);
    if (!needAnalyze) return true;

    clearThermalKluCache(klu);
    klu.n = n;
    klu.nnz = nnz;
    klu.patternHash = patternHash;
    klu.symbolic = klu_analyze(n,
                               const_cast<int*>(A.outerIndexPtr()),
                               const_cast<int*>(A.innerIndexPtr()),
                               &klu.common);
    if (klu.symbolic == nullptr) {
        writeDomainLog(logFile, "熱", "[ERROR] DirectT: KLU analyze に失敗");
        return false;
    }
    klu.analyzed = true;
    return true;
}

bool factorizeWithKlu(KluCache& klu,
                      const Eigen::SparseMatrix<double>& A,
                      std::uint64_t valueHash,
                      std::ostream& logFile) {
    if (!klu.analyzed) return false;
    if (klu.factorized && klu.valueHash == valueHash) return true;

    // 同じパターンで値だけ変わったときは、前回のピボット順のまま値を入れ直す（klu_refactor）。
    // 前回の順序では条件が悪いときは、ピボット選択からやり直す。
    if (klu.numeric != nullptr) {
        constexpr double kMinRefactorRcond = 1e-12;
        if (klu_refactor(const_cast<int*>(A.outerIndexPtr()),
                         const_cast<int*>(A.innerIndexPtr()),
                         const_cast<double*>(A.valuePtr()),
                         klu.symbolic,
                         klu.numeric,
                         &klu.common) &&
            klu.common.status == KLU_OK &&
            klu_rcond(klu.symbolic, klu.numeric, &klu.common) &&
            klu.common.rcond >= kMinRefactorRcond) {
            klu.factorized = true;
            klu.refactored = true;
            klu.valueHash = valueHash;
            return true;
        }
        clearKluNumeric(klu);
    }
    klu.numeric = klu_factor(const_cast<int*>(A.outerIndexPtr()),
                             const_cast<int*>(A.innerIndexPtr()),
                             const_cast<double*>(A.valuePtr()),
                             klu.symbolic,
                             &klu.common);
    if (klu.numeric == nullptr) {
        writeDomainLog(logFile, "熱", "[ERROR] DirectT: KLU 因子分解に失敗（特異/悪条件）");
        return false;
    }
    klu.factorized = true;
    klu.valueHash = valueHash;
    return true;
}

bool solveWithKlu(KluCache& klu,
                  const Eigen::VectorXd& b,
                  Eigen::VectorXd& sol,
                  std::ostream& logFile) {
    if (!klu.analyzed || !klu.factorized) return false;
    sol = b;
    const int ok = klu_solve(klu.symbolic, klu.numeric, klu.n, 1, sol.data(), &klu.common);
    if (ok == 0) {
        writeDomainLog(logFile, "熱", "[ERROR] DirectT: KLU solve に失敗");
        return false;
    }
    return true;
}
#endif

} // namespace

bool resolveThermalLuBackendPreference(DirectTSolverContext& ctx, std::ostream& logFile) {
    if (ctx.luBackendState >= 0) return ctx.luBackendState == 1;

    const char* env = std::getenv(kLuBackendEnv);
    const std::string requested = (env != nullptr) ? std::string(env) : std::string();
    const bool forceLu = (requested == "lu" || requested == "LU" || requested == "eigen" ||
                          requested == "EIGEN" || requested == "sparselu" || requested == "SPARSELU");
    const bool forceKlu = (requested == "klu" || requested == "KLU");
    if (forceLu) {
        ctx.luBackendState = 0;
        writeDomainLog(logFile, "熱", "[INFO] DirectT: LU backend=Eigen::SparseLU (forced by env)");
        return false;
    }

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
    if (!requested.empty() && !forceKlu) {
        ctx.luBackendState = 1;
        writeDomainLog(logFile, "熱", "[WARN] DirectT: 不明な LU backend env。既定 KLU を使用");
        return true;
    }
    ctx.luBackendState = 1;
    writeDomainLog(logFile, "熱", "[INFO] DirectT: LU backend=KLU");
    return true;
#else
    ctx.luBackendState = 0;
    if (forceKlu) {
        writeDomainLog(logFile, "熱", "[WARN] DirectT: KLU 不可のため Eigen::SparseLU へフォールバック");
    } else {
        writeDomainLog(logFile, "熱", "[INFO] DirectT: LU backend=Eigen::SparseLU (KLU なし)");
    }
    return false;
#endif
}

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
void clearThermalKluNumeric(KluCache& klu) {
    clearKluNumeric(klu);
}

void clearThermalKluCache(KluCache& klu) {
    clearKluNumeric(klu);
    if (klu.symbolic != nullptr) {
        klu_free_symbolic(&klu.symbolic, &klu.common);
        klu.symbolic = nullptr;
    }
    klu.analyzed = false;
    klu.n = 0;
    klu.nnz = 0;
    klu.patternHash = 0;
    klu.valueHash = 0;
    klu_defaults(&klu.common);
}
#endif

ThermalSparseLuBackend::ThermalSparseLuBackend(DirectTSolverContext& ctx,
                                               std::ostream& logFile,
                                               bool& useKluBackend)
    : logFile_(logFile),
      useKluBackend_(useKluBackend),
      sparseLu_(ctx.sparseLu),
      stats_(ctx.stats)
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
      ,
      klu_(ctx.klu)
#endif
{
}

void ThermalSparseLuBackend::ensureEigenSparseLuAnalyzed(SparseLUCache& sparseLu) {
    if (sparseLu.eigenAnalyzed) return;
    sparseLu.solver.analyzePattern(sparseLu.A);
    sparseLu.eigenAnalyzed = true;
}

void ThermalSparseLuBackend::fallbackToEigen(const std::string& logScope, const char* stageLabel) {
    writeDomainLog(logFile_,
                   "熱",
                   "[WARN] " + logScope + ": fallback to Eigen::SparseLU after KLU " +
                       std::string(stageLabel) + " failure");
    useKluBackend_ = false;
}

bool ThermalSparseLuBackend::analyze(const Eigen::SparseMatrix<double>& A,
                                     int n,
                                     size_t nnz,
                                     std::uint64_t patternHash,
                                     const std::string& logScope) {
    if (useKluBackend_) {
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
        if (!ensureKluPattern(klu_, A, n, nnz, patternHash, logFile_)) {
            fallbackToEigen(logScope, "analyze");
        }
        if (useKluBackend_) {
            sparseLu_.analyzed = true;
            sparseLu_.eigenAnalyzed = false;
            return true;
        }
#else
        (void)logScope;
        sparseLu_.analyzed = false;
        sparseLu_.eigenAnalyzed = false;
        return false;
#endif
    }
    sparseLu_.solver.analyzePattern(A);
    sparseLu_.analyzed = true;
    sparseLu_.eigenAnalyzed = true;
    return true;
}

bool ThermalSparseLuBackend::factorize(const Eigen::SparseMatrix<double>& A,
                                       std::uint64_t valueHash,
                                       const std::string& logScope,
                                       const std::string& eigenFactorizeFailMsg) {
    if (useKluBackend_) {
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
        if (factorizeWithKlu(klu_, A, valueHash, logFile_)) return true;
        fallbackToEigen(logScope, "factorize");
#endif
    }
    ensureEigenSparseLuAnalyzed(sparseLu_);
    sparseLu_.solver.factorize(A);
    if (sparseLu_.solver.info() != Eigen::Success) {
        writeDomainLog(logFile_, "熱", eigenFactorizeFailMsg);
        return false;
    }
    return true;
}

bool ThermalSparseLuBackend::solve(const Eigen::VectorXd& b,
                                   Eigen::VectorXd& sol,
                                   const std::string& logScope,
                                   const std::string& eigenFactorizeFailMsg,
                                   const std::string& eigenSolveFailMsg) {
    if (useKluBackend_) {
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
        if (solveWithKlu(klu_, b, sol, logFile_)) return true;
        fallbackToEigen(logScope, "solve");
        sparseLu_.factorized = false;
#endif
    }
    if (!sparseLu_.factorized) {
        ++stats_.luFactorize;
        if (!factorize(sparseLu_.A, sparseLu_.valueHash, logScope, eigenFactorizeFailMsg)) return false;
        sparseLu_.factorized = true;
    }
    sol = sparseLu_.solver.solve(b);
    if (sparseLu_.solver.info() != Eigen::Success) {
        if (!eigenSolveFailMsg.empty()) writeDomainLog(logFile_, "熱", eigenSolveFailMsg);
        return false;
    }
    return true;
}

} // namespace ThermalSolverLinearDirect::detail