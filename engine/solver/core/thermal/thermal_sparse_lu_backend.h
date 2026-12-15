#pragma once

#include "core/thermal/thermal_direct_internal.h"

#include <eigen3/Eigen/Sparse>
#include <ostream>
#include <string>

namespace ThermalSolverLinearDirect::detail {

/** VTSIMNX_THERMAL_DIRECT_LU とビルド設定から KLU 優先かを解決し ctx.luBackendState を埋める。 */
bool resolveThermalLuBackendPreference(DirectTSolverContext& ctx, std::ostream& logFile);

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
void clearThermalKluCache(KluCache& klu);
/** 数値分解だけを捨てる（次の分解はピボット選択からやり直す）。記号解析は残す。 */
void clearThermalKluNumeric(KluCache& klu);
#endif

/** KLU / Eigen::SparseLU を analyze・factorize・solve の共通 API で扱い、失敗時は一箇所で Eigen へ落とす。 */
class ThermalSparseLuBackend {
public:
    ThermalSparseLuBackend(DirectTSolverContext& ctx, std::ostream& logFile, bool& useKluBackend);

    bool analyze(const Eigen::SparseMatrix<double>& A,
                 int n,
                 size_t nnz,
                 std::uint64_t patternHash,
                 const std::string& logScope);

    /** 成功時は sparseLu.factorized は未設定（呼び出し側が従来どおり立てる）。 */
    bool factorize(const Eigen::SparseMatrix<double>& A,
                   std::uint64_t valueHash,
                   const std::string& logScope,
                   const std::string& eigenFactorizeFailMsg);

    bool solve(const Eigen::VectorXd& b,
               Eigen::VectorXd& sol,
               const std::string& logScope,
               const std::string& eigenFactorizeFailMsg,
               const std::string& eigenSolveFailMsg);

    bool usingKlu() const { return useKluBackend_; }

private:
    void fallbackToEigen(const std::string& logScope, const char* stageLabel);

    static void ensureEigenSparseLuAnalyzed(SparseLUCache& sparseLu);

    std::ostream& logFile_;
    bool& useKluBackend_;
    SparseLUCache& sparseLu_;
    DirectTStats& stats_;
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
    KluCache& klu_;
#endif
};

} // namespace ThermalSolverLinearDirect::detail