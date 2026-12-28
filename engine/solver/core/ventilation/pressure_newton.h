#pragma once

#include "core/ventilation/newton_branches.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <limits>

namespace ventilation {

// Non-owning scalar problem view. Storage and evaluators must outlive the cache;
// rebuild the view/cache when the structure changes. Preserve source block order.
struct PressureNewtonParameter {
    double* value;
    int size = 1;
    bool constant = false;
};
struct PressureNewtonResidual {
    int size = 0;
    std::vector<double*> parameters;
    std::function<bool(double const* const*, double*, double**)> evaluate;
    const NewtonBalance* balance = nullptr;
    bool hasLoss = false;
};
struct PressureNewtonProblem {
    std::vector<PressureNewtonParameter> parameters;
    std::vector<PressureNewtonResidual> residuals;
};


// 圧力問題の非所有ビューを、外部ソルバーに依存せず
// Gauss–Newton 法（疎 QR、Armijo の後退直線探索）で解く。
// 最終的な合否は呼び出し側の物理収支判定が行う。ここは残差を下げるだけ。
struct PressureNewtonResult {
    bool finished = false;      // 残差が residualTol 以下に下がった
    bool candidateRetained = false; // unfinished iterate, never a convergence claim
    bool usable = false;        // この問題を扱えた（損失関数・多次元ブロックなし）
    int iterations = 0;         // Newton ステップ数
    double initialCost = std::numeric_limits<double>::infinity();   // ½‖r‖²
    double finalCost = 0.0;
    const char* reason = "";
    bool reusedLayout = false;
    int patternAnalyses = 0;
    int factorizations = 0;
    int valueUpdates = 0;  // Refilled the compressed matrix without rebuilding its structure.
};

struct PressureNewtonOptions {
    double residualTol = 0.0;   // max|r| の目標（物理許容値より小さくする）
    int maxIterations = 30;
    int maxBacktracks = 30;
    bool damped = false; // Levenberg–Marquardt fallback, same residual target
    bool retainFailedCandidate = false; // caller must continue solving or restore its original state
    int polishIterations = 1; // number of existing final LM iterations eligible for undamped polish
};

// One cache per immutable problem structure. Parameter values and numerical
// derivatives may change. Recreate before modifying blocks or their ownership.
class PressureNewtonCache {
public:
    explicit PressureNewtonCache(const PressureNewtonProblem& problem);
    ~PressureNewtonCache();
    PressureNewtonResult solve(const PressureNewtonOptions& options);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Failure restores the initial parameters unless explicitly retained for continuation.
PressureNewtonResult solvePressureNewton(const PressureNewtonProblem& problem, const PressureNewtonOptions& options);

// Ordinary solves may pass improved Newton values to LM. Coupling refinement
// may instead retain an unfinished LM candidate for the caller's physical audit.
// The caller supplies the remaining budget (after any coordinate sweeps).
template<class Solve>
PressureNewtonResult solvePressureStages(Solve solve, std::size_t budget,
                                         double tolerance, bool refineForCoupling) {
    PressureNewtonOptions options;
    options.residualTol = tolerance;
    options.maxIterations = static_cast<int>(std::min<std::size_t>(30, budget));
    options.retainFailedCandidate = !refineForCoupling;
    auto newton = solve(options);
    const auto spent = static_cast<std::size_t>(newton.iterations);
    if (!newton.usable || newton.finished || spent >= budget) return newton;

    options.maxIterations = static_cast<int>(std::min<std::size_t>(100, budget - spent));
    options.damped = true;
    if (!refineForCoupling) options.polishIterations = 3;
    options.retainFailedCandidate = refineForCoupling;
    auto lm = solve(options);
    lm.iterations += newton.iterations;
    return lm;
}

} // namespace ventilation
