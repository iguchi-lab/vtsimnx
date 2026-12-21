#pragma once

#include <ceres/ceres.h>
#include <memory>

namespace ventilation {

// 圧力問題（Ceres::Problem に登録済みの残差ブロック）を、Ceres を呼ばずに
// Gauss–Newton 法（疎 QR、Armijo の後退直線探索）で解く。
// 最終的な合否は呼び出し側の物理収支判定が行う。ここは残差を下げるだけ。
struct PressureNewtonResult {
    bool finished = false;      // 残差が residualTol 以下に下がった
    bool roundoffCandidate = false; // NOT finished; retained for independent physical fallback check only
    bool usable = false;        // この問題を扱えた（損失関数・多次元ブロックなし）
    int iterations = 0;         // Newton ステップ数
    double initialCost = 0.0;   // ½‖r‖²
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
    bool returnRoundoffCandidate = false; // opt-in for the existing physical fallback, never changes residualTol
};

// One cache per immutable problem structure. Parameter values and numerical
// derivatives may change. Recreate before modifying blocks or their ownership.
class PressureNewtonCache {
public:
    explicit PressureNewtonCache(ceres::Problem& problem);
    ~PressureNewtonCache();
    PressureNewtonResult solve(const PressureNewtonOptions& options);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 失敗時は復元する。returnRoundoffCandidate により明示された場合だけ
// roundoffCandidate=true の未達点を返す。呼出側が独立検証し、棄却時に復元する。
PressureNewtonResult solvePressureNewton(ceres::Problem& problem, const PressureNewtonOptions& options);

} // namespace ventilation
