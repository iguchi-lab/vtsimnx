#pragma once

#include "../../vtsim_solver.h"
#include <cstdint>
#include <ostream>
#include <optional>
#include <string>

// 前方宣言
class ThermalNetwork;

namespace ThermalSolverLinearDirect {

namespace detail {
struct DirectTSolverContext;
}

// Share the exact equipment and flow eligibility with the capacity controller.
bool usesCoolingConstraint(ThermalNetwork& network, const std::string& key,
                           const SimulationConstants& constants);

// Fixed-flow room temperature with zero sensible lift at a direct RAC.
std::optional<double> racNeutralTemperature(ThermalNetwork& network, const std::string& key,
                                            const SimulationConstants& constants, std::ostream& log);

// Change in coil temperature lift per kelvin of setpoint at fixed flows.
std::optional<double> heatingLiftResponse(ThermalNetwork& network, const std::string& key,
                                          const SimulationConstants& constants);

struct DirectTCacheStats {
    std::uint64_t calls = 0;
    std::uint64_t coeffSigChanged = 0;
    std::uint64_t rhsPrecomputeRebuild = 0;
    std::uint64_t rhsOnlyBuild = 0;
    std::uint64_t fullBuild = 0;
    std::uint64_t solveCached = 0;
    std::uint64_t solveFull = 0;
    std::uint64_t solveWoodbury = 0;
    std::uint64_t luFactorize = 0;
};

// 熱計算（温度に関して線形を前提）を「絶対温度」AT=b の形で疎直接法で解く（LLT/LDLT/SparseLU）
void solveTemperaturesLinearDirect(
    ThermalNetwork& network,
    const SimulationConstants& constants,
    std::ostream& logFile);

// 明示コンテキスト版（並列化・テスト用）。ctx に LU/トポロジ/統計を保持する。
void solveTemperaturesLinearDirect(
    ThermalNetwork& network,
    const SimulationConstants& constants,
    std::ostream& logFile,
    detail::DirectTSolverContext& ctx);

// テスト/診断用（キャッシュ挙動の検証に使用）
DirectTCacheStats getDirectTCacheStats();
DirectTCacheStats getDirectTCacheStats(detail::DirectTSolverContext& ctx);
void resetDirectTCacheStats();
// 既定コンテキストを明示的に初期化（キャッシュ破棄）する
void resetDirectTSolverContext();

// Hold unconstrained zero-volume nodes at the accepted timestep-start state,
// never at a rejected intermediate control candidate.
void captureUnconstrainedTemperatureReference(ThermalNetwork& network);

// Re-evaluate heat balance and setpoint constraints at the state being accepted,
// including humidity/latent-source changes made after the temperature solve.
// The heat balance is judged as a temperature defect |r_i|/diag_i [K] against
// temperatureDefectTolK (the coupling temperature tolerance), like the moisture
// acceptance. maxDefectKOut receives the largest defect when not null.
bool validateCurrentState(ThermalNetwork& network,
                          const SimulationConstants& constants,
                          double temperatureDefectTolK,
                          std::ostream& logFile,
                          double* maxDefectKOut = nullptr);

} // namespace ThermalSolverLinearDirect
