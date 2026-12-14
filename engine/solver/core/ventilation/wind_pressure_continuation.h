#pragma once

#include "core/ventilation/pressure_solve_result.h"
#include "simulation_metrics.h"
#include "vtsim_solver.h"

#include <functional>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

class VentilationNetwork;

namespace ventilation {

// 通常の圧力求解が外壁風圧の跳躍で不合格のとき、前ステップ受理風圧から
// 現ステップ目標へ線形補間して解き直す。分割数は 8 → 32 → 128。
inline constexpr int kWindContinuationDivisions[] = {8, 32, 128};

// 風圧ノードの（頂点番号, 圧力 [Pa]）。ノード名の昇順・重複なしで並べる。
using WindPressures = std::vector<std::pair<Vertex, double>>;

// シミュレーションインスタンス単位の受理風圧履歴。thread_local には置かない。
class WindPressureHistory {
public:
    void clear();

    // 現グラフの対象ノード圧を目標として取り込み、継続可否を決める。
    // 受理履歴はここでは更新しない（目標風圧で合格してから commit する）。
    bool prepare(const Graph& graph,
                 const std::unordered_map<std::string, Vertex>& keyToVertex,
                 const std::vector<std::string>& windKeys);

    void commitAcceptedTarget();

    bool eligible() const { return eligible_; }
    const WindPressures& start() const { return start_; }
    const WindPressures& target() const { return target_; }
    const WindPressures& accepted() const { return accepted_; }

private:
    WindPressures accepted_;
    WindPressures start_;
    WindPressures target_;
    bool eligible_ = false;
};

// PassiveDeadEndReduction の前に呼ぶ。行き止まり葉を固定圧と誤認しないため。
std::vector<std::string> identifyWindPressureNodes(
    const Graph& graph,
    const std::optional<std::vector<std::string>>& configured,
    std::ostream& logs);

using PressureSolveFn = std::function<PressureSolveResult(bool refine)>;

// Describe the reported candidate independently of text logging.
nlohmann::json describePressureCandidate(
    const Graph& graph,
    const std::unordered_map<std::string, Vertex>& keyToVertex,
    const PressureSolveResult& result,
    const char* kind);

// 通常求解を先に行い、不合格かつ履歴があり風圧が変わっていれば継続する。
// 中間解は初期値にだけ使い、失敗時はグラフ圧を呼び出し前に戻す。
PressureSolveResult runWindPressureContinuation(
    Graph& graph,
    const std::unordered_map<std::string, Vertex>& keyToVertex,
    WindPressureHistory& history,
    std::ostream& logs,
    bool refinePressure,
    const PressureSolveFn& solve,
    simulation::TimestepSolveMetrics* metrics = nullptr);

PressureSolveResult solvePressureWithWindContinuation(
    VentilationNetwork& network,
    const SimulationConstants& constants,
    std::ostream& logs,
    bool refinePressure,
    const std::vector<std::string>& windKeys,
    simulation::TimestepSolveMetrics* metrics = nullptr);

} // namespace ventilation
