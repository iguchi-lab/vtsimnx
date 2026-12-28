#pragma once

#include "../../vtsim_solver.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>

namespace ventilation {

// Signed volume flow in the branch's configured direction, indexed by unique_id.
using BranchFlowRateMap = std::unordered_map<std::string, double>;

// 換気体積流量収支の物理指標。
// ventilationTolerance は「計算圧力ノード（calc_p）体積流量収支の最大絶対値 [m³/s]」として解釈する。
// （既定は質量流量。ventilation_balance="volume" では体積流量。mass では balance に Σṁ/ρ0 [m³/s 相当]。）
struct BalanceMetrics {
    double maxAbs = 0.0;
    double l1 = 0.0;
    double l2 = 0.0;
    double rmse = 0.0;
    std::size_t nodeCount = 0;
    // rtol>0 かつ流量あり: max_i(|balance_i| - rtol·Σ_j|Q_ij|)
    double massBalanceMaxAdjustedResidual = 0.0;
    bool relativeToleranceEvaluated = false;
    // calc_p ノードがすべて balance に存在する（欠落なし）
    bool complete = true;
    // 集計に使った収支値がすべて有限
    bool finite = true;
};

// 節点ごとの Σ|Q|（出入りの両方）。flows を 1 回だけ走査する。キーは flows の文字列を参照する。
inline std::unordered_map<std::string_view, double> incidentAbsoluteFlowSums(const FlowRateMap& flows) {
    std::unordered_map<std::string_view, double> sums;
    sums.reserve(flows.size());
    for (const auto& kv : flows) {
        const double q = kv.second;
        if (!std::isfinite(q)) continue;
        sums[kv.first.first] += std::abs(q);
        if (kv.first.second != kv.first.first) sums[kv.first.second] += std::abs(q);
    }
    return sums;
}

inline BalanceMetrics computeBalanceMetrics(const FlowBalanceMap& balance) {
    BalanceMetrics m;
    double sumsq = 0.0;
    for (const auto& kv : balance) {
        if (!std::isfinite(kv.second)) {
            m.finite = false;
            ++m.nodeCount;
            continue;
        }
        const double a = std::abs(kv.second);
        m.maxAbs = std::max(m.maxAbs, a);
        m.l1 += a;
        sumsq += kv.second * kv.second;
        ++m.nodeCount;
    }
    m.l2 = std::sqrt(sumsq);
    m.rmse = (m.nodeCount > 0 && m.finite)
                 ? std::sqrt(sumsq / static_cast<double>(m.nodeCount))
                 : 0.0;
    return m;
}

// 固定圧力境界（calc_p=false）は外部リザーバなので収支ゼロを要求しない。
// calc_p ノードの balance 欠落は complete=false（スキップして合格にしない）。
inline BalanceMetrics computePressureUnknownBalanceMetrics(
        const FlowBalanceMap& balance,
        const Graph& graph,
        const FlowRateMap* flows = nullptr,
        double massBalanceRelativeTolerance = 0.0) {
    BalanceMetrics m;
    double sumsq = 0.0;
    const bool useRelative =
        (massBalanceRelativeTolerance > 0.0) && (flows != nullptr);
    const auto incidentSums = useRelative ? incidentAbsoluteFlowSums(*flows)
                                          : std::unordered_map<std::string_view, double>{};
    for (auto v : graph.vertices()) {
        if (!graph[v].calc_p) {
            continue;
        }
        auto it = balance.find(graph[v].key);
        if (it == balance.end()) {
            m.complete = false;
            continue;
        }
        if (!std::isfinite(it->second)) {
            m.finite = false;
            ++m.nodeCount;
            continue;
        }
        const double a = std::abs(it->second);
        m.maxAbs = std::max(m.maxAbs, a);
        if (useRelative) {
            const auto found = incidentSums.find(graph[v].key);
            const double incident = found == incidentSums.end() ? 0.0 : found->second;
            const double adjusted = a - massBalanceRelativeTolerance * incident;
            m.massBalanceMaxAdjustedResidual =
                std::max(m.massBalanceMaxAdjustedResidual, adjusted);
            m.relativeToleranceEvaluated = true;
        }
        m.l1 += a;
        sumsq += it->second * it->second;
        ++m.nodeCount;
    }
    m.l2 = std::sqrt(sumsq);
    m.rmse = (m.nodeCount > 0 && m.finite && m.complete)
                 ? std::sqrt(sumsq / static_cast<double>(m.nodeCount))
                 : 0.0;
    return m;
}

inline bool acceptMassBalance(const BalanceMetrics& metrics,
                            double massBalanceMaxAbs,
                            double massBalanceRelativeTolerance = 0.0) {
    if (!(massBalanceMaxAbs > 0.0)) {
        return false;
    }
    if (!(metrics.nodeCount > 0 && metrics.complete && metrics.finite && std::isfinite(metrics.maxAbs))) {
        return false;
    }
    if (massBalanceRelativeTolerance <= 0.0) {
        return metrics.maxAbs <= massBalanceMaxAbs;
    }
    if (!metrics.relativeToleranceEvaluated) {
        return metrics.maxAbs <= massBalanceMaxAbs;
    }
    return metrics.massBalanceMaxAdjustedResidual <= massBalanceMaxAbs;
}

// primary / fallback 共通の解評価結果（出力用 balance は全ノード）。
struct PressureSolutionEvaluation {
    FlowRateMap flows;
    BranchFlowRateMap branchFlows;
    FlowBalanceMap allNodeBalances;
    BalanceMetrics solvedNodeMetrics;
    bool flowOk = false;
    bool accepted = false;
    std::string detail;

    // Mixed P/Q and coordinate seeds must also pass the strict absolute check.
    bool passesStrictBalance(double limit) const {
        const double residual = solvedNodeMetrics.maxAbs;
        return flowOk && accepted && std::isfinite(residual) && residual <= limit;
    }
};

// 内部停止条件と物理合否を分離する内部設定。
struct PressureSolverTolerances {
    double massBalanceMaxAbs = 1e-6;      // [m³/s] max |calc_p node volume-flow balance|
    double massBalanceRelative = 0.0;     // rtol in |balance| <= atol + rtol·Σ|Q|
};

inline PressureSolverTolerances makePressureSolverTolerances(const SimulationConstants& constants) {
    PressureSolverTolerances t;
    t.massBalanceMaxAbs = constants.ventilationTolerance;
    t.massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    return t;
}

} // namespace ventilation
