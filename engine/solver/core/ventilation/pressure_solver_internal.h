#pragma once

// Internal types shared by pressure solver files.
// This header is intentionally not included from `pressure_solver.h`
// to keep public compile-time dependencies low.

#include "core/ventilation/pressure_solve_result.h"
#include "core/ventilation/pressure_balance.h"

#include <optional>
#include <string>
#include <vector>

struct PressureSolverSetup {
    std::vector<std::string> nodeNames;
    std::vector<double> pressures;
    std::vector<Vertex> unknowns; // parameter -> vertex, in graph order
    // 高速化用: Vertex(=0..V-1) -> param index（無ければ -1）
    std::vector<int> vertexToParameterIndexVec;

    // A new topology gets a fresh setup. Refresh only values while the
    // Newton problem retains pointers to the pressure array.
    void initializeUnknowns(const Graph& graph, const PressureMap* seed = nullptr) {
        unknowns.clear();
        nodeNames.clear();
        pressures.clear();
        vertexToParameterIndexVec.assign(graph.vertexCount(), -1);
        for (auto v : graph.vertices()) {
            const auto& node = graph[v];
            if (!node.calc_p) continue;
            vertexToParameterIndexVec[v] = static_cast<int>(unknowns.size());
            unknowns.push_back(v);
            nodeNames.push_back(node.key);
            pressures.push_back(node.current_p);
            if (seed) {
                const auto it = seed->find(node.key);
                if (it != seed->end()) pressures.back() = it->second;
            }
        }
    }
    void refreshPressures(const Graph& graph) {
        for (size_t i = 0; i < unknowns.size(); ++i)
            pressures[i] = graph[unknowns[i]].current_p;
    }

    // 高速化用: incident edges（全エッジ走査を避ける）
    std::vector<std::vector<Edge>> incidentEdgesByVertex;
    // 直近の searchPrimaryPressure で自前 Newton を試したか・物理合格したか（計測用）
    bool newtonAttempted = false;
    bool newtonAccepted = false;
    int newtonIterations = 0;
    // 探索の終了判定で合格した圧力と、その評価。同じ圧力の最終評価に使い回す。
    struct AcceptedEvaluation {
        VertexPressures pressures;
        ventilation::PressureSolutionEvaluation evaluation;
    };
    std::optional<AcceptedEvaluation> acceptedEvaluation;
};

// Only the evaluation of the pressure map being returned determines acceptance.
inline PressureSolveResult makeEvaluatedPressureResult(
        PressureMap pressures,
        ventilation::PressureSolutionEvaluation evaluation,
        const char* method,
        bool usedFallback = false) {
    const bool accepted = evaluation.accepted;
    return makePressureSolveResult(
        std::move(pressures), std::move(evaluation.flows),
        std::move(evaluation.allNodeBalances), accepted, evaluation.solvedNodeMetrics,
        accepted ? method : "",
        accepted && usedFallback, std::move(evaluation.branchFlows));
}
