#pragma once

// Internal definitions for PressureSolver private nested structs.
// This header is intentionally not included from `pressure_solver.h`
// to keep public compile-time dependencies low.

#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_balance.h"
#include <ceres/ceres.h>

#include <map>
#include <string>
#include <vector>

struct PressureSolver::Impl::TrialResult {
    bool converged = false;
    double usedTolerance = 0.0;
};

struct PressureSolver::Impl::SolverSetup {
    std::vector<std::string> nodeNames;
    std::vector<double> pressures;
    std::map<Vertex, size_t> vertexToParameterIndex;
    // 高速化用: Vertex(=0..V-1) -> param index（無ければ -1）
    std::vector<int> vertexToParameterIndexVec;
    // 高速化用: incident edges（全エッジ走査を避ける）
    std::vector<std::vector<Edge>> incidentEdgesByVertex;
};

// Only the evaluation of the pressure map being returned determines acceptance.
inline PressureSolveResult makeEvaluatedPressureResult(
        PressureMap pressures,
        ventilation::PressureSolutionEvaluation evaluation,
        const char* method,
        const ceres::Solver::Summary& searchSummary,
        bool usedFallback = false) {
    const bool accepted = evaluation.accepted;
    return makePressureSolveResult(
        std::move(pressures), std::move(evaluation.flows),
        std::move(evaluation.allNodeBalances), accepted, evaluation.solvedNodeMetrics,
        accepted ? method : "",
        accepted ? static_cast<int>(searchSummary.num_successful_steps) : 0,
        accepted && usedFallback, std::move(evaluation.branchFlows));
}

