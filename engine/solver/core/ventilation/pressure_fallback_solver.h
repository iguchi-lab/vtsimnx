#pragma once

#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "core/ventilation/edge_mutation_guard.h"

#include "core/ventilation/pressure_search_summary.h"
#include <ceres/ceres.h>

#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ventilation::native_pressure { class ProblemBuilder; }

// Fallback 経路（partition / aggregate / mutation / full-node / decision）。
// 型もここへ閉じ、公開 PressureSolver ヘッダには出さない。
class PressureFallbackSolver {
public:
    explicit PressureFallbackSolver(PressureSolver::Impl& owner);

    std::optional<PressureSolveResult> run(
        const SimulationConstants& constants,
        PressureSolverSetup& setup,
        ventilation::PressureSearchSummary& summary);

private:
    using Impl = PressureSolver::Impl;
    using SolverSetup = PressureSolverSetup;
    using FallbackLogger = std::function<void(int, const std::string&)>;

    struct AggregateMapping {
        std::map<int, size_t> groupToParamIndex;
        std::map<Vertex, size_t> vertexToParamIndex;
        std::vector<int> vertexToParamIndexVec;
        std::vector<std::string> nodeNames;
        size_t parameterCount = 0;
    };

    struct FullNodeSetup {
        std::map<Vertex, size_t> vertexToParamIndex;
        std::vector<int> vertexToParamIndexVec;
        std::vector<std::string> nodeNames;
        std::vector<double> pressures;
    };

    struct SupernodePartition {
        std::vector<Vertex> vertices;
        std::map<Vertex, int> v2i;
        std::vector<int> groupOfVertex;
        std::vector<std::vector<Edge>> incidentEdgesByVertex;
        size_t highEdgeCount = 0;
        size_t condensedNodeCount = 0;
    };

    struct AggregateSolveResult {
        AggregateMapping mapping;
        std::vector<double> pressures;
        PressureMap pressureMap;
        ventilation::PressureSearchSummary summary;
        bool ok = false;
        int superCount = 0;
        double anchorTargetPressure = 0.0;
        bool hasAnchorTarget = false;
    };

    struct InterfaceFreezeResult {
        size_t fixedFlowCount = 0;
        size_t alreadyFixed = 0;
        bool skipped = false;
        std::vector<std::pair<Edge, double>> frozenFlows;
    };

    struct FullNodeSolveResult {
        FullNodeSetup setup;
        VertexPressures pressures;
        ventilation::PressureSearchSummary summary;
        bool ok = false;
    };

    struct FallbackOuterState {
        double lastCostOuter = std::numeric_limits<double>::infinity();
        double lastNetworkCostOuter = std::numeric_limits<double>::infinity();
        PressureMap prevPressureMap;
        PressureMap finalPressureMap;
        FlowRateMap finalFlowRates;
        FlowBalanceMap finalBalances;
        bool finalHaveSolution = false;
    };

    enum class FallbackOuterAction {
        AcceptSolution,
        ContinueOuter,
        StopOuter
    };

    AggregateMapping buildAggregateMapping(
        const Graph& graph,
        const std::vector<Vertex>& vertices,
        const std::vector<int>& groupOfVertex);
    std::vector<double> initializeAggregatePressures(
        const Graph& graph,
        const AggregateMapping& mapping,
        const PressureMap& prevPressureMap);
    void setupAggregateProblem(
        ventilation::native_pressure::ProblemBuilder& problem,
        const AggregateMapping& mapping,
        Graph& graph,
        const std::vector<Vertex>& vertices,
        const std::vector<int>& groupOfVertex,
        const PressureMap& prevPressureMap,
        std::vector<double>& pressures,
        int superCount,
        const std::vector<std::vector<Edge>>& incidentEdgesByVertex);
    FullNodeSetup buildFullNodeSetup(
        const Graph& graph,
        const PressureMap& aggregatePressureMap);
    bool runFullNodeTrials(
        const SimulationConstants& constants,
        ceres::Problem& fullProblem,
        ventilation::PressureSearchSummary& fullSummary,
        FullNodeSetup& setup,
        double massBalanceMaxAbs,
        const FallbackLogger& fallbackLog);
    SupernodePartition detectSupernodePartition(
        const SimulationConstants& constants,
        const PressureMap& currentPressures);
    AggregateSolveResult solveAggregatedNetwork(
        const SimulationConstants& constants,
        Graph& g,
        const SupernodePartition& partition,
        const PressureMap& prevPressureMap,
        const FallbackLogger& fallbackLog);
    InterfaceFreezeResult freezeInterfaceFlows(
        Graph& g,
        ventilation::EdgeMutationGuard& edgeGuard,
        const SupernodePartition& partition,
        const AggregateMapping& aggregateMapping,
        const PressureMap& aggregatePressureMap,
        const PressureMap& prevPressureMap,
        int outer,
        const FallbackLogger& fallbackLog);
    FullNodeSolveResult solveFullNetwork(
        const SimulationConstants& constants,
        Graph& g,
        const SupernodePartition& partition,
        const PressureMap& aggregatePressureMap,
        const FallbackLogger& fallbackLog);
    std::optional<PressureSolveResult> tryPrimaryWarmStart(
        const SimulationConstants& constants,
        SolverSetup& setup,
        const PressureMap& seedPressures,
        double massBalanceMaxAbs);

    FallbackOuterAction evaluateFallbackOuter(
        const SimulationConstants& constants,
        Graph& g,
        ventilation::EdgeMutationGuard& edgeGuard,
        const SupernodePartition& partition,
        const AggregateSolveResult& aggregate,
        FullNodeSolveResult& fullNode,
        const InterfaceFreezeResult& freeze,
        int outer,
        int maxOuter,
        int minOuter,
        const std::string& outerTag,
        const ventilation::PressureSolverTolerances& tols,
        FallbackOuterState& state,
        const FallbackLogger& fallbackLog);

    Impl& owner_;
    PressureFlowEval flowEval_;
};
