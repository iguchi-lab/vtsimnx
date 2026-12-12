#pragma once

#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_solver_internal.h"

#include <optional>

// Fallback 経路（partition / aggregate / mutation / full-node / decision）の入口。
// Ceres 依存は実装側に閉じ、公開 PressureSolver ヘッダには出さない。
class PressureFallbackSolver {
public:
    explicit PressureFallbackSolver(PressureSolver::Impl& owner);

    std::optional<PressureSolveResult> run(
        const SimulationConstants& constants,
        PressureSolver::Impl::SolverSetup& setup,
        ceres::Solver::Summary& summary);

private:
    using Impl = PressureSolver::Impl;
    using SolverSetup = Impl::SolverSetup;
    using AggregateMapping = Impl::AggregateMapping;
    using FullNodeSetup = Impl::FullNodeSetup;
    using SupernodePartition = Impl::SupernodePartition;
    using AggregateSolveResult = Impl::AggregateSolveResult;
    using InterfaceFreezeResult = Impl::InterfaceFreezeResult;
    using FullNodeSolveResult = Impl::FullNodeSolveResult;
    using FallbackOuterState = Impl::FallbackOuterState;
    using FallbackOuterAction = Impl::FallbackOuterAction;
    using FallbackLogger = Impl::FallbackLogger;
    using TrialResult = Impl::TrialResult;

    AggregateMapping buildAggregateMapping(
        const Graph& graph,
        const std::vector<Vertex>& vertices,
        const std::vector<int>& groupOfVertex);
    std::vector<double> initializeAggregatePressures(
        const Graph& graph,
        const AggregateMapping& mapping,
        const PressureMap& prevPressureMap);
    void setupAggregateProblem(
        ceres::Problem& problem,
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
        ceres::Solver::Summary& fullSummary,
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
};
