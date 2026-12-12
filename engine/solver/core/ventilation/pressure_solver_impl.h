#pragma once

// PressureSolver 実装詳細（Ceres 依存）。ventilation 実装 .cpp からのみ include する。

#include "core/ventilation/pressure_solver.h"
#include "core/ventilation/edge_mutation_guard.h"
#include "core/ventilation/pressure_balance.h"

#include <ceres/ceres.h>
#include <fstream>
#include <memory>
#include <optional>
#include <unordered_map>

class PressureFallbackSolver;
class PressureCeresTrials;

struct PressureSolver::Impl {
    using SolverResult = PressureSolveResult; // 内部は詳細結果を返す

    Impl(VentilationNetwork& network, std::ostream& logFile);

    VentilationNetwork& network_;
    std::ostream& logFile_;

    struct TrialResult;
    struct SolverSetup;

    friend class PressureFallbackSolver;
    friend class PressureCeresTrials;

    void setInitialPressures(std::vector<double>& pressures,
                           const std::vector<std::string>& nodeNames);
    bool initializeSolverSetup(SolverSetup& setup);

    double calculateTotalPressure(double pressure, double temperature, double height) const;
    std::optional<double> calculatePressureDifference(
        const VertexProperties& sourceNode,
        const VertexProperties& targetNode,
        const EdgeProperties& edgeData,
        const PressureMap& pressureMap) const;
    void addFlowBalanceConstraints(const SolverSetup& setup, ceres::Problem& problem);

    std::optional<SolverResult> runFallbackLoop(
        const SimulationConstants& constants,
        SolverSetup& setup,
        ceres::Solver::Summary& summary);

    std::optional<SolverResult> tryPrimaryWarmStart(
        const SimulationConstants& constants,
        SolverSetup& setup,
        const PressureMap& seedPressures,
        double massBalanceMaxAbs);

    std::optional<SolverResult> tryMixedOpeningPressure(
        const SimulationConstants& constants, const SolverSetup& setup,
        const PressureMap& seed, double tolerance);

    PressureMap extractPressures(const std::vector<double>& pressures,
                                const std::vector<std::string>& nodeNames);

    struct FlowComputationResult {
        FlowRateMap flows;
        ventilation::BranchFlowRateMap branchFlows;
        bool ok = true;
        std::string detail;
    };

    FlowComputationResult calculateFlowRates(const PressureMap& pressureMap, bool keepBranchFlows);
    std::optional<std::map<std::string, double>> calculateIndividualFlowRates(const PressureMap& pressureMap);

    ventilation::PressureSolutionEvaluation evaluatePressureSolution(
        const PressureMap& pressureMap,
        double massBalanceMaxAbs,
        bool keepBranchFlows = false);

    ventilation::InterfaceFlowConsistency evaluateInterfaceFlowConsistency(
        const PressureMap& pressureMap,
        const std::vector<std::pair<Edge, double>>& frozenFlows) const;

    FlowBalanceMap verifyBalance(const FlowRateMap& flowRates);

    std::optional<double> calculateFlowForEdge(const PressureMap& pressureMap, Edge edge) const;

    SolverResult solvePressures(const SimulationConstants& constants, bool refineForCoupling);

    // 同一 PressureSolver 寿命内（構造シグネチャ不変）で primary Problem を再利用
    bool ensurePrimaryProblemCached();
    bool primaryProblemReady_ = false;
    std::unique_ptr<SolverSetup> primarySetup_;
    std::unique_ptr<ceres::Problem> primaryProblem_;
};
