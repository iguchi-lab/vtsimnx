#include "core/ventilation/pressure_fallback_lm.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "network/ventilation_network.h"

#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>

PressureFallbackSolver::FullNodeSolveResult PressureFallbackSolver::solveFullNetwork(
        const SimulationConstants& constants,
        Graph& g,
        const SupernodePartition& partition,
        const PressureMap& aggregatePressureMap,
        const FallbackLogger& fallbackLog) {
    FullNodeSolveResult result;
    PressureSolverSetup setup;
    setup.initializeUnknowns(g, &aggregatePressureMap);
    const auto native = owner_.buildNativeProblem(setup, partition.incidentEdgesByVertex);
    result.ok = runFullNodeTrials(
        constants, native, result.summary, setup,
        ventilation::makePressureSolverTolerances(constants).massBalanceMaxAbs, fallbackLog);
    result.pressures = flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParameterIndexVec);
    return result;
}

bool PressureFallbackSolver::runFullNodeTrials(const SimulationConstants& constants,
                                     const ventilation::PressureNewtonProblem& native,
                                     ventilation::PressureSearchSummary& fullSummary,
                                     PressureSolverSetup& setup,
                                     double massBalanceMaxAbs,
                                     const std::function<void(int, const std::string&)>& fallbackLog) {

    const double massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    auto checkFlow = [&]() -> bool {
        auto eval = flowEval_.evaluatePressureSolution(
            flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParameterIndexVec),
            massBalanceMaxAbs, /*keepBranchFlows=*/false, massBalanceRelative);
        if (eval.flowOk && eval.accepted) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << eval.solvedNodeMetrics.maxAbs;
            fallbackLog(2, "[全節点] 仮ネットワーク物理収支合格 | mass_maxAbs=" + os.str());
            return true;
        }
        return false;
    };

    return ventilation::tryFallbackLm(native, massBalanceMaxAbs, constants.maxInnerIterations,
                                      fullSummary, checkFlow);
}
