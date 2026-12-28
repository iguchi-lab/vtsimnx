#include "core/ventilation/pressure_search.h"
#include "core/ventilation/pressure_newton.h"
#include "core/ventilation/pressure_mixed_passive_network.h"
#include "core/ventilation/pressure_coordinate_fan.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <iomanip>
#include <sstream>
#include <vector>

PressureSearch::PressureSearch(VentilationNetwork& network, std::ostream& logFile)
    : network_(network), logFile_(logFile), flowEval_(network, logFile) {}

void PressureSearch::searchPrimaryPressure(const SimulationConstants& constants,
                                       const ventilation::PressureNewtonProblem& problem,
                                       ventilation::PressureSearchSummary& summary,
                                       SolverSetup& setup,
                                       double massBalanceMaxAbs,
                                       bool refineForCoupling,
                                       ventilation::PressureNewtonCache* cache) {
    setup.acceptedEvaluation.reset();
    // A trial can end the search, but this flag never authorizes its output.
    auto checkSearchStop = [&]() -> bool {
        if (!std::isfinite(summary.final_cost)) return false;
        VertexPressures vertexPressures =
            flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParameterIndexVec);
        const double massBalanceRelative =
            effectiveVentilationBalanceRelativeTolerance(constants);
        auto eval = flowEval_.evaluatePressureSolution(
            vertexPressures, massBalanceMaxAbs, /*keepBranchFlows=*/true, massBalanceRelative);
        if (eval.flowOk && eval.accepted) {
            writeDomainLog(logFile_, "圧力", "物理収支合格のため試行を終了します (mass_maxAbs=" +
                                   std::to_string(eval.solvedNodeMetrics.maxAbs) + ")");
            setup.acceptedEvaluation.emplace(SolverSetup::AcceptedEvaluation{
                std::move(vertexPressures), std::move(eval)});
            return true;
        }
        if (eval.flowOk) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(6);
            oss << "物理収支未達: mass_maxAbs=" << eval.solvedNodeMetrics.maxAbs
                << " > tol=" << massBalanceMaxAbs
                << " → 次の手法へ";
            writeDomainLog(logFile_, "圧力", oss.str());
        } else {
            writeDomainLog(logFile_, "圧力", "物理収支評価失敗: " + eval.detail + " → 次の手法へ");
        }
        return false;
    };

    // Gauss–Newton and damped LM both require physical acceptance.
    // A retained refinement iterate must pass the same physical checks.
    // Ordinary pressure solves still require the original strict residual target.
    setup.newtonAttempted = false;
    setup.newtonAccepted = false;
    setup.newtonIterations = 0;
    {
        const auto initialPressures = setup.pressures;
        const double strict = 0.1 * massBalanceMaxAbs;
        const auto newton = ventilation::solvePressureStages(
            [&](const ventilation::PressureNewtonOptions& options) {
                auto step = cache ? cache->solve(options) : ventilation::solvePressureNewton(problem, options);
                if (options.damped)
                    writeDomainLog(logFile_, "圧力", std::string("LM: ") +
                                   (step.finished ? "accepted residual" : step.reason));
                return step;
            }, constants.maxInnerIterations, refineForCoupling ? std::min(1e-13, strict) : strict,
            refineForCoupling);
        if (newton.usable) {
            setup.newtonAttempted = true;
            setup.newtonIterations = newton.iterations;
            summary = ventilation::PressureSearchSummary{};
            summary.final_cost = newton.finalCost;
            summary.termination_type = newton.finished ? ventilation::PressureTermination::Converged : ventilation::PressureTermination::NoConvergence;
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(6)
                << "Newton: " << (newton.finished ? "収束" : "未収束") << " | iter=" << newton.iterations
                << " | cost=" << newton.finalCost
                << " | layout_reused=" << newton.reusedLayout
                << " | analyses=" << newton.patternAnalyses
                << " | factorizations=" << newton.factorizations
                << " | value_updates=" << newton.valueUpdates;
            const bool refinementCandidate = refineForCoupling && newton.candidateRetained;
            if (!newton.finished) oss << " | 理由=" << newton.reason
                << (refinementCandidate ? " | refinement LM candidate: strict target not met" : "");
            writeDomainLog(logFile_, "圧力", oss.str());
            if ((newton.finished || refinementCandidate) && checkSearchStop()) {
                setup.newtonAccepted = true;
                return;
            }
        }
        // Restore the seed after a rejected continuation or retained refinement.
        if (!refineForCoupling || newton.candidateRetained) {
            std::copy(initialPressures.begin(), initialPressures.end(), setup.pressures.begin());
        }
    }

    if (refineForCoupling) return;

    // Both alternatives have already passed the strict forward balance audit.
    // Keep the parameter array in place, since the Newton cache points into it.
    auto acceptCandidate = [&](bool attempted, int iterations, double cost,
                               std::optional<ventilation::NativeMixedPassiveCandidate>& candidate) {
        if (attempted) {
            setup.newtonAttempted = true;
            setup.newtonIterations += iterations;
        }
        if (!candidate) return false;
        std::copy(candidate->pressures.begin(), candidate->pressures.end(), setup.pressures.begin());
        setup.newtonAccepted = true;
        summary = ventilation::PressureSearchSummary{};
        summary.final_cost = cost;
        summary.termination_type = ventilation::PressureTermination::Converged;
        setup.acceptedEvaluation.emplace(std::move(candidate->accepted));
        return true;
    };
    auto mixed = ventilation::tryNativeMixedPassive(
        network_, flowEval_, setup, constants, massBalanceMaxAbs, logFile_);
    const auto& solve = mixed.result.solve;
    if (acceptCandidate(mixed.result.eligible, solve.iterations, solve.finalCost, mixed.candidate)) return;
    if (cache) {
        auto fan = ventilation::tryFanCoordinatePressure(
            network_, flowEval_, setup, constants, massBalanceMaxAbs, *cache, logFile_);
        acceptCandidate(fan.attempted, fan.iterations, fan.solve.finalCost, fan.candidate);
    }
}
