#include "core/ventilation/pressure_search.h"
#include "core/ventilation/pressure_newton.h"
#include "core/ventilation/pressure_mixed_passive_network.h"
#include "core/ventilation/pressure_coordinate_fan.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <cctype>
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
        ventilation::PressureNewtonOptions newtonOptions;
        newtonOptions.residualTol = refineForCoupling ? std::min(1e-13, 0.1 * massBalanceMaxAbs) : 0.1 * massBalanceMaxAbs;
        newtonOptions.maxIterations = static_cast<int>(std::min<std::size_t>(30, constants.maxInnerIterations));
        // Preserve useful ordinary-Newton progress for LM within the same total
        // iteration budget. Coupling refinement keeps its existing trajectory.
        const auto initialPressures = setup.pressures;
        newtonOptions.retainFailedCandidate = !refineForCoupling;
        auto newton=cache ? cache->solve(newtonOptions)
                          : ventilation::solvePressureNewton(problem,newtonOptions);
        // An ordinary retained Newton iterate only seeds LM. Its acceptance
        // still requires the original strict residual target and physical check.
        if (newton.usable && !newton.finished) {
            const auto iterations = newton.iterations;
            newtonOptions.damped = true;
            // Allow two additional local Newton polishing attempts *within*
            // the existing LM budget, only for ordinary pressure solves.
            if (!refineForCoupling) newtonOptions.polishIterations = 3;
            // Retain only a finite, cost-improved LM iterate; the native solver
            // restores on unusable/evaluation failure. This does not change its target.
            newtonOptions.retainFailedCandidate = refineForCoupling;
            newtonOptions.maxIterations = static_cast<int>(std::min<std::size_t>(
                100, constants.maxInnerIterations - std::min<std::size_t>(
                    constants.maxInnerIterations, static_cast<std::size_t>(iterations))));
            if (newtonOptions.maxIterations > 0) {
                auto lm=cache ? cache->solve(newtonOptions)
                              : ventilation::solvePressureNewton(problem,newtonOptions);
                lm.iterations += iterations;
                writeDomainLog(logFile_, "圧力", std::string("LM: ") + (lm.finished ? "accepted residual" : lm.reason));
                newton = lm;
            }
        }
        if (newton.usable) {
            setup.newtonAttempted = true;
            setup.newtonIterations = newton.iterations;
            summary = ventilation::PressureSearchSummary{};
            summary.initial_cost = newton.initialCost;
            summary.final_cost = newton.finalCost;
            summary.termination_type = newton.finished ? ventilation::PressureTermination::Converged : ventilation::PressureTermination::NoConvergence;
            summary.num_successful_steps = newton.iterations;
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

    // Try an equivalent mixed P/Q formulation
    // only for supported passive, anchored networks. Rejected candidates
    if (!refineForCoupling) {
        auto mixed = ventilation::tryNativeMixedPassive(
            network_, flowEval_, setup, constants, massBalanceMaxAbs, logFile_);
        if (mixed.result.eligible) {
            setup.newtonAttempted = true;
            setup.newtonIterations += mixed.result.solve.iterations;
        }
        if (mixed.candidate) {
            std::copy(mixed.candidate->pressures.begin(), mixed.candidate->pressures.end(),
                      setup.pressures.begin());
            setup.newtonAccepted = true;
            summary = ventilation::PressureSearchSummary{};
            summary.initial_cost = mixed.result.solve.initialCost;
            summary.final_cost = mixed.result.solve.finalCost;
            summary.termination_type = ventilation::PressureTermination::Converged;
            summary.num_successful_steps = mixed.result.solve.iterations;
            setup.acceptedEvaluation.emplace(std::move(mixed.candidate->accepted));
            return;
        }
    }

    if (!refineForCoupling && cache) {
        auto fan = ventilation::tryFanCoordinatePressure(
            network_, flowEval_, setup, constants, massBalanceMaxAbs, *cache, logFile_);
        if (fan.attempted) {
            setup.newtonAttempted = true;
            setup.newtonIterations += fan.iterations;
        }
        if (fan.candidate) {
            std::copy(fan.candidate->pressures.begin(), fan.candidate->pressures.end(),
                      setup.pressures.begin());
            setup.newtonAccepted = true;
            summary = ventilation::PressureSearchSummary{};
            summary.initial_cost = fan.solve.initialCost;
            summary.final_cost = fan.solve.finalCost;
            summary.termination_type = ventilation::PressureTermination::Converged;
            summary.num_successful_steps = fan.iterations;
            setup.acceptedEvaluation.emplace(std::move(fan.candidate->accepted));
            return;
        }
    }
}
