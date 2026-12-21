#include "core/ventilation/pressure_ceres_call.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "core/ventilation/pressure_ceres_trials.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "core/ventilation/pressure_mixed_opening.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <boost/range/iterator_range.hpp>
#include <iomanip>
#include <sstream>
#include <utility>

PressureSolver::Impl::SolverResult PressureSolver::Impl::solvePressures(
    const SimulationConstants& constants, bool refineForCoupling) {
    ventilation::flow_curve::applySimulationTuning(constants);
    const auto tols = ventilation::makePressureSolverTolerances(constants);
    PressureFlowEval flow(network_, logFile_);

    if (!ensurePrimaryProblemCached()) {
        // calc_p ノードなし = 全圧既知。流量のみ評価して自明解として受理する。
        writeDomainLog(logFile_, "圧力", "[INFO] 圧力未知ノードがないため固定圧ネットワークとして流量評価します");
        const auto& graph = network_.getGraph();
        VertexPressures vertexPressures(boost::num_vertices(graph));
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            vertexPressures[v] = graph[v].current_p;
        }
        const PressureMap pressureMap = flow.toPressureMap(vertexPressures);
        auto eval = flow.evaluatePressureSolution(
            vertexPressures,
            tols.massBalanceMaxAbs,
            /*keepBranchFlows=*/true,
            tols.massBalanceRelative);
        if (!eval.flowOk) {
            network_.setLastPressureConverged(false);
            writeDomainLog(logFile_, "圧力", "[WARN] 固定圧ネットワークの風量評価に失敗: " + eval.detail);
            return makePressureSolveResult(pressureMap, {}, {}, /*accepted=*/false, {}, "fixed_pressure");
        }
        network_.setLastPressureConverged(true);
        writeDomainLog(logFile_, "圧力", "固定圧ネットワーク: 流量評価完了（圧力求解スキップ）");
        return makePressureSolveResult(
            pressureMap, eval.flows, eval.allNodeBalances,
            /*accepted=*/true, eval.solvedNodeMetrics, "fixed_pressure", 0, false,
            std::move(eval.branchFlows));
    }

    auto& setup = *primarySetup_;
    auto& pressures = setup.pressures;
    auto& nodeNames = setup.nodeNames;

    // calc_p can be set even when every incident branch has a prescribed
    // flow. No pressure change can correct the residual in this case.
    if (primaryNative_.parameters.empty()) {
        const auto candidate = flow.extractVertexPressures(pressures, setup.vertexToParameterIndexVec);
        auto eval = flow.evaluatePressureSolution(candidate, tols.massBalanceMaxAbs,
                                                  /*keepBranchFlows=*/true, tols.massBalanceRelative);
        network_.setLastPressureConverged(eval.accepted);
        writeDomainLog(logFile_, "圧力", std::string("圧力変数なし | physical_accepted=") +
                       (eval.accepted ? "1" : "0") + " | " + eval.detail);
        const bool accepted = eval.accepted;
        return makePressureSolveResult(flow.extractPressures(pressures, nodeNames),
            std::move(eval.flows), std::move(eval.allNodeBalances), accepted,
            eval.solvedNodeMetrics, accepted ? "primary" : "", 0, false,
            std::move(eval.branchFlows));
    }

    const auto beforeCeres = ventilation::pressureCeresDispatches;
    ventilation::PressureSearchSummary summary;
    PressureCeresTrials(network_, logFile_).searchPrimaryPressure(
        constants, [this]() -> ceres::Problem& { return getPrimaryCeresProblem(); },
        summary, setup, tols.massBalanceMaxAbs, refineForCoupling, primaryNewton_.get());
    auto withNewton = [&](PressureSolveResult r) {
        r.ceresCalls = ventilation::pressureCeresDispatches - beforeCeres;
        r.couplingRefinement = refineForCoupling;
        r.newtonAttempted = setup.newtonAttempted;
        r.newtonAccepted = setup.newtonAccepted && r.accepted && r.method == "primary";
        r.newtonIterations = setup.newtonIterations;
        if (r.newtonAccepted) r.ceresIterations = 0;
        return r;
    };

    // 外部出力用。fallback が setup.pressures を書き換える前に確定する。
    PressureMap pressureMap = flow.extractPressures(pressures, nodeNames);
    const VertexPressures vertexPressures =
        flow.extractVertexPressures(pressures, setup.vertexToParameterIndexVec);
    // 探索の終了判定で評価した圧力と同じなら、その評価をそのまま使う。
    auto reusable = std::exchange(setup.acceptedEvaluation, std::nullopt);
    auto eval = reusable && reusable->pressures == vertexPressures
        ? std::move(reusable->evaluation)
        : flow.evaluatePressureSolution(
              vertexPressures,
              tols.massBalanceMaxAbs,
              /*keepBranchFlows=*/true,
              tols.massBalanceRelative);
    if (!eval.flowOk) {
        writeDomainLog(logFile_, "圧力", "[WARN] primary 解の風量評価に失敗。fallback を試行します。");
        network_.setLastPressureConverged(false);
    } else {
        const auto& metrics = eval.solvedNodeMetrics;
        // Newton で受理したときは summary に Newton の値が入っている。ログでは解法名を分ける。
        const char* method = setup.newtonAccepted ? "newton" : "ceres";
        const bool solverSaidConverged = summary.termination_type == ventilation::PressureTermination::Converged;
        const std::size_t iterations = setup.newtonAccepted
            ? static_cast<std::size_t>(setup.newtonIterations) : summary.iteration_count;
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "圧力計算評価 | " << method << "_term="
            << (solverSaidConverged ? "CONVERGENCE" : "OTHER")
            << " | " << method << "_cost=" << summary.final_cost
            << " | mass_maxAbs=" << metrics.maxAbs
            << " | mass_tol=" << tols.massBalanceMaxAbs
            << " | solved_nodes=" << metrics.nodeCount
            << " | physical_accepted=" << (eval.accepted ? 1 : 0)
            << " | iter=" << iterations;
        writeDomainLog(logFile_, "圧力", oss.str());
        if (eval.accepted) {
            network_.setLastPressureConverged(true);
            std::ostringstream acceptedLog;
            acceptedLog << std::scientific << std::setprecision(6) << metrics.maxAbs;
            writeDomainLog(logFile_, "圧力",
                     "物理収支合格 | mass_maxAbs=" + acceptedLog.str() +
                         " | tol=" + std::to_string(tols.massBalanceMaxAbs));
            return withNewton(makeEvaluatedPressureResult(std::move(pressureMap), std::move(eval),
                                                          "primary", summary.num_successful_steps));
        }
    }

    auto fallbackResult = PressureFallbackSolver(*this).run(constants, setup, summary);
    if (fallbackResult) {
        return withNewton(std::move(*fallbackResult));
    }
    if (auto mixed = PressureMixedOpeningSolver(network_, logFile_).tryMixedOpeningPressure(
            constants, setup, vertexPressures, tols.massBalanceMaxAbs)) {
        return withNewton(std::move(*mixed));
    }

    network_.setLastPressureConverged(false);
    return withNewton(makeEvaluatedPressureResult(std::move(pressureMap), std::move(eval),
                                                  "primary", summary.num_successful_steps));
}
