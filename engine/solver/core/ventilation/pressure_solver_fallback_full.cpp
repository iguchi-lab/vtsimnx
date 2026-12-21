#include "core/ventilation/pressure_fallback_lm.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_ceres_trials.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/pressure_newton_ceres.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_solver_trial_spec.h"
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
    result.setup = buildFullNodeSetup(g, aggregatePressureMap);
    ventilation::native_pressure::ProblemBuilder builder;
    auto& vToParamIdxFull = result.setup.vertexToParamIndex;
    const auto& fullNodeNames = result.setup.nodeNames;
    std::vector<double>& fullNodePressures = result.setup.pressures;

    for (const auto& nodeName : fullNodeNames) {
        auto it = owner_.network_.getKeyToVertex().find(nodeName);
        if (it == owner_.network_.getKeyToVertex().end()) {
            continue;
        }
        builder.addFlowBalance({it->second}, true, g,
            result.setup.vertexToParamIndexVec, partition.incidentEdgesByVertex,
            owner_.network_.densityCache(), fullNodePressures);
    }
    // Primary と同じ連結成分解析で、固定圧境界のない成分へゲージアンカーを付ける。
    builder.addGaugeAnchors(
        g,
        result.setup.vertexToParamIndexVec,
        fullNodePressures,
        &partition.incidentEdgesByVertex,
        owner_.logFile_,
        /*anchorWeight=*/1.0);

    result.ok = runFullNodeTrials(
        constants,
        builder.view(),
        result.summary,
        result.setup,
        ventilation::makePressureSolverTolerances(constants).massBalanceMaxAbs,
        fallbackLog);

    result.pressures.resize(boost::num_vertices(g));
    auto vrB = boost::vertices(g);
    for (auto v : boost::make_iterator_range(vrB)) {
        const auto& node = g[v];
        if (node.calc_p) {
            size_t idx = vToParamIdxFull[v];
            result.pressures[v] = fullNodePressures[idx];
        } else {
            result.pressures[v] = node.current_p;
        }
    }

    return result;
}

PressureFallbackSolver::FullNodeSetup PressureFallbackSolver::buildFullNodeSetup(
    const Graph& graph,
    const PressureMap& aggregatePressureMap) {
    FullNodeSetup setup;
    size_t nextIndex = 0;
    auto vr = boost::vertices(graph);
    for (auto v : boost::make_iterator_range(vr)) {
        const auto& node = graph[v];
        if (!node.calc_p) {
            continue;
        }
        setup.vertexToParamIndex[v] = nextIndex++;
        setup.nodeNames.push_back(node.key);
    }
    setup.pressures.resize(nextIndex, 0.0);
    for (const auto& kv : setup.vertexToParamIndex) {
        Vertex v = kv.first;
        size_t idx = kv.second;
        const auto& node = graph[v];
        double p0 = aggregatePressureMap.count(node.key)
                        ? aggregatePressureMap.at(node.key)
                        : node.current_p;
        setup.pressures[idx] = p0;
    }
    setup.vertexToParamIndexVec.assign(static_cast<size_t>(boost::num_vertices(graph)), -1);
    for (const auto& kv : setup.vertexToParamIndex) {
        setup.vertexToParamIndexVec[static_cast<size_t>(kv.first)] = static_cast<int>(kv.second);
    }
    return setup;
}

bool PressureFallbackSolver::runFullNodeTrials(const SimulationConstants& constants,
                                     const ventilation::PressureNewtonProblem& native,
                                     ventilation::PressureSearchSummary& fullSummary,
                                     FullNodeSetup& setup,
                                     double massBalanceMaxAbs,
                                     const std::function<void(int, const std::string&)>& fallbackLog) {
    bool physicalAccepted = false;
    auto log2 = [&](const std::string& msg) { fallbackLog(2, msg); };
    PressureCeresTrials trials(owner_.network_, owner_.logFile_);

    const double massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    auto checkFlow = [&]() -> bool {
        auto eval = flowEval_.evaluatePressureSolution(
            flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParamIndexVec),
            massBalanceMaxAbs, /*keepBranchFlows=*/false, massBalanceRelative);
        if (eval.flowOk && eval.accepted) {
            physicalAccepted = true;
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << eval.solvedNodeMetrics.maxAbs;
            fallbackLog(2, "[全節点] 仮ネットワーク物理収支合格 | mass_maxAbs=" + os.str());
            return true;
        }
        return false;
    };

    if (ventilation::tryFallbackLm(native, massBalanceMaxAbs, constants.maxInnerIterations,
                                   fullSummary, checkFlow)) return true;
    auto fallback = ventilation::pressureCeresProblem(native);
    auto& fullProblem = *fallback;
    auto checkPhysical = [&]() {
        return std::isfinite(fullSummary.final_cost) && checkFlow();
    };

    auto tryTrial = [&](const std::string& startMsg,
                        const std::string& successPrefix,
                        const std::function<void(ceres::Solver::Options&)>& configure,
                        bool normalizeFlowResiduals = false) {
        if (physicalAccepted) return;
        auto r = trials.runSolverTrial(startMsg,
                                       /*successLog=*/"",
                                       fullProblem,
                                       fullSummary,
                                       constants.ventilationTolerance,
                                       configure,
                                       log2, normalizeFlowResiduals);
        // Ceres CONVERGENCE は診断。物理合格で打ち切る。
        if (r.converged) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << fullSummary.final_cost;
            fallbackLog(2, successPrefix + os.str() + " | tol=" + std::to_string(r.usedTolerance));
        }
        (void)checkPhysical();
    };

    for (const auto& t : ventilation::fullNodeTrustRegionTrials()) {
        if (physicalAccepted) break;
        tryTrial(
            t.startLog,
            t.successLog,
            [&](ceres::Solver::Options& o) { t.configure(o, constants); }, t.normalizeFlowResiduals);
    }

    if (!physicalAccepted) {
        fallbackLog(2, "[全節点-⑤] 段階的緩和法でソルバーを再実行します");
        auto r = trials.runTwoStageRelaxation(
            constants,
            fullProblem,
            fullSummary,
            "[全節点-⑤] 段階1",
            "[全節点-⑤] 段階2",
            [&](const ventilation::PressureSearchSummary& s1) {
                std::ostringstream os;
                os << std::scientific << std::setprecision(6) << s1.final_cost;
                fallbackLog(3, "[全節点-⑤] 段階1完了 | residual=" + os.str());
            },
            log2);
        (void)r;
        if (checkPhysical()) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << fullSummary.final_cost;
            fallbackLog(2, "[全節点-⑤] 物理合格 | residual=" + os.str() + " | tol=" +
                               std::to_string(r.usedTolerance));
        }
    }

    tryTrial("[全節点-⑥] Line Search方式でソルバーを再実行します",
             "[全節点-⑥] Ceres CONVERGENCE | residual=",
             [&](ceres::Solver::Options& o) {
                 ventilation::configureLineSearchLbfgs(o, constants);
             });

    if (!physicalAccepted) {
        fallbackLog(2, "[全節点-⑦] 超精密設定で最終試行します");
        const double refCost = fullSummary.final_cost;
        auto r = trials.runUltraPreciseTrial(
            constants,
            fullProblem,
            fullSummary,
            "[全節点-⑦] 超精密設定",
            refCost,
            [&](double usedTol) {
                fallbackLog(3, "[全節点-⑦] 調整済み許容誤差=" + std::to_string(usedTol));
            },
            log2);
        (void)r;
        if (checkPhysical()) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << fullSummary.final_cost;
            fallbackLog(2, "[全節点-⑦] 物理合格 | residual=" + os.str() + " | tol=" +
                               std::to_string(r.usedTolerance));
        }
    }

    // ok: 仮ネットワーク上で質量収支合格（復元後の iface は decision 側）
    return physicalAccepted;
}

