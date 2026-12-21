#include "core/ventilation/pressure_fallback_lm.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_native_constraints.h"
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

    const double massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    auto checkFlow = [&]() -> bool {
        auto eval = flowEval_.evaluatePressureSolution(
            flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParamIndexVec),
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
