#include "core/ventilation/pressure_fallback_lm.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_ceres_trials.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/pressure_newton_ceres.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_solver_trial_spec.h"
#include "network/ventilation_network.h"

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <vector>

PressureFallbackSolver::AggregateSolveResult PressureFallbackSolver::solveAggregatedNetwork(
        const SimulationConstants& constants,
        Graph& g,
        const SupernodePartition& partition,
        const PressureMap& prevPressureMap,
        const FallbackLogger& fallbackLog) {
    auto log2 = [&](const std::string& msg) { fallbackLog(2, msg); };
    PressureCeresTrials trials(owner_.network_, owner_.logFile_);

    AggregateSolveResult result;
    result.mapping = buildAggregateMapping(g, partition.vertices, partition.groupOfVertex);
    auto& vToParamIdx = result.mapping.vertexToParamIndex;
    result.pressures = initializeAggregatePressures(g, result.mapping, prevPressureMap);

    ventilation::native_pressure::ProblemBuilder builder;
    result.superCount = *std::max_element(partition.groupOfVertex.begin(), partition.groupOfVertex.end()) + 1;
    setupAggregateProblem(
        builder,
        result.mapping,
        g,
        partition.vertices,
        partition.groupOfVertex,
        prevPressureMap,
        result.pressures,
        result.superCount,
        partition.incidentEdgesByVertex);

    // A converged aggregate is only a seed. Full-node acceptance remains mandatory.
    bool aggregateConverged = ventilation::tryFallbackLm(
        builder.view(), ventilation::makePressureSolverTolerances(constants).massBalanceMaxAbs,
        constants.maxInnerIterations, result.summary, [] { return true; });
    std::unique_ptr<ceres::Problem> fallback;
    auto aggregateProblem = [&]() -> ceres::Problem& {
        if (!fallback) fallback = ventilation::pressureCeresProblem(builder.view());
        return *fallback;
    };
    auto tryAggregateTrial = [&](const std::string& label,
                         const std::function<void(ceres::Solver::Options&)>& configure,
                         bool normalizeFlowResiduals = false) {
        if (aggregateConverged) return;
        auto r = trials.runSolverTrial(label,
                                       /*successLog=*/"",
                                       aggregateProblem(),
                                       result.summary,
                                       constants.ventilationTolerance,
                                       configure,
                                       log2, normalizeFlowResiduals);
        aggregateConverged = r.converged;
        if (aggregateConverged) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << result.summary.final_cost;
            fallbackLog(2, label + " 収束 | residual=" + os.str() + " | tol=" +
                               std::to_string(r.usedTolerance));
        }
    };

    for (const auto& t : ventilation::aggregateTrustRegionTrials()) {
        if (aggregateConverged) break;
        tryAggregateTrial(t.startLog, [&](ceres::Solver::Options& o) { t.configure(o, constants); }, t.normalizeFlowResiduals);
    }

    if (!aggregateConverged) {
        fallbackLog(2, "[集約-⑤] 段階的緩和法でソルバーを再実行します");
        auto r = trials.runTwoStageRelaxation(
            constants,
            aggregateProblem(),
            result.summary,
            "[集約-⑤] 段階1",
            "[集約-⑤] 段階2",
            [&](const ventilation::PressureSearchSummary& s1) {
                std::ostringstream os;
                os << std::scientific << std::setprecision(6) << s1.final_cost;
                fallbackLog(3, "[集約-⑤] 段階1完了 | residual=" + os.str());
            },
            log2);
        aggregateConverged = r.converged;
        if (aggregateConverged) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << result.summary.final_cost;
            fallbackLog(2, "[集約-⑤] 収束 | residual=" + os.str() + " | tol=" +
                               std::to_string(r.usedTolerance));
        }
    }

    tryAggregateTrial("[集約-⑥] Line Search方式でソルバーを再実行します",
              [&](ceres::Solver::Options& o) { ventilation::configureLineSearchLbfgs(o, constants); });

    if (!aggregateConverged) {
        fallbackLog(2, "[集約-⑦] 超精密設定で最終試行します");
        const double refCost = result.summary.final_cost;
        auto r = trials.runUltraPreciseTrial(
            constants,
            aggregateProblem(),
            result.summary,
            "[集約-⑦] 超精密設定",
            refCost,
            [&](double usedTol) {
                fallbackLog(3, "[集約-⑦] 調整済み許容誤差=" + std::to_string(usedTol));
            },
            log2);
        aggregateConverged = r.converged;
        if (aggregateConverged) {
            std::ostringstream os;
            os << std::scientific << std::setprecision(6) << result.summary.final_cost;
            fallbackLog(2, "[集約-⑦] 収束 | residual=" + os.str() + " | tol=" +
                               std::to_string(r.usedTolerance));
        }
    }

    if (!aggregateConverged) {
        std::ostringstream os;
        os.setf(std::ios::scientific);
        os << std::setprecision(6) << result.summary.final_cost;
        fallbackLog(2, "[集約] 未収束 | residual=" + os.str() +
                           " | tol=" + std::to_string(constants.ventilationTolerance));
    }
    result.ok = aggregateConverged;

    auto vrA = boost::vertices(g);
    for (auto v : boost::make_iterator_range(vrA)) {
        const auto& node = g[v];
        if (node.calc_p) {
            size_t idx = vToParamIdx[v];
            result.pressureMap[node.key] = result.pressures[idx];
        } else {
            result.pressureMap[node.key] = node.current_p;
        }
    }

    if (result.superCount > 0) {
        double sumG0 = 0.0;
        int cntG0 = 0;
        for (size_t i = 0; i < partition.vertices.size(); ++i) {
            if (partition.groupOfVertex[i] != 0) continue;
            const auto& node = g[partition.vertices[i]];
            if (!node.calc_p) continue;
            auto it = result.pressureMap.find(node.key);
            if (it != result.pressureMap.end()) {
                sumG0 += it->second;
                cntG0++;
            }
        }
        if (cntG0 > 0) {
            result.anchorTargetPressure = sumG0 / static_cast<double>(cntG0);
            result.hasAnchorTarget = true;
        }
    }

    return result;
}

PressureFallbackSolver::AggregateMapping PressureFallbackSolver::buildAggregateMapping(
    const Graph& graph,
    const std::vector<Vertex>& vertices,
    const std::vector<int>& groupOfVertex) {
    AggregateMapping mapping;
    for (size_t i = 0; i < vertices.size(); ++i) {
        Vertex v = vertices[i];
        const auto& node = graph[v];
        if (!node.calc_p) {
            continue;
        }
        int gid = groupOfVertex[i];
        if (gid >= 0) {
            if (!mapping.groupToParamIndex.count(gid)) {
                size_t idx = mapping.groupToParamIndex.size();
                mapping.groupToParamIndex[gid] = idx;
            }
            mapping.vertexToParamIndex[v] = mapping.groupToParamIndex[gid];
        } else {
            size_t idx = mapping.groupToParamIndex.size() + 1000000 + i;
            mapping.vertexToParamIndex[v] = idx;
        }
        mapping.nodeNames.push_back(node.key);
    }

    std::map<size_t, size_t> remap;
    size_t next = mapping.groupToParamIndex.size();
    for (auto& kv : mapping.vertexToParamIndex) {
        size_t oldIdx = kv.second;
        if (oldIdx >= 1000000) {
            auto it = remap.find(oldIdx);
            if (it == remap.end()) {
                size_t newIdx = next++;
                remap[oldIdx] = newIdx;
                kv.second = newIdx;
            } else {
                kv.second = it->second;
            }
        }
    }
    mapping.parameterCount = next;
    // Vertex -> param index (vecS前提)
    mapping.vertexToParamIndexVec.assign(static_cast<size_t>(boost::num_vertices(graph)), -1);
    for (const auto& kv : mapping.vertexToParamIndex) {
        mapping.vertexToParamIndexVec[static_cast<size_t>(kv.first)] = static_cast<int>(kv.second);
    }
    return mapping;
}

std::vector<double> PressureFallbackSolver::initializeAggregatePressures(
    const Graph& graph,
    const AggregateMapping& mapping,
    const PressureMap& prevPressureMap) {
    std::vector<double> pressures(mapping.parameterCount, 0.0);
    for (const auto& kv : mapping.vertexToParamIndex) {
        Vertex v = kv.first;
        size_t idx = kv.second;
        const auto& node = graph[v];
        double p0 = prevPressureMap.count(node.key)
                        ? prevPressureMap.at(node.key)
                        : node.current_p;
        if (idx < pressures.size()) {
            pressures[idx] = p0;
        }
    }
    return pressures;
}

void PressureFallbackSolver::setupAggregateProblem(
    ventilation::native_pressure::ProblemBuilder& builder,
    const AggregateMapping& mapping,
    Graph& graph,
    const std::vector<Vertex>& vertices,
    const std::vector<int>& groupOfVertex,
    const PressureMap& prevPressureMap,
    std::vector<double>& aggregatePressures,
    int superCount,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex) {
    const auto* density = owner_.network_.densityCache();

    auto addNodeResidual = [&](Vertex nodeVertex) {
        builder.addFlowBalance({nodeVertex}, true, graph,
            mapping.vertexToParamIndexVec, incidentEdgesByVertex, density, aggregatePressures);
    };

    if (superCount > 0) {
        std::vector<std::vector<Vertex>> groupVertices(superCount);
        std::vector<Vertex> nonGroupVertices;
        for (size_t i = 0; i < vertices.size(); ++i) {
            const auto& node = graph[vertices[i]];
            if (!node.calc_p) continue;
            int gid = groupOfVertex[i];
            if (gid >= 0) {
                groupVertices[gid].push_back(vertices[i]);
            } else {
                nonGroupVertices.push_back(vertices[i]);
            }
        }

        for (const auto& gv : groupVertices) {
            if (gv.empty()) continue;
            builder.addFlowBalance(gv, false, graph,
                mapping.vertexToParamIndexVec, incidentEdgesByVertex, density, aggregatePressures);
        }

        for (auto v : nonGroupVertices) {
            const auto& node = graph[v];
            if (!node.calc_p) continue;
            addNodeResidual(v);
        }

        // 前回平均圧への弱い正則化（ゲージ固定とは別。流量収支を支配しない重み）。
        std::vector<double> groupMean(superCount, 0.0);
        std::vector<int> groupCount(superCount, 0);
        for (int gid = 0; gid < superCount; ++gid) {
            for (auto v : groupVertices[gid]) {
                const auto& node = graph[v];
                auto it = prevPressureMap.find(node.key);
                if (it != prevPressureMap.end()) {
                    groupMean[gid] += it->second;
                    groupCount[gid]++;
                }
            }
        }
        for (const auto& kv : mapping.groupToParamIndex) {
            int gid = kv.first;
            size_t idx = kv.second;
            if (!(gid >= 0 && gid < superCount && groupCount[gid] > 0)) {
                continue;
            }
            const double target = groupMean[gid] / static_cast<double>(groupCount[gid]);
            builder.addSoftAnchor(aggregatePressures[idx], target, /*weight=*/1e-9);
        }
    } else {
        const auto& keyToVertex = owner_.network_.getKeyToVertex();
        for (const auto& nodeName : mapping.nodeNames) {
            auto it = keyToVertex.find(nodeName);
            if (it == keyToVertex.end()) {
                continue;
            }
            addNodeResidual(it->second);
        }
    }

    // 固定圧境界のない連結成分ごとにゲージを1つだけ固定（全グループへの強固定はしない）。
    builder.addGaugeAnchors(
        graph,
        mapping.vertexToParamIndexVec,
        aggregatePressures,
        &incidentEdgesByVertex,
        owner_.logFile_,
        /*anchorWeight=*/1.0);
}
