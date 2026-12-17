#include "core/ventilation/air_density.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/edge_mutation_guard.h"
#include "core/ventilation/flow_law.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_solver_internal.h"

#include <map>

PressureFallbackSolver::InterfaceFreezeResult PressureFallbackSolver::freezeInterfaceFlows(
        Graph& g,
        ventilation::EdgeMutationGuard& edgeGuard,
        const SupernodePartition& partition,
        const AggregateMapping& aggregateMapping,
        const PressureMap& aggregatePressureMap,
        const PressureMap& prevPressureMap,
        int outer,
        const FallbackLogger& fallbackLog) {
    InterfaceFreezeResult result;
    const auto& vToParamIdx = aggregateMapping.vertexToParamIndex;
    const auto& v2i = partition.v2i;
    const auto& groupOfVertex = partition.groupOfVertex;

    const PressureMap& pressureMapForFixed = (outer >= 2) ? prevPressureMap : aggregatePressureMap;
    auto indivOpt = flowEval_.calculateIndividualFlowRates(
        flowEval_.vertexPressuresFromMap(pressureMapForFixed));
    if (!indivOpt) {
        fallbackLog(2, "[界面] 固定流量化スキップ: 風量評価失敗");
        result.skipped = true;
        return result;
    }
    std::map<std::string, double> indivFlows = std::move(*indivOpt);

    auto erInt = boost::edges(g);
    for (auto e : boost::make_iterator_range(erInt)) {
        auto sv = boost::source(e, g);
        auto tv = boost::target(e, g);
        auto itS = vToParamIdx.find(sv);
        auto itT = vToParamIdx.find(tv);
        if (itS != vToParamIdx.end() && itT != vToParamIdx.end() && itS->second == itT->second) {
            const auto& epz = g[e];
            auto itId = indivFlows.find(epz.unique_id);
            if (itId != indivFlows.end()) itId->second = 0.0;
        }
    }

    auto er2 = boost::edges(g);
    for (auto e : boost::make_iterator_range(er2)) {
        auto sv = boost::source(e, g);
        auto tv = boost::target(e, g);
        auto& ep = g[e];

        int si = v2i.at(sv);
        int ti = v2i.at(tv);
        int gidS = groupOfVertex[si];
        int gidT = groupOfVertex[ti];
        bool crossCluster = (gidS != gidT) && (gidS >= 0 || gidT >= 0);
        if (!crossCluster) continue;
        if (ep.type == "fixed_flow") {
            result.alreadyFixed++;
            continue;
        }

        auto itf = indivFlows.find(ep.unique_id);
        if (itf != indivFlows.end()) {
            // mass: 固定流量は ρ0 の体積として数えるので、元の枝の ṁ/ρ0 で固定する。
            // 界面流量の一致判定（frozenFlows）は体積流量のまま。
            double fixedFlow = itf->second;
            if (ventilation::flow_curve::massBalance()) {
                fixedFlow *= ventilation::massFlowRatio(
                    FlowCalculation::resolveFlowLaw(ep), itf->second,
                    ventilation::dryDensity(g[sv].current_t, g[sv].current_x), ventilation::dryDensity(g[tv].current_t, g[tv].current_x));
            }
            edgeGuard.convertToFixedFlow(e, fixedFlow);
            result.frozenFlows.emplace_back(e, itf->second);
            result.fixedFlowCount++;
        }
    }
    const std::string flowSource = (outer >= 2) ? "source=全節点(prev)" : "source=集約(current)";
    fallbackLog(2, "[界面] 固定流量化ブランチ=" + std::to_string(result.fixedFlowCount) +
                      " | already_fixed=" + std::to_string(result.alreadyFixed) +
                      " | " + flowSource);
    return result;
}
