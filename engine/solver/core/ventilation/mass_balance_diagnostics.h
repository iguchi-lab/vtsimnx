#pragma once

#include "core/ventilation/air_density.h"
#include "core/ventilation/flow_law.h"
#include "../../vtsim_solver.h"
#include "core/ventilation/pressure_balance.h"
#include "core/ventilation/pressure_solver.h"

#include <boost/range/iterator_range.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <unordered_map>

namespace ventilation {

// 診断専用。圧力の残差・受理判定には使わない（既定の受理は体積流量収支、§7-6.1。
// ventilation_balance="mass" の受理は PressureFlowEval の Σṁ/ρ0）。
// 各枝の質量流量を風上ノードの ρ(T)·Q とし、calc_p ノードで流入を正に集計する。
struct MassBalanceDiagnostics {
    FlowBalanceMap volumeBalances; // [m³/s]
    FlowBalanceMap massBalances;   // [kg/s]
    double maxAbsVolume = 0.0;           // [m³/s]
    double maxAbsMass = 0.0;             // [kg/s]
    double maxAbsVolumeEquivalent = 0.0; // max |r_m,i| / ρ_i [m³/s]、ε_v と同じ単位
    // max |r_m,i| / (½ Σ_j ρ_up |Q_ij|)。通過質量流量がないノードは対象外。
    double maxRelative = 0.0;
    std::string maxRelativeNode;
    std::size_t nodeCount = 0;
    // 全枝の流量が branchFlows にある
    bool complete = true;
    bool finite = true;
};

inline MassBalanceDiagnostics computeUpwindMassBalanceDiagnostics(
        const Graph& graph,
        const BranchFlowRateMap& branchFlows) {
    MassBalanceDiagnostics out;
    std::unordered_map<std::string, double> throughput;
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        if (!graph[v].calc_p) continue;
        out.volumeBalances[graph[v].key] = 0.0;
        out.massBalances[graph[v].key] = 0.0;
        throughput[graph[v].key] = 0.0;
    }

    auto accumulate = [&](const std::string& key, double sign, double q, double m) {
        auto it = out.massBalances.find(key);
        if (it == out.massBalances.end()) return;
        it->second += sign * m;
        out.volumeBalances[key] += sign * q;
        throughput[key] += 0.5 * std::abs(m);
    };

    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        const auto it = branchFlows.find(graph[e].unique_id);
        if (it == branchFlows.end()) {
            out.complete = false;
            continue;
        }
        const double q = it->second;
        const auto sv = boost::source(e, graph);
        const auto tv = boost::target(e, graph);
        if (!std::isfinite(q)) {
            out.finite = false;
            continue;
        }
        if (q == 0.0 || sv == tv) continue;
        const bool moist = flow_curve::runtimeTuning().moistDensity;
        const auto& upstream = graph[q > 0.0 ? sv : tv];
        const double rhoUp = moist && FlowCalculation::isFixedVolumeFlowEdge(graph[e])
            ? PhysicalConstants::DENSITY_DRY_AIR : dryDensity(upstream.current_t, upstream.current_x);
        const double m = rhoUp * q;
        accumulate(graph[sv].key, -1.0, q, m);
        accumulate(graph[tv].key, 1.0, q, m);
    }

    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        if (!graph[v].calc_p) continue;
        const std::string& key = graph[v].key;
        const double rv = out.volumeBalances[key];
        const double rm = out.massBalances[key];
        ++out.nodeCount;
        if (!std::isfinite(rv) || !std::isfinite(rm)) {
            out.finite = false;
            continue;
        }
        out.maxAbsVolume = std::max(out.maxAbsVolume, std::abs(rv));
        out.maxAbsMass = std::max(out.maxAbsMass, std::abs(rm));
        out.maxAbsVolumeEquivalent = std::max(
            out.maxAbsVolumeEquivalent, std::abs(rm) / dryDensity(graph[v].current_t, graph[v].current_x));
        const double through = throughput[key];
        if (through > 0.0 && std::abs(rm) / through > out.maxRelative) {
            out.maxRelative = std::abs(rm) / through;
            out.maxRelativeNode = key;
        }
    }
    return out;
}

} // namespace ventilation
