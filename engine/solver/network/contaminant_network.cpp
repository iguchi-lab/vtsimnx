#include "network/contaminant_network.h"

#include "network/ventilation_network.h"
#include "transport/concentration_flow.h"

#include <algorithm>
#include <unordered_set>

#include <boost/range/iterator_range.hpp>

void ContaminantNetwork::buildTerms(ConstNodeStateView nodeState,
                                    const VentilationNetwork& ventNetwork,
                                    ContaminantNetworkTerms& terms,
                                    const SimulationConstants& constants) const {
    ensureNodeIndex(nodeState);
    const auto& tGraph = nodeState.graph;
    const auto& vGraph = ventNetwork.getGraph();
    const auto& tKeyToV = nodeKeyToVertex;

    const auto idxOf = [](Vertex v) -> size_t { return static_cast<size_t>(v); };
    const size_t nV = static_cast<size_t>(boost::num_vertices(tGraph));

    // 生成項: dust_generation を target 側へ集計（濃度の基準と流量の単位に従う）
    terms.genByVertex.clear();
    terms.genByVertex.reserve(boost::num_vertices(tGraph) / 4 + 1);
    for (auto e : boost::make_iterator_range(boost::edges(vGraph))) {
        const auto& ep = vGraph[e];
        if (!ep.current_enabled) continue;
        const double g = ep.current_dust_generation;
        if (g == 0.0) continue;
        auto itT = tKeyToV.find(ep.target);
        if (itT == tKeyToV.end()) continue;
        terms.genByVertex[itT->second] += g;
    }

    // 運搬量を決める流量（実体積または基準密度換算）。eta は inflow のみに適用。
    terms.outSum.assign(nV, 0.0); // Σ(outflow) [m3/s]
    terms.inSum.assign(nV, 0.0);
    terms.inflow.assign(nV, {});
    terms.inflow.reserve(nV);

    for (auto e : boost::make_iterator_range(boost::edges(vGraph))) {
        const auto& ep = vGraph[e];
        if (!ep.current_enabled) continue;

        const Vertex vSv = boost::source(e, vGraph);
        const Vertex vTv = boost::target(e, vGraph);

        if (ep.flow_rate == 0.0) continue;
        const double eta = ep.eta; // 未設定は0

        // nodeGraph 側の頂点へマッピング
        const std::string& kS = vGraph[vSv].key;
        const std::string& kT = vGraph[vTv].key;
        auto itTS = tKeyToV.find(kS);
        auto itTT = tKeyToV.find(kT);
        if (itTS == tKeyToV.end() || itTT == tKeyToV.end()) continue;
        Vertex tS = itTS->second;
        Vertex tT = itTT->second;

        Vertex src = tS;
        Vertex dst = tT;
        const auto upstream = ep.flow_rate >= 0.0 ? tS : tT;
        double q = transport::concentrationFlow(ep, tGraph[upstream].current_t, tGraph[upstream].current_x, constants);
        if (q < 0.0) {
            q = -q;
            src = tT;
            dst = tS;
        }

        terms.outSum[idxOf(src)] += q;
        terms.inSum[idxOf(dst)] += q;
        // 同一 source→dst の複数枝は合算（湿度側と同様。連鎖展開の重複キー対策）
        const double qEff = q * (1.0 - eta);
        auto& ins = terms.inflow[idxOf(dst)];
        bool merged = false;
        for (auto& in : ins) {
            if (in.first == src) {
                in.second += qEff;
                merged = true;
                break;
            }
        }
        if (!merged) {
            ins.push_back({src, qEff});
        }
    }

    // HRV内部のゼロ容量節点も連立する。公開出力のcalc_cフラグは変えず、
    // OA→SA / RA→EAを遅れや濃度0の固定境界なしで接続する。
    std::unordered_set<Vertex> hrvVertices;
    for (auto v : boost::make_iterator_range(boost::vertices(tGraph))) {
        const auto& node = tGraph[v];
        if (node.type != "hrv") continue;
        hrvVertices.insert(v);
        if (node.ac_spec.is_object() && node.ac_spec.contains("exhaust_node") &&
            node.ac_spec["exhaust_node"].is_string()) {
            auto it = tKeyToV.find(node.ac_spec["exhaust_node"].get<std::string>());
            if (it != tKeyToV.end()) hrvVertices.insert(it->second);
        }
    }

    // 更新対象をkeyでソートして決定性を確保
    terms.updateVertices.clear();
    terms.updateVertices.reserve(nV / 4 + 1);
    for (auto v : boost::make_iterator_range(boost::vertices(tGraph))) {
        if (tGraph[v].calc_c || hrvVertices.count(v)) terms.updateVertices.push_back(v);
    }
    std::sort(terms.updateVertices.begin(), terms.updateVertices.end(), [&](Vertex a, Vertex b) {
        return tGraph[a].key < tGraph[b].key;
    });
}

void ContaminantNetwork::ensureNodeIndex(ConstNodeStateView nodeState) const {
    const Graph* ptr = &nodeState.graph;
    const size_t nV = static_cast<size_t>(boost::num_vertices(nodeState.graph));
    const size_t nE = static_cast<size_t>(boost::num_edges(nodeState.graph));
    if (nodeIndexInitialized &&
        cachedGraphPtr_ == ptr &&
        cachedNumVertices_ == nV &&
        cachedNumEdges_ == nE &&
        cachedTopologyRevision_ == nodeState.topologyRevision) {
        return;
    }

    nodeKeyToVertex.clear();
    const auto& graph = nodeState.graph;
    nodeKeyToVertex.reserve(nV);
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        nodeKeyToVertex.emplace(graph[v].key, v);
    }
    cachedGraphPtr_ = ptr;
    cachedNumVertices_ = nV;
    cachedNumEdges_ = nE;
    cachedTopologyRevision_ = nodeState.topologyRevision;
    nodeIndexInitialized = true;
    outputCacheInitialized = false;
    outputVerticesOrdered.clear();
    outputKeysOrdered.clear();
}
