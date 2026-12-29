#include "core/people.h"
#include "network/humidity_network.h"
#include "hrv/hrv_controller.h"
#include "network/ventilation_network.h"
#include "core/humidity/humidity_coupling.h"
#include "types/common_types.h"
#include "core/ventilation/flow_law.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace {
constexpr double roundoffKgS = 1e-14;

// Only called for a stopped, storage-free AC with a tiny net outlet.
// An intentional prescribed flow, even below roundoff, is not pressure noise.
bool pressureOutletOnly(const Graph& graph, const std::string& key,
                        const std::vector<HumidityBranchFlow>* trialFlows) {
    bool outgoing = false;
    size_t slot = 0;
    for (auto e : graph.edges()) {
        const auto& branch = graph[e];
        const double volume = trialFlows ? (*trialFlows)[slot].volume : branch.flow_rate;
        ++slot;
        if (!branch.current_enabled || volume == 0.) continue;
        auto from = graph.source(e);
        auto to = graph.target(e);
        if (volume < 0.) std::swap(from, to);
        if (graph[to].key == key) return false;
        if (graph[from].key != key) continue;
        const auto law = FlowCalculation::resolveFlowLaw(branch);
        if (law == FlowCalculation::FlowLaw::FixedVolume ||
            law == FlowCalculation::FlowLaw::Unknown) return false;
        outgoing = true;
    }
    return outgoing;
}

// The pressure solver can leave one-sided roundoff at storage-free coils.
// Any removed transport is removed at both ends, never from just one row.
void removeAirconPressureRoundoff(const VertexProperties& node, const Graph& vGraph,
                                  Vertex v, HumidityNetworkTerms& terms,
                                  const std::vector<HumidityBranchFlow>* trialFlows) {
    // A passive aircon with no storage, sink or outflow has no mixing
    // equation. A pressure solve can leave roundoff on its inlet only.
    // Remove that transfer at BOTH ends so the existing isolated-node
    // equation retains x_n. Never drop a balanced through-flow.
    if (node.type != "aircon" || node.v != 0 || node.moisture_capacity != 0) return;
    if (terms.outSum[v] == 0 && !terms.inflow[v].empty() &&
        terms.moistureLinks[v].empty() && !terms.genByVertex.count(v)) {
        double incoming = 0;
        for (const auto& link : terms.inflow[v]) incoming += link.second;
        if (incoming <= roundoffKgS) {
            for (const auto& [src, rate] : terms.inflow[v])
                terms.outSum[src] = std::max(0.0, terms.outSum[src] - rate);
            terms.inflow[v].clear();
        }
    }
    // Outlet-only roundoff would otherwise give m*x=0 and erase x_n.
    // Drop the same transfer from every receiving row, keeping adjacency.
    if (!node.on &&
        terms.inflow[v].empty() && terms.outSum[v] > 0 && terms.outSum[v] <= roundoffKgS &&
        terms.moistureLinks[v].empty() && !terms.genByVertex.count(v) &&
        pressureOutletOnly(vGraph, node.key, trialFlows)) {
        for (Vertex dst : terms.ventNeighbors[v]) {
            auto& links = terms.inflow[dst];
            links.erase(std::remove_if(links.begin(), links.end(),
                [v](const auto& link) { return link.first == v; }), links.end());
        }
        terms.outSum[v] = 0.;
    }
}
} // namespace

HumidityNetwork::HumidityNetwork()
    : humiditySolverContext_(std::make_unique<core::humidity::HumiditySolverContext>()),
      humidistatSolverContext_(std::make_unique<core::humidity::HumiditySolverContext>()) {}

HumidityNetwork::~HumidityNetwork() = default;
HumidityNetwork::HumidityNetwork(HumidityNetwork&&) noexcept = default;
HumidityNetwork& HumidityNetwork::operator=(HumidityNetwork&&) noexcept = default;

core::humidity::HumiditySolverContext& HumidityNetwork::humiditySolverContext() {
    return *humiditySolverContext_;
}

core::humidity::HumiditySolverContext& HumidityNetwork::humidistatSolverContext() {
    return *humidistatSolverContext_;
}

bool HumidityNetworkTerms::addRecoveryRow(const Graph& graph, Vertex target, Vertex inlet,
                                           Vertex other, double fraction) {
    const auto& n = graph[target];
    if (n.calc_x || n.v != 0. || n.moisture_capacity != 0. ||
        !moistureLinks[target].empty() || genByVertex.count(target) || boundaryMix.count(target))
        return false;
    boundaryMix[target] = {{inlet,1.-fraction},{other,fraction}};
    updateVertices.push_back(target);
    return true;
}

void HumidityNetwork::buildTerms(ConstNodeStateView nodeState,
                                 const VentilationNetwork& ventNetwork,
                                 HumidityNetworkTerms& terms,
                                 const std::vector<HumidityBranchFlow>* trialFlows) const {
    ensureNodeIndex(nodeState);
    const auto& tGraph = nodeState.graph;
    const auto& vGraph = ventNetwork.getGraph();
    if (trialFlows && trialFlows->size() != vGraph.edgeCount())
        throw std::invalid_argument("humidity trial flow count does not match ventilation graph");
    collectGenerationAndRefreshNodes(tGraph, vGraph, terms);
    const size_t nV = tGraph.vertexCount();
    resetTransportTerms(terms, nV);
    // Apply the same drain to the implicit solve and the independent acceptance check.
    for (const auto& [v, rate] : humiditySolverContext_->roomCondensation)
        terms.genByVertex[v] -= rate;

    assembleVentilationTerms(vGraph, terms, nV, trialFlows);
    assembleMaterialTerms(tGraph, terms);
    selectHumidityRows(tGraph, vGraph, terms, trialFlows);
}

void HumidityNetwork::buildStepTerms(ConstNodeStateView state, const VentilationNetwork& vent,
                                     HumidityNetworkTerms& terms, bool dryRecovery) const {
    buildTerms(state, vent, terms);
    if (dryRecovery) hrv::addDryHumidityRows(state.graph, vent, nodeKeyToVertex, terms);
}

static void addOccupantWater(const Graph& tGraph,HumidityNetworkTerms& terms) {
    for (const auto& source : people::sources()) {
        if (source.n)
            terms.genByVertex[source.room] += people::water(source, tGraph[source.room].current_t);
    }
}

void HumidityNetwork::collectGenerationAndRefreshNodes(const Graph& tGraph, const Graph& vGraph,
                                                       HumidityNetworkTerms& terms) const {
    const auto& tKeyToV = nodeKeyToVertex;
    const size_t nV = static_cast<size_t>(tGraph.vertexCount());
    // Validate the cached endpoints during the existing generation pass. Even
    // disabled branches participate: a same-size rebuild can change their endpoints.
    bool rebuild = moistureNodes_.empty() || ventEndpoints_.size() != vGraph.edgeCount();
    terms.genByVertex.clear();
    size_t slot = 0;
    for (auto e : vGraph.edges()) {
        if (!rebuild) {
            const auto& endpoints = ventEndpoints_[slot++];
            rebuild = endpoints.from >= nV || endpoints.to >= nV ||
                tGraph[endpoints.from].key != vGraph[vGraph.source(e)].key ||
                tGraph[endpoints.to].key != vGraph[vGraph.target(e)].key;
        }
        const auto& ep = vGraph[e];
        if (!ep.current_enabled) continue;
        const double g = ep.current_humidity_generation;
        if (g == 0.0) continue;
        auto itT = tKeyToV.find(ep.target);
        if (itT == tKeyToV.end()) continue;
        terms.genByVertex[itT->second] += g;
    }

    addOccupantWater(tGraph,terms);
    if (rebuild) rebuildMoistureNodes(tGraph, vGraph);
}

void HumidityNetwork::resetTransportTerms(HumidityNetworkTerms& terms, size_t nV) const {
    // 同じ節点集合で使い回す項は、前回書いた節点だけを消せばよい。
    const bool reuse = !terms.nodes.empty() && terms.nodes == moistureNodes_ &&
        terms.outSum.size() == nV && terms.inflow.size() == nV && terms.moistureLinks.size() == nV &&
        terms.phaseChangeLinks.size() == nV && terms.ventNeighbors.size() == nV;

    if (reuse) for (Vertex v : moistureNodes_) terms.outSum[v] = 0.0;
    else terms.outSum.assign(nV, 0.0);
    const auto clearLists = [&](auto& lists) {
        if (reuse) {
            for (Vertex v : moistureNodes_) lists[v].clear();
            return;
        }
        lists.resize(nV);
        for (auto& list : lists) list.clear();  // 確保済みの領域は残す
    };
    clearLists(terms.inflow);
    clearLists(terms.moistureLinks);
    clearLists(terms.phaseChangeLinks);
    clearLists(terms.ventNeighbors);
    terms.updateVertices.clear();
    terms.boundaryMix.clear();
    terms.nodes = moistureNodes_;
}

void HumidityNetwork::assembleVentilationTerms(const Graph& vGraph, HumidityNetworkTerms& terms,
                                              size_t nV,
                                              const std::vector<HumidityBranchFlow>* trialFlows) const {
    std::fill(ventPairSlots_.begin(), ventPairSlots_.end(), VentPairSlots{});

    // 換気枝から inflow/outflow を構築し、有効枝は流量ゼロでも無向隣接を登録
    size_t slot = 0;
    for (auto e : vGraph.edges()) {
        const auto [from, to, pair] = ventEndpoints_[slot];
        const auto& ep = vGraph[e];
        const auto flow = trialFlows ? (*trialFlows)[slot] :
            HumidityBranchFlow{ep.flow_rate, ep.advection_density_ratio};
        ++slot;
        if (!ep.current_enabled || from >= nV || to >= nV) continue;

        // 空調に接する枝も湿気移流に含める。暖房・停止の過乾燥防止は
        // 求解前の吸込湿度同期（supplyX パススルー）であり、枝を切ると
        // 異室回路で水分が保存されない。
        auto& slots = ventPairSlots_[pair];
        // Preserve the first enabled edge's original adjacency order.
        if (from != to && !slots.connected) {
            terms.ventNeighbors[from].push_back(to);
            terms.ventNeighbors[to].push_back(from);
            slots.connected = true;
        }

        const double f = flow.volume; // [m3/s]
        if (f == 0.0) continue;

        Vertex src = from;
        Vertex dst = to;
        double mDot = f * PhysicalConstants::DENSITY_DRY_AIR * flow.densityRatio; // [kg/s]
        if (mDot < 0.0) {
            mDot = -mDot;
            std::swap(src, dst);
        }

        terms.outSum[src] += mDot;
        // 同一 source→dst の複数枝は合算（連鎖展開の重複キー対策）
        auto& ins = terms.inflow[dst];
        auto& index = src <= dst ? slots.ascending : slots.descending;
        if (index == VentPairSlots::missing) {
            index = ins.size();
            ins.push_back({src, mDot});
        } else {
            ins[index].second += mDot;
        }
    }
}

void HumidityNetwork::assembleMaterialTerms(const Graph& tGraph, HumidityNetworkTerms& terms) const {
    // 湿気回路網（双方向）
    for (auto e : moistureEdges_) {
        const auto& ep = tGraph[e];
        if (!ep.current_enabled) continue;
        const double k = ep.moisture_conductance;
        const Vertex sv = tGraph.source(e);
        const Vertex tv = tGraph.target(e);
        terms.moistureLinks[sv].push_back({tv, k});
        terms.moistureLinks[tv].push_back({sv, k});
        // 潜熱・相変化診断は phase_change のみ（未指定は既定 phase_change）
        if (ep.moisture_transfer_type.empty() || ep.moisture_transfer_type == "phase_change") {
            terms.phaseChangeLinks[sv].push_back({tv, k});
            terms.phaseChangeLinks[tv].push_back({sv, k});
        }
    }
}

void HumidityNetwork::selectHumidityRows(const Graph& tGraph, const Graph& vGraph,
                                         HumidityNetworkTerms& terms,
                                         const std::vector<HumidityBranchFlow>* trialFlows) const {
    // 除湿時だけ supplyX を固定。暖房・停止・乾きコイルは同じ線形系で
    // 混合湿度を解き、還気循環による水分の消失を防ぐ。
    // Keep the graph order for corrections that affect both ends of a flow.
    for (Vertex v : airconNodes_)
        if (airconHumidityPassthrough(tGraph[v]))
            removeAirconPressureRoundoff(tGraph[v], vGraph, v, terms, trialFlows);
    std::copy_if(humidityRowOrder_.begin(), humidityRowOrder_.end(),
                 std::back_inserter(terms.updateVertices),
                 [&](Vertex v) { return humiditySolveNode(tGraph[v]); });
}

void HumidityNetwork::ensureNodeIndex(ConstNodeStateView nodeState) const {
    const Graph* ptr = &nodeState.graph;
    const size_t nV = static_cast<size_t>(nodeState.graph.vertexCount());
    const size_t nE = static_cast<size_t>(nodeState.graph.edgeCount());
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
    condensationCandidates_.rooms.clear();
    condensationCandidates_.airSurfaceEdges.clear();
    for (auto v : graph.vertices()) {
        nodeKeyToVertex.emplace(graph[v].key, v);
        if (graph[v].type == "normal") condensationCandidates_.rooms.push_back(v);
    }
    moistureEdges_.clear();
    for (auto e : graph.edges()) {
        if (graph[e].moisture_conductance > 0.0) moistureEdges_.push_back(e);
        const auto& a = graph[graph.source(e)].type;
        const auto& b = graph[graph.target(e)].type;
        // Include ALL parallel air/surface edges: an explicit vapour link
        // of any branch type can suppress the implicit convection film.
        if ((a == "normal" && b == "layer") || (a == "layer" && b == "normal"))
            condensationCandidates_.airSurfaceEdges.push_back(e);
    }
    cachedGraphPtr_ = ptr;
    cachedNumVertices_ = nV;
    cachedNumEdges_ = nE;
    cachedTopologyRevision_ = nodeState.topologyRevision;
    nodeIndexInitialized = true;
    moistureNodes_.clear();
    // グラフが変わった場合は出力キャッシュも無効化
    outputCacheInitialized = false;
    outputVerticesOrdered.clear();
    outputKeysOrdered.clear();
}

// 壁の内部など、水分の出入りも貯留もない節点では全ての項が0になる。
// 条件はどれも計算中に変わらないので、グラフが変わったときだけ集め直す。
void HumidityNetwork::rebuildMoistureNodes(const Graph& nodes, const Graph& vent) const {
    const auto count = nodes.vertexCount();
    airconNodes_.clear();
    std::vector<char> used(count, 0);
    const auto mark = [&](const std::string& key) -> Vertex {
        const auto it = nodeKeyToVertex.find(key);
        if (it == nodeKeyToVertex.end()) return count;
        used[it->second] = 1;
        return it->second;
    };
    ventEndpoints_.clear();
    ventEndpoints_.reserve(vent.edgeCount());
    std::map<std::pair<Vertex, Vertex>, std::size_t> pairIds;
    for (auto e : vent.edges()) {
        const Vertex from = mark(vent[vent.source(e)].key);
        const Vertex to = mark(vent[vent.target(e)].key);
        const auto it = pairIds.try_emplace(std::minmax(from, to), pairIds.size()).first;
        ventEndpoints_.push_back({from, to, it->second});
    }
    ventPairSlots_.resize(pairIds.size());
    for (const auto& e : moistureEdges_)
        used[nodes.source(e)] = used[nodes.target(e)] = 1;
    for (auto v : nodes.vertices()) {
        const auto& n = nodes[v];
        if (n.calc_x || n.v != 0.0 || n.moisture_capacity != 0.0) used[v] = 1;
        if (n.type == "aircon") {
            airconNodes_.push_back(v);
            used[v] = 1;
            mark(n.set_node);
            mark(n.in_node);
        }
    }
    moistureNodes_.clear();
    for (size_t v = 0; v < used.size(); ++v) if (used[v]) moistureNodes_.push_back(static_cast<Vertex>(v));
    humidityRowOrder_ = moistureNodes_;
    std::sort(humidityRowOrder_.begin(), humidityRowOrder_.end(), [&](Vertex a, Vertex b) {
        return nodes[a].key < nodes[b].key;
    });
}
