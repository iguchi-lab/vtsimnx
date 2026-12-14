#include "network/ventilation_network.h"
#include "core/ventilation/pressure_solver.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "core/ventilation/mass_flow.h"
#include "utils/utils.h"
#include "network/thermal_network.h"

#include <iostream>
#include <set>
#include <unordered_map>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cstdint>
#include <functional>

#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range.hpp>

VentilationNetwork::VentilationNetwork() = default;
VentilationNetwork::~VentilationNetwork() = default;
VentilationNetwork::VentilationNetwork(VentilationNetwork&&) noexcept = default;
VentilationNetwork& VentilationNetwork::operator=(VentilationNetwork&&) noexcept = default;

namespace {

inline void hashCombine(std::uint64_t& seed, std::uint64_t v) {
    seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

} // namespace

// ノードを追加
Vertex VentilationNetwork::addNode(const VertexProperties& node) {
    VertexProperties props = node;
    props.name = node.key;  // nameフィールドにkeyの値を設定

    Vertex v = boost::add_vertex(props, graph);
    keyToVertex[node.key] = v;
    return v;
}

// エッジを追加
void VentilationNetwork::addEdge(const EdgeProperties& edge) {
    auto sourceIt = keyToVertex.find(edge.source);
    auto targetIt = keyToVertex.find(edge.target);
    if (sourceIt == keyToVertex.end() || targetIt == keyToVertex.end()) {
        std::vector<std::string> missingNodes;
        if (sourceIt == keyToVertex.end()) {
            missingNodes.push_back(edge.source);
        }
        if (targetIt == keyToVertex.end()) {
            missingNodes.push_back(edge.target);
        }
        std::string message = "換気ブランチ '" + edge.key + "' に必要なノードが見つかりません: ";
        for (size_t i = 0; i < missingNodes.size(); ++i) {
            message += missingNodes[i];
            if (i + 1 < missingNodes.size()) {
                message += ", ";
            }
        }
        throw std::runtime_error(message);
    }
    boost::add_edge(sourceIt->second, targetIt->second, edge, graph);
    timestepUpdateCacheInitialized = false;
}

// ノード数を取得
int VentilationNetwork::getNodeCount() const {
    return static_cast<int>(boost::num_vertices(graph));
}

// エッジ数を取得
int VentilationNetwork::getEdgeCount() const {
    return static_cast<int>(boost::num_edges(graph));
}

// キーによるノードアクセス
VertexProperties& VentilationNetwork::getNode(const std::string& key) {
    return graph[keyToVertex.at(key)];
}

void VentilationNetwork::invalidateCaches() {
    timestepUpdateCacheInitialized = false;
    timestepUpdateVertices.clear();
    timestepUpdateEdges.clear();
    pressureCacheInitialized = false;
    pressureVerticesOrdered.clear();
    pressureKeysOrdered.clear();
    flowRateCacheInitialized = false;
    flowRateEdgesOrdered.clear();
    flowRateKeysOrdered.clear();
    invalidateSupernodeCache();
    invalidatePressureSolverContext();
}

const std::vector<double>* VentilationNetwork::densityCache() const {
    if (densityByVertex_.empty()) {
        return nullptr;
    }
    return &densityByVertex_;
}

void VentilationNetwork::refreshDensityCache() {
    const size_t n = static_cast<size_t>(boost::num_vertices(graph));
    densityByVertex_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        densityByVertex_[i] = calculateDensity(graph[static_cast<Vertex>(i)].current_t);
    }
}

std::uint64_t VentilationNetwork::pressureStructureSignature() const {
    std::uint64_t h = 0;
    hashCombine(h, static_cast<std::uint64_t>(boost::num_vertices(graph)));
    hashCombine(h, static_cast<std::uint64_t>(boost::num_edges(graph)));

    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        hashCombine(h, graph[v].calc_p ? 1ULL : 0ULL);
    }

    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        const auto& ep = graph[e];
        hashCombine(h, ep.current_enabled ? 1ULL : 0ULL);
        hashCombine(h, static_cast<std::uint64_t>(std::hash<std::string>{}(ep.type)));
        hashCombine(h, static_cast<std::uint64_t>(boost::source(e, graph)));
        hashCombine(h, static_cast<std::uint64_t>(boost::target(e, graph)));
    }
    // 残差の構成（キャッシュした primary Problem）が収支の設定に依存する。
    if (massBalance_) {
        hashCombine(h, openingDensityUpwind_ ? 0x6d61737375ULL : 0x6d61737372ULL);
    }
    return h;
}

void VentilationNetwork::invalidatePressureSolverContext() {
    pressureStructureValid_ = false;
    pressureStructureSig_ = 0;
    densityByVertex_.clear();
    pressureSolver_.reset();
}

// データから換気回路網を構築
void VentilationNetwork::buildFromData(const std::vector<VertexProperties>& allNodes,
                                       const std::vector<EdgeProperties>& ventilationBranches,
                                       const SimulationConstants& simConstants,
                                       std::ostream& logs) {
    // 再構築に備えて内部状態をリセット（積み増し防止）
    graph = Graph{};
    keyToVertex.clear();
    invalidateCaches();
    lastPressureConverged = false;
    windPressureHistory_.clear();

    // pressureCalc=false でも、熱計算（移流）で換気ブランチの fixed_flow 等が必要になるため
    // 換気回路網自体は構築しておく（圧力は解かない）。
    if (simConstants.pressureCalc || simConstants.temperatureCalc || simConstants.humidityCalc || simConstants.concentrationCalc) {
        writeLog(logs, "  換気回路網を作成中...");
        int verbosity = simConstants.logVerbosity;
        if (verbosity < 0) verbosity = 1;
        // 換気ブランチ両端のノードを収集
        std::set<std::string> allNodeKeys;
        for (const auto& edge : ventilationBranches) {
            allNodeKeys.insert(edge.source);
            allNodeKeys.insert(edge.target);
        }

        // 必要なノードのみ追加
        for (const auto& node : allNodes) {
            if (allNodeKeys.find(node.key) != allNodeKeys.end()) {
                addNode(node);
                if (verbosity >= 2) {
                    std::ostringstream oss;
                    oss << "    換気回路網にノードを追加: " << node.key << " (" << node.type << ") "
                        << "calc_p:" << (node.calc_p ? "true" : "false") << " "
                        << "calc_t:" << (node.calc_t ? "true" : "false") << " "
                        << "calc_x:" << (node.calc_x ? "true" : "false") << " "
                        << "calc_c:" << (node.calc_c ? "true" : "false");
                    writeLog(logs, oss.str());
                }
            }
        }

        // 換気ブランチを追加
        for (const auto& edge : ventilationBranches) {
            addEdge(edge);
        }

        // pressureCalc=false の場合でも、熱計算（移流）で流量が必要になる。
        // - fixed_flow はもちろん確定値
        // - type 未指定でも vol が与えられている枝（例: builder が出す「換気量固定」や aircon の送風）も
        //   「固定流量」とみなし、flow_rate を vol から設定する
        if (!simConstants.pressureCalc) {
            for (auto e : boost::make_iterator_range(boost::edges(graph))) {
                auto& ep = graph[e];
                if (FlowCalculation::isFixedVolumeFlowEdge(ep)) {
                    ep.flow_rate = FlowCalculation::calculateUnifiedFlow(/*dp=*/0.0, ep);
                }
            }
        }
    }

    {
        std::ostringstream oss;
        oss << "  換気回路網を作成しました: "
            << getNodeCount() << "ノード, "
            << getEdgeCount() << "ブランチ";
        writeLog(logs, oss.str());
    }
}

// ノード圧力更新
void VentilationNetwork::updateNodePressures(const PressureMap& pressureMap) {
    for (auto const& [name, pressure] : pressureMap) {
        auto it = keyToVertex.find(name);
        if (it != keyToVertex.end()) {
            graph[it->second].current_p = pressure;
        }
    }
}

// ノード温度更新
void VentilationNetwork::updateNodeTemperatures(const TemperatureMap& tempMap) {
    for (auto const& [name, temp] : tempMap) {
        auto it = keyToVertex.find(name);
        if (it != keyToVertex.end()) {
            graph[it->second].current_t = temp;
        }
    }
}

void VentilationNetwork::syncTemperaturesFromThermalNetwork(const ThermalNetwork& thermalNetwork) {
    const auto& tKeyToV = thermalNetwork.getKeyToVertex();
    const auto& tGraph = thermalNetwork.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        const std::string& key = graph[v].key;
        auto it = tKeyToV.find(key);
        if (it != tKeyToV.end()) {
            graph[v].current_t = tGraph[it->second].current_t;
        }
    }
}

// 圧力計算
PressureSolveResult VentilationNetwork::solvePressureDetailed(const SimulationConstants& constants,
                                                              std::ostream& logs,
                                                              bool refineForCoupling) {
    ventilation::flow_curve::applySimulationTuning(constants);
    massBalance_ = constants.ventilationMassBalance;
    openingDensityUpwind_ = !constants.ventilationOpeningDensityRho0;
    refreshDensityCache();
    const auto sig = pressureStructureSignature();
    if (!pressureSolver_ || sig != pressureStructureSig_) {
        pressureSolver_ = std::make_unique<PressureSolver>(*this, logs);
        pressureStructureSig_ = sig;
        pressureStructureValid_ = true;
    }
    return pressureSolver_->solveDetailed(constants, refineForCoupling);
}

std::tuple<PressureMap, std::map<std::pair<std::string, std::string>, double>, FlowBalanceMap>
VentilationNetwork::solvePressure(const SimulationConstants& constants, std::ostream& logs) {
    return solvePressureDetailed(constants, logs).asTuple();
}

// Commit only a complete, evaluated solution. The node-pair totals remain
// available for API compatibility; transport uses signed per-branch values.
void VentilationNetwork::applySolveResults(const PressureSolveResult& result) {
    if (!result.accepted || result.branchFlows.size() != boost::num_edges(graph)) {
        throw std::invalid_argument("Cannot apply a rejected or incomplete pressure solution");
    }
    std::vector<std::pair<Edge, double>> flows;
    flows.reserve(result.branchFlows.size());
    for (auto edge : boost::make_iterator_range(boost::edges(graph))) {
        const auto it = result.branchFlows.find(graph[edge].unique_id);
        if (it == result.branchFlows.end() || !std::isfinite(it->second)) {
            throw std::invalid_argument("Missing or non-finite flow for ventilation branch: "
                                        + graph[edge].unique_id);
        }
        flows.emplace_back(edge, it->second);
    }
    updateNodePressures(result.pressures);
    for (const auto& [edge, flow] : flows) graph[edge].flow_rate = flow;
    if (!massBalance_) return;
    // 受理解の ṁ を一度だけ確定する。ρ は圧力求解の開始時の値（熱の反復中に評価し直さない）。
    for (const auto& [edge, flow] : flows) {
        const auto sv = boost::source(edge, graph);
        const auto tv = boost::target(edge, graph);
        auto densityOf = [&](Vertex v) {
            return static_cast<size_t>(v) < densityByVertex_.size()
                       ? densityByVertex_[static_cast<size_t>(v)]
                       : calculateDensity(graph[v].current_t);
        };
        graph[edge].advection_density_ratio = ventilation::massFlowRatio(
            FlowCalculation::resolveFlowLaw(graph[edge]), flow, densityOf(sv), densityOf(tv));
    }
}

// タイムステップに応じてノードとエッジの時変プロパティを更新
void VentilationNetwork::updatePropertiesForTimestep(const std::vector<VertexProperties>& allNodes,
                                                     const std::vector<EdgeProperties>& ventilationBranches,
                                                     long timestep) {
    // 時系列を保持している graph 内のプロパティを更新（JSON再パースは不要）
    (void)allNodes;
    (void)ventilationBranches;

    // 時系列を持たない頂点・枝では updateForTimestep は何もしないので、対象を一度だけ集める。
    // 固定風量の枝は、ステップ内で flow_rate が書き換わりうるので毎ステップ戻す。
    if (!timestepUpdateCacheInitialized) {
        timestepUpdateVertices.clear();
        timestepUpdateEdges.clear();
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            if (graph[v].needsTimestepUpdate()) timestepUpdateVertices.push_back(v);
        }
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            const auto& ep = graph[e];
            if (ep.hasTimeSeries() || FlowCalculation::isFixedVolumeFlowEdge(ep)) timestepUpdateEdges.push_back(e);
        }
        timestepUpdateCacheInitialized = true;
    }
    for (const auto v : timestepUpdateVertices) graph[v].updateForTimestep(static_cast<int>(timestep));
    for (const auto e : timestepUpdateEdges) {
        auto& ep = graph[e];
        ep.updateForTimestep(static_cast<int>(timestep));
        // pressure を解かない場合でも、fixed_flow および vol 指定枝は確定値なので flow_rate を追従させる
        // （type 未指定の「換気量固定」/ aircon 送風なども含む）
        if (FlowCalculation::isFixedVolumeFlowEdge(ep)) {
            ep.flow_rate = FlowCalculation::calculateUnifiedFlow(/*dp=*/0.0, ep);
        }
    }
}
