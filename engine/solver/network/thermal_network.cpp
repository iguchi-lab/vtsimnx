#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "core/thermal/thermal_solver.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_direct_response.h"
#include "utils/utils.h"

#include <iostream>
#include <set>
#include <stdexcept>
#include <fstream>
#include <unordered_map>
#include <sstream>
#include <algorithm>
#include <cstdint>

#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range.hpp>

ThermalNetwork::ThermalNetwork()
    : directTContext_(std::make_unique<ThermalSolverLinearDirect::detail::DirectTSolverContext>()) {}

ThermalNetwork::~ThermalNetwork() = default;
ThermalNetwork::ThermalNetwork(ThermalNetwork&&) noexcept = default;
ThermalNetwork& ThermalNetwork::operator=(ThermalNetwork&&) noexcept = default;

ThermalSolverLinearDirect::detail::DirectTSolverContext& ThermalNetwork::directTContext() {
    return *directTContext_;
}

// ノードを追加
Vertex ThermalNetwork::addNode(const VertexProperties& node) {
    VertexProperties props = node;
    props.name = node.key;  // nameフィールドにkeyの値を設定

    humidityObservationNodes_.reset();
    Vertex v = boost::add_vertex(props, graph);
    keyToVertex[node.key] = v;
    return v;
}

// エッジを追加
void ThermalNetwork::addEdge(const EdgeProperties& edge) {
    auto sourceIt = keyToVertex.find(edge.source);
    auto targetIt = keyToVertex.find(edge.target);
    if (sourceIt == keyToVertex.end() || targetIt == keyToVertex.end()) {
        std::vector<std::string> missingNodes;
        if (sourceIt == keyToVertex.end()) missingNodes.push_back(edge.source);
        if (targetIt == keyToVertex.end()) missingNodes.push_back(edge.target);
        std::string message = "熱ブランチ '" + edge.key + "' に必要なノードが見つかりません: ";
        for (size_t i = 0; i < missingNodes.size(); ++i) {
            message += missingNodes[i];
            if (i + 1 < missingNodes.size()) message += ", ";
        }
        throw std::runtime_error(message);
    }
    boost::add_edge(sourceIt->second, targetIt->second, edge, graph);
    indexedGraph_ = nullptr;
    advectionIncidentCacheInitialized = false;
    advectionEdgesIncident.clear();
    timestepUpdateCacheInitialized = false;
}

// ノード数を取得
int ThermalNetwork::getNodeCount() const {
    return static_cast<int>(boost::num_vertices(graph));
}

// エッジ数を取得
int ThermalNetwork::getEdgeCount() const {
    return static_cast<int>(boost::num_edges(graph));
}

// キーによるノードアクセス
VertexProperties& ThermalNetwork::getNode(const std::string& key) {
    return graph[keyToVertex.at(key)];
}

const VertexProperties& ThermalNetwork::getNode(const std::string& key) const {
    return graph[keyToVertex.at(key)];
}

const HumidityObservationNodes& ThermalNetwork::humidityObservationNodes() const {
    if (!humidityObservationNodes_) {
        HumidityObservationNodes nodes;
        for (const auto v : boost::make_iterator_range(boost::vertices(graph))) {
            const auto& n = graph[v];
            if (n.type == "normal" || n.type == "aircon" || n.type == "hrv")
                nodes.air.push_back(v);
            if (idealRoomLoadControlMode(n.control_mode)) nodes.idealUnits.push_back(v);
        }
        humidityObservationNodes_ = std::move(nodes);
    }
    return *humidityObservationNodes_;
}

void ThermalNetwork::invalidateCaches() {
    humidityObservationNodes_.reset();
    temperatureCacheInitialized = false;
    temperatureVerticesOrdered.clear();
    temperatureKeysOrdered.clear();
    temperatureVerticesOrderedCapacity.clear();
    temperatureKeysOrderedCapacity.clear();
    temperatureVerticesOrderedLayer.clear();
    temperatureKeysOrderedLayer.clear();

    heatRateCacheInitialized = false;
    heatRateEdgesOrderedAdvection.clear();
    heatRateKeysOrderedAdvection.clear();
    heatRateEdgesOrderedHeatGeneration.clear();
    heatRateKeysOrderedHeatGeneration.clear();
    heatRateEdgesOrderedSolarGain.clear();
    heatRateKeysOrderedSolarGain.clear();
    heatRateEdgesOrderedNocturnalLoss.clear();
    heatRateKeysOrderedNocturnalLoss.clear();
    heatRateEdgesOrderedConvection.clear();
    heatRateKeysOrderedConvection.clear();
    heatRateEdgesOrderedConduction.clear();
    heatRateKeysOrderedConduction.clear();
    heatRateEdgesOrderedRadiation.clear();
    heatRateKeysOrderedRadiation.clear();
    heatRateEdgesOrderedCapacity.clear();
    heatRateKeysOrderedCapacity.clear();

    indexedGraph_ = nullptr;
    advectionById_.clear();
    transferSlots_.clear();
    responseEdges_.clear();
    advectionIncidentCacheInitialized = false;
    advectionEdgesIncident.clear();
    timestepUpdateCacheInitialized = false;
    timestepUpdateVertices.clear();
    timestepUpdateEdges.clear();
}

const std::vector<Edge>& ThermalNetwork::advectionEdgesIncidentTo(Vertex v) const {
    if (!advectionIncidentCacheInitialized) {
        advectionEdgesIncident.clear();
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            if (graph[e].getTypeCode() != EdgeProperties::TypeCode::Advection) continue;
            const Vertex sv = boost::source(e, graph);
            const Vertex tv = boost::target(e, graph);
            advectionEdgesIncident[sv].push_back(e);
            if (tv != sv) advectionEdgesIncident[tv].push_back(e);
        }
        advectionIncidentCacheInitialized = true;
    }
    static const std::vector<Edge> kNone;
    const auto it = advectionEdgesIncident.find(v);
    return it == advectionEdgesIncident.end() ? kNone : it->second;
}

void ThermalNetwork::notifyChanged(ThermalChange change) {
    directTContext().invalidateFor(change);
}

// データからネットワークを構築（熱ブランチのみ）
void ThermalNetwork::buildFromData(const std::vector<VertexProperties>& allNodes,
                                   const std::vector<EdgeProperties>& thermalBranches,
                                   const std::vector<EdgeProperties>& ventilationBranches,
                                   const SimulationConstants& simConstants,
                                   std::ostream& logs) {

    // 再構築に備えて内部状態をリセット（積み増し防止）
    graph = Graph{};
    keyToVertex.clear();
    lastThermalConverged = true;
    lastThermalRmseBalance = 0.0;
    lastThermalMaxBalance = 0.0;
    lastThermalMethod.clear();
    clearCarriedHumidityLatent();
    clearMoistEnthalpyHumidityXn();
    invalidateCaches();
    ++topologyRevision_;
    // Graph オブジェクトのアドレスは変わらないため、このネットワークの DirectT コンテキストを破棄する。
    directTContext_->reset();

    if (simConstants.temperatureCalc || simConstants.humidityCalc || simConstants.concentrationCalc) {
        writeLog(logs, "  熱回路網を作成中...");
        int verbosity = simConstants.logVerbosity;
        if (verbosity < 0) verbosity = 1;
        // 熱ブランチの両端ノードを収集
        std::set<std::string> allNodeKeys;
        if (simConstants.temperatureCalc || simConstants.humidityCalc) {
            for (const auto& edge : thermalBranches) {
                allNodeKeys.insert(edge.source);
                allNodeKeys.insert(edge.target);
            }
        }
        // 換気ブランチの両端ノードも対象に含める
        for (const auto& edge : ventilationBranches) {
            allNodeKeys.insert(edge.source);
            allNodeKeys.insert(edge.target);
        }

        // 対象ノードを追加
        for (const auto& node : allNodes) {
            if (allNodeKeys.find(node.key) != allNodeKeys.end()) {
                addNode(node);
                if (verbosity >= 2) {
                    std::ostringstream oss;
                    oss << "    熱回路網にノードを追加: " << node.key << " (" << node.type << ") "
                        << "calc_p:" << (node.calc_p ? "true" : "false") << " "
                        << "calc_t:" << (node.calc_t ? "true" : "false") << " "
                        << "calc_x:" << (node.calc_x ? "true" : "false") << " "
                        << "calc_c:" << (node.calc_c ? "true" : "false");
                    writeLog(logs, oss.str());
                }
            }
        }

        // 熱ブランチを追加
        // - 温度計算: 従来どおり全て利用
        // - 湿度計算: moisture_conductance を持つ枝を humidity_solver が参照するため読み込む
        if (simConstants.temperatureCalc || simConstants.humidityCalc) {
            for (const auto& edge : thermalBranches) {
                addEdge(edge);
            }
        }

        if (simConstants.temperatureCalc) {
            // response_conduction の履歴初期化（両端の初期温度で埋める）
            // - parseNodes(..., timestep=0) 済みなので current_t が入っている前提
            for (auto e : boost::make_iterator_range(boost::edges(graph))) {
                auto& ep = graph[e];
                if (ep.getTypeCode() != EdgeProperties::TypeCode::ResponseConduction) continue;
                const Vertex sv = boost::source(e, graph);
                const Vertex tv = boost::target(e, graph);
                const double Ts0 = graph[sv].current_t;
                const double Tt0 = graph[tv].current_t;

                const size_t tSrcLag = (ep.resp_a_src.size() > 0 ? ep.resp_a_src.size() - 1 : 0);
                const size_t tTgtLag = (ep.resp_a_tgt.size() > 0 ? ep.resp_a_tgt.size() - 1 : 0);
                // b係数の遅れも同じ長さを要求するのが自然だが、入力の自由度を保つため max を採用
                const size_t tLagMax = std::max({tSrcLag, tTgtLag,
                                                 (ep.resp_b_src.size() > 0 ? ep.resp_b_src.size() - 1 : 0),
                                                 (ep.resp_b_tgt.size() > 0 ? ep.resp_b_tgt.size() - 1 : 0)});

                ep.hist_t_src.assign(tLagMax, Ts0);
                ep.hist_t_tgt.assign(tLagMax, Tt0);
                ep.hist_q_src.assign(ep.resp_c_src.size(), 0.0);
                ep.hist_q_tgt.assign(ep.resp_c_tgt.size(), 0.0);
                ep.current_q_src = 0.0;
                ep.current_q_tgt = 0.0;
                ep.response_initialized = true;
            }

            // 換気ブランチに対応する移流熱ブランチを作成・追加
            for (const auto& ventEdge : ventilationBranches) {
                EdgeProperties advectionEdge;
                advectionEdge.key = "advection_" + ventEdge.key;
                advectionEdge.unique_id = "advection_" + ventEdge.unique_id;
                advectionEdge.type = "advection";
                advectionEdge.source = ventEdge.source;
                advectionEdge.target = ventEdge.target;
                advectionEdge.flow_rate = 0.0; // 初期値
                advectionEdge.comment = "換気ブランチ " + ventEdge.key + " に対応する移流熱ブランチ";

                // エアコンノードへの流入（還気）判定を事前に行う
                auto itT = keyToVertex.find(ventEdge.target);
                if (itT != keyToVertex.end()) {
                    if (graph[itT->second].type == "aircon") {
                        advectionEdge.is_aircon_inflow = true;
                    }
                }

                addEdge(advectionEdge);
            }
            if (!ventilationBranches.empty() && verbosity >= 2) {
                std::ostringstream oss;
                oss << "    換気ブランチに対応する移流熱ブランチを " << ventilationBranches.size() << " 個作成しました";
                writeLog(logs, oss.str());
            }
        }
    }

    {
        std::ostringstream oss;
        oss << "  熱回路網を作成しました: "
            << getNodeCount() << "ノード, "
            << getEdgeCount() << "ブランチ";
        writeLog(logs, oss.str());
    }
}

void ThermalNetwork::ensureTransferIndex() {
    if (indexedGraph_ == &graph) return;
    advectionById_.clear();
    transferSlots_.clear();
    responseEdges_.clear();
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        const auto& ep = graph[e];
        if (ep.getTypeCode() == EdgeProperties::TypeCode::Advection) {
            advectionById_[ep.unique_id] = e;
        } else if (ep.getTypeCode() == EdgeProperties::TypeCode::ResponseConduction) {
            responseEdges_.push_back(e);
        }
    }
    indexedGraph_ = &graph;
}

void ThermalNetwork::syncFlowRatesFromVentilationNetwork(const VentilationNetwork& ventNetwork) {
    ensureTransferIndex();
    const auto& ventGraph = ventNetwork.getGraph();
    const auto count = boost::num_edges(ventGraph);
    const bool rebuild = transferSlots_.size() != count;
    if (rebuild) transferSlots_.resize(count);
    std::size_t i = 0;
    for (auto edge : boost::make_iterator_range(boost::edges(ventGraph))) {
        const auto& src = ventGraph[edge];
        auto& slot = transferSlots_[i++];
        // 換気側だけ同じ枝数で再構築されても、並列枝を取り違えない。
        if (rebuild || slot.ventId != src.unique_id) {
            const auto it = advectionById_.find("advection_" + src.unique_id);
            slot.ventId = src.unique_id;
            slot.target.reset();
            if (it != advectionById_.end()) slot.target = it->second;
        }
        if (!slot.target) continue;
        auto& dst = graph[*slot.target];
        dst.flow_rate = src.flow_rate;
        dst.advection_density_ratio = src.advection_density_ratio;
        dst.current_enabled = src.current_enabled;
        dst.current_humidity_generation = src.current_humidity_generation;
        dst.humidity_source_type = src.humidity_source_type;
    }
}

// 温度計算
void ThermalNetwork::solveTemperature(const SimulationConstants& constants, std::ostream& logs) {
    ThermalSolver solver(*this, logs);
    solver.solveTemperatures(constants);
}

void ThermalNetwork::setLastThermalConvergence(bool ok, double rmseBalance, double maxBalance, const std::string& method) {
    lastThermalConverged = ok;
    lastThermalRmseBalance = rmseBalance;
    lastThermalMaxBalance = maxBalance;
    lastThermalMethod = method;
}

// タイムステップに応じてノードとエッジの時変プロパティを更新
void ThermalNetwork::updatePropertiesForTimestep(const std::vector<VertexProperties>& allNodes,
                                                  const std::vector<EdgeProperties>& thermalBranches,
                                                 const std::vector<EdgeProperties>& ventilationBranches,
                                                  long timestep) {
    // 時系列を保持している graph 内のプロパティを更新（JSON再パースは不要）
    (void)allNodes;
    (void)thermalBranches;
    (void)ventilationBranches;

    // 時系列を持たない頂点・枝では updateForTimestep は何もしないので、対象を一度だけ集めて
    // それだけを更新する（全頂点・全枝を毎ステップなめるとメモリアクセスが重い）。
    if (!timestepUpdateCacheInitialized) {
        timestepUpdateVertices.clear();
        timestepUpdateEdges.clear();
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            if (graph[v].needsTimestepUpdate()) timestepUpdateVertices.push_back(v);
        }
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            const auto& ep = graph[e];
            // 移流エッジは換気同期で flow_rate が入るため時系列更新は不要
            if (ep.getTypeCode() == EdgeProperties::TypeCode::Advection) continue;
            if (ep.hasTimeSeries()) timestepUpdateEdges.push_back(e);
        }
        timestepUpdateCacheInitialized = true;
    }
    for (const auto v : timestepUpdateVertices) graph[v].updateForTimestep(static_cast<int>(timestep));
    for (const auto e : timestepUpdateEdges) graph[e].updateForTimestep(static_cast<int>(timestep));
}

void ThermalNetwork::commitResponseConductionHistory() {
    ensureTransferIndex();
    for (auto e : responseEdges_) {
        auto& ep = graph[e];
        const Vertex sv = boost::source(e, graph);
        const Vertex tv = boost::target(e, graph);
        thermal_direct_response::commitResponseHistory(ep, graph[sv].current_t, graph[tv].current_t);
    }
} 