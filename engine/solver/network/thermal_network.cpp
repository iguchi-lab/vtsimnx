#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "core/thermal/thermal_solver.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/thermal/thermal_direct_internal.h"
#include "utils/utils.h"

#include <iostream>
#include <stdexcept>
#include <fstream>
#include <unordered_map>
#include <sstream>
#include <algorithm>
#include <cstdint>

ThermalNetwork::ThermalNetwork()
    : directTContext_(std::make_unique<ThermalSolverLinearDirect::detail::DirectTSolverContext>()) {}

ThermalNetwork::~ThermalNetwork() = default;
ThermalNetwork::ThermalNetwork(ThermalNetwork&&) noexcept = default;
ThermalNetwork& ThermalNetwork::operator=(ThermalNetwork&&) noexcept = default;

ThermalSolverLinearDirect::detail::DirectTSolverContext& ThermalNetwork::directTContext() {
    return *directTContext_;
}

// Local heat-loss slope [W/K] with adjacent temperatures held fixed.
double ThermalNetwork::localConductance(Vertex site) const {
    const auto& edges = directTContext_->topology.incidentEdges;
    if (site >= edges.size() || !graph[site].calc_t) return 0.;
    double total = 0.;
    for (auto edge : edges[site])
        thermal_edge_physics::assembleTemperatureCoeffsAtNode(graph, edge, site, 1.,
            [&](Vertex v, double k) { if (v == site) total -= k; });
    return total;
}

// ノードを追加
Vertex ThermalNetwork::addNode(const VertexProperties& node) {
    VertexProperties props = node;
    props.name = node.key;  // nameフィールドにkeyの値を設定

    nodeGroups_.reset();
    Vertex v = graph.addVertex(props);
    keyToVertex[node.key] = v;
    return v;
}

// エッジを追加
void ThermalNetwork::addEdge(const EdgeProperties& edge) {
    network_update::addEdge(graph, keyToVertex, edge, "熱");
    indexedGraph_ = nullptr;
    updates_.ready = false;
}

// ノード数を取得
int ThermalNetwork::getNodeCount() const {
    return static_cast<int>(graph.vertexCount());
}

// エッジ数を取得
int ThermalNetwork::getEdgeCount() const {
    return static_cast<int>(graph.edgeCount());
}

// キーによるノードアクセス
VertexProperties& ThermalNetwork::getNode(const std::string& key) {
    return graph[keyToVertex.at(key)];
}

const VertexProperties& ThermalNetwork::getNode(const std::string& key) const {
    return graph[keyToVertex.at(key)];
}

const ThermalNodeGroups& ThermalNetwork::nodeGroups() const {
    if (!nodeGroups_) {
        ThermalNodeGroups nodes;
        for (const auto v : graph.vertices()) {
            const auto& n = graph[v];
            if (n.type == "normal" || n.type == "aircon" || n.type == "hrv")
                nodes.air.push_back(v);
            if (n.type == "aircon") nodes.aircons.push_back(v);
            if (n.type == "hrv") nodes.recovery.push_back(v);
            if (idealRoomLoadControlMode(n.control_mode)) nodes.idealUnits.push_back(v);
        }
        nodeGroups_ = std::move(nodes);
    }
    return *nodeGroups_;
}

void ThermalNetwork::invalidateCaches() {
    nodeGroups_.reset();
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
    updates_ = {};
}

const std::vector<Edge>& ThermalNetwork::incidentEdges(Vertex v) const {
    ThermalSolverLinearDirect::detail::ensureThermalTopology(*this, *directTContext_);
    return directTContext_->topology.incidentEdges.at(v);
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
        const int verbosity = simConstants.logVerbosity;
        if (simConstants.temperatureCalc || simConstants.humidityCalc)
            network_update::addNodes(*this, allNodes, logs, verbosity, "熱", thermalBranches, ventilationBranches);
        else
            network_update::addNodes(*this, allNodes, logs, verbosity, "熱", ventilationBranches);

        // 熱ブランチを追加
        // - 温度計算: 従来どおり全て利用
        // - 湿度計算: moisture_conductance を持つ枝を humidity_solver が参照するため読み込む
        if (simConstants.temperatureCalc || simConstants.humidityCalc) {
            for (const auto& edge : thermalBranches) {
                addEdge(edge);
            }
        }

        if (simConstants.temperatureCalc) {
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
    for (auto e : graph.edges()) {
        const auto& ep = graph[e];
        if (ep.getTypeCode() == EdgeProperties::TypeCode::Advection) {
            advectionById_[ep.unique_id] = e;
        }
    }
    indexedGraph_ = &graph;
}

void ThermalNetwork::syncFlowRatesFromVentilationNetwork(const VentilationNetwork& ventNetwork) {
    ensureTransferIndex();
    const auto& ventGraph = ventNetwork.getGraph();
    const auto count = ventGraph.edgeCount();
    const bool rebuild = transferSlots_.size() != count;
    if (rebuild) transferSlots_.resize(count);
    std::size_t i = 0;
    for (auto edge : ventGraph.edges()) {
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
void ThermalNetwork::updatePropertiesForTimestep(long timestep) {
    // Advection flow comes from ventilation synchronization.
    updates_.apply(graph, static_cast<int>(timestep), [](const EdgeProperties& edge) {
        return edge.getTypeCode() != EdgeProperties::TypeCode::Advection && edge.hasTimeSeries();
    }, [](EdgeProperties&) {});
}
