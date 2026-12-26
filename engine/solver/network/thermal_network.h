#pragma once

#include "core/thermal/thermal_change.h"
#include "network/node_state_view.h"
#include "vtsim_solver.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <fstream>
#include <ostream>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <tuple>
#include <map>
#include <string>

using json = nlohmann::json;

class VentilationNetwork; // forward declaration

namespace ThermalSolverLinearDirect {
namespace detail {
struct DirectTSolverContext;
} // namespace detail
} // namespace ThermalSolverLinearDirect

// Fixed membership only. Preserve graph order for floating-point accumulation.
struct ThermalNodeGroups {
    std::vector<Vertex> air;
    std::vector<Vertex> idealUnits;
    std::vector<Vertex> aircons;
    std::vector<Vertex> recovery;
};

// 熱回路網クラス
class ThermalNetwork {
private:
    Graph graph;
    mutable std::optional<ThermalNodeGroups> nodeGroups_;
    std::unordered_map<std::string, Vertex> keyToVertex;  // キーから頂点への高速マッピング
    // 直近の熱計算の収束情報（ログだけだと上位ロジックが判断できないため保持する）
    bool lastThermalConverged = true;
    double lastThermalRmseBalance = 0.0;
    double lastThermalMaxBalance = 0.0;
    std::string lastThermalMethod;
    // 出力用（temperature）キャッシュ：キー順を固定して値配列で回す
    // 温度は 3 系列に分けて出力する:
    // - main   : normal + aircon + unknown
    // - capacity: capacity
    // - layer  : layer
    mutable bool temperatureCacheInitialized = false;
    mutable std::vector<Vertex> temperatureVerticesOrdered;          // main
    mutable std::vector<std::string> temperatureKeysOrdered;         // main
    mutable std::vector<Vertex> temperatureVerticesOrderedCapacity;  // capacity
    mutable std::vector<std::string> temperatureKeysOrderedCapacity; // capacity
    mutable std::vector<Vertex> temperatureVerticesOrderedLayer;     // layer
    mutable std::vector<std::string> temperatureKeysOrderedLayer;    // layer

    // 出力用（humidity x）キャッシュ：calc_x ノードをキー順で固定
    // (x の出力キャッシュは HumidityNetwork 側に移管)
    // 出力用（heat_rate）キャッシュ：キー順を固定して値配列で回す
    mutable bool heatRateCacheInitialized = false;
    mutable std::vector<Edge> heatRateEdgesOrderedAdvection;
    mutable std::vector<std::string> heatRateKeysOrderedAdvection;
    mutable std::vector<Edge> heatRateEdgesOrderedHeatGeneration;
    mutable std::vector<std::string> heatRateKeysOrderedHeatGeneration;
    mutable std::vector<Edge> heatRateEdgesOrderedSolarGain;
    mutable std::vector<std::string> heatRateKeysOrderedSolarGain;
    mutable std::vector<Edge> heatRateEdgesOrderedNocturnalLoss;
    mutable std::vector<std::string> heatRateKeysOrderedNocturnalLoss;
    mutable std::vector<Edge> heatRateEdgesOrderedConvection;
    mutable std::vector<std::string> heatRateKeysOrderedConvection;
    mutable std::vector<Edge> heatRateEdgesOrderedConduction;
    mutable std::vector<std::string> heatRateKeysOrderedConduction;
    mutable std::vector<Edge> heatRateEdgesOrderedRadiation;
    mutable std::vector<std::string> heatRateKeysOrderedRadiation;
    mutable std::vector<Edge> heatRateEdgesOrderedCapacity;
    mutable std::vector<std::string> heatRateKeysOrderedCapacity;

    // 熱側の枝はグラフの再構築・追加時に再索引する。
    struct TransferSlot {
        std::string ventId;
        std::optional<Edge> target;
    };
    const Graph* indexedGraph_ = nullptr;
    std::unordered_map<std::string, Edge> advectionById_;
    std::vector<TransferSlot> transferSlots_;
    void ensureTransferIndex();

    // 毎ステップ更新が要る頂点・枝（時系列を持つもの、空調）。それ以外は値が変わらない。
    mutable bool timestepUpdateCacheInitialized = false;
    mutable std::vector<Vertex> timestepUpdateVertices;
    mutable std::vector<Edge> timestepUpdateEdges;
    mutable bool advectionIncidentCacheInitialized = false;
    mutable std::unordered_map<Vertex, std::vector<Edge>> advectionEdgesIncident;

    // buildFromData のたびに増加。DirectT のトポロジキャッシュ無効化に使う。
    std::uint64_t topologyRevision_ = 0;

    // 熱計算で熱流内訳の更新を採用状態の検査まで遅らせる（setDeferHeatBreakdown）
    bool deferHeatBreakdown_ = false;

    // DirectT キャッシュ・作業バッファ（ネットワーク単位で所有し並列実行時の競合を避ける）
    std::unique_ptr<ThermalSolverLinearDirect::detail::DirectTSolverContext> directTContext_;

    // タイムステップ跨ぎの湿度潜熱 [W]（同一 ThermalNetwork のみ。buildFromData でクリア）
    std::vector<double> carriedHumidityLatent_;
    // 湿りエンタルピー: ステップ初期絶対湿度 x_n（頂点順）
    std::vector<double> moistEnthalpyHumidityXn_;

public:
    ThermalNetwork();
    ~ThermalNetwork();
    ThermalNetwork(const ThermalNetwork&) = delete;
    ThermalNetwork& operator=(const ThermalNetwork&) = delete;
    ThermalNetwork(ThermalNetwork&&) noexcept;
    ThermalNetwork& operator=(ThermalNetwork&&) noexcept;

    // 1) Node/Graph access
    double localConductance(Vertex site) const;
    const Graph& getGraph() const { return graph; }
    Graph& getGraph() { return graph; }
    const std::unordered_map<std::string, Vertex>& getKeyToVertex() const { return keyToVertex; }
    // 頂点 v に出入りする移流エッジ（グラフ構築後に一度だけ集める）
    const std::vector<Edge>& advectionEdgesIncidentTo(Vertex v) const;
    ConstNodeStateView nodeStateView() const {
        return ConstNodeStateView{graph, keyToVertex, topologyRevision_};
    }
    NodeStateView nodeStateView() {
        return NodeStateView{graph, keyToVertex, topologyRevision_};
    }
    ThermalSolverLinearDirect::detail::DirectTSolverContext& directTContext();

    // true の間、熱計算は edge の出力用熱流内訳（heat_rate）を更新しない。
    // 内訳は採用状態の ThermalSolverLinearDirect::validateCurrentState が確定する。
    // 既定 false（solveTemperature 単体で内訳を読む呼び出し側の互換のため）。
    void setDeferHeatBreakdown(bool defer) { deferHeatBreakdown_ = defer; }
    bool deferHeatBreakdown() const { return deferHeatBreakdown_; }

    // ノード・エッジ操作
    Vertex addNode(const VertexProperties& node);
    void addEdge(const EdgeProperties& edge);
    int getNodeCount() const;
    int getEdgeCount() const;
    VertexProperties& getNode(const std::string& key);
    const VertexProperties& getNode(const std::string& key) const;

    // 2) Build / Update / Sync
    void buildFromData(const std::vector<VertexProperties>& allNodes,
                       const std::vector<EdgeProperties>& thermalBranches,
                       const std::vector<EdgeProperties>& ventilationBranches,
                       const SimulationConstants& simConstants,
                       std::ostream& logs);

    // 換気回路網から風量を同期
    void syncFlowRatesFromVentilationNetwork(const VentilationNetwork& ventNetwork);

    // タイムステップに応じてノードとエッジの時変プロパティを更新
    void updatePropertiesForTimestep(long timestep);
    // Compatibility for callers that still pass the original input arrays.
    void updatePropertiesForTimestep(const std::vector<VertexProperties>&, const std::vector<EdgeProperties>&,
                                     const std::vector<EdgeProperties>&,
                                     long timestep) { updatePropertiesForTimestep(timestep); }

    // 3) Solve
    void solveTemperature(const SimulationConstants& constants, std::ostream& logs);

    // 4) Output APIs
    // 汎用出力（主系列: temperature main）
    const std::vector<std::string>& getOutputKeys() const;
    std::vector<double> collectOutputValues() const;

    // 専用出力
    // 温度（3系列）
    const std::vector<std::string>& getTemperatureKeys() const;
    void collectThermalSeries(TimestepResult& out, const ArtifactIO::OutputSelection* selection = nullptr) const;
    std::vector<double> collectTemperatureValues() const;
    const std::vector<std::string>& getTemperatureKeysCapacity() const;
    std::vector<double> collectTemperatureValuesCapacity() const;
    const std::vector<std::string>& getTemperatureKeysLayer() const;
    std::vector<double> collectTemperatureValuesLayer() const;

    // heat_rate（カテゴリ別）
    const std::vector<std::string>& getHeatRateKeysAdvection() const;
    std::vector<double> collectHeatRateValuesAdvection() const;
    const std::vector<std::string>& getHeatRateKeysHeatGeneration() const;
    std::vector<double> collectHeatRateValuesHeatGeneration() const;
    const std::vector<std::string>& getHeatRateKeysSolarGain() const;
    std::vector<double> collectHeatRateValuesSolarGain() const;
    const std::vector<std::string>& getHeatRateKeysNocturnalLoss() const;
    std::vector<double> collectHeatRateValuesNocturnalLoss() const;
    const std::vector<std::string>& getHeatRateKeysConvection() const;
    std::vector<double> collectHeatRateValuesConvection() const;
    const std::vector<std::string>& getHeatRateKeysConduction() const;
    std::vector<double> collectHeatRateValuesConduction() const;
    const std::vector<std::string>& getHeatRateKeysRadiation() const;
    std::vector<double> collectHeatRateValuesRadiation() const;
    const std::vector<std::string>& getHeatRateKeysCapacity() const;
    std::vector<double> collectHeatRateValuesCapacity() const;

    // 5) Diagnostics / cache controls
    // Invalidate after changing a node type or its configured control mode.
    const ThermalNodeGroups& nodeGroups() const;
    const ThermalNodeGroups& humidityObservationNodes() const { return nodeGroups(); }
    void invalidateCaches();
    // グラフの状態を外から書き換えたときに呼ぶ。捨てる範囲は DirectT 側が change から決める。
    void notifyChanged(ThermalChange change);
    void setLastThermalConvergence(bool ok, double rmseBalance, double maxBalance, const std::string& method);
    bool getLastThermalConverged() const { return lastThermalConverged; }
    double getLastThermalRmseBalance() const { return lastThermalRmseBalance; }
    double getLastThermalMaxBalance() const { return lastThermalMaxBalance; }
    const std::string& getLastThermalMethod() const { return lastThermalMethod; }
    std::uint64_t getTopologyRevision() const { return topologyRevision_; }

    // 潜熱持ち越し（シミュレーション間混入防止のためネットワーク所有）
    void clearCarriedHumidityLatent() { carriedHumidityLatent_.clear(); }
    const std::vector<double>& carriedHumidityLatent() const { return carriedHumidityLatent_; }
    void setCarriedHumidityLatent(std::vector<double> values) {
        carriedHumidityLatent_ = std::move(values);
    }

    // 湿りエンタルピー用: タイムステップ初期湿度 x_n（頂点インデックス）
    void setMoistEnthalpyHumidityXn(std::vector<double> values) {
        moistEnthalpyHumidityXn_ = std::move(values);
    }
    void clearMoistEnthalpyHumidityXn() { moistEnthalpyHumidityXn_.clear(); }
    const std::vector<double>* moistEnthalpyHumidityXn() const {
        return moistEnthalpyHumidityXn_.empty() ? nullptr : &moistEnthalpyHumidityXn_;
    }
};


