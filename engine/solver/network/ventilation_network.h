#pragma once

#include "core/ventilation/pressure_solve_result.h"
#include "core/ventilation/flow_aggregation.h"
#include "core/ventilation/wind_pressure_continuation.h"
#include "network/node_state_view.h"
#include "vtsim_solver.h"
#include <cstdint>
#include <memory>
#include <vector>
#include <fstream>
#include <ostream>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <tuple>
#include <map>

using json = nlohmann::json;

class ThermalNetwork; // forward declaration
class PressureSolver;

// 圧力ソルバ再利用用コンテキスト（密度キャッシュ + 構造シグネチャ）
struct PressureSolverContext {
    std::uint64_t structureSignature = 0;
    std::vector<double> densityByVertex;
    bool valid = false;
};

// 換気回路網クラス
class VentilationNetwork {
private:
    friend class PressureFlowEval;
    ventilation::FlowAggregation flowAggregation_;
    Graph graph;
    std::unordered_map<std::string, Vertex> keyToVertex;  // キーから頂点への高速マッピング

    // 出力用（pressure）キャッシュ：キー順を固定して値配列で回す
    mutable bool pressureCacheInitialized = false;
    mutable std::vector<Vertex> pressureVerticesOrdered;
    mutable std::vector<std::string> pressureKeysOrdered;

    // 出力用（flow_rate）キャッシュ：キー順を固定して値配列で回す
    // 毎ステップ更新が要る頂点・枝（時系列を持つもの、空調、固定風量の枝）
    bool timestepUpdateCacheInitialized = false;
    std::vector<Vertex> timestepUpdateVertices;
    std::vector<Edge> timestepUpdateEdges;
    mutable bool flowRateCacheInitialized = false;
    mutable std::vector<Edge> flowRateEdgesOrdered;
    mutable std::vector<std::string> flowRateKeysOrdered;

    // 直近の圧力計算が収束したかどうか
    bool lastPressureConverged = false;

    // 外壁風圧継続用の受理履歴（インスタンス単位。開始・再構築で空）
    ventilation::WindPressureHistory windPressureHistory_;

    // 圧力ソルバ: 密度キャッシュ + 構造シグネチャ（構造不変時はソルバ再利用）
    mutable std::vector<double> densityByVertex_;
    mutable std::uint64_t pressureStructureSig_ = 0;
    mutable bool pressureStructureValid_ = false;
    // 直近の圧力求解の simulation.ventilation_balance（"mass" なら true、#155）
    bool massBalance_ = false;
    bool openingDensityUpwind_ = true;
    std::unique_ptr<PressureSolver> pressureSolver_;

public:
    VentilationNetwork();
    ~VentilationNetwork();
    VentilationNetwork(const VentilationNetwork&) = delete;
    VentilationNetwork& operator=(const VentilationNetwork&) = delete;
    VentilationNetwork(VentilationNetwork&&) noexcept;
    VentilationNetwork& operator=(VentilationNetwork&&) noexcept;
    // 1) Node/Graph access
    const Graph& getGraph() const { return graph; }
    Graph& getGraph() { return graph; }
    const std::unordered_map<std::string, Vertex>& getKeyToVertex() const { return keyToVertex; }
    ConstNodeStateView nodeStateView() const { return ConstNodeStateView{graph, keyToVertex}; }
    NodeStateView nodeStateView() { return NodeStateView{graph, keyToVertex}; }

    // ノード・エッジ操作
    Vertex addNode(const VertexProperties& node);
    void addEdge(const EdgeProperties& edge);
    int getNodeCount() const;
    int getEdgeCount() const;
    VertexProperties& getNode(const std::string& key);

    // 2) Build / Update / Sync
    void buildFromData(const std::vector<VertexProperties>& allNodes,
                       const std::vector<EdgeProperties>& ventilationBranches,
                       const SimulationConstants& simConstants,
                       std::ostream& logs);

    void updateNodePressures(const PressureMap& pressureMap);
    void applySolveResults(const PressureSolveResult& result);
    // 温度マップを作らずに ThermalNetwork の graph から反映する
    void syncTemperaturesFromThermalNetwork(const ThermalNetwork& thermalNetwork,
                                            bool calculatedOnly = false);
    // 固定吹出・HRV境界も含め、輸送出力を共通節点状態に揃える。
    void syncTransportState(ConstNodeStateView nodeState);

    // A thermal node need not have a ventilation counterpart. Only X is
    // transported. The material history W is managed on the thermal graph.
    void syncHumidity(VertexProperties& thermal, double x) {
        thermal.current_x = x;
        const auto it = keyToVertex.find(thermal.key);
        if (it != keyToVertex.end()) graph[it->second].current_x = x;
    }

    void applySolvedHumidity(VertexProperties& thermal, double x) {
        syncHumidity(thermal, x);
        thermal.current_w = x;
    }

    void updatePropertiesForTimestep(long timestep);
    // Compatibility for callers that still pass the original input arrays.
    void updatePropertiesForTimestep(const std::vector<VertexProperties>&, const std::vector<EdgeProperties>&,
                                     long timestep) { updatePropertiesForTimestep(timestep); }

    // 3) Solve
    // accepted / metrics / method を含む詳細結果。連成側はこちらを使う。
    PressureSolveResult solvePressureDetailed(const SimulationConstants& constants, std::ostream& logs,
                                             bool refineForCoupling = false);

    // 4) Output APIs
    // 汎用出力（主系列: pressure）
    const std::vector<std::string>& getOutputKeys() const;
    std::vector<double> collectOutputValues() const;

    // 専用出力
    const std::vector<std::string>& getPressureKeys() const;
    void collectVentilationSeries(TimestepResult& out, bool pressure, bool mass, const ArtifactIO::OutputSelection* selection = nullptr) const;
    const std::vector<Vertex>& pressureVerticesInKeyOrder() const {
        (void)getPressureKeys();
        return pressureVerticesOrdered;
    }
    void capturePressureValues(std::vector<double>& values) const;
    std::vector<double> collectPressureValues() const;
    const std::vector<std::string>& getFlowRateKeys() const;
    std::vector<double> collectFlowRateValues() const;
    // 移流の質量流量 [kg/s]（ρ0·flow_rate·advection_density_ratio）。キー順は getFlowRateKeys と同一。
    std::vector<double> collectMassFlowRateValues() const;
    // 湿気移動量（kg/s, 水分基準）。キー順は getFlowRateKeys と同一。
    double humidityFluxAt(std::size_t i) const;
    double concentrationFluxAt(std::size_t i, const SimulationConstants& constants, ConstNodeStateView nodeState) const;
    std::vector<double> collectHumidityFluxValues() const;
    // 汚染物質移動量（濃度×流量, count/s 相当）。キー順は getFlowRateKeys と同一。
    std::vector<double> collectConcentrationFluxValues(
        const SimulationConstants& constants, ConstNodeStateView nodeState) const;

    // pressureCalc=false（固定流量など）の場合でも、aircon制御等が参照できるように
    // (sourceKey,targetKey)->flow_rate の map を生成する。
    FlowRateMap collectFlowRateMap() const;

    // 5) Diagnostics / cache controls
    void invalidateCaches();
    void setLastPressureConverged(bool v) { lastPressureConverged = v; }
    bool getLastPressureConverged() const { return lastPressureConverged; }

    // 圧力ソルバ密度キャッシュ / 構造シグネチャ
    const std::vector<double>* densityCache() const;
    void refreshDensityCache();
    std::uint64_t pressureStructureSignature() const;
    void invalidatePressureSolverContext();

    ventilation::WindPressureHistory& windPressureHistory() { return windPressureHistory_; }
    const ventilation::WindPressureHistory& windPressureHistory() const {
        return windPressureHistory_;
    }

};
