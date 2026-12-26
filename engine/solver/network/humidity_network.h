#pragma once

#include "network/node_state_view.h"
#include "types/graph_types.h"

#include <cstddef>
#include <cmath>
#include <cstdint>
#include <memory>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

class VentilationNetwork;

// Zero-removal equipment is an algebraic mixing node, even during cooling.
// Only an active dehumidification process owns a fixed supply boundary.
// Share this role across assembly, relaxation, rollback and physical checks.
inline bool airconHumidityPassthrough(const VertexProperties& node) {
    return node.type == "aircon" &&
           (!node.on || node.current_mode == AirconRequestedMode::Off ||
            node.current_mode == AirconRequestedMode::Heating ||
            (node.current_mode == AirconRequestedMode::Auto && std::isfinite(node.required_heat_w) &&
             node.required_heat_w >= 0.0) ||
            !(node.aircon_moisture_removal_kg_s > 0.0));
}

inline bool humiditySolveNode(const VertexProperties& node) {
    return node.type == "aircon" ? airconHumidityPassthrough(node) : node.calc_x;
}

namespace core::humidity {
struct HumiditySolverContext;
}

using WeightedVertexLinks = std::vector<std::vector<std::pair<Vertex, double>>>;

// A trial can supply candidate transport without changing accepted graph state.
// Entries follow ventilation graph edge order, including disabled edges.
struct HumidityBranchFlow {
    double volume;       // signed m3/s
    double densityRatio; // dry-air mass conversion relative to reference density
};

struct HumidityNetworkTerms {
    std::unordered_map<Vertex, double> genByVertex;
    std::vector<double> outSum;
    WeightedVertexLinks inflow;
    WeightedVertexLinks moistureLinks;      // 全 moisture_conductance（湿度方程式）
    WeightedVertexLinks phaseChangeLinks;   // moisture_transfer_type=phase_change のみ
    // 有効換気枝の無向隣接（流量・向き非依存）。疎行列の固定上位パターン用。
    std::vector<std::vector<Vertex>> ventNeighbors;
    std::vector<Vertex> updateVertices;
    // Optional algebraic boundary X_v = sum(w_j*X_j), not a water
    // flux or capacity. Only massless, source-free outlets qualify.
    std::unordered_map<Vertex, std::vector<std::pair<Vertex, double>>> boundaryMix;
    // 水分の出入り・貯留・空調に関わる節点（グラフ順）。空なら全節点を対象にする。
    std::vector<Vertex> nodes;

    bool addRecoveryRow(const Graph& graph, Vertex target, Vertex inlet, Vertex other, double fraction);
};

// 湿気収支の内訳 [kg/s]（診断用。ソルバ数値には影響しない）
struct MoistureBalanceTerms {
    std::vector<double> ventilationTransport;
    std::vector<double> vaporGeneration;
    // 全 moistureLinks の正味水蒸気流入（湿度方程式と一致。残差検算に使用）
    std::vector<double> materialTransport;
    // moisture_transfer_type=phase_change のみ（潜熱 from_phase_change 用）
    std::vector<double> materialPhaseChange;
    // 空調ノードの除湿診断 [kg/s]（負=空気から除去）。吹出 x=supplyX 境界に織込み済みのため
    // 残差には含めない（calc_x 空調では二重計上になる）。
    std::vector<double> airconCondensation;
    std::vector<double> storage;             // C*(x_new-x_n)/dt
    std::vector<double> residual;            // storage - (vent+gen+materialTransport)
    double maxAbsResidual = 0.0;
    std::vector<Vertex> nodes;               // 値を書いた節点。ほかは常に0
};

// Only topology is retained. Enable flags, transfer coefficients, and
// condensation rates are evaluated for each attempt.
struct CondensationCandidates {
    std::vector<Vertex> rooms;
    std::vector<Edge> airSurfaceEdges;
};

// Independent evaluation of the current state, not the solver's termsBuffer().
struct MoistureEvaluationWorkspace {
    HumidityNetworkTerms terms;
    MoistureBalanceTerms balance;
    std::vector<double> latentHeat;
};

// 湿気ネットワーク固有の組み立て責務を集約するヘルパー。
// ノード状態は呼び出し元（現状: ThermalNetwork）が保持し、ここでは参照のみ行う。
class HumidityNetwork {
public:
    HumidityNetwork();
    ~HumidityNetwork();
    HumidityNetwork(const HumidityNetwork&) = delete;
    HumidityNetwork& operator=(const HumidityNetwork&) = delete;
    HumidityNetwork(HumidityNetwork&&) noexcept;
    HumidityNetwork& operator=(HumidityNetwork&&) noexcept;

    // 2) Build / Update / Sync
    void buildTerms(ConstNodeStateView nodeState,
                    const VentilationNetwork& ventNetwork,
                    HumidityNetworkTerms& terms,
                    const std::vector<HumidityBranchFlow>* trialFlows = nullptr) const;
    void buildStepTerms(ConstNodeStateView nodeState, const VentilationNetwork& ventNetwork,
                        HumidityNetworkTerms& terms, bool dryRecovery) const;

    // 4) Output APIs
    const std::vector<std::string>& getOutputKeys(ConstNodeStateView nodeState) const;
    std::vector<double> collectOutputValues(ConstNodeStateView nodeState) const;
    const auto& outputVertices(ConstNodeStateView nodeState) const {
        (void)getOutputKeys(nodeState);
        return outputVerticesOrdered;
    }

    // 5) Diagnostics / cache controls
    void invalidateCaches();
    // Runtime-only rollback: topology and symbolic analysis remain valid.
    void invalidateTrialValues();

    core::humidity::HumiditySolverContext& humiditySolverContext();
    // Graph order from the most recent buildTerms / buildStepTerms.
    const std::vector<Vertex>& airconNodes() const { return airconNodes_; }
    // 湿度更新で毎回作り直す項の置き場。配列の確保を使い回す。
    HumidityNetworkTerms& termsBuffer() { return termsBuffer_; }
    core::humidity::HumiditySolverContext& humidistatSolverContext();

    const CondensationCandidates& condensationCandidates(ConstNodeStateView nodeState) const {
        ensureNodeIndex(nodeState);
        return condensationCandidates_;
    }
    MoistureEvaluationWorkspace& evaluationWorkspace() { return evaluationWorkspace_; }
    const MoistureBalanceTerms& lastMoistureBalance() const { return lastMoistureBalance_; }
    MoistureBalanceTerms& moistureBalanceBuffer() { return lastMoistureBalance_; }
    // Exchange buffers only after all acceptance checks and control retries.
    void commitEvaluatedBalance() {
        std::swap(lastMoistureBalance_, evaluationWorkspace_.balance);
    }

private:
    void ensureNodeIndex(ConstNodeStateView nodeState) const;
    void rebuildMoistureNodes(const Graph& nodes, const Graph& vent) const;
    void collectGenerationAndRefreshNodes(const Graph& tGraph, const Graph& vGraph,
                                          HumidityNetworkTerms& terms) const;
    void resetTransportTerms(HumidityNetworkTerms& terms, size_t nV) const;
    void assembleVentilationTerms(const Graph& vGraph, HumidityNetworkTerms& terms, size_t nV,
                                  const std::vector<HumidityBranchFlow>* trialFlows) const;
    void assembleMaterialTerms(const Graph& tGraph, HumidityNetworkTerms& terms) const;
    void selectHumidityRows(const Graph& tGraph, const Graph& vGraph, HumidityNetworkTerms& terms,
                            const std::vector<HumidityBranchFlow>* trialFlows) const;

    mutable bool nodeIndexInitialized = false;
    mutable const Graph* cachedGraphPtr_ = nullptr;
    mutable size_t cachedNumVertices_ = 0;
    mutable size_t cachedNumEdges_ = 0;
    mutable std::uint64_t cachedTopologyRevision_ = 0;
    mutable std::unordered_map<std::string, Vertex> nodeKeyToVertex;
    // moisture_conductance を持つ熱側の枝（登録順）。計算中に変わらないので一度だけ集める。
    mutable std::vector<Edge> moistureEdges_;
    mutable CondensationCandidates condensationCandidates_;
    mutable std::vector<Vertex> moistureNodes_;
    // Stable candidate order only. Aircon operating states are read on each trial.
    mutable std::vector<Vertex> humidityRowOrder_, airconNodes_;
    // Thermal vertex indices in ventilation edge order. No flow or enabled state is cached.
    struct VentEndpoints { Vertex from, to; std::size_t pair; };
    // Each unordered pair has one adjacency slot and two directed inflow
    // slots. Slot contents are cleared at every assembly, never cached flows.
    struct VentPairSlots {
        static constexpr std::size_t missing = std::numeric_limits<std::size_t>::max();
        std::size_t ascending = missing, descending = missing;
        bool connected = false;
    };
    mutable std::vector<VentEndpoints> ventEndpoints_;
    mutable std::vector<VentPairSlots> ventPairSlots_;
    mutable bool outputCacheInitialized = false;
    mutable std::vector<Vertex> outputVerticesOrdered;
    mutable std::vector<std::string> outputKeysOrdered;

    std::unique_ptr<core::humidity::HumiditySolverContext> humiditySolverContext_;
    std::unique_ptr<core::humidity::HumiditySolverContext> humidistatSolverContext_;
    MoistureBalanceTerms lastMoistureBalance_;
    HumidityNetworkTerms termsBuffer_;
    MoistureEvaluationWorkspace evaluationWorkspace_;
};
