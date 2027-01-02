#pragma once

#include "network/output_order.h"
#include "types/graph_types.h"

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

class VentilationNetwork;
struct SimulationConstants;

using WeightedContaminantLinks = std::vector<std::vector<std::pair<Vertex, double>>>;

struct ContaminantNetworkTerms {
    std::unordered_map<Vertex, double> genByVertex;
    std::vector<double> outSum;
    std::vector<double> inSum; // 除去前の輸送流量（ゼロ容量節点の混合分母）
    WeightedContaminantLinks inflow;
    std::vector<Vertex> updateVertices;
};

// 濃度の指数積分で、係数（A, b, Δt）が前の時刻と同じなら拡大行列の指数 E を使い回す。
struct ConcentrationExpCache {
    bool valid = false;
    double dt = 0.0;
    Eigen::MatrixXd A;
    Eigen::VectorXd b;
    Eigen::MatrixXd E;
};

// 汚染物質濃度(c)ネットワークの項組み立て責務を集約するヘルパー。
class ContaminantNetwork {
public:
    // 2) Build / Update / Sync
    void buildTerms(ConstNodeStateView nodeState,
                    const VentilationNetwork& ventNetwork,
                    ContaminantNetworkTerms& terms,
                    const SimulationConstants& constants) const;

    // 4) Output APIs
    const std::vector<std::string>& getOutputKeys(ConstNodeStateView nodeState) const;
    std::vector<double> collectOutputValues(ConstNodeStateView nodeState) const;
    const auto& outputVertices(ConstNodeStateView nodeState) const {
        (void)getOutputKeys(nodeState);
        return columns_.vertices;
    }

    // 5) Diagnostics / cache controls
    void invalidateCaches();
    ConcentrationExpCache& expCache() const { return expCache_; }

private:

    mutable output_order::NodeColumns columns_;
    mutable ConcentrationExpCache expCache_;
};
