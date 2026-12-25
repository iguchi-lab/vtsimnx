#include "network/humidity_network.h"
#include "core/humidity/humidity_coupling.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include <boost/range/iterator_range.hpp>

const std::vector<std::string>& HumidityNetwork::getOutputKeys(ConstNodeStateView nodeState) const {
    ensureNodeIndex(nodeState);
    if (!outputCacheInitialized) {
        const auto& graph = nodeState.graph;
        std::vector<std::pair<std::string, Vertex>> items;
        items.reserve(boost::num_vertices(graph) / 4 + 1);
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            const auto& nd = graph[v];
            const bool isCalcX = nd.calc_x;
            const bool isZeroVolume = !(nd.v > 0.0);
            if (!isCalcX && !isZeroVolume) continue;
            items.emplace_back(nd.key, v);
        }
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        outputVerticesOrdered.clear();
        outputKeysOrdered.clear();
        outputVerticesOrdered.reserve(items.size());
        outputKeysOrdered.reserve(items.size());
        for (const auto& kv : items) {
            outputKeysOrdered.push_back(kv.first);
            outputVerticesOrdered.push_back(kv.second);
        }
        outputCacheInitialized = true;
    }
    return outputKeysOrdered;
}

std::vector<double> HumidityNetwork::collectOutputValues(ConstNodeStateView nodeState) const {
    const auto& keys = getOutputKeys(nodeState);
    (void)keys;
    const auto& graph = nodeState.graph;
    std::vector<double> values;
    values.resize(outputVerticesOrdered.size());
    for (size_t i = 0; i < outputVerticesOrdered.size(); ++i) {
        values[i] = graph[outputVerticesOrdered[i]].current_x;
    }
    return values;
}

void HumidityNetwork::invalidateTrialValues() {
    // Do not reuse a discarded trial's numerical factors or solution.
    // The next solve checks the existing pattern signature and refactorizes.
    // The graph's static node/output ordering has not changed.
    for (auto* ctx : {humidistatSolverContext_.get(), humiditySolverContext_.get()}) {
        if (!ctx) continue;
        ctx->fixedHumidityVertices.clear();
        ctx->factorized = false;
        ctx->coefficientSignature = 0;
        ctx->rhsSignature = 0;
        ctx->rhs.resize(0);
        ctx->solution.resize(0);
        ctx->lastRelativeResidual = 0.;
    }
}

void HumidityNetwork::invalidateCaches() {
    nodeIndexInitialized = false;
    cachedGraphPtr_ = nullptr;
    cachedNumVertices_ = 0;
    cachedNumEdges_ = 0;
    cachedTopologyRevision_ = 0;
    nodeKeyToVertex.clear();
    condensationCandidates_ = {};
    outputCacheInitialized = false;
    outputVerticesOrdered.clear();
    outputKeysOrdered.clear();
    if (humidistatSolverContext_) humidistatSolverContext_->invalidate();
    if (humiditySolverContext_) {
        humiditySolverContext_->invalidate();
    }
}

