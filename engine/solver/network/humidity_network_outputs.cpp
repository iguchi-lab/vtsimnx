#include "network/humidity_network.h"
#include "core/humidity/humidity_coupling.h"

#include "network/output_order.h"
#include <string>
#include <vector>

const std::vector<std::string>& HumidityNetwork::getOutputKeys(ConstNodeStateView nodeState) const {
    ensureNodeIndex(nodeState);
    if (!outputCacheInitialized) {
        output_order::selectNodes(nodeState.graph,
            [](const VertexProperties& node) { return node.calc_x || !(node.v > 0.); },
            outputVerticesOrdered, outputKeysOrdered);
        outputCacheInitialized = true;
    }
    return outputKeysOrdered;
}

std::vector<double> HumidityNetwork::collectOutputValues(ConstNodeStateView nodeState) const {
    (void)getOutputKeys(nodeState);
    return output_order::values(nodeState.graph, outputVerticesOrdered, &VertexProperties::current_x);
}

void HumidityNetwork::invalidateTrialValues() {
    // Do not reuse a discarded trial's numerical factors or solution.
    // The next solve checks the existing matrix structure and refactorizes.
    // The graph's static node/output ordering has not changed.
    for (auto* ctx : {humidistatSolverContext_.get(), humiditySolverContext_.get()}) {
        if (!ctx) continue;
        ctx->fixedHumidityVertices.clear();
        ctx->factorized = false;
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

