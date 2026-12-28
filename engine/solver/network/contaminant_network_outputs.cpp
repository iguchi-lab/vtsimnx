#include "network/contaminant_network.h"

#include "network/output_order.h"
#include <string>
#include <vector>

const std::vector<std::string>& ContaminantNetwork::getOutputKeys(ConstNodeStateView nodeState) const {
    ensureNodeIndex(nodeState);
    if (!outputCacheInitialized) {
        output_order::selectNodes(nodeState.graph,
            [](const VertexProperties& node) { return node.calc_c; },
            outputVerticesOrdered, outputKeysOrdered);
        outputCacheInitialized = true;
    }
    return outputKeysOrdered;
}

std::vector<double> ContaminantNetwork::collectOutputValues(ConstNodeStateView nodeState) const {
    (void)getOutputKeys(nodeState);
    return output_order::values(nodeState.graph, outputVerticesOrdered, &VertexProperties::current_c);
}

void ContaminantNetwork::invalidateCaches() {
    expCache_ = ConcentrationExpCache{};
    nodeIndexInitialized = false;
    cachedGraphPtr_ = nullptr;
    cachedNumVertices_ = 0;
    cachedNumEdges_ = 0;
    cachedTopologyRevision_ = 0;
    nodeKeyToVertex.clear();
    outputCacheInitialized = false;
    outputVerticesOrdered.clear();
    outputKeysOrdered.clear();
}
