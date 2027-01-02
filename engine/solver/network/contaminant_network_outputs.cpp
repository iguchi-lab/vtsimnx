#include "network/contaminant_network.h"

#include "network/output_order.h"
#include <string>
#include <vector>

const std::vector<std::string>& ContaminantNetwork::getOutputKeys(ConstNodeStateView nodeState) const {
    return columns_.select(nodeState, [](const VertexProperties& node) {
        return node.calc_c;
    });
}

std::vector<double> ContaminantNetwork::collectOutputValues(ConstNodeStateView nodeState) const {
    (void)getOutputKeys(nodeState);
    return output_order::values(nodeState.graph, columns_.vertices, &VertexProperties::current_c);
}

void ContaminantNetwork::invalidateCaches() {
    expCache_ = ConcentrationExpCache{};
    columns_ = {};
}
