#include "network/humidity_network.h"
#include "core/humidity/humidity_coupling.h"

#include "network/output_order.h"
#include <string>
#include <vector>

const std::vector<std::string>& HumidityNetwork::getOutputKeys(ConstNodeStateView nodeState) const {
    return columns_.select(nodeState, [](const VertexProperties& node) {
        return node.calc_x || !(node.v > 0.);
    });
}

std::vector<double> HumidityNetwork::collectOutputValues(ConstNodeStateView nodeState) const {
    (void)getOutputKeys(nodeState);
    return output_order::values(nodeState.graph, columns_.vertices, &VertexProperties::current_x);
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
    columns_ = {};
    topology_ = {};
    condensationCandidates_ = {};
    if (humidistatSolverContext_) humidistatSolverContext_->invalidate();
    if (humiditySolverContext_) {
        humiditySolverContext_->invalidate();
    }
}
