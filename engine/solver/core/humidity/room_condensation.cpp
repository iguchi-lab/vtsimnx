#include "core/humidity/room_condensation.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/moist_transport_jacobian.h"

namespace core::humidity {
namespace {
namespace heat = ThermalSolverLinearDirect::detail;
namespace edge = thermal_edge_physics;

void addTransportRhs(const Graph& g, const EdgeProperties& branch, Vertex a, Vertex b,
                     const HumiditySolverContext& linear, const Eigen::MatrixXd& water,
                     Eigen::VectorXd& rhs) {
    const auto dx = [&](Vertex u, Eigen::Index col) {
        const int row = linear.rowIndex(u);
        return row < 0 ? 0. : -water(row, col);
    };
    const double m = thermal_moist_air::massFlowKgPerS(branch.flow_rate) * branch.advection_density_ratio;
    const auto q = thermal_moist_air::linearizeTransport(
        g[a].current_t, g[a].current_x, g[b].current_t, g[b].current_x, m);
    for (Eigen::Index col = 0; col < rhs.size(); ++col)
        rhs[col] += q.dSourceX * dx(a, col) + q.dTargetX * dx(b, col);
}

// Positive water columns are -dX/dD. In A*T=b the heat source enters b
// with a minus sign. Differentiate the incoming enthalpy and storage at
// fixed mass flow, with the same receiving row as the thermal assembly.
void moistureHeatRhs(const Graph& g, const heat::TopologyCache& topo, Vertex v,
                       const HumiditySolverContext& linear, const Eigen::MatrixXd& water,
                       double storage, Eigen::VectorXd& rhs) {
    rhs.setZero();
    for (auto e : topo.incidentEdges[v]) {
        const auto& branch = g[e];
        if (!edge::isActive(branch)) continue;
        if (branch.getTypeCode() != EdgeProperties::TypeCode::Advection ||
            std::abs(branch.flow_rate) < archenv::FLOW_RATE_MIN) continue;
        const auto a = g.source(e), b = g.target(e);
        const auto dest = edge::advectionDestination(g, branch, a, b);
        if (!dest.receivesHeat || dest.vertex != v) continue;
        addTransportRhs(g, branch, a, b, linear, water, rhs);
    }
    const int row = linear.rowIndex(v);
    if (row >= 0)
        rhs -= storage * archenv::vapor_enthalpy(g[v].current_t) * water.row(row).transpose();
}

std::vector<double> vapourStorage(ThermalNetwork& thermal, const Graph& graph,
                                  const SimulationConstants& c, heat::DirectTSolverContext& ctx) {
    if (!ctx.topology.moist.enabled) return {};
    heat::prepareMoistStorage(thermal, c, ctx, graph, graph.vertexCount());
    std::vector<double> storage(graph.vertexCount(), 0.);
    heat::addVapourStorageRates(graph, ctx.topology, storage);
    return storage;
}
} // namespace

bool RoomCondensation::buildTemperatureResponse(
        const Graph& graph, const SimulationConstants& c, const std::vector<Drain*>& active,
        const Eigen::MatrixXd& water, const std::vector<Eigen::Index>& column) {
    const auto size = static_cast<Eigen::Index>(active.size());
    auto& ctx = thermal.directTContext();
    const auto& topo = ctx.topology;
    if (!topo.initialized || topo.graphPtr != &graph || topo.topologyRevision != thermal.getTopologyRevision())
        return false;
    const auto n = topo.parameterIndexToVertex.size();
    if (!n || topo.moist.enabled != enthalpy) return false;

    const auto storage = vapourStorage(thermal, graph, c, ctx);
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, size);
    // Films sharing a room have the same water forcing. Traverse each
    // balance once, then add only the two site-specific heat sources.
    Eigen::VectorXd moisture = Eigen::VectorXd::Zero(water.cols());
    for (std::size_t i = 0; i < n; ++i) {
        const auto u = topo.parameterIndexToVertex[i];
        if (heat::activeSetpointAircon(graph, topo, u) != std::numeric_limits<Vertex>::max()) continue;
        const auto v = heat::balanceVertex(graph, topo, u);
        if (enthalpy) moistureHeatRhs(graph, topo, v, linear, water, storage[v], moisture);
        for (Eigen::Index j = 0; j < size; ++j) {
            const auto& d = *active[j];
            const double t = graph[d.site].current_t;
            if (v == d.site) rhs(i,j) += edge::heatSourceToRhs(archenv::vapor_latent_heat(t));
            if (enthalpy && v == d.air) rhs(i,j) -= edge::heatSourceToRhs(archenv::vapor_enthalpy(t));
            rhs(i,j) += moisture[column[j]];
        }
    }
    if (!heat::solveTemperatureResponse(graph, ctx, c, rhs)) return false;
    temperatureSlope.setZero(size, size);
    for (Eigen::Index i = 0; i < size; ++i) {
        const auto& receiver = *active[i];
        const int row = topo.vertexToParameterIndex[receiver.site];
        if (row >= 0) temperatureSlope.row(i) = boundarySlope(graph, receiver) * rhs.row(row);
    }
    return temperatureSlope.allFinite();
}
} // namespace core::humidity
