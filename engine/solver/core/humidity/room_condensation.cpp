#include "core/humidity/room_condensation.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/moist_transport_jacobian.h"

namespace core::humidity {
namespace {
namespace heat = ThermalSolverLinearDirect::detail;
namespace edge = thermal_edge_physics;

// Positive water columns are -dX/dD. In A*T=b the heat source enters b
// with a minus sign. Differentiate the incoming enthalpy and storage at
// fixed mass flow, with the same receiving row as the thermal assembly.
double moistureHeatRhs(const Graph& g, const heat::TopologyCache& topo, Vertex v,
                       const HumiditySolverContext& linear, const Eigen::MatrixXd& water,
                       Eigen::Index col, double storage) {
    const auto dx = [&](Vertex u) {
        const int row = linear.rowIndex(u);
        return row < 0 ? 0. : -water(row, col);
    };
    double rhs = 0.;
    for (auto e : topo.incidentEdges[v]) {
        const auto& branch = g[e];
        if (!edge::isActive(branch)) continue;
        if (branch.getTypeCode() != EdgeProperties::TypeCode::Advection ||
            std::abs(branch.flow_rate) < archenv::FLOW_RATE_MIN) continue;
        const auto a = g.source(e), b = g.target(e);
        const auto dest = edge::advectionDestination(g, branch, a, b);
        if (!dest.receivesHeat || dest.vertex != v) continue;
        const double m = thermal_moist_air::massFlowKgPerS(branch.flow_rate) * branch.advection_density_ratio;
        const auto q = thermal_moist_air::linearizeTransport(
            g[a].current_t, g[a].current_x, g[b].current_t, g[b].current_x, m);
        rhs += q.dSourceX * dx(a) + q.dTargetX * dx(b);
    }
    return rhs + storage * archenv::vapor_enthalpy(g[v].current_t) * dx(v);
}
} // namespace

bool RoomCondensation::addTemperatureResponse(
        const Graph& graph, const SimulationConstants& c, const std::vector<Drain*>& active,
        const Eigen::MatrixXd& water, const std::vector<Eigen::Index>& column, Eigen::MatrixXd& jac) const {
    if (std::none_of(active.begin(), active.end(), [&](auto d) { return graph[d->site].calc_t; }))
        return true;
    auto& ctx = thermal.directTContext();
    const auto& topo = ctx.topology;
    if (!topo.initialized || topo.graphPtr != &graph || topo.topologyRevision != thermal.getTopologyRevision())
        return false;
    const auto n = topo.parameterIndexToVertex.size();
    if (!n || topo.moist.enabled != enthalpy) return false;

    std::vector<double> storage;
    if (enthalpy) {
        heat::prepareMoistStorage(thermal, c, ctx, graph, graph.vertexCount());
        storage.assign(graph.vertexCount(), 0.);
        heat::addVapourStorageRates(graph, topo, storage);
    }
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, jac.cols());
    for (Eigen::Index j = 0; j < jac.cols(); ++j) {
        const auto& d = *active[j];
        const double t = graph[d.site].current_t;
        // Match applyDrainSteps: each outer correction freezes specific
        // enthalpies at the current site temperature and then updates them.
        for (std::size_t i = 0; i < n; ++i) {
            const auto u = topo.parameterIndexToVertex[i];
            if (heat::activeSetpointAircon(graph, topo, u) != std::numeric_limits<Vertex>::max()) continue;
            const auto v = heat::balanceVertex(graph, topo, u);
            if (v == d.site) rhs(i,j) += edge::heatSourceToRhs(archenv::vapor_latent_heat(t));
            if (enthalpy) {
                if (v == d.air) rhs(i,j) -= edge::heatSourceToRhs(archenv::vapor_enthalpy(t));
                rhs(i,j) += moistureHeatRhs(graph, topo, v, linear, water, column[j], storage[v]);
            }
        }
    }
    if (!heat::solveTemperatureResponse(graph, ctx, c, rhs)) return false;
    Eigen::MatrixXd response = Eigen::MatrixXd::Zero(jac.rows(), jac.cols());
    for (Eigen::Index i = 0; i < jac.rows(); ++i) {
        const auto& receiver = *active[i];
        const int row = topo.vertexToParameterIndex[receiver.site];
        if (row >= 0) response.row(i) = boundarySlope(graph, receiver) * rhs.row(row);
    }
    if (!response.allFinite()) return false;
    jac += response;
    return true;
}
} // namespace core::humidity
