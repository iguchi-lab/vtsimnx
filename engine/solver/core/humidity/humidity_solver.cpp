#include "simulation_data_profile.h"
#include "core/humidity/humidity_solver.h"

#include "core/humidity/humidity_coupling.h"
#include "core/humidity/coil_boundary.h"
#include "network/humidity_network.h"
#include "network/ventilation_network.h"
#include "simulation_metrics.h"
#include "simulation_error.h"
#include <Eigen/QR>
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_tolerances.h"
#include "archenv/include/archenv.h"
#include "types/common_types.h"
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <cmath>
#include <vector>

namespace core::humidity {

namespace {
constexpr double kIdealHumidityTol = 1e-9;

void clearIdealRoomLoadLatent(Graph& graph, const HumidityNetworkTerms& terms) {
    for (Vertex v : terms.nodes) {
        auto& n = graph[v];
        if (n.getTypeCode() != VertexProperties::TypeCode::Aircon) continue;
        if (!aircon::humidity_control::idealRoomLoad(n)) continue;
        n.aircon_step.required_moisture_kg_s = 0.0;
        n.aircon_step.required_latent_w = 0.0;
    }
}

// Use the index belonging to this thermal topology, including after a rebuild.
Vertex vertexByKeyOrThrow(NodeStateView nodes, const std::string& key) {
    const auto it = nodes.keyToVertex.find(key);
    if (it != nodes.keyToVertex.end()) return it->second;
    throw std::out_of_range("humidity: node not found: " + key);
}

std::unordered_map<Vertex, double> idealRoomLoadHumidityFixes(ConstNodeStateView nodes, const HumidityNetworkTerms& terms) {
    const auto& graph = nodes.graph;
    std::unordered_map<Vertex, double> fixes;
    for (Vertex ac : terms.nodes) {
        const auto& node = graph[ac];
        if (!aircon::humidity_control::idealRoomLoadHumidityActive(node)) continue;
        const auto found = nodes.keyToVertex.find(node.set_node);
        if (found == nodes.keyToVertex.end()) continue;
        const Vertex room = found->second;
        const double targetX = archenv::absolute_humidity(
            node.current_pre_temp, node.current_pre_rh);
        if (!(targetX >= 0.0) || !std::isfinite(targetX)) continue;
        // Dehumidify only: fix when free-floating humidity exceeds the setpoint.
        if (graph[room].current_x > targetX + kIdealHumidityTol) {
            fixes[room] = targetX;
        }
    }
    return fixes;
}

void assignIdealRoomLoadLatent(NodeStateView nodes, const HumidityNetworkTerms& terms,
                               MoistureBalanceTerms& bal) {
    auto& graph = nodes.graph;
    clearIdealRoomLoadLatent(graph, terms);
    for (Vertex ac : terms.nodes) {
        auto& node = graph[ac];
        if (!aircon::humidity_control::idealRoomLoadHumidityActive(node)) continue;
        const auto found = nodes.keyToVertex.find(node.set_node);
        if (found == nodes.keyToVertex.end()) continue;
        const size_t i = static_cast<size_t>(found->second);
        if (i >= bal.residual.size()) continue;
        // residual = S_ac [kg/s] into air; removal is positive when S_ac < 0.
        const double removal = std::max(0.0, -bal.residual[i]);
        node.aircon_step.required_moisture_kg_s = removal;
        node.aircon_step.required_latent_w = removal * PhysicalConstants::LATENT_HEAT_VAPORIZATION;
        bal.residual[i] = 0.0;
    }
    bal.maxAbsResidual = 0.0;
    for (Vertex v : terms.updateVertices) {
        const size_t i = static_cast<size_t>(v);
        if (i < bal.residual.size()) {
            bal.maxAbsResidual = std::max(bal.maxAbsResidual, std::abs(bal.residual[i]));
        }
    }
}

// For a single wet recirculating coil the moisture response fixes both
// inlet and outlet x at the RH target. Test gross cooling and reheat at that
// same state before re-solving the water balance with the new boundary.
bool wetReheatTrial(const Graph& graph, const HumidityNetworkTerms& terms,
                    Vertex ac, Vertex room, bool moist) {
    const auto& node = graph[ac];
    if (!node.on || !aircon::humidity_control::enabled(node) ||
        !aircon::humidity_control::simultaneous(node) || node.in_node != node.set_node ||
        node.aircon_control_state != AirconControlState::SetpointControlled ||
        node.aircon_step.humidity_capacity_limited || !node.aircon_step.humidity_demand ||
        airconHumidityPassthrough(node))
        return false;
    const double request = node.aircon_step.humidity_supply_request;
    if (!std::isfinite(request) || std::abs(request - node.current_x) <= aircon::tol::kSupplyX) return false;
    const auto& inlet = terms.inflow[ac];
    if (inlet.size() != 1 || inlet.front().first != room || !(terms.outSum[ac] > 1e-9) ||
        std::abs(inlet.front().second - terms.outSum[ac]) > 1e-9) return false;
    AirconValidationData data{};
    data.indoorTemp = graph[room].current_t;
    data.indoorX = aircon::humidity_control::targetHumidityRatio(node, data.indoorTemp);
    data.airconTemp = node.current_t;
    const double flow = terms.outSum[ac] / PhysicalConstants::DENSITY_DRY_AIR;
    const auto loads = aircon::latent::estimateLatentProcess(
        data, OperationMode::Cooling, 0., flow, node, moist);
    if (!(loads.reheatCapacity > 0.) || !(loads.condensationRateKgPerS > 0.) ||
        loads.humidityCapacityLimited || loads.saturationLimited || loads.supplyX != request ||
        loads.coilTemp < node.min_coil_temperature) return false;
    const auto limit = aircon::capacity::resolveMaxHeatCapacity(node, OperationMode::Cooling);
    if (limit && aircon::latent::totalHeatCapacity(loads) > *limit) return false;
    return true;
}

// Probe all controlled supply boundaries together. One factorization serves the
// baseline and every response column; the small AC response system accounts for
// cross-room interference before the outer physical constraint iteration.
struct HumidistatResponse {
    Eigen::VectorXd base, baseSet, baseIn, target;
    Eigen::MatrixXd gains, inletGains;
};

struct HumidistatSolution {
    Eigen::VectorXd request, intake;
    std::vector<bool> limited;
};

struct HumidistatUnits {
    std::vector<Vertex> units, rooms, inlets;
    std::vector<double> targets;
};

HumidistatResponse probeHumidistats(
    Graph& graph, const HumidistatUnits& group, const HumidityNetworkTerms& terms,
    double dt, double tolerance, const HumiditySolverContext& current,
    HumiditySolverContext& probe, simulation::TimestepSolveMetrics* metrics) {
    const auto& [units, rooms, inlets, targets] = group;
    const auto n = static_cast<Eigen::Index>(units.size());
    // 項は共有し、未知数の並びだけ空調ノードを除いたものを使う（#233）。
    std::vector<Vertex> vertices = terms.updateVertices;
    vertices.erase(std::remove_if(vertices.begin(), vertices.end(), [&](Vertex v) {
        return std::find(group.units.begin(), group.units.end(), v) != group.units.end();
    }), vertices.end());
    probe.xN = current.xN;
    probe.xIterate = current.xIterate;
    probe.xSolved = current.xSolved;
    HumidistatResponse response;
    auto& [base, baseSet, baseIn, target, gains, inletGains] = response;
    base.resize(n); baseSet.resize(n); baseIn.resize(n); target.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        // A hypothetical zero boundary can violate prescribed moisture sinks.
        base[i] = std::max({0.0, graph[units[i]].current_x, graph[inlets[i]].current_x});
        probe.xIterate[units[i]] = base[i];
        target[i] = targets[i];
    }
    auto solveProbe = [&]() {
        const auto stats = solveHumidityImplicitStep(graph, terms, dt, tolerance, probe, nullptr, &vertices);
        if (metrics) {
            metrics->humidityPatternAnalyzes += stats.patternAnalyzes;
            metrics->humidityFactorizes += stats.factorizes;
            metrics->humidityRhsOnlySolves += stats.rhsOnlySolves;
            metrics->humiditySolutionReuse += stats.solutionReuse;
        }
        if (!stats.converged) throw simulation::Error(simulation::ErrorCode::HumidityNotConverged,
            "Humidistat water-balance response failed");
    };
    solveProbe();
    for (Eigen::Index i = 0; i < n; ++i) {
        baseSet[i] = probe.xSolved[rooms[i]]; baseIn[i] = probe.xSolved[inlets[i]];
    }
    constexpr double delta = 0.01;
    gains.resize(n,n); inletGains.resize(n,n);
    for (Eigen::Index column = 0; column < n; ++column) {
        probe.xIterate[units[column]] = base[column] + delta;
        solveProbe();
        for (Eigen::Index row = 0; row < n; ++row) {
            gains(row,column) = (probe.xSolved[rooms[row]] - baseSet[row]) / delta;
            inletGains(row,column) = (probe.xSolved[inlets[row]] - baseIn[row]) / delta;
        }
        probe.xIterate[units[column]] = base[column];
    }
    return response;
}

HumidistatSolution constrainHumidistats(const Graph& graph, const HumidistatUnits& group,
                                        const HumidistatResponse& response) {
    const auto& [base, baseSet, baseIn, target, gains, inletGains] = response;
    const auto& units = group.units;
    const auto& inlets = group.inlets;
    const auto n = base.size();
    Eigen::VectorXd adjustment = gains.completeOrthogonalDecomposition().solve(target-baseSet);
    Eigen::VectorXd request = base + adjustment;
    // A constrained unit cannot provide its hypothetical target boundary.
    // Keep that actual boundary in the free units' response equations, while
    // retaining its own unconstrained request for capacity/release control.
    std::vector<bool> limited(static_cast<std::size_t>(n), false);
    for (Eigen::Index pass = 0; pass <= n; ++pass) {
        bool added = false;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (limited[i]) continue;
            const auto& node = graph[units[i]];
            const double inletX = graph[inlets[i]].current_x;
            const bool simultaneous = aircon::humidity_control::simultaneous(node);
            const bool temperatureHeld = simultaneous ||
                node.current_pre_temp >= node.current_requested_pre_temp-aircon::tol::kTempBandK;
            const double upperX = std::min(inletX,
                aircon::latent::saturationHumidityUpperBound(node.current_t));
            const double lowerX = std::min(inletX,
                aircon::latent::saturationHumidityUpperBound(node.min_coil_temperature));
            const bool bound = node.aircon_control_state == AirconControlState::CapacityLimited ||
                node.aircon_step.humidity_capacity_limited ||
                (node.control_mode == AirconControlMode::HumidityPriority &&
                 node.aircon_step.humidity_overcool_hold &&
                 node.current_pre_temp <= node.current_requested_pre_temp-node.max_overcooling+aircon::tol::kTempBandK) ||
                (node.on && temperatureHeld && request[i] > upperX+aircon::tol::kHumidistatX) ||
                (node.on && simultaneous && request[i] < lowerX-aircon::tol::kHumidistatX);
            if (bound) { limited[i] = true; added = true; }
        }
        if (!added) break;
        std::vector<Eigen::Index> freeUnits;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (limited[i]) adjustment[i] = graph[units[i]].current_x-base[i];
            else { freeUnits.push_back(i); adjustment[i] = 0.0; }
        }
        if (freeUnits.empty()) break;
        const Eigen::Index m = static_cast<Eigen::Index>(freeUnits.size());
        Eigen::MatrixXd freeGains(m,m);
        Eigen::VectorXd residual = target-baseSet-gains*adjustment, freeRhs(m);
        for (Eigen::Index i = 0; i < m; ++i) {
            freeRhs[i] = residual[freeUnits[i]];
            for (Eigen::Index j = 0; j < m; ++j) freeGains(i,j) = gains(freeUnits[i],freeUnits[j]);
        }
        const Eigen::VectorXd freeAdjustment = freeGains.completeOrthogonalDecomposition().solve(freeRhs);
        for (Eigen::Index i = 0; i < m; ++i) {
            adjustment[freeUnits[i]] = freeAdjustment[i];
            request[freeUnits[i]] = base[freeUnits[i]]+freeAdjustment[i];
        }
    }
    Eigen::VectorXd intake = baseIn + inletGains * adjustment;
    if (!request.allFinite() || !intake.allFinite()) throw simulation::Error(
        simulation::ErrorCode::HumidityNotConverged, "Nonfinite humidistat response solution");
    return {std::move(request), std::move(intake), std::move(limited)};
}

std::optional<Vertex> updateHumidistatRequests(
                              NodeStateView nodes, const HumidityNetworkTerms& terms,
                              double dt, double tolerance,
                              const HumiditySolverContext& current,
                              HumiditySolverContext& probe,
                              simulation::TimestepSolveMetrics* metrics, bool moist) {
    auto& graph = nodes.graph;
    bool active = false;
    for (Vertex v : terms.nodes)
        active = active || (graph[v].type == "aircon" && aircon::humidity_control::enabled(graph[v]));
    if (!active) return {};
    std::size_t equipment = 0;
    HumidistatUnits group;
    auto& [units, rooms, inlets, targets] = group;
    for (Vertex ac : terms.nodes) {
        auto& node = graph[ac];
        if (node.type != "aircon") continue;
        ++equipment;
        if (!aircon::humidity_control::enabled(node)) continue;
        const auto room = vertexByKeyOrThrow(nodes, node.set_node);
        const double targetX = aircon::humidity_control::targetHumidityRatio(node, graph[room].current_t);
        node.aircon_step.humidity_demand = graph[room].current_x > targetX + aircon::tol::kHumidistatX;
        node.aircon_step.humidity_supply_request = targetX;
        if (!(terms.outSum[ac] > 1e-9)) continue; // restart fan before probing
        units.push_back(ac); rooms.push_back(room); inlets.push_back(vertexByKeyOrThrow(nodes, node.in_node));
        targets.push_back(targetX);
    }
    const Eigen::Index n = static_cast<Eigen::Index>(units.size());
    if (n == 0) return {};
    const auto response = probeHumidistats(graph, group, terms, dt, tolerance, current, probe, metrics);
    const auto [request, intake, limited] = constrainHumidistats(graph, group, response);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (response.gains.row(i).norm() <= 1e-10) continue; // disconnected target remains visibly unmet
        auto& node = graph[units[i]];
        node.aircon_step.humidity_supply_request = std::max(0.0, request[i]);
        node.aircon_step.humidity_demand = request[i] < intake[i] - aircon::tol::kHumidistatX;
        if (equipment == 1 && aircon::humidity_control::coupledEnabled() &&
            !limited[i] && wetReheatTrial(graph, terms, units[i], rooms[i], moist))
            return units[i];
    }
    return {};
}
} // namespace

HumiditySolveStats updateHumidityIfEnabled(const SimulationConstants& constants,
                                           VentilationNetwork& ventNetwork,
                                           Graph& nodeGraph,
                                           ConstNodeStateView nodeState,
                                           HumidityNetwork& humidityNetwork,
                                           TimingList& timings,
                                           const std::string& meta,
                                           const std::vector<double>* xN,
                                           simulation::TimestepSolveMetrics* metrics) {
    HumiditySolveStats stats{};
    if (!constants.humidityCalc) return stats;

    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::Humidity);
    ScopedTimer timer(timings, "humidity_update", meta);

    auto& tGraph = nodeGraph;
    const NodeStateView nodes{tGraph,nodeState.keyToVertex,nodeState.topologyRevision};

    const double dt = static_cast<double>(constants.timestep);
    if (!(dt > 0.0)) return stats;

    const bool dryRecovery = useDryRecoveryRows(constants);
    HumidityNetworkTerms& terms = humidityNetwork.termsBuffer();
    humidityNetwork.buildStepTerms(nodeState, ventNetwork, terms, dryRecovery);
    stats.activeVertices = static_cast<int>(terms.updateVertices.size());
    if (stats.activeVertices == 0) return stats;

    auto& ctx = humidityNetwork.humiditySolverContext();
    const size_t nV = static_cast<size_t>(tGraph.vertexCount());
    ctx.xIterate.resize(nV);
    ctx.xN.resize(nV);
    ctx.xSolved.resize(nV);
    for (Vertex v : terms.nodes) {
        const size_t i = static_cast<size_t>(v);
        const double xk = tGraph[v].current_x;
        ctx.xIterate[i] = xk;
        ctx.xSolved[i] = xk;
        if (xN != nullptr && i < xN->size()) {
            ctx.xN[i] = (*xN)[i];
        } else {
            ctx.xN[i] = xk;
        }
    }

    clearIdealRoomLoadLatent(tGraph, terms);

    auto solveWater = [&](const std::unordered_map<Vertex,double>* fixed = nullptr) {
        const auto solve = solveHumidityImplicitStep(tGraph, terms, dt, constants.humiditySolverTolerance, ctx, fixed);
        stats.iterations += solve.iterations;
        stats.finalRelativeResidual = solve.finalRelativeResidual;
        stats.converged = solve.converged;
        stats.patternAnalyzes += solve.patternAnalyzes;
        stats.factorizes += solve.factorizes;
        stats.rhsOnlySolves += solve.rhsOnlySolves;
        stats.solutionReuse += solve.solutionReuse;
        if (metrics) {
            metrics->humidityPatternAnalyzes += solve.patternAnalyzes;
            metrics->humidityFactorizes += solve.factorizes;
            metrics->humidityRhsOnlySolves += solve.rhsOnlySolves;
            metrics->humiditySolutionReuse += solve.solutionReuse;
        }
        return solve.converged;
    };

    if (!solveWater()) return stats;
    std::size_t probes = 0;
    const auto boundaries = coolingCoilProposals(tGraph, terms, constants, ctx, humidityNetwork.airconNodes(), probes);
    stats.rhsOnlySolves += probes;
    if (metrics) metrics->humidityRhsOnlySolves += probes;
    if (!boundaries.empty()) {
        for (const auto& coil : boundaries) {
            tGraph[coil.unit].aircon_moisture_removal_kg_s = coil.removal;
            ctx.xIterate[coil.unit] = ctx.xSolved[coil.unit] = coil.supply;
            ventNetwork.applySolvedHumidity(tGraph[coil.unit], coil.supply);
        }
        humidityNetwork.buildStepTerms(nodeState, ventNetwork, terms, dryRecovery);
        stats.activeVertices = static_cast<int>(terms.updateVertices.size());
        if (!solveWater()) return stats;
    }
    auto applySolution = [&] {
        for (Vertex v : terms.updateVertices) ventNetwork.applySolvedHumidity(tGraph[v], ctx.xSolved[v]);
    };
    applySolution();

    const auto idealFixes = idealRoomLoadHumidityFixes(nodeState, terms);
    if (!idealFixes.empty()) {
        // Neighbor states after the free solve become the iterate for the fixed pass.
        for (Vertex v : terms.nodes) {
            ctx.xIterate[static_cast<size_t>(v)] = tGraph[v].current_x;
        }
        if (!solveWater(&idealFixes)) return stats;
        applySolution();
    }

    const auto ac = updateHumidistatRequests(nodes, terms, dt, constants.humiditySolverTolerance, ctx,
        humidityNetwork.humidistatSolverContext(), metrics, constants.moistEnthalpyEnabled);
    if (ac && idealFixes.empty()) {
        // Same previous-step storage, new wet boundary. The outer coil check
        // still owns final acceptance, including passive outlet saturation.
        const double x = tGraph[*ac].aircon_step.humidity_supply_request;
        ctx.xIterate[*ac] = x;
        if (!solveWater()) return stats;
        ctx.xSolved[*ac] = x;
        applySolution();
        ventNetwork.applySolvedHumidity(tGraph[*ac], x);
    }

    auto& bal = humidityNetwork.moistureBalanceBuffer();
    evaluateMoistureBalanceTerms(tGraph, terms, ctx.xN, dt, bal);
    assignIdealRoomLoadLatent(nodes, terms, bal);
    stats.maxMoistureBalanceResidual = humidityNetwork.lastMoistureBalance().maxAbsResidual;

    stats.updated = true;
    return stats;
}

} // namespace core::humidity
