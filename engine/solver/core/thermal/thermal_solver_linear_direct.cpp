#include "aircon/aircon_onoff.h"
#include "core/coupling_options.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/thermal/thermal_direct_internal.h"

#include "core/thermal/thermal_schur.h"

#include "aircon/heating_constraint.h"
#include "aircon/aircon_latent.h"
#include <algorithm>
#include <optional>
#include <cstdlib>
#include <string>

namespace ThermalSolverLinearDirect {

namespace {

struct DirectReturnCircuit {
    Vertex ac;
    Vertex room;
    int i, j;
    double flow;
};

// Both constraints require a single, balanced return/supply circuit.
// The eligibility of the model, mode and solver remains separate.
std::optional<DirectReturnCircuit> directReturnCircuit(const Graph& graph,
                                                        const detail::TopologyCache& topo,
                                                        Vertex ac) {
    const Vertex room = topo.airconSetVertex[ac];
    if (room == std::numeric_limits<Vertex>::max()) return {};
    const int i = topo.vertexToParameterIndex[room], j = topo.vertexToParameterIndex[ac];
    if (i < 0 || j < 0 || i == j || topo.fixedRowAirconVertex[i] != ac) return {};
    double flow = 0., outlet = 0.;
    for (auto e : topo.incidentEdges[ac]) {
        const auto& edge = graph[e];
        if (edge.getTypeCode() != EdgeProperties::TypeCode::Advection) return {};
        const double q = edge.flow_rate * edge.advection_density_ratio;
        if (!(q > 0.) || !std::isfinite(q)) return {};
        if (graph.source(e) == room) flow += q;
        else if (graph.target(e) == room) outlet += q;
        else return {};
    }
    if (!(flow > archenv::FLOW_RATE_MIN) || !std::isfinite(flow) || std::abs(flow - outlet) > 1e-9) return {};
    return DirectReturnCircuit{ac, room, i, j, flow};
}

struct HeatingCircuit {
    Vertex ac;
    int room, outlet;
    double lift;
    bool limited = false;

    bool exceedsLimit(const std::vector<double>& t) const {
        return aircon::capacity::runningState(t[outlet] - t[room], lift) == AirconControlState::CapacityLimited;
    }
};

std::optional<HeatingCircuit> heatingCircuit(const Graph& graph, const detail::TopologyCache& topo,
                                              Vertex ac, bool humidityCalc) {
    const auto& unit = graph[ac];
    if (!aircon::capacity::heatingConstraintEnabled(unit)) return {};
    const auto circuit = directReturnCircuit(graph, topo, ac);
    if (!circuit) return {};
    const auto rating = aircon::capacity::resolveMaxHeatCapacity(unit, OperationMode::Heating);
    if (!rating || !std::isfinite(*rating)) return {};
    const bool humidity = topo.moist.enabled || humidityCalc;
    const double x = graph[circuit->room].current_x;
    if (humidity && (!(x >= 0.) || !std::isfinite(x))) return {};
    // Keep the existing allowance for moisture iteration and float output.
    const double maxQ = *rating - (humidity ? 0.01 : 0.);
    const double conductance = aircon::capacity::heatingConductance(circuit->flow, x, humidity);
    const double lift = maxQ / conductance;
    if (!(lift > 0.) || !std::isfinite(lift)) return {};
    return HeatingCircuit{ac, circuit->i, circuit->j, lift};
}

// Keep each room balance in its outlet row. At each pass replace all
// overloaded setpoint rows together, then re-evaluate the other rooms.
bool solveHeatingConstraint(Graph& graph, detail::DirectTSolverContext& ctx,
                            std::vector<double>& t, const SimulationConstants& constants,
                            std::ostream& log) {
    const auto& topo = ctx.topology;
    std::vector<HeatingCircuit> units;
    bool needsSolve = false;
    for (Vertex ac : topo.airconVertices) {
        const auto& unit = graph[ac];
        if (!unit.on) continue;
        auto circuit = heatingCircuit(graph, topo, ac, constants.humidityCalc);
        if (!circuit) return false;
        units.push_back(*circuit);
        needsSolve |= circuit->exceedsLimit(t);
    }
    if (units.empty()) return false;
    // Even a single unit can leave the limit when return humidity drops.
    // Rebuild from the requested target instead of the previous limited one.
    const bool restart = (units.size() > 1 || constants.humidityCalc) && std::any_of(units.begin(), units.end(),
        [&](const auto& u) { return graph[u.ac].aircon_control_state == AirconControlState::CapacityLimited; });
    if (!needsSolve && !restart) return false;
    auto trial = ctx.system;
    detail::DirectTSolverContext scratch;
    std::vector<double> candidate = t;
    auto solve = [&]() {
        trial.updatePatternHash();
        std::string method;
        return detail::solveSparseDirect(scratch, trial, candidate,
            effectiveThermalLinearResidualRelativeTolerance(constants), log, method);
    };
    if (restart) {
        for (const auto& u : units) {
            const auto target = graph[u.ac].current_requested_pre_temp;
            if (!std::isfinite(target)) return false;
            trial.b[u.room] = target;
        }
        if (!solve()) return false;
    }
    for (;;) {
        bool added = false;
        for (auto& u : units) {
            const int i = u.room, j = u.outlet;
            if (!std::isfinite(candidate[i]) || !std::isfinite(candidate[j])) return false;
            if (u.limited || !u.exceedsLimit(candidate)) continue;
            trial.colIndices[i] = {std::min(i, j), std::max(i, j)};
            const double sign = i < j ? -1. : 1.;
            trial.A[i] = {sign, -sign};
            trial.b[i] = u.lift;
            u.limited = added = true;
        }
        if (!added) break;
        if (!solve()) return false;
    }
    for (const auto& u : units) {
        const double target = restart ? graph[u.ac].current_requested_pre_temp : t[u.room];
        if (u.limited && (candidate[u.room] > target ||
            std::abs(candidate[u.outlet] - candidate[u.room] - u.lift) > 1e-8)) return false;
        if (!u.limited && std::abs(candidate[u.room] - target) > 1e-8) return false;
    }
    t.swap(candidate);
    for (const auto& u : units) {
        auto& unit = graph[u.ac];
        unit.current_pre_temp = u.limited ? t[u.room] : unit.current_requested_pre_temp;
        unit.aircon_control_state = u.limited ? AirconControlState::CapacityLimited
                                            : AirconControlState::SetpointControlled;
    }
    return true;
}

std::optional<DirectReturnCircuit> coolingRow(const Graph& graph, const detail::TopologyCache& topo,
                                               Vertex ac) {
    const auto& unit = graph[ac];
    if (!aircon::capacity::directRoomUnit(unit) ||
        unit.current_mode != AirconRequestedMode::Cooling ||
        (unit.control_mode != AirconControlMode::TemperaturePriority &&
         (unit.control_mode != AirconControlMode::HumidityPriority ||
          !coupling_options::constraints().specified()))) return {};
    return directReturnCircuit(graph, topo, ac);
}

bool coolingEnabled(const Graph& graph, const detail::TopologyCache& topo,
                    const SimulationConstants& constants) {
    return topo.graphPtr == &graph && aircon::capacity::directCapacityEnabled() &&
           constants.humidityCouplingActive();
}

std::optional<Vertex> soleRunningUnit(const Graph& graph, const detail::TopologyCache& topo) {
    std::optional<Vertex> running;
    for (Vertex v : topo.airconVertices) {
        if (!graph[v].on) continue;
        if (running) return {};
        running = v;
    }
    return running;
}

struct CoolingCoil {
    const VertexProperties& unit;
    double x, flow, g, maxQ;
    bool floorActive;

    auto operator()(double tr, double ts) const {
        return aircon::latent::evaluateCoolingCoil(unit, tr, ts, x,
            thermal_moist_air::massFlowKgPerS(flow));
    }

    bool feasible(double tr, double ts, const aircon::latent::LatentProcessResult& loads) const {
        return ts <= tr && (unit.model != "RAC" || ts >= 5.) &&
            (!floorActive || loads.coilTemp >= unit.min_coil_temperature) &&
            aircon::latent::totalHeatCapacity(loads) <= maxQ;
    }
};

std::optional<CoolingCoil> coolingCoil(const Graph& graph, const DirectReturnCircuit& row) {
    const auto& unit = graph[row.ac];
    const auto rating = aircon::capacity::resolveMaxHeatCapacity(unit, OperationMode::Cooling);
    const double x = graph[row.room].current_x;
    if (!rating || !std::isfinite(*rating) || !(*rating > .01) || !(x >= 0.) || !std::isfinite(x)) return {};
    const double g = thermal_moist_air::massFlowKgPerS(row.flow) * archenv::SPECIFIC_HEAT_AIR;
    // Retain the existing 0.01 W margin for moisture iteration and float output.
    return CoolingCoil{unit, x, row.flow, g, *rating - .01,
        unit.control_mode == AirconControlMode::HumidityPriority || aircon::latent::usesPhysicalCoil(unit)};
}

// Temperatures in the assembled outlet columns refer to the old humidity.
// Keep them in that coordinate system until every room has converged.
struct CoolingTrial {
    DirectReturnCircuit row;
    CoolingCoil coil;
    double target;
    std::vector<double> response;
    double supply = 0.;
    double humidity = 0.;
    double removal = 0.;
    AirconControlState state = AirconControlState::SetpointControlled;

    double duty(double tr, double ts, bool moist) const {
        if (!moist) return coil.g * (tr - ts);
        return thermal_moist_air::massFlowKgPerS(coil.flow) *
            thermal_moist_air::enthalpyRise(ts, coil.unit.current_x, tr, coil.x);
    }

    double discharge(double tr, double q, bool moist) const {
        if (!moist) return tr - q/coil.g;
        return aircon::capacity::bisectFeasibleBoundary(tr, std::max(-80., tr - q/coil.g),
            [&](double t) { return aircon::latent::totalHeatCapacity(coil(tr, t)) <= q; }, 40, 0.);
    }

    bool record(double tr, double ts, double q, bool moist, double requested) {
        const auto loads = coil(tr, ts);
        if (!coil.feasible(tr, ts, loads) || !std::isfinite(loads.supplyX) ||
            (moist && std::abs(aircon::latent::totalHeatCapacity(loads)-q) > 1e-5)) return false;
        supply = ts;
        humidity = loads.supplyX;
        removal = loads.condensationRateKgPerS;
        state = aircon::capacity::runningState(requested, q);
        return true;
    }

    // Eliminate all other temperatures along one setpoint response.
    // The projected load is sensible for dry transport and total for moist.
    template<class Response>
    std::optional<double> project(double tr, double ts, bool moist, bool fleet, Response solve) {
        const double q0 = duty(tr, ts, moist);
        const double minimum = fleet ? aircon::onoff::kLoadDeadbandW : 0.;
        if (!aircon::capacity::hasSensibleDemand(q0, minimum) || !std::isfinite(q0)) return {};
        if (tr == target && (fleet || !moist) && ts >= 5.) {
            const double outlet = moist ? discharge(tr, q0, true) : ts;
            if (record(tr, outlet, q0, moist, q0)) return 0.;
        }
        if (response.empty() && !solve(row.i, response)) return {};
        const double k = q0 - duty(tr+1., ts+response[row.j], moist);
        if (!(k > 0.) || !std::isfinite(k)) return {};
        const double requested = q0 + k*(tr-target);
        auto roomAt = [&](double q) { return tr + (q0-q)/k; };
        auto allowed = [&](double q) {
            const double room = roomAt(q), outlet = discharge(room, q, moist);
            return outlet > -80. && coil.feasible(room, outlet, coil(room, outlet));
        };
        const double q = aircon::capacity::projectDuty(requested, coil.maxQ, allowed);
        if (!(q > minimum)) return {};
        const double room = roomAt(q), outlet = discharge(room, q, moist);
        if (!record(room, outlet, q, moist, requested)) return {};
        return room-tr;
    }
};

bool solveCoolingConstraint(Graph& graph, detail::DirectTSolverContext& ctx,
                            std::vector<double>& t, const SimulationConstants& constants,
                            std::ostream& log) {
    const auto& topo = ctx.topology;
    if (!coolingEnabled(graph, topo, constants)) return false;
    const bool moist = topo.moist.enabled;
    const bool fleet = !soleRunningUnit(graph, topo);
    std::vector<CoolingTrial> trials;
    for (Vertex v : topo.airconVertices) {
        const auto& u = graph[v];
        if (!u.on) continue;
        const bool limited = u.aircon_control_state == AirconControlState::CapacityLimited;
        if (fleet && (u.control_mode != AirconControlMode::TemperaturePriority ||
            !aircon::latent::usesPhysicalCoil(u) ||
            (!limited && (u.aircon_control_state != AirconControlState::SetpointControlled ||
                          u.current_pre_temp != u.current_requested_pre_temp)))) return false;
        const auto row = coolingRow(graph, topo, v);
        if (!row) return false;
        const auto coil = coolingCoil(graph, *row);
        if (!coil) return false;
        const double target = limited && u.control_mode == AirconControlMode::TemperaturePriority
            ? u.current_requested_pre_temp : t[row->i];
        trials.push_back({*row, *coil, target, {}});
    }
    if (trials.empty()) return false;
    // A y = e_i. Preserve the full sparse response even when temperatures
    // came from wall elimination: changing pivot order perturbs coil roots.
    // In that case factor A once, lazily, without modifying the live system.
    std::optional<detail::DirectTSolverContext> scratch;
    const auto tolerance = effectiveThermalLinearResidualRelativeTolerance(constants);
    auto solve = [&](int i, std::vector<double>& slope) {
        const Eigen::VectorXd rhs = Eigen::VectorXd::Unit(t.size(), i);
        std::string method;
        slope.resize(t.size());
        const bool solved = ctx.condensedMode && !scratch
            ? detail::solveSparseDirect(scratch.emplace(), ctx.system, slope, tolerance, log, method, &rhs)
            : detail::solveWithCachedFactorization(scratch ? *scratch : ctx, rhs, slope, tolerance, log, method);
        return solved && std::abs(slope[i] - 1.) <= 1e-8;
    };

    // Evaluate every projection from the same network snapshot. Discard the
    // entire candidate on an infeasible coil, a stop, or a stalled iteration.
    std::vector<double> candidate = t, change(t.size());
    for (int sweep = 0; sweep < 32; ++sweep) {
        std::fill(change.begin(), change.end(), 0.);
        double error = 0.;
        bool active = false;
        for (auto& trial : trials) {
            const auto& row = trial.row;
            const auto delta = trial.project(candidate[row.i], candidate[row.j], moist, fleet, solve);
            if (!delta || !std::isfinite(*delta)) return false;
            active |= !trial.response.empty();
            error = std::max(error, std::abs(*delta));
            if (*delta != 0.)
                for (size_t r = 0; r < t.size(); ++r) change[r] += *delta * trial.response[r];
        }
        if (!active) return false;
        for (size_t r = 0; r < t.size(); ++r) candidate[r] += change[r];
        if (fleet && error > 1e-10) continue;
        // The projected quantity can include latent heat. Only sensible
        // demand permits running. Check all rooms before writing any state.
        if (fleet) {
            for (const auto& trial : trials) {
                const double sensible = trial.coil.g * (candidate[trial.row.i] - trial.supply);
                if (!aircon::capacity::hasSensibleDemand(sensible, aircon::onoff::kLoadDeadbandW))
                    return false;
            }
        }
        for (const auto& trial : trials) {
            // A free dry row keeps the supply humidity owned by the water
            // solver. Only projected rows and enthalpy columns need a new one.
            if (!moist && trial.response.empty()) continue;
            auto& unit = graph[trial.row.ac];
            candidate[trial.row.j] = trial.supply;
            unit.current_pre_temp = candidate[trial.row.i];
            if (fleet || trial.state == AirconControlState::CapacityLimited)
                unit.aircon_control_state = trial.state;
            unit.current_x = trial.humidity;
            unit.aircon_moisture_removal_kg_s = trial.removal;
        }
        t.swap(candidate);
        return true;
    }
    return false;
}

// A running direct-return RAC uses the room row for the setpoint and
// the outlet row for the room's heat balance. Keep that balance intact
// when an unattainable setpoint would require an extreme outlet.
// A separate factorization keeps the ordinary Schur/LU caches untouched.
bool limitRacOutlets(Graph& graph, detail::DirectTSolverContext& ctx,
                     std::vector<double>& t, const SimulationConstants& constants,
                     std::ostream& log) {
    const auto& topo = ctx.topology;
    struct Bound { size_t room, outlet; double value; };
    std::vector<Bound> bounds;
    std::optional<detail::LinearSystem> trial;
    for (;;) {
        const auto previous = bounds.size();
        for (Vertex ac : topo.airconVertices) {
            const auto& unit = graph[ac];
            if (!unit.on || unit.model != "RAC" || unit.in_node != unit.set_node ||
                unit.control_mode != AirconControlMode::TemperaturePriority) continue;
            const Vertex room = topo.airconSetVertex[ac];
            if (room == std::numeric_limits<Vertex>::max()) continue;
            const int i = topo.vertexToParameterIndex[room];
            const int j = topo.vertexToParameterIndex[ac];
            if (i < 0 || j < 0 || topo.fixedRowAirconVertex[i] != ac ||
                !std::isfinite(t[j]) || !std::isfinite(t[i])) continue;
            const auto mode = unit.current_mode;
            const bool heat = mode == AirconRequestedMode::Heating || mode == AirconRequestedMode::Auto;
            const bool cool = mode == AirconRequestedMode::Cooling || mode == AirconRequestedMode::Auto;
            constexpr double upper = 60., lower = 5., eps = 1e-8;
            double limit;
            if (heat && t[j] > upper + eps && t[i] < upper) limit = upper;
            else if (cool && t[j] < lower - eps && t[i] > lower) limit = lower;
            else continue;
            if (std::any_of(bounds.begin(), bounds.end(), [j](const Bound& b) {
                    return b.outlet == static_cast<size_t>(j);
                })) throw std::runtime_error("RAC outlet constraint violated: " + unit.key);
            if (!trial) trial.emplace(ctx.system);
            // Move the room balance back to the room row, fix only the outlet.
            trial->A[i] = trial->A[j];
            trial->colIndices[i] = trial->colIndices[j];
            trial->b[i] = trial->b[j];
            trial->A[j] = {1.};
            trial->colIndices[j] = {j};
            trial->b[j] = limit;
            bounds.push_back({static_cast<size_t>(i), static_cast<size_t>(j), limit});
        }
        if (bounds.size() == previous) break;
        trial->updatePatternHash();
        detail::DirectTSolverContext scratch;
        std::string method;
        if (!detail::solveSparseDirect(scratch, *trial, t,
                effectiveThermalLinearResidualRelativeTolerance(constants), log, method))
            throw std::runtime_error("RAC outlet constrained solve failed");
        // A coupled room can now require its own bound. Each pass adds at
        // least one new constraint, so at most one solve per unit is needed.
    }
    for (const auto& b : bounds) {
        if (!std::isfinite(t[b.outlet]) || std::abs(t[b.outlet] - b.value) > 1e-8 ||
            !std::isfinite(t[b.room])) throw std::runtime_error("Invalid RAC outlet solution");
    }
    for (const auto& b : bounds) {
        auto& unit = graph[topo.parameterIndexToVertex[b.outlet]];
        unit.current_pre_temp = t[b.room];
        unit.aircon_control_state = AirconControlState::CapacityLimited;
    }
    return !bounds.empty();
}

std::uint64_t hashRhsValues(const std::vector<double>& rhs) {
    std::uint64_t h = 0;
    for (double v : rhs) h = thermal_linear_utils::hashDoubleBits(h, v);
    return h;
}

std::string stripRhsCachedSuffixes(const std::string& method) {
    static const std::string kSuffix = "(rhs-cached)";
    std::string base = method;
    while (base.size() >= kSuffix.size() &&
           base.compare(base.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
        base.resize(base.size() - kSuffix.size());
    }
    return base;
}

std::string makeRhsCachedLabel(const std::string& method) {
    return stripRhsCachedSuffixes(method) + "(rhs-cached)";
}

} // namespace

bool usesCoolingConstraint(ThermalNetwork& network, const std::string& key,
                           const SimulationConstants& constants) {
    const auto& graph = network.getGraph();
    const auto& topo = network.directTContext().topology;
    if (topo.topologyRevision != network.getTopologyRevision() || !coolingEnabled(graph, topo, constants))
        return false;
    const auto ac = soleRunningUnit(graph, topo);
    return ac && graph[*ac].key == key && coolingRow(graph, topo, *ac).has_value();
}

DirectTCacheStats getDirectTCacheStats() {
    return getDirectTCacheStats(detail::defaultDirectTContext());
}

DirectTCacheStats getDirectTCacheStats(detail::DirectTSolverContext& ctx) {
    const auto& stats = ctx.stats;
    DirectTCacheStats s;
    s.calls = stats.calls;
    s.coeffSigChanged = stats.coeffSigChanged;
    s.rhsPrecomputeRebuild = stats.rhsPrecomputeRebuild;
    s.rhsOnlyBuild = stats.rhsOnlyBuild;
    s.fullBuild = stats.fullBuild;
    s.solveCached = stats.solveCached;
    s.solveFull = stats.solveFull;
    s.luFactorize = stats.luFactorize;
    return s;
}

void resetDirectTSolverContext() {
    detail::defaultDirectTContext().reset();
}

void captureUnconstrainedTemperatureReference(ThermalNetwork& network) {
    auto& ctx = network.directTContext();
    const auto& graph = network.getGraph();
    ctx.temperatureReferenceGraph = &graph;
    ctx.unconstrainedTemperatureReference.resize(graph.vertexCount());
    for (auto v : graph.vertices())
        ctx.unconstrainedTemperatureReference[v] = graph[v].current_t;
}

void resetDirectTCacheStats() {
    // テストの再現性のため、統計とキャッシュをまとめて無効化
    resetDirectTSolverContext();
}

void detail::ensureThermalTopology(const ThermalNetwork& network, detail::DirectTSolverContext& ctx) {
    auto& graph = network.getGraph();
    const size_t curV = graph.vertexCount();
    const size_t curE = graph.edgeCount();

    const bool needRebuildTopo =
        (!ctx.topology.initialized) ||
        (ctx.topology.graphPtr != &graph) ||
        (ctx.topology.numVertices != curV) ||
        (ctx.topology.numEdges != curE) ||
        (ctx.topology.topologyRevision != network.getTopologyRevision());

    if (needRebuildTopo) {
        ++ctx.stats.topoRebuild;
        detail::rebuildTopologyCache(network, graph, curV, curE, ctx.topology);
        std::size_t layers = 0;
        for (const auto v : ctx.topology.parameterIndexToVertex) {
            if (graph[v].getTypeCode() == VertexProperties::TypeCode::Layer) ++layers;
        }
        ctx.topology.preferCondensation = preferThermalCondensation(
            ctx.topology.nodeNames.size(), layers);
    }

    const size_t n = ctx.topology.nodeNames.size();
    if (n == 0) return;

    if (needRebuildTopo || ctx.systemGraphPtr != &graph || ctx.systemN != n || ctx.system.colIndices.size() != n) {
        ctx.system.initWithPattern(ctx.topology.rowColsPattern);
        ctx.systemN = n;
        ctx.systemGraphPtr = &graph;
    }
}

bool validateCurrentState(ThermalNetwork& network,
                          const SimulationConstants& constants,
                          double temperatureDefectTolK,
                          std::ostream& logFile,
                          double* maxDefectKOut) {
    auto& ctx = network.directTContext();
    auto& graph = network.getGraph();
    const auto& topo = ctx.topology;
    const size_t n = topo.parameterIndexToVertex.size();
    if (maxDefectKOut) *maxDefectKOut = 0.0;
    if (n == 0) return network.getLastThermalConverged();
    if (!topo.initialized || topo.graphPtr != &graph) return false;
    ctx.postprocessReuse.valid = false;
    // 連成の温度許容と同じ尺度で判定する。熱計算の後に湿度・潜熱が更新されても、
    // その影響が連成で許した温度変化以内なら受理する（W の絶対値では判定しない）。
    detail::AcceptanceDefect acceptance;
    acceptance.toleranceK = temperatureDefectTolK;
    // 枝の有効・無効は直前の熱計算から変わらないので、そのときの署名で控えの有無を決める。
    if (ctx.system.constantRows.matches(n, ctx.lastCoeffSigBreakdown.enableSig, topo.moist.enabled))
        acceptance.constantRows = &ctx.system.constantRows;
    detail::postprocessAndReport(network, graph, topo, graph.vertexCount(), n,
        constants, "accepted-state", logFile, std::chrono::high_resolution_clock::now(), ctx.stats,
        &acceptance, true, acceptance.constantRows);
    if (maxDefectKOut) *maxDefectKOut = acceptance.defectK;
    if (!network.getLastThermalConverged()) return false;
    for (size_t i = 0; i < topo.fixedRowAirconVertex.size(); ++i) {
        const Vertex ac = topo.fixedRowAirconVertex[i];
        if (ac == std::numeric_limits<Vertex>::max()) continue;
        const double error = std::abs(graph[topo.parameterIndexToVertex[i]].current_t -
                                      graph[ac].current_pre_temp);
        if (!std::isfinite(error) || error > effectiveAirconTemperatureToleranceK(constants)) return false;
    }
    return true;
}

namespace {
// Record all reasons even when an earlier condition already prevents reuse.
bool reusableFactorization(detail::DirectTSolverContext& ctx, size_t n, std::uint64_t coeffSig) {
    const bool analyzed = ctx.sparseLu.analyzed;
    const bool factorized = ctx.sparseLu.factorized || (ctx.chol.analyzed && ctx.chol.ready());
    const bool sameSize = ctx.sparseLu.n == static_cast<int>(n);
    const bool sameCoefficients = ctx.sparseLu.coeffSig == coeffSig;
    ctx.stats.reuseMissNotAnalyzed += !analyzed;
    ctx.stats.reuseMissNoFactorized += !factorized;
    ctx.stats.reuseMissSizeMismatch += !sameSize;
    ctx.stats.reuseMissCoeffSigMismatch += !sameCoefficients;
    return !ctx.condensedMode && analyzed && factorized && sameSize && sameCoefficients;
}

} // namespace

namespace detail {
void prepareMoistStorage(ThermalNetwork& network, const SimulationConstants& constants,
                         detail::DirectTSolverContext& ctx, const Graph& graph, size_t curV) {
    ctx.topology.moist.enabled = constants.moistEnthalpyEnabled;
    ctx.topology.moist.dt = static_cast<double>(constants.timestep);
    ctx.topology.moist.humidityXnByVertex = network.moistEnthalpyHumidityXn();
    // Keep dry capacitance disabled. Discretize only the vapour inventory
    // m * x * (Lv + cpv*T), using the same time level as the humidity solve.
    auto& vapour = ctx.topology.vapourOnly;
    const auto* xn = ctx.topology.moist.humidityXnByVertex;
    if (constants.moistEnthalpyEnabled && xn && ctx.temperatureReferenceGraph == &graph &&
        !ctx.topology.vapourOnlyVertices.empty() && constants.timestep > 0) {
        vapour.resize(curV);
        for (Vertex v : ctx.topology.vapourOnlyVertices) {
            const double mass = graph[v].effectiveMoistureCapacity();
            const double rate = mass / constants.timestep;
            const double x0 = xn->at(v), x = graph[v].current_x;
            const double t0 = ctx.unconstrainedTemperatureReference.at(v);
            vapour[v].slope = rate * x * archenv::SPECIFIC_HEAT_WATER_VAPOR;
            vapour[v].previousW = rate * ((x0 - x) * archenv::LATENT_HEAT_VAPORIZATION +
                x0 * archenv::SPECIFIC_HEAT_WATER_VAPOR * t0);
        }
    } else {
        vapour.clear();
    }
    auto& storage = ctx.topology.moist.dedicatedStorage;
    storage.clear();
    if (constants.moistEnthalpyEnabled && !ctx.topology.dedicatedAirEdges.empty()) {
        // A dedicated air-storage edge already carries the full vapour term.
        // Do not add it again to the parallel lumped dry heat capacity.
        if (aircon::capacity::directCapacityEnabled()) {
            storage.assign(graph.vertexCount(), false);
            for (const auto& [air, edge] : ctx.topology.dedicatedAirEdges)
                if (graph[edge].current_enabled) storage[air] = true;
        }
    }
}

void prepareReduction(DirectTSolverContext& ctx, const SimulationConstants& constants,
                      std::uint64_t enableSig) {
    const bool condensed = constants.useCondensedThermal ||
        (constants.autoCondensedThermal && ctx.topology.preferCondensation);
    if (ctx.condensedMode != condensed) {
        ctx.invalidateFor(ThermalChange::Values);
        ctx.condensedMode = condensed;
    }
    if (!ctx.system.constantRows.matches(ctx.systemN, enableSig, ctx.topology.moist.enabled))
        ctx.schur.reset();
}

void prepareWallFactor(const Graph& graph, DirectTSolverContext& ctx) {
    if (!ctx.schur) {
        ctx.schur = std::make_shared<detail::ThermalSchur>();
        ctx.schur->prepare(ctx.system, [&](int i) {
            const Vertex v = ctx.topology.parameterIndexToVertex[i];
            return ctx.system.constantRows.isConstant[i] &&
                   graph[v].getTypeCode() == VertexProperties::TypeCode::Layer;
        });
    }
}

struct ResponseSystem {
    const std::vector<std::vector<double>>& A;
    const std::vector<std::vector<int>>& colIndices;
    const Eigen::VectorXd& b;
};

bool solveTemperatureResponse(const Graph& graph, DirectTSolverContext& ctx,
                              const SimulationConstants& constants, Eigen::MatrixXd& rhs) {
    const auto n = ctx.systemN;
    if (n != static_cast<size_t>(rhs.rows()) || ctx.systemGraphPtr != &graph) return false;
    const auto sig = computeCoeffSignatureBreakdown(graph, ctx.topology);
    prepareReduction(ctx, constants, sig.enableSig);
    // A coupled Newton commit invalidates the sequential solution. Rebuild
    // dynamic rows from the committed state, retaining only valid wall rows.
    const auto& saved = ctx.solutionReuse;
    if (!saved.valid || saved.graphPtr != &graph || saved.n != n || saved.coeffSig != sig.combined()) {
        ctx.invalidateFor(ThermalChange::AirconValues);
        buildLinearSystemAbsoluteFast(graph, ctx.topology, sig.enableSig, ctx.system);
    }
    if (ctx.condensedMode) prepareWallFactor(graph, ctx);
    const double tolerance = effectiveThermalLinearResidualRelativeTolerance(constants);
    std::vector<double> x(n);
    std::ostringstream log;
    std::string method;
    bool reuse = saved.valid && !ctx.condensedMode && ctx.sparseLu.coeffSig == sig.combined();
    // Reject forcing on a free row before replacing any input column.
    for (std::size_t i = 0; i < n; ++i)
        if (ctx.system.unconstrainedRows[i] && !(rhs.row(i).array() == 0.).all()) return false;
    ThermalSchur::ReducedFactor factor;
    for (Eigen::Index j = 0; j < rhs.cols(); ++j) {
        const Eigen::VectorXd b = rhs.col(j);
        const ResponseSystem system{ctx.system.A, ctx.system.colIndices, b};
        if (!ctx.condensedMode || !ctx.schur->solveColumn(system, x, tolerance, factor)) {
            const bool ok = reuse ? solveWithCachedFactorization(ctx, b, x, tolerance, log, method)
                                  : solveSparseDirect(ctx, ctx.system, x, tolerance, log, method, &b);
            if (!ok) return false;
            ctx.sparseLu.coeffSig = sig.combined();
            reuse = true;
        }
        rhs.col(j) = Eigen::Map<const Eigen::VectorXd>(x.data(), n);
    }
    return true;
}

} // namespace detail

namespace {
// Both the normal solve and the neutral-temperature trial hold isolated rows.
// The caller decides how to report an unconnected source.
std::optional<double> fillUnconstrainedRows(detail::LinearSystem& system, const Graph& graph,
                                            const detail::DirectTSolverContext& ctx) {
    for (size_t i = 0; i < system.unconstrainedRows.size(); ++i) {
        if (!system.unconstrainedRows[i]) continue;
        const auto v = ctx.topology.parameterIndexToVertex[i];
        const auto reference = ctx.unconstrainedTemperature(graph, v, system.b[i], 1e-12);
        if (!reference) return std::abs(system.b[i]);
        system.b[i] = *reference;
    }
    return {};
}

struct ThermalCacheKey {
    const Graph* graph;
    size_t n;
    std::uint64_t coeffSig;
    std::uint64_t rhsHash;

    template<class Cache>
    bool matches(const Cache& cache) const {
        return cache.valid && cache.graphPtr == graph && cache.n == n &&
               cache.coeffSig == coeffSig && cache.rhsHash == rhsHash;
    }

    template<class Cache>
    void store(Cache& cache, bool valid) const {
        cache.valid = valid;
        cache.graphPtr = graph;
        cache.n = n;
        cache.coeffSig = coeffSig;
        cache.rhsHash = rhsHash;
    }
};
} // namespace

void solveTemperaturesLinearDirect(ThermalNetwork& network,
                                   const SimulationConstants& constants,
                                   std::ostream& logFile) {
    solveTemperaturesLinearDirect(network, constants, logFile, detail::defaultDirectTContext());
}

void solveTemperaturesLinearDirect(ThermalNetwork& network,
                                   const SimulationConstants& constants,
                                   std::ostream& logFile,
                                   detail::DirectTSolverContext& ctx) {
    ++ctx.stats.calls;
    auto startTime = std::chrono::high_resolution_clock::now();
    auto& graph = network.getGraph();
    const size_t curV = graph.vertexCount();
    detail::ensureThermalTopology(network, ctx);
    const size_t n = ctx.topology.nodeNames.size();
    if (n == 0) {
        network.setLastThermalConvergence(true, 0.0, 0.0, "DirectT(no-active-node)");
        return;
    }

    // 湿りエンタルピー組立コンテキスト（係数署名より前に同期）
    detail::prepareMoistStorage(network, constants, ctx, graph, curV);

    const detail::CoeffSignatureBreakdown coeffSigBreakdown =
        detail::computeCoeffSignatureBreakdown(graph, ctx.topology);
    const std::uint64_t coeffSig = coeffSigBreakdown.combined();
    if (ctx.stats.calls > 1 && ctx.lastCoeffSig != 0 && coeffSig != ctx.lastCoeffSig) {
        ++ctx.stats.coeffSigChanged;
        if (ctx.lastCoeffSigBreakdown.flowSig != coeffSigBreakdown.flowSig) {
            ++ctx.stats.coeffSigFlowChanged;
        }
        if (ctx.lastCoeffSigBreakdown.airconOnSig != coeffSigBreakdown.airconOnSig) {
            ++ctx.stats.coeffSigAirconOnChanged;
        }
        if (ctx.lastCoeffSigBreakdown.setNodeActiveSig != coeffSigBreakdown.setNodeActiveSig) {
            ++ctx.stats.coeffSigSetNodeChanged;
        }
    }
    ctx.lastCoeffSig = coeffSig;
    ctx.lastCoeffSigBreakdown = coeffSigBreakdown;

    detail::prepareReduction(ctx, constants, coeffSigBreakdown.enableSig);
    const bool canReuseFactorization = reusableFactorization(ctx, n, coeffSig);

    // 右辺前計算は行列再利用時だけ使う。湿りエンタルピー連成では係数が毎反復変わり、
    // 先に組むと fullBuild と二重になる。固定温度行だけは検算用に常に同期する。
    if (canReuseFactorization) {
        if (ctx.topology.rhsCoeffSig != coeffSig ||
            ctx.topology.fixedRowAirconVertex.size() != n ||
            ctx.topology.rhs.begin.size() != n + 1) {
            ++ctx.stats.rhsPrecomputeRebuild;
            detail::rebuildRhsPrecomputeForCoeffSig(graph, ctx.topology, coeffSig);
        }
        ++ctx.stats.rhsOnlyBuild;
        detail::buildRhsOnlyAbsoluteFast(graph, ctx.topology, ctx.system.b);
    } else {
        detail::fillFixedRowAirconVertex(graph, ctx.topology);
        ctx.topology.rhsCoeffSig = 0;
        ++ctx.stats.fullBuild;
        detail::buildLinearSystemAbsoluteFast(graph, ctx.topology, coeffSigBreakdown.enableSig, ctx.system);
    }

    if (const auto source = fillUnconstrainedRows(ctx.system, graph, ctx)) {
        network.setLastThermalConvergence(false, *source, *source, "DirectT(unconnected-source)");
        return;
    }
    const ThermalCacheKey key{&graph, n, coeffSig, hashRhsValues(ctx.system.b)};

    ctx.temperaturesBuffer.assign(n, 0.0);
    std::vector<double>& temperatures = ctx.temperaturesBuffer;
    bool solved = false;
    std::string method = "LLT";
    const bool canReusePreviousSolution =
        canReuseFactorization && key.matches(ctx.solutionReuse) && ctx.solutionReuse.temperatures.size() == n;
    if (ctx.condensedMode) {
        detail::prepareWallFactor(graph, ctx);
        solved = ctx.schur->solve(ctx.system, temperatures,
                                  effectiveThermalLinearResidualRelativeTolerance(constants));
        if (solved) {
            ++ctx.stats.solveFull;
            method = "Schur";
        }
    }
    if (canReuseFactorization) {
        ++ctx.stats.solveCached;
        if (canReusePreviousSolution) {
            ++ctx.stats.rhsSolutionReuse;
            temperatures = ctx.solutionReuse.temperatures;
            method = makeRhsCachedLabel(ctx.solutionReuse.method);
            solved = true;
        } else {
            if (ctx.rhsBuffer.size() != static_cast<int>(n)) ctx.rhsBuffer.resize(static_cast<int>(n));
            for (size_t i = 0; i < n; ++i) ctx.rhsBuffer[static_cast<int>(i)] = ctx.system.b[i];
            solved = detail::solveWithCachedFactorization(
                ctx,
                ctx.rhsBuffer,
                temperatures,
                effectiveThermalLinearResidualRelativeTolerance(constants),
                logFile,
                method);
        }
    } else if (!solved) {
        ++ctx.stats.solveFull;
        solved = detail::solveSparseDirect(
            ctx,
            ctx.system,
            temperatures,
            effectiveThermalLinearResidualRelativeTolerance(constants),
            logFile,
            method);
        if (solved) {
            ctx.sparseLu.coeffSig = coeffSig;
        }
    }

    if (!solved) {
        throw std::runtime_error("thermal solve failed (direct absolute T solver)");
    }

    if (ctx.condensedMode && method != "Schur") method = "Schur-fallback/" + method;

    const bool heatLimited = solveHeatingConstraint(graph, ctx, temperatures, constants, logFile);
    const bool coolLimited = !heatLimited && solveCoolingConstraint(graph, ctx, temperatures, constants, logFile);
    const bool outletLimited = heatLimited || coolLimited || limitRacOutlets(graph, ctx, temperatures, constants, logFile);
    if (coolLimited) method += "/cooling-coil";
    else if (outletLimited) method += heatLimited ? "/heating-capacity" : "/RAC-outlet";

    // A global RHS scale mixes heat-balance rows [W] with temperature
    // constraints [K]. Validate the latter independently before accepting or
    // caching a solution, including reused solutions.
    const double setpointToleranceK = effectiveAirconTemperatureToleranceK(constants);
    for (size_t i = 0; i < n; ++i) {
        const Vertex ac = ctx.topology.fixedRowAirconVertex[i];
        if (ac == std::numeric_limits<Vertex>::max()) continue;
        const double target = graph[ac].current_pre_temp;
        const double errorK = std::abs(temperatures[i] - target);
        if (!std::isfinite(errorK) || errorK > setpointToleranceK) {
            ctx.solutionReuse.valid = false;
            ctx.postprocessReuse.valid = false;
            std::ostringstream oss;
            oss << "thermal setpoint constraint violated: node=" << ctx.topology.nodeNames[i]
                << " T_C=" << temperatures[i] << " target_C=" << target
                << " error_K=" << errorK << " tolerance_K=" << setpointToleranceK;
            throw std::runtime_error(oss.str());
        }
    }

    key.store(ctx.solutionReuse, !outletLimited);
    ctx.solutionReuse.temperatures = temperatures;
    ctx.solutionReuse.method = stripRhsCachedSuffixes(method);

    for (size_t i = 0; i < n; ++i) graph[ctx.topology.parameterIndexToVertex[i]].current_t = temperatures[i];
    const bool canReusePostprocess =
        !outletLimited && canReusePreviousSolution && key.matches(ctx.postprocessReuse);

    if (canReusePostprocess) {
        ++ctx.stats.postprocessReuse;
        network.setLastThermalConvergence(
            ctx.postprocessReuse.converged,
            ctx.postprocessReuse.rmse,
            ctx.postprocessReuse.maxBalance,
            makeRhsCachedLabel(ctx.postprocessReuse.method));
        auto durUs = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - startTime);
        const double durMs = static_cast<double>(durUs.count()) / 1000.0;
        std::ostringstream oss;
        oss << "--------熱計算(線形): "
            << (ctx.postprocessReuse.converged ? "収束" : "未収束")
            << " (method=" << makeRhsCachedLabel(ctx.postprocessReuse.method)
            << ", RMSE=" << std::scientific << std::setprecision(6) << ctx.postprocessReuse.rmse
            << ", maxBalance=" << ctx.postprocessReuse.maxBalance
            << ", time=" << std::fixed << std::setprecision(3) << durMs << "ms"
            << ", post=cached)";
        writeLog(logFile, oss.str());
    } else {
        detail::postprocessAndReport(network, graph, ctx.topology, curV, n, constants, method, logFile, startTime, ctx.stats,
            nullptr, /*storeBreakdown=*/!network.deferHeatBreakdown(),
            ctx.system.constantRows.matches(n, coeffSigBreakdown.enableSig, ctx.topology.moist.enabled)
                ? &ctx.system.constantRows : nullptr);
    }

    key.store(ctx.postprocessReuse, !outletLimited);
    ctx.postprocessReuse.converged = network.getLastThermalConverged();
    ctx.postprocessReuse.rmse = network.getLastThermalRmseBalance();
    ctx.postprocessReuse.maxBalance = network.getLastThermalMaxBalance();
    ctx.postprocessReuse.method = stripRhsCachedSuffixes(network.getLastThermalMethod());
}

std::optional<double> racNeutralTemperature(ThermalNetwork& network, const std::string& key,
                                            const SimulationConstants& constants, std::ostream& log) {
    const auto& ctx = network.directTContext();
    const auto& topo = ctx.topology;
    const auto& keys = network.getKeyToVertex();
    const auto it = keys.find(key);
    if (it == keys.end() || topo.graphPtr != &network.getGraph() ||
        topo.topologyRevision != network.getTopologyRevision()) return {};
    const auto ac = it->second;
    const auto room = topo.airconSetVertex[ac];
    if (room == std::numeric_limits<Vertex>::max()) return {};
    const int i = topo.vertexToParameterIndex[room], j = topo.vertexToParameterIndex[ac];
    if (i < 0 || j < 0 || i == j || topo.fixedRowAirconVertex[i] != ac) return {};
    // Rebuild a private system at the current flows after HVAC Newton.
    // Never reuse a previous sequential matrix or change its factorization.
    detail::LinearSystem trial;
    if (network.getLastThermalMethod() == "HVAC-Newton") {
        const auto& graph = network.getGraph();
        const auto signature = detail::computeCoeffSignatureBreakdown(graph, topo);
        trial.initWithPattern(topo.rowColsPattern);
        detail::buildLinearSystemAbsoluteFast(graph, topo, signature.enableSig, trial);
        if (fillUnconstrainedRows(trial, graph, ctx)) return {};
    } else {
        trial = ctx.system;
    }
    // Solve T_supply = T_room to bracket the zero-load endpoint.
    trial.colIndices[i] = {std::min(i,j), std::max(i,j)};
    trial.A[i] = {1., -1.};
    trial.b[i] = 0.;
    trial.updatePatternHash();
    detail::DirectTSolverContext scratch;
    std::string method;
    std::vector<double> t(trial.b.size());
    if (!detail::solveSparseDirect(scratch, trial, t,
            effectiveThermalLinearResidualRelativeTolerance(constants), log, method) ||
        !std::isfinite(t[i])) return {};
    return t[i];
}

std::optional<double> heatingLiftResponse(ThermalNetwork& network, const std::string& key,
                                          const SimulationConstants& constants) {
    auto& ctx = network.directTContext();
    const auto& topo = ctx.topology;
    const auto& graph = network.getGraph();
    const auto& keys = network.getKeyToVertex();
    const auto it = keys.find(key);
    if (it == keys.end() || !ctx.condensedMode || !ctx.schur ||
        topo.graphPtr != &graph || topo.topologyRevision != network.getTopologyRevision() ||
        ctx.solutionReuse.method != "Schur" || !ctx.solutionReuse.valid) return {};
    const auto ac = it->second;
    const auto& unit = graph[ac];
    const auto room = keys.find(unit.set_node);
    if (!unit.on || unit.in_node != unit.set_node || room == keys.end() ||
        ac >= topo.vertexToParameterIndex.size() || room->second >= topo.vertexToParameterIndex.size())
        return {};
    const int i = topo.vertexToParameterIndex[room->second];
    const int j = topo.vertexToParameterIndex[ac];
    const auto n = ctx.system.b.size();
    if (i < 0 || j < 0 || static_cast<size_t>(j) >= n || static_cast<size_t>(i) >= n ||
        static_cast<size_t>(i) >= topo.fixedRowAirconVertex.size() ||
        topo.fixedRowAirconVertex[i] != ac || ctx.system.b[i] != unit.current_pre_temp) return {};
    // A y = e_room. Only the fixed-temperature RHS changes. Do not overwrite
    // the live system, the accepted temperatures or the reuse signature.
    Eigen::VectorXd b = Eigen::VectorXd::Zero(n);
    b[i] = 1.;
    const detail::ResponseSystem response{ctx.system.A, ctx.system.colIndices, b};
    std::vector<double> y;
    if (!ctx.schur->solve(response, y, effectiveThermalLinearResidualRelativeTolerance(constants)))
        return {};
    const double lift = y[j] - y[i];
    if (!std::isfinite(lift) || lift <= 1e-8 || std::abs(y[i] - 1.) > 1e-8) return {};
    return lift;
}

} // namespace ThermalSolverLinearDirect
