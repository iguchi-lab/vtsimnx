#pragma once

#include "aircon/aircon_saturation.h"
#include "core/humidity/humidity_coupling.h"
#include "network/thermal_network.h"
#include "simulation_error.h"
#include "simulation_metrics.h"
#include <algorithm>
#include <cmath>
#include <Eigen/LU>
#include <set>
#include <utility>

namespace core::humidity {

// One timestep attempt. A drain removes vapour from an air node and deposits
// latent heat at its condensation site. Liquid is drained immediately.
class RoomCondensation {
    struct Drain {
        Vertex air, site;
        double transfer = 0; // surface mass transfer [kg dry air/s]; zero = bulk-air saturation
        std::string branch;
        double rate = 0, previousRate = 0, previousError = 0, heat = 0, vapour = 0;
        bool surface() const { return transfer > 0; }
        double resistance() const { return surface() ? 1. / transfer : 0.; }
        bool bindingBulk() const { return !surface() && rate > 0.; }
    };
    HumiditySolverContext& linear;
    bool enthalpy;
    std::vector<Drain> drains;
    // Modified Newton within one timestep attempt. Retain only the thermal
    // part for a stable set of drains, never trial states or residuals.
    std::vector<Drain*> thermalDrains;
    Eigen::MatrixXd temperatureSlope;
    // Retain the original acceptance check before extending a slow solve (#342).
    static constexpr unsigned firstBudget = 32;
    static constexpr unsigned maxCorrections = 2 * firstBudget;
    unsigned corrections = 0;
    ThermalNetwork& thermal;

    static bool room(const VertexProperties& n) {
        return n.calc_x && n.type == "normal" && n.v > 0;
    }

    static double boundary(const Graph& graph, const Drain& d) {
        return d.surface() ? archenv::absolute_humidity(graph[d.site].current_t, 100.)
                           : aircon::latent::saturationHumidityUpperBound(graph[d.air].current_t);
    }

    static double boundarySlope(const Graph& graph, const Drain& d) {
        const double t = graph[d.site].current_t;
        return d.surface() ? archenv::absolute_humidity_slope(t, 100.)
                           : aircon::latent::saturationHumidityUpperBoundSlope(t);
    }

    static bool frozen(const Graph& graph, const Drain& d) {
        return d.surface() && graph[d.site].current_t <= 0;
    }

    static double error(const Graph& graph, const Drain& d) {
        return graph[d.air].current_x - boundary(graph, d) -
               (d.surface() ? d.rate / d.transfer : 0);
    }

    bool balanced(const Graph& graph, const Drain& d, double e) const {
        if (frozen(graph, d)) return d.rate == 0;
        const auto& n = graph[d.air];
        // The original room saturation guard also protects float32 output.
        const double tol = 2 * std::numeric_limits<float>::epsilon() * n.current_x;
        if (d.surface()) {
            const double target = d.transfer * std::max(0., n.current_x - boundary(graph, d));
            // A converged air/flow network can still move the dew point by
            // a few micrograms per kg. At each budget boundary, allow that
            // noise on a wet film, capped at 0.36 mg/h (0.000251 W).
            const bool checkpoint = corrections == firstBudget || corrections == maxCorrections;
            const double limit = checkpoint && d.rate > 0. && target > 0.
                ? std::clamp(d.transfer * 1e-8, 1e-12, 1e-10) : 1e-12;
            return std::abs(d.rate - target) <= limit;
        }
        return aircon::latent::unsaturatedBeforeAndAfterSerialization(n.current_t, n.current_x) &&
               (d.rate == 0 || std::abs(e) <= tol);
    }

public:
    explicit RoomCondensation(HumidityNetwork& humidity, ThermalNetwork& network, bool moist = false)
        : linear(humidity.humiditySolverContext()), enthalpy(moist), thermal(network) {
        const auto nodes = std::as_const(thermal).nodeStateView();
        const auto& graph = nodes.graph;
        const auto& candidates = humidity.condensationCandidates(nodes);
        linear.roomCondensation.clear();
        for (Vertex v : candidates.rooms) {
            if (room(graph[v]) && graph[v].calc_t) drains.push_back({v, v, 0., {}});
        }
        // Convection branches identify a physical air/surface pair. Radiation,
        // conduction, air/air links and explicit vapour-transfer links do not.
        std::set<std::pair<Vertex, Vertex>> explicitTransfer;
        for (auto edge : candidates.airSurfaceEdges) {
            const auto& b = graph[edge];
            if (b.current_enabled && b.moisture_conductance > 0)
                explicitTransfer.insert(std::minmax(graph.source(edge), graph.target(edge)));
        }
        for (auto edge : candidates.airSurfaceEdges) {
            const auto& b = graph[edge];
            if (b.type != "conductance" || b.subtype != "convection" ||
                !b.current_enabled || !(b.conductance > 0) || b.moisture_conductance > 0) continue;
            Vertex a = graph.source(edge), s = graph.target(edge);
            if (graph[a].type == "layer") std::swap(a, s);
            if (room(graph[a]) && graph[s].type == "layer" && !graph[s].calc_x &&
                !explicitTransfer.count(std::minmax(a, s)))
                drains.push_back({a, s, b.conductance / archenv::SPECIFIC_HEAT_AIR, b.unique_id});
        }
        linear.roomCondensationActive = true;
    }
    ~RoomCondensation() {
        linear.roomCondensationActive = false;
        linear.roomCondensation.clear();
    }

private:
    std::vector<Drain*> collectActiveDrains(const Graph& graph, bool& moistureChanged) {
        // All drains sharing a moisture network use the same isothermal
        // response; surface rows add film resistance and latent heating.
        std::vector<Drain*> active;
        for (auto& d : drains) {
            if (linear.rowIndex(d.air)<0) continue;
            const double e = error(graph, d);
            const bool needsCorrection = !balanced(graph, d, e);
            if (d.rate > 0 || needsCorrection) active.push_back(&d);
            moistureChanged |= needsCorrection;
        }
        return active;
    }

    // A fixed surface contributes film resistance only. With no usable
    // thermal response, retain the local slope for the outer iteration.
    double drainResponse(const Graph& graph, const Drain& d, bool networkResponse) const {
        const double resistance = d.resistance();
        const double conductance = networkResponse ? 0. : thermal.localConductance(d.site);
        if (!(conductance > 0.)) return resistance;
        return resistance + boundarySlope(graph, d) *
            archenv::vapor_latent_heat(graph[d.site].current_t) / conductance;
    }

    bool buildTemperatureResponse(const Graph& graph, const SimulationConstants& c,
                                const std::vector<Drain*>& active, const Eigen::MatrixXd& water,
                                const std::vector<Eigen::Index>& column);

    bool addTemperatureResponse(const Graph& graph, const SimulationConstants& c,
                                const std::vector<Drain*>& active, const Eigen::MatrixXd& water,
                                const std::vector<Eigen::Index>& column, Eigen::MatrixXd& jac) {
        // Films have a positive transfer resistance. The first projected
        // update tests whether a bulk constraint (zero resistance) binds.
        if (thermalDrains != active) {
            thermalDrains.clear();
            if (std::none_of(active.begin(), active.end(), [](auto d) { return d->bindingBulk(); }))
                return false;
            if (!buildTemperatureResponse(graph, c, active, water, column)) return false;
            thermalDrains = active;
        }
        jac += temperatureSlope;
        return true;
    }

    // Bulk condensation responds to the same air temperature that
    // drives every film. Damp the first step until a joint secant is available.
    static double initialRelaxation(const std::vector<Drain*>& active) {
        return std::all_of(active.begin(), active.end(),
                           [](const Drain* site) { return site->surface(); }) ? 1. : 0.5;
    }

    // Estimate one step length for the entire coupled direction. Along the
    // last rate increment, compare the predicted and measured residual drop.
    static double responseRelaxation(const std::vector<Drain*>& active, const Eigen::MatrixXd& jac,
                                     const Eigen::VectorXd& errors, const std::vector<bool>& fixed) {
        Eigen::VectorXd dr(errors.size()), drop(errors.size());
        for (Eigen::Index j = 0; j < errors.size(); ++j) {
            const auto& d = *active[j];
            if (fixed[j] || d.rate <= 0.) return initialRelaxation(active);
            dr[j] = d.rate - d.previousRate;
            drop[j] = d.previousError - errors[j];
        }
        if (!(drop.squaredNorm() > 0.)) return 0.5;
        const double scale = (jac * dr).dot(drop) / drop.squaredNorm();
        return scale > 0. ? std::clamp(scale, 0.1, 1.) : 0.5;
    }

    Eigen::MatrixXd drainJacobian(const Graph& graph, const SimulationConstants& c,
                                  const std::vector<Drain*>& active) {
        const auto size = static_cast<Eigen::Index>(active.size());
        // All films on the same air node have one water forcing column.
        // Compute the independent columns using the same factored multi-RHS
        // response and residual check as the reduced PTX Jacobian.
        std::vector<Vertex> rooms;
        std::vector<Eigen::Index> column;
        column.reserve(active.size());
        for (const auto* d : active) {
            const auto room=std::find(rooms.begin(),rooms.end(),d->air);
            column.push_back(room-rooms.begin());
            if (room==rooms.end()) rooms.push_back(d->air);
        }
        Eigen::MatrixXd rhs=Eigen::MatrixXd::Zero(linear.rhs.size(),rooms.size());
        for (std::size_t j=0;j<rooms.size();++j) {
            const Vertex v=rooms[j];
            if (!linear.fixedHumidityVertices.count(v))
                rhs(linear.rowAt(v),j)=waterRowScale(graph[v].effectiveMoistureCapacity(),c.timestep);
        }
        Eigen::MatrixXd response;
        if (!linear.solveSensitivity(rhs,response,linearTolerance(c.humiditySolverTolerance)))
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged,
                                    "Invalid condensation moisture response");
        Eigen::MatrixXd jac(size,size);
        for (Eigen::Index i=0;i<size;++i)
            for (Eigen::Index j=0;j<size;++j)
                jac(i,j)=response(linear.rowAt(active[i]->air),column[j]);
        const bool coupled = addTemperatureResponse(graph, c, active, response, column, jac);
        for (Eigen::Index j=0;j<size;++j) {
            const auto& d = *active[j];
            jac(j,j) += drainResponse(graph, d, coupled);
        }
        return jac;
    }

    void solveDrainResponse(const Graph& graph, const SimulationConstants& c,
                            const std::vector<Drain*>& active, Eigen::VectorXd& delta) {
        const auto size = static_cast<Eigen::Index>(active.size());
        auto jac = drainJacobian(graph, c, active);
        Eigen::VectorXd errors(size), rates(size);
        std::vector<bool> fixed(active.size(), false);
        for (Eigen::Index j = 0; j < size; ++j) {
            const auto& d = *active[j];
            errors[j] = error(graph, d);
            rates[j] = d.rate;
        }
        auto constrain = [&](Eigen::Index j) {
            fixed[j] = true;
            jac.row(j).setZero();
            jac(j,j) = 1.;
            errors[j] = -rates[j];
        };
        for (Eigen::Index j = 0; j < size; ++j)
            if (frozen(graph, *active[j])) constrain(j);
        if (!jac.allFinite() || !errors.allFinite())
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Invalid condensation moisture response");
        if (size == 1 && !(jac(0,0) > 0.))
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Invalid condensation moisture response");
        // Nonnegative rates: remove negative trial drains from the
        // active set and re-solve the remaining equations.
        for (Eigen::Index iteration = 0; iteration <= size; ++iteration) {
            Eigen::FullPivLU<Eigen::MatrixXd> lu(jac);
            if (!lu.isInvertible())
                throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Singular condensation moisture response");
            delta = lu.solve(errors);
            if (!delta.allFinite())
                throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Invalid condensation trial");
            bool constrained = false;
            for (Eigen::Index j = 0; j < size; ++j) {
                if (!fixed[j] && rates[j] + delta[j] < -1e-15) {
                    constrain(j);
                    constrained = true;
                }
            }
            if (!constrained) break;
        }
        // A constrained drain must reach zero exactly. Damping its rate
        // would leave a spurious positive bulk drain on unsaturated air.
        const double alpha = responseRelaxation(active, jac, errors, fixed);
        for (Eigen::Index j = 0; j < size; ++j)
            delta[j] = fixed[j] ? -rates[j] : alpha * delta[j];
    }

    bool applyDrainSteps(const Graph& graph, const std::vector<Drain*>& active,
                         const Eigen::VectorXd& delta, bool moistureChanged,
                         std::vector<double>& scheduled) {
        const auto size = static_cast<Eigen::Index>(active.size());
        bool changed = false;
        for (Eigen::Index j = 0; j < size; ++j) {
            auto& d = *active[j];
            const double e = error(graph, d);
            const double next = frozen(graph, d) ? 0. : std::max(0., d.rate + delta[j]);
            const double heat = next * archenv::vapor_latent_heat(graph[d.site].current_t);
            // The room loses vapour at the condensation site temperature.
            // Releasing L(T) there leaves only the drained liquid enthalpy
            // in the combined room + surface balance.
            const double vapour = enthalpy ? next * archenv::vapor_enthalpy(graph[d.site].current_t) : 0.;
            if (!moistureChanged && std::abs(heat - d.heat) < 1e-6 &&
                std::abs(vapour - d.vapour) < 1e-6) continue;
            scheduled[d.air] -= vapour - d.vapour;
            d.vapour = vapour;
            scheduled[d.site] += heat - d.heat;
            d.previousRate = d.rate;
            d.previousError = e;
            d.rate = next;
            d.heat = heat;
            changed = true;
        }
        return changed;
    }

    void publishDrains() {
        linear.roomCondensation.clear();
        for (const auto& d : drains)
            if (d.rate > 0) linear.roomCondensation[d.air] += d.rate;
        if (++corrections > maxCorrections)
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Condensation did not converge");
    }

public:
    bool advance(const Graph& graph, const SimulationConstants& c, std::vector<double>& scheduled) {
        bool moistureChanged = false;
        const auto active = collectActiveDrains(graph, moistureChanged);
        if (active.empty()) return false;
        const auto size = static_cast<Eigen::Index>(active.size());
        Eigen::VectorXd delta = Eigen::VectorXd::Zero(size);
        if (moistureChanged) solveDrainResponse(graph, c, active, delta);
        const bool changed = applyDrainSteps(graph, active, delta, moistureChanged, scheduled);
        if (changed) publishDrains();
        return changed;
    }

    void finish(Graph& graph, simulation::TimestepSolveMetrics* metrics) const {
        if (metrics) {
            metrics->roomCondensation = nlohmann::json::array();
            metrics->surfaceCondensation = nlohmann::json::array();
            metrics->surfaceFrostUnmodeled = nlohmann::json::array();
            metrics->roomCondensationCorrections = corrections;
        }
        for (const auto& d : drains) {
            graph[d.site].heat_source -= d.heat;
            graph[d.air].heat_source += d.vapour;
            if (!metrics) continue;
            if (d.rate > 0) {
                nlohmann::json event = {{"room", graph[d.air].key}, {"kg_s", d.rate}, {"latent_W", d.heat}};
                if (d.surface()) {
                    event["surface"] = graph[d.site].key;
                    event["branch"] = d.branch;
                    metrics->surfaceCondensation.push_back(std::move(event));
                } else {
                    metrics->roomCondensation.push_back(std::move(event));
                }
            }
            if (frozen(graph, d) && graph[d.air].current_x > boundary(graph, d))
                metrics->surfaceFrostUnmodeled.push_back({{"room", graph[d.air].key},
                    {"surface", graph[d.site].key}, {"branch", d.branch}});
        }
    }
};
} // namespace core::humidity
