#pragma once

#include "aircon/aircon_saturation.h"
#include "core/humidity/humidity_coupling.h"
#include "simulation_error.h"
#include "simulation_metrics.h"
#include <algorithm>
#include <cmath>
#include <Eigen/LU>
#include <set>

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
    };
    HumiditySolverContext& linear;
    bool enthalpy;
    std::vector<Drain> drains;
    // Retain the original acceptance check before extending a slow solve (#342).
    static constexpr unsigned firstBudget = 32;
    static constexpr unsigned maxCorrections = 2 * firstBudget;
    unsigned corrections = 0;
    Eigen::Index previousActiveSize = 0;

    static bool room(const VertexProperties& n) {
        return n.calc_x && n.type == "normal" && n.v > 0;
    }

    static double boundary(const Graph& graph, const Drain& d) {
        return d.surface() ? archenv::absolute_humidity(graph[d.site].current_t, 100.)
                           : aircon::latent::saturationHumidityUpperBound(graph[d.air].current_t);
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
    explicit RoomCondensation(HumidityNetwork& humidity, ConstNodeStateView nodes, bool moist = false)
        : linear(humidity.humiditySolverContext()), enthalpy(moist) {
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
        // response; surface rows add the finite film resistance 1/G.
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

    static double singleDrainStep(const Drain& d, double response, double e) {
        // Same bounded secant as the single-room correction; the
        // accepted state includes thermal feedback at the drain site.
        if (!(response > 0))
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Invalid condensation moisture response");
        const double limit = e / response;
        double step = 0.5 * limit;
        const double dr = d.rate - d.previousRate, de = e - d.previousError;
        if (dr * de < 0) {
            const double secant = -e * dr / de;
            if (std::abs(secant) <= std::abs(limit)) step = secant;
        }
        return step;
    }

    double responseRelaxation(const std::vector<Drain*>& active, const Eigen::MatrixXd& jac,
                              const Eigen::VectorXd& errors, const std::vector<bool>& fixed) const {
        const auto size = static_cast<Eigen::Index>(active.size());
        // Estimate one relaxation factor from the previous actual
        // coupled response (including surface warming). Keep the
        // original half step for an active-set change, a non-improving
        // residual, or the slow-solve checkpoint.
        double relaxation = 0.5;
        if (corrections < firstBudget && previousActiveSize == size &&
            std::none_of(fixed.begin(), fixed.end(), [](bool f) { return f; })) {
            Eigen::VectorXd dr(size), de(size);
            bool sameWetSet = true;
            for (Eigen::Index j = 0; j < size; ++j) {
                const auto& d = *active[j];
                sameWetSet &= d.rate > 0. && d.previousRate > 0.;
                dr[j] = d.rate - d.previousRate;
                de[j] = d.previousError - errors[j];
            }
            if (sameWetSet && errors.squaredNorm() < (errors + de).squaredNorm() &&
                de.squaredNorm() > 0.) {
                const double scale = (jac * dr).dot(de) / de.squaredNorm();
                if (std::isfinite(scale)) relaxation = std::clamp(scale, 0.5, 1.);
            }
        }
        return relaxation;
    }

    Eigen::MatrixXd moistureResponse(const Graph& graph, double dt,
                                     const std::vector<Drain*>& active) const {
        const auto size = static_cast<Eigen::Index>(active.size());
        Eigen::MatrixXd jac(size, size);
        for (Eigen::Index j = 0; j < size; ++j) {
            const auto& d = *active[j];
            // Every drain on one air node has the same moisture RHS.
            // Share its column before adding individual film resistances.
            Eigen::Index k = 0;
            while (k < j && active[k]->air != d.air) ++k;
            if (k < j) {
                jac.col(j) = jac.col(k);
            } else if (linear.fixedHumidityVertices.count(d.air)) {
                jac.col(j).setZero();
            } else {
                Eigen::VectorXd rhs = Eigen::VectorXd::Zero(linear.rhs.size());
                rhs[linear.rowAt(d.air)] = dt / graph[d.air].effectiveMoistureCapacity();
                const Eigen::VectorXd response = linear.solver->solve(rhs);
                for (Eigen::Index i = 0; i < size; ++i)
                    jac(i,j) = response[linear.rowAt(active[i]->air)];
            }
        }
        return jac;
    }

    void solveDrainResponse(const Graph& graph, double dt,
                            const std::vector<Drain*>& active, Eigen::VectorXd& delta) const {
        const auto size = static_cast<Eigen::Index>(active.size());
        auto jac = moistureResponse(graph, dt, active);
        Eigen::VectorXd errors(size), rates(size);
        std::vector<bool> fixed(active.size(), false);
        for (Eigen::Index j = 0; j < size; ++j) {
            const auto& d = *active[j];
            if (d.surface()) jac(j,j) += 1 / d.transfer;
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
        if (size == 1 && !fixed[0]) {
            delta[0] = singleDrainStep(*active[0], jac(0,0), errors[0]);
            return;
        }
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
        delta *= responseRelaxation(active, jac, errors, fixed);
    }

    bool applyDrainSteps(const Graph& graph, const std::vector<Drain*>& active,
                         const Eigen::VectorXd& delta, bool moistureChanged,
                         std::vector<double>& scheduled) {
        const auto size = static_cast<Eigen::Index>(active.size());
        bool changed = false;
        for (Eigen::Index j = 0; j < size; ++j) {
            auto& d = *active[j];
            const double e = error(graph, d);
            double step = delta[j];
            const bool coupledFilm = size > 1 && d.surface();
            // In the second budget, damp the coupled wet-film direction
            // uniformly. Clipping each component to its own secant can
            // disturb the shared air moisture response (#758). The 0.5
            // relaxation in solveDrainResponse gives a net step of 0.2.
            if (corrections >= firstBudget && coupledFilm &&
                d.rate > 0. && d.rate + step > 0. && !frozen(graph, d))
                step *= 0.4;
            // The isothermal Jacobian omits the warming of a wet surface.
            // When its film residual reverses, bound a further overshoot by
            // the zero crossing between the two actual coupled states.
            if (corrections < firstBudget && coupledFilm && e * d.previousError < 0.) {
                const double secant = -e * (d.rate - d.previousRate) / (e - d.previousError);
                if (step * secant > 0. && std::abs(secant) < std::abs(step))
                    step = secant;
            }
            const double next = frozen(graph, d) ? 0. : std::max(0., d.rate + step);
            const double heat = next * archenv::vapor_latent_heat(graph[d.site].current_t);
            // The room loses vapour at the condensation site temperature.
            // Releasing L(T) there leaves only the drained liquid enthalpy
            // in the combined room + surface balance.
            const double vapour = enthalpy ? next * (archenv::LATENT_HEAT_VAPORIZATION +
                archenv::SPECIFIC_HEAT_WATER_VAPOR * graph[d.site].current_t) : 0.;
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

    void publishDrains(Eigen::Index size) {
        previousActiveSize = size;
        linear.roomCondensation.clear();
        for (const auto& d : drains)
            if (d.rate > 0) linear.roomCondensation[d.air] += d.rate;
        if (++corrections > maxCorrections)
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Condensation did not converge");
    }

public:
    bool advance(const Graph& graph, double dt, std::vector<double>& scheduled) {
        bool moistureChanged = false;
        const auto active = collectActiveDrains(graph, moistureChanged);
        if (active.empty()) return false;
        const auto size = static_cast<Eigen::Index>(active.size());
        Eigen::VectorXd delta = Eigen::VectorXd::Zero(size);
        if (moistureChanged) solveDrainResponse(graph, dt, active, delta);
        const bool changed = applyDrainSteps(graph, active, delta, moistureChanged, scheduled);
        if (changed) publishDrains(size);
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
