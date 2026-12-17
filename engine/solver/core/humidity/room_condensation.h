#pragma once

#include "aircon/aircon_saturation.h"
#include "core/humidity/humidity_coupling.h"
#include "simulation_error.h"
#include "simulation_metrics.h"
#include <cstdlib>
#include <Eigen/LU>
#include <string_view>

namespace core::humidity {

// One timestep attempt. Liquid drains immediately. Do not carry the latent
// source into the material phase-change history or a rejected retry.
class RoomCondensation {
    struct Trial {
        double previousRate = 0, previousError = 0, heat = 0;
    };
    HumiditySolverContext& linear;
    std::unordered_map<Vertex, Trial> trials;
    unsigned corrections = 0;

public:
    explicit RoomCondensation(HumiditySolverContext& ctx) : linear(ctx) {
        linear.roomCondensation.clear();
    }
    ~RoomCondensation() { linear.roomCondensation.clear(); }

    static bool enabled() {
        const char* flag = std::getenv("VTSIMNX_BETA_ROOM_CONDENSATION");
        return flag && std::string_view(flag) == "1";
    }

    bool advance(const Graph& graph, double dt, std::vector<double>& scheduled) {
        // Strongly connected rooms respond to one another's drains. A
        // diagonal-only correction is slow when the ventilation mixes their
        // humidity (e.g. LD and kitchen). Solve the small response system
        // for the active air nodes together, keeping T fixed for this trial.
        std::vector<Vertex> active;
        for (Vertex v : linear.updateVertices) {
            const auto& n = graph[v];
            if (!n.calc_t || !n.calc_x || n.type != "normal" || !(n.v > 0)) continue;
            if (trials.count(v) || !aircon::latent::unsaturatedBeforeAndAfterSerialization(n.current_t, n.current_x))
                active.push_back(v);
        }
        std::unordered_map<Vertex, double> jointDelta;
        const bool jointNeeded = active.size() > 1 && std::any_of(active.begin(), active.end(), [&](Vertex v) {
            const auto& n = graph[v];
            const double rate = linear.roomCondensation[v];
            const double tol = 2 * std::numeric_limits<float>::epsilon() * n.current_x;
            return !aircon::latent::unsaturatedBeforeAndAfterSerialization(n.current_t, n.current_x) ||
                (rate > 0 && std::abs(n.current_x - aircon::latent::saturationHumidityUpperBound(n.current_t)) > tol);
        });
        if (jointNeeded) {
            const auto size = static_cast<Eigen::Index>(active.size());
            Eigen::MatrixXd response(size, size);
            Eigen::VectorXd errors(size), rates(size);
            for (Eigen::Index j = 0; j < size; ++j) {
                const Vertex v = active[j];
                const auto& n = graph[v];
                const double capacity = n.moisture_capacity > 0 ? n.moisture_capacity
                    : PhysicalConstants::DENSITY_DRY_AIR * n.v;
                Eigen::VectorXd rhs = Eigen::VectorXd::Zero(linear.rhs.size());
                rhs[linear.rowByVertex.at(v)] = dt / capacity;
                const Eigen::VectorXd column = linear.solver->solve(rhs);
                for (Eigen::Index i = 0; i < size; ++i)
                    response(i,j) = column[linear.rowByVertex.at(active[i])];
                errors[j] = n.current_x - aircon::latent::saturationHumidityUpperBound(n.current_t);
                rates[j] = linear.roomCondensation[v];
            }
            if (!response.allFinite() || !errors.allFinite())
                throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Invalid joint room moisture response");
            // Active set: if a trial drain would be negative, constrain it
            // to zero and resolve remaining saturation conditions.
            Eigen::MatrixXd jac = response;
            Eigen::VectorXd rhs = errors;
            Eigen::VectorXd delta(size);
            std::vector<bool> fixed(active.size(), false);
            for (Eigen::Index iteration = 0; iteration <= size; ++iteration) {
                Eigen::FullPivLU<Eigen::MatrixXd> lu(jac);
                if (!lu.isInvertible())
                    throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Singular joint room moisture response");
                delta = lu.solve(rhs);
                if (!delta.allFinite())
                    throw simulation::Error(simulation::ErrorCode::HumidityNotConverged, "Invalid joint room condensation trial");
                bool constrained = false;
                for (Eigen::Index j = 0; j < size; ++j) {
                    if (rates[j] + delta[j] < -1e-15 && !fixed[j]) {
                        fixed[j] = true;
                        jac.row(j).setZero();
                        jac(j,j) = 1.0;
                        rhs[j] = -rates[j];
                        constrained = true;
                    }
                }
                if (!constrained) break;
            }
            for (Eigen::Index j = 0; j < size; ++j) jointDelta.emplace(active[j], 0.5 * delta[j]);
        }
        bool changed = false;
        for (Vertex v : linear.updateVertices) {
            const auto& n = graph[v];
            if (!n.calc_t || !n.calc_x || n.type != "normal" || !(n.v > 0)) continue;
            const bool dry = aircon::latent::unsaturatedBeforeAndAfterSerialization(n.current_t, n.current_x);
            if (dry && !trials.count(v)) continue;
            auto& trial = trials[v];
            double& rate = linear.roomCondensation[v];
            const double error = n.current_x - aircon::latent::saturationHumidityUpperBound(n.current_t);
            const double latent = archenv::vapor_latent_heat(n.current_t);
            // Resolve the boundary to two float ULP scales inside the eight-epsilon
            // guard. Still require physical saturation checks in both representations.
            const double tolerance = 2 * std::numeric_limits<float>::epsilon() * n.current_x;
            const bool balanced = dry && (rate == 0 || std::abs(error) <= tolerance);
            double next = rate;
            if (jointNeeded) {
                next = std::max(0.0, rate + jointDelta.at(v));
            } else if (!balanced) {
                // Isothermal response to a unit drain, including recirculation.
                // Reuse the humidity LU. Later secants include thermal feedback.
                const int row = linear.rowByVertex.at(v);
                const double capacity = n.moisture_capacity > 0 ? n.moisture_capacity
                    : PhysicalConstants::DENSITY_DRY_AIR * n.v;
                Eigen::VectorXd rhs = Eigen::VectorXd::Zero(linear.rhs.size());
                rhs[row] = dt / capacity;
                const Eigen::VectorXd response = linear.solver->solve(rhs);
                if (!(response[row] > 0 && std::isfinite(response[row])))
                    throw simulation::Error(simulation::ErrorCode::HumidityNotConverged,
                                            "Invalid room moisture response");
                const double limit = error / response[row];
                double delta = 0.5 * limit;
                const double dr = rate - trial.previousRate;
                const double de = error - trial.previousError;
                if (dr * de < 0) {
                    const double secant = -error * dr / de;
                    if (std::abs(secant) <= std::abs(limit)) delta = secant;
                }
                next = std::max(0.0, rate + delta);
            }
            const double heat = next * latent;
            if (!jointNeeded && balanced && std::abs(heat - trial.heat) < 1e-6) continue;
            scheduled[v] += heat - trial.heat;
            trial = {rate, error, heat};
            rate = next;
            changed = true;
        }
        if (changed && ++corrections > 32)
            throw simulation::Error(simulation::ErrorCode::HumidityNotConverged,
                                    "Room condensation did not converge");
        return changed;
    }

    void finish(Graph& graph, simulation::TimestepSolveMetrics* metrics) const {
        if (metrics) {
            metrics->roomCondensation = nlohmann::json::array();
            metrics->roomCondensationCorrections = corrections;
        }
        for (Vertex v : linear.updateVertices) {
            auto it = trials.find(v);
            if (it == trials.end()) continue;
            const double rate = linear.roomCondensation.at(v);
            graph[v].heat_source -= it->second.heat;
            if (metrics && rate > 0)
                metrics->roomCondensation.push_back({{"room", graph[v].key},
                    {"kg_s", rate}, {"latent_W", it->second.heat}});
        }
    }
};
} // namespace core::humidity
