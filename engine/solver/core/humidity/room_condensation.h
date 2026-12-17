#pragma once

#include "aircon/aircon_saturation.h"
#include "core/humidity/humidity_coupling.h"
#include "simulation_error.h"
#include "simulation_metrics.h"
#include <cstdlib>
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
            if (!balanced) {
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
            if (balanced && std::abs(heat - trial.heat) < 1e-6) continue;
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
