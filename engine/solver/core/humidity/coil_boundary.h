#pragma once

#include "core/coupling_options.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_latent.h"
#include "archenv/include/archenv.h"
#include "core/humidity/humidity_coupling.h"
#include <boost/range/iterator_range.hpp>
#include <cmath>
#include <optional>

namespace core::humidity {

struct CoilBoundary {
    Vertex unit;
    double supply, removal;
};

inline std::optional<Vertex> singleWetCoilUnit(const Graph& graph, const HumidityNetworkTerms& terms) {
    std::optional<Vertex> unit;
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        if (graph[v].type != "aircon") continue;
        if (unit) return {};
        unit = v;
    }
    if (!unit) return {};
    const auto ac = *unit;
    const auto& n = graph[ac];
    if (!n.on || n.current_mode != AirconRequestedMode::Cooling ||
        n.control_mode != AirconControlMode::TemperaturePriority ||
        !aircon::airflow::isDuctCentralModel(n) || aircon::humidity_control::idealRoomLoad(n) ||
        n.v > 0 || n.moisture_capacity > 0 || !terms.moistureLinks[ac].empty() ||
        terms.genByVertex.count(ac) || terms.inflow[ac].size() != 1) return {};
    return ac;
}

inline bool validWetCoilOutlets(const Graph& graph, const HumidityNetworkTerms& terms,
                                const HumiditySolverContext& ctx, Vertex ac,
                                const Eigen::VectorXd& response, double scale, double supplyChange) {
    const auto& n = graph[ac];
    // Leave a binding discharge-plenum limit to the ordinary controller.
    // Do not reinstall an unconstrained wet boundary on every retry.
    for (auto v : ctx.updateVertices) {
        const double predicted = ctx.xSolved[v] + supplyChange * response[ctx.rowByVertex.at(v)] / scale;
        if (!std::isfinite(predicted) || predicted < 0) return false;
        const auto& outlet = graph[v];
        if (outlet.type != "normal" || outlet.v > 0 || outlet.moisture_capacity > 0 ||
            outlet.key == n.in_node || outlet.key == n.set_node) continue;
        for (const auto& link : terms.inflow[v])
            if (link.first == ac && predicted >= aircon::latent::saturationHumidityUpperBound(outlet.current_t))
                return false;
    }
    return true;
}

// The current water solution is already available. At fixed T and flow,
// x_return(s) = x_return(s0) + gain*(s-s0). Use one backsolve, never an
// explicit inverse. Keep the passive (dry) row until a wet root is verified.
inline std::optional<CoilBoundary> wetCoilBoundary(
        const Graph& graph, const HumidityNetworkTerms& terms,
        const SimulationConstants& constants, const HumiditySolverContext& ctx,
        bool& backsolve) {
    if (!coupling_options::wetCoil() || !constants.temperatureCalc ||
        constants.moistEnthalpyEnabled || constants.humidityRelaxation != 1.0 ||
        !ctx.factorized || !ctx.solver) return {};
    const auto unit = singleWetCoilUnit(graph, terms);
    if (!unit) return {};
    const auto ac = *unit;
    const auto& n = graph[ac];
    if (!n.on || n.current_mode != AirconRequestedMode::Cooling ||
        n.control_mode != AirconControlMode::TemperaturePriority ||
        !aircon::airflow::isDuctCentralModel(n) || aircon::humidity_control::idealRoomLoad(n) ||
        n.v > 0 || n.moisture_capacity > 0 || !terms.moistureLinks[ac].empty() ||
        terms.genByVertex.count(ac) || terms.inflow[ac].size() != 1) return {};
    const auto [inlet, mass] = terms.inflow[ac].front();
    if (graph[inlet].key != n.in_node || !(mass > 1e-8) ||
        std::abs(terms.outSum[ac] - mass) > 1e-7 || !ctx.rowByVertex.count(inlet)) return {};
    AirconValidationData data{};
    data.indoorTemp = graph[inlet].current_t;
    data.airconTemp = n.current_t;
    const double sensible = mass * archenv::SPECIFIC_HEAT_AIR * (data.indoorTemp - data.airconTemp);
    if (!(sensible > 0)) return {};
    auto coil = [&](double x) {
        data.indoorX = x;
        return aircon::latent::estimateLatentProcess(data, OperationMode::Cooling, sensible,
                                                    mass / archenv::DENSITY_DRY_AIR, n, false);
    };
    const double s0 = ctx.xSolved[ac], x0 = ctx.xSolved[inlet];
    const auto first = coil(x0);
    if (!(first.condensationRateKgPerS > 0) ||
        std::abs(first.supplyX - s0) <= 1e-11) return {};

    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(ctx.rhs.size());
    const bool dry = ctx.rowByVertex.count(ac);
    if (dry) {
        // Perturb the mixing row, then normalize by the resulting supply change.
        rhs[ctx.rowByVertex.at(ac)] = 1;
    } else {
        // A known supply appears in the RHS of all downstream rows.
        for (auto v : ctx.updateVertices) {
            const double cap = graph[v].moisture_capacity > 0 ? graph[v].moisture_capacity
                : graph[v].v * PhysicalConstants::DENSITY_DRY_AIR;
            for (const auto& [src, rate] : terms.inflow[v])
                if (src == ac) rhs[ctx.rowByVertex.at(v)] += rate * (cap > 0 ? constants.timestep / cap : 1.);
        }
    }
    backsolve = true;
    const Eigen::VectorXd response = ctx.solver->solve(rhs);
    const double scale = dry ? response[ctx.rowByVertex.at(ac)] : 1.;
    if (!(scale > 0) || !std::isfinite(scale) || !response.allFinite()) return {};
    const double gain = response[ctx.rowByVertex.at(inlet)] / scale;
    if (!(gain >= 0 && gain < 1)) return {};

    // Solve F(s) = coil(x_return(s)).supplyX - s. Each evaluation includes
    // the surface temperature, saturation limit and condensate rate.
    double prev = s0, fprev = first.supplyX - s0, s = first.supplyX;
    for (int k = 0; k < 8; ++k) {
        const double x = x0 + gain * (s - s0);
        if (!(s >= 0 && x > s)) return {};
        const auto loads = coil(x);
        const double f = loads.supplyX - s;
        if (std::abs(f) <= 1e-12 && loads.condensationRateKgPerS > 0 &&
            std::isfinite(loads.coilTemp) && aircon::latent::unsaturatedBeforeAndAfterSerialization(n.current_t, s)) {
            if (!validWetCoilOutlets(graph, terms, ctx, ac, response, scale, s - s0)) return {};
            return CoilBoundary{ac, s, loads.condensationRateKgPerS};
        }
        if (std::abs(f - fprev) < 1e-15) return {};
        const double next = s - f * (s - prev) / (f - fprev);
        prev = s;
        fprev = f;
        s = next;
    }
    return {};
}

} // namespace core::humidity
