#pragma once

#include "core/coupling_options.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_latent.h"
#include "archenv/include/archenv.h"
#include "core/humidity/humidity_coupling.h"
#include <cmath>
#include <optional>

namespace core::humidity {

inline aircon::latent::LatentProcessResult evaluateReducedCoil(
        const VertexProperties& node, double inlet, double outlet,
        double x, double mass, bool enthalpy=true, aircon::latent::CoilPartials* partials=nullptr) {
    AirconValidationData data{};
    data.indoorTemp = inlet;
    data.airconTemp = outlet;
    data.indoorX = x;
    data.setTemp = node.current_pre_temp;
    // Same sensible input to the forward coil as calculateHeatCapacity.
    const double sensible = mass * archenv::SPECIFIC_HEAT_AIR * std::max(0.,inlet-outlet);
    return aircon::latent::estimateLatentProcess(data,OperationMode::Cooling,sensible,
                        mass/archenv::DENSITY_DRY_AIR,node,enthalpy,partials);
}

struct CoilBoundary {
    Vertex unit;
    double supply, removal;
};

inline bool supportsCoilResponse(const VertexProperties& n, bool single) {
    return (single && aircon::airflow::isDuctCentralModel(n)) ||
           ((n.model == "RAC" || n.model == "CRIEPI") && n.in_node == n.set_node);
}

inline bool coolingCoilCandidate(const Graph& graph, const HumidityNetworkTerms& terms, Vertex ac, bool single) {
    const auto& n = graph[ac];
    return n.on && n.current_mode == AirconRequestedMode::Cooling &&
           n.control_mode == AirconControlMode::TemperaturePriority && supportsCoilResponse(n, single) &&
           !aircon::humidity_control::idealRoomLoad(n) && n.v == 0 && n.moisture_capacity == 0 &&
           terms.moistureLinks[ac].empty() && !terms.genByVertex.count(ac) && terms.inflow[ac].size() == 1;
}

inline bool validWetCoilOutlets(const Graph& graph, const HumidityNetworkTerms& terms,
                                const HumiditySolverContext& ctx, Vertex ac,
                                const Eigen::VectorXd& response, double scale, double supplyChange) {
    const auto& n = graph[ac];
    // Leave a binding discharge-plenum limit to the ordinary controller.
    // Do not reinstall an unconstrained wet boundary on every retry.
    for (auto v : ctx.updateVertices) {
        const double predicted = ctx.xSolved[v] + supplyChange * response[ctx.rowAt(v)] / scale;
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

// The current linear water solution is available. Derive the affine
// return response to a prescribed supply humidity from one backsolve.
// Both dry (mixing row) and wet (fixed-boundary RHS) starts use this
// same response; no explicit inverse or duplicated moisture assembly.
struct CoilWaterResponse {
    Eigen::VectorXd response;
    double scale, gain;
};

inline std::optional<CoilWaterResponse> coilWaterResponse(
        const Graph& graph, const HumidityNetworkTerms& terms,
        const HumiditySolverContext& ctx, Vertex ac, Vertex inlet,
        const SimulationConstants& constants, bool& backsolve) {
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(ctx.rhs.size());
    const bool dry = ctx.rowIndex(ac) >= 0;
    if (dry) {
        // Perturb the mixing row, then normalize by the resulting supply change.
        rhs[ctx.rowAt(ac)] = 1;
    } else {
        // A known supply appears in the RHS of all downstream rows.
        for (auto v : ctx.updateVertices) {
            const double cap = graph[v].effectiveMoistureCapacity();
            for (const auto& [src, rate] : terms.inflow[v])
                if (src == ac) rhs[ctx.rowAt(v)] += rate * waterRowScale(cap, constants.timestep);
        }
    }
    backsolve = true;
    Eigen::MatrixXd batch;
    if (!ctx.solveSensitivity(rhs,batch,linearTolerance(constants.humiditySolverTolerance))) return {};
    Eigen::VectorXd response = batch.col(0);
    const double scale = dry ? response[ctx.rowAt(ac)] : 1.;
    if (!(scale > 0) || !std::isfinite(scale)) return {};
    const double gain = response[ctx.rowAt(inlet)] / scale;
    if (!(gain >= 0 && gain < 1)) return {};
    return CoilWaterResponse{std::move(response), scale, gain};
}

inline bool validWetSupply(const aircon::latent::LatentProcessResult& loads,
                           double outlet, double supply) {
    return loads.condensationRateKgPerS>0. && std::isfinite(loads.coilTemp) &&
           aircon::latent::unsaturatedBeforeAndAfterSerialization(outlet,supply);
}

// Solve F(s) = coil(x_return(s)).supplyX - s. The original forward
// equipment law owns the surface temperature, saturation and condensate.
// The caller supplies additional acceptance checks for its physical network.
template<class Coil, class Validate>
std::optional<CoilBoundary> solveCoilWaterRoot(Vertex ac, double outlet,
        double s0, double x0, double gain, double s,
        Coil coil, Validate validate) {
    for (int k=0;k<8;++k) {
        const double x=x0+gain*(s-s0);
        if (!(s>=0. && x>s)) return {};
        aircon::latent::CoilPartials d;
        const auto loads=coil(x,&d);
        const double f=loads.supplyX-s;
        if (std::abs(f)<=1e-12 && validWetSupply(loads,outlet,s)) {
            if (!validate(s)) return {};
            return CoilBoundary{ac,s,loads.condensationRateKgPerS};
        }
        const double slope=1.-gain*d.dInX;
        if (!(slope>0. && std::isfinite(slope))) return {};
        s+=f/slope;
    }
    return {};
}

template<class Coil, class Validate>
std::optional<CoilBoundary> coilWaterEquilibrium(Vertex ac, double outlet,
        double s0, double x0, double gain, const aircon::latent::LatentProcessResult& first,
        Coil coil, Validate validate) {
    // A retained wet boundary can depress the return humidity. Start
    // from the exact mixing equilibrium if the initial coil is dry.
    double s=first.supplyX;
    if (first.condensationRateKgPerS == 0.) {
        const double dry=s0+(x0-s0)/(1.-gain);
        if (!(dry >= 0.) || !std::isfinite(dry)) return {};
        const auto trial=coil(dry);
        if (trial.condensationRateKgPerS==0. && trial.supplyX==dry)
            return CoilBoundary{ac,dry,0.};
        s=trial.supplyX;
    }
    return solveCoilWaterRoot(ac,outlet,s0,x0,gain,s,coil,validate);
}

inline bool validCoilReturn(const Graph& graph, const HumidityNetworkTerms& terms,
                            const HumiditySolverContext& ctx, Vertex ac) {
    const auto [inlet, mass] = terms.inflow[ac].front();
    return graph[inlet].key == graph[ac].in_node && mass > 1e-8 &&
           std::abs(terms.outSum[ac] - mass) <= 1e-7 && ctx.rowIndex(inlet) >= 0;
}

inline std::optional<CoilBoundary> coolingCoilBoundary(
        const Graph& graph, const HumidityNetworkTerms& terms,
        const SimulationConstants& constants, const HumiditySolverContext& ctx,
        Vertex ac, bool& backsolve) {
    const auto& n = graph[ac];
    const auto [inlet, mass] = terms.inflow[ac].front();
    if (!validCoilReturn(graph, terms, ctx, ac)) return {};
    const double ti = graph[inlet].current_t;
    if (!(ti > n.current_t)) return {};
    auto coil = [&](double x, aircon::latent::CoilPartials* d=nullptr) {
        return evaluateReducedCoil(n, ti, n.current_t, x, mass, false,d);
    };
    const double s0 = ctx.xSolved[ac], x0 = ctx.xSolved[inlet];
    const auto first = coil(x0);
    const bool dry = first.condensationRateKgPerS == 0. && first.supplyX == x0;
    if (dry ? ctx.rowIndex(ac) >= 0 : std::abs(first.supplyX - s0) <= 1e-11) return {};
    const auto response = coilWaterResponse(graph,terms,ctx,ac,inlet,constants,backsolve);
    if (!response) return {};
    return coilWaterEquilibrium(ac,n.current_t,s0,x0,response->gain,first,coil,[&](double supply) {
        return validWetCoilOutlets(graph,terms,ctx,ac,response->response,response->scale,supply-s0);
    });
}

// All returns refer to the same water solution. One common solve after
// applying the proposals checks their interaction through the rooms.
inline std::vector<CoilBoundary> coolingCoilProposals(const Graph& graph, const HumidityNetworkTerms& terms,
        const SimulationConstants& constants, const HumiditySolverContext& ctx,
        const std::vector<Vertex>& units, std::size_t& solves) {
    std::vector<CoilBoundary> proposals;
    if (!coupling_options::wetCoil() || !constants.temperatureCalc ||
        constants.moistEnthalpyEnabled || constants.humidityRelaxation != 1. ||
        !ctx.factorized || !ctx.solver) return proposals;
    for (auto ac : units) {
        if (!coolingCoilCandidate(graph, terms, ac, units.size() == 1)) continue;
        bool backsolve = false;
        const auto proposal = coolingCoilBoundary(graph, terms, constants, ctx, ac, backsolve);
        if (backsolve) ++solves;
        if (proposal) proposals.push_back(*proposal);
    }
    return proposals;
}

} // namespace core::humidity
