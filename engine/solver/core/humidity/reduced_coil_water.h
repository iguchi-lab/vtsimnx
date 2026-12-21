#pragma once

#include "core/humidity/coil_boundary.h"
#include "aircon/aircon_tolerances.h"

namespace core::humidity {

// For fixed P/T the candidate starts with the ordinary massless dry
// mixing row. A wet coil replaces that row by its forward equipment
// law, using the very same water response as wetCoilBoundary.
struct ReducedCoilWater {
    aircon::latent::LatentProcessResult loads;
    std::optional<CoilWaterResponse> wet;
    double supply = 0., dInT = 0., dOutT = 0., dInX = 0.;
};

inline aircon::latent::LatentProcessResult evaluateReducedCoil(
        const VertexProperties& node, double inlet, double outlet,
        double x, double mass) {
    AirconValidationData data{};
    data.indoorTemp = inlet;
    data.airconTemp = outlet;
    data.indoorX = x;
    data.setTemp = node.current_pre_temp;
    // Same sensible input to the forward coil as calculateHeatCapacity.
    const double sensible = mass * archenv::SPECIFIC_HEAT_AIR * std::max(0.,inlet-outlet);
    return aircon::latent::estimateLatentProcess(data,OperationMode::Cooling,sensible,
                        mass/archenv::DENSITY_DRY_AIR,node,true);
}

template<class Derivatives>
inline bool coilPartialDerivatives(Derivatives& result, const VertexProperties& node,
        double inlet, double outlet, double x, double mass) {
    // Differentiate the forward equipment model (including its actual
    // saturation/coil laws), not a second approximation to that model.
    constexpr double hT = 1e-5;
    const double hX = std::min(1e-8,.25*x);
    if (!(hX>0.)) return false;
    auto supply = [&](double ti,double to,double xi) {
        return evaluateReducedCoil(node,ti,to,xi,mass).supplyX;
    };
    result.dInT = (supply(inlet+hT,outlet,x)-supply(inlet-hT,outlet,x))/(2*hT);
    result.dOutT = (supply(inlet,outlet+hT,x)-supply(inlet,outlet-hT,x))/(2*hT);
    result.dInX = (supply(inlet,outlet,x+hX)-supply(inlet,outlet,x-hX))/(2*hX);
    return std::isfinite(result.dInT) && std::isfinite(result.dOutT) && std::isfinite(result.dInX);
}

inline bool reducedCoilDerivatives(ReducedCoilWater& result, const VertexProperties& node,
        double inlet, double outlet, double x, double mass) {
    if (!coilPartialDerivatives(result,node,inlet,outlet,x,mass)) return false;
    // A nearly singular wet active set is left to the ordinary controller.
    return 1.-result.wet->gain*result.dInX>1e-9;
}

inline std::optional<ReducedCoilWater> reduceCoolingCoil(
        const Graph& graph, const HumidityNetworkTerms& terms, const HumiditySolverContext& ctx,
        Vertex ac, Vertex inlet, double ti, double to, double mass, double dt, double tolerance,
        std::vector<double>& humidity) {
    if (!ctx.rowByVertex.count(ac) || !ctx.rowByVertex.count(inlet) ||
        !(mass > 1e-8) || !(dt>0.) || !ctx.factorized || !ctx.solver) return {};
    const double s0=ctx.xSolved[ac], x0=ctx.xSolved[inlet];
    const auto& node=graph[ac];
    auto coil=[&](double x) { return evaluateReducedCoil(node,ti,to,x,mass); };
    ReducedCoilWater result;
    result.loads=coil(x0);
    result.supply=s0;
    if (!(result.loads.condensationRateKgPerS>0.)) {
        if (std::abs(result.loads.supplyX-s0)>aircon::tol::kSupplyX ||
            !aircon::latent::unsaturatedBeforeAndAfterSerialization(to,s0)) return {};
        return result;
    }
    bool backsolve=false;
    result.wet=coilWaterResponse(graph,terms,ctx,ac,inlet,dt,backsolve);
    if (!result.wet) return {};
    const auto& response=*result.wet;
    const auto root=solveCoilWaterRoot(ac,to,s0,x0,response.gain,result.loads,coil,[](double){return true;});
    if (!root) return {};
    result.supply=root->supply;
    const double x=x0+response.gain*(result.supply-s0);
    result.loads=coil(x);
    if (!reducedCoilDerivatives(result,node,ti,to,x,mass)) return {};
    const Eigen::VectorXd adjusted=ctx.solution+response.response*((result.supply-s0)/response.scale);
    if (!adjusted.allFinite() || adjusted.minCoeff()<0.) return {};
    // Reconstruct the original complete water rows. Only the coil row
    // carries condensate removal, which has the same sign as outflow.
    Eigen::VectorXd residual=ctx.matrix*adjusted-ctx.rhs;
    residual[ctx.rowByVertex.at(ac)]+=result.loads.condensationRateKgPerS;
    const double rhsNorm=ctx.rhs.norm();
    const double tol=tolerance>0. ? tolerance : 1e-9;
    if (!residual.allFinite() || residual.norm() > (rhsNorm>0. ? tol*rhsNorm : tol)) return {};
    for (Vertex v : ctx.updateVertices) humidity[v]=adjusted[ctx.rowByVertex.at(v)];
    return result;
}

// A dX = b' - A' X is already solved using the dry mixing matrix.
// Let R_c=1 and R_in=gain. The physical wet constraint gives a rank-one
// correction to each derivative: (f_X*dX_in + f_T*dT - dX_c)/(1-f_X*gain).
inline bool applyReducedCoilSensitivity(const ReducedCoilWater& coil,
        const HumiditySolverContext& ctx, Vertex ac, Vertex inlet,
        int inletTemperatureColumn, int outletTemperatureColumn, Eigen::MatrixXd& sensitivity) {
    if (!coil.wet) return true;
    const int r=ctx.rowByVertex.at(inlet), c=ctx.rowByVertex.at(ac);
    const auto& response=*coil.wet;
    Eigen::RowVectorXd delta=coil.dInX*sensitivity.row(r)-sensitivity.row(c);
    if (inletTemperatureColumn>=0) delta[inletTemperatureColumn]+=coil.dInT;
    if (outletTemperatureColumn>=0) delta[outletTemperatureColumn]+=coil.dOutT;
    delta/=1.-coil.dInX*response.gain;
    sensitivity.noalias()+=(response.response/response.scale)*delta;
    return sensitivity.allFinite();
}

} // namespace core::humidity
