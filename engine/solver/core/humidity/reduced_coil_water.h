#pragma once

#include "core/humidity/coil_boundary.h"
#include "aircon/aircon_tolerances.h"
#include <Eigen/LU>

namespace core::humidity {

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

struct CoilPartials {
    double dInT=0., dOutT=0., dInX=1.;
};

inline bool coilPartialDerivatives(CoilPartials& result, const VertexProperties& node,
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

// All coefficients refer to the same current P/T iterate and existing
// massless dry mixing rows. Airflow is fixed for these direct-return units.
struct CoolingWaterUnit {
    Vertex unit, inlet;
    double ti, to, mass;
    int tiColumn, toColumn;
};

struct ReducedFleetWater {
    std::vector<CoolingWaterUnit> units;
    std::vector<aircon::latent::LatentProcessResult> loads;
    std::vector<CoilPartials> partials;
    Eigen::MatrixXd response, jacobian;
};

// A X = b - E d. Here d>=0 is the condensate in kg/s and E contains
// one unit impulse per massless coil row. Reuse the existing sparse
// factor for every column, then solve only the small equipment system.
inline bool evaluateFleetWater(const Graph& graph, const HumiditySolverContext& ctx,
        const Eigen::VectorXd& drain, ReducedFleetWater& fleet,
        Eigen::VectorXd& x, Eigen::VectorXd& residual) {
    x=ctx.solution-fleet.response*drain;
    if (!x.allFinite() || x.minCoeff()<0.) return false;
    const int n=static_cast<int>(fleet.units.size());
    fleet.jacobian=Eigen::MatrixXd::Identity(n,n);
    residual=drain;
    for (int k=0;k<n;++k) {
        const auto& unit=fleet.units[k];
        const int row=ctx.rowByVertex.at(unit.inlet);
        const auto& node=graph[unit.unit];
        auto& loads=fleet.loads[k];
        auto& d=fleet.partials[k];
        loads=evaluateReducedCoil(node,unit.ti,unit.to,x[row],unit.mass);
        d=CoilPartials{};
        if (loads.condensationRateKgPerS>0. &&
            !coilPartialDerivatives(d,node,unit.ti,unit.to,x[row],unit.mass)) return false;
        if (!std::isfinite(loads.condensationRateKgPerS) || loads.condensationRateKgPerS<0.) return false;
        residual[k]-=loads.condensationRateKgPerS;
        fleet.jacobian.row(k)+=unit.mass*(1.-d.dInX)*fleet.response.row(row);
    }
    return residual.allFinite() && fleet.jacobian.allFinite();
}

inline bool acceptedFleetWater(const HumiditySolverContext& ctx, const ReducedFleetWater& fleet,
        const Eigen::VectorXd& x, double tolerance) {
    Eigen::VectorXd residual=ctx.matrix*x-ctx.rhs;
    for (std::size_t k=0;k<fleet.units.size();++k) {
        const auto& unit=fleet.units[k];
        const auto& loads=fleet.loads[k];
        const int row=ctx.rowByVertex.at(unit.unit);
        if (std::abs(x[row]-loads.supplyX)>aircon::tol::kSupplyX ||
            !aircon::latent::unsaturatedBeforeAndAfterSerialization(unit.to,x[row])) return false;
        residual[row]+=loads.condensationRateKgPerS;
    }
    const double norm=ctx.rhs.norm();
    const double tol=tolerance>0. ? tolerance : 1e-9;
    return residual.allFinite() && residual.norm()<=(norm>0. ? tol*norm : tol);
}

inline std::optional<ReducedFleetWater> reduceCoolingFleet(
        const Graph& graph, const HumiditySolverContext& ctx,
        const std::vector<CoolingWaterUnit>& units, double tolerance,
        std::vector<double>& humidity) {
    const int n=static_cast<int>(units.size());
    if (n<1 || n>4 || !ctx.solver || !ctx.factorized) return {};
    ReducedFleetWater fleet;
    fleet.units=units;
    fleet.loads.resize(n);
    fleet.partials.resize(n);
    Eigen::MatrixXd impulses=Eigen::MatrixXd::Zero(ctx.solution.size(),n);
    for (int k=0;k<n;++k) {
        const auto& u=units[k];
        if (!(u.mass>1e-8) || !ctx.rowByVertex.count(u.unit) ||
            !ctx.rowByVertex.count(u.inlet) || u.inlet==u.unit ||
            graph[u.unit].v!=0. || graph[u.unit].moisture_capacity!=0.) return {};
        const int row=ctx.rowByVertex.at(u.unit);
        if (impulses.row(row).sum()!=0.) return {};
        impulses(row,k)=1.;
    }
    fleet.response=ctx.solver->solve(impulses);
    if (ctx.solver->info()!=Eigen::Success || !fleet.response.allFinite()) return {};
    Eigen::VectorXd drain=Eigen::VectorXd::Zero(n), x, residual;
    if (!evaluateFleetWater(graph,ctx,drain,fleet,x,residual)) return {};
    // Local safeguarded Newton, with the same water balance tolerance
    // verified independently at acceptance. No negative condensation.
    for (int iter=0;iter<16;++iter) {
        if (residual.lpNorm<Eigen::Infinity>()<=1e-14 &&
            acceptedFleetWater(ctx,fleet,x,tolerance)) {
            for (Vertex v : ctx.updateVertices) humidity[v]=x[ctx.rowByVertex.at(v)];
            return fleet;
        }
        Eigen::FullPivLU<Eigen::MatrixXd> lu(fleet.jacobian);
        if (!lu.isInvertible()) return {};
        const Eigen::VectorXd direction=lu.solve(-residual);
        bool accepted=false;
        const double previous=residual.norm();
        for (double alpha=1.;alpha>=1./4096.;alpha*=.5) {
            Eigen::VectorXd candidate=drain+alpha*direction;
            // A coil which becomes dry can release its drain exactly.
            candidate=candidate.cwiseMax(0.);
            if (!evaluateFleetWater(graph,ctx,candidate,fleet,x,residual)) continue;
            if (residual.norm()>=previous) continue;
            drain=std::move(candidate);
            accepted=true;
            break;
        }
        if (!accepted) return {};
    }
    return {};
}

// With fixed mass flow dD = J^-1 [m(1-f_X)dX_in - m f_T dT].
// The same inverse water responses restore every eliminated X derivative.
inline bool applyReducedFleetSensitivity(const ReducedFleetWater& fleet,
        const HumiditySolverContext& ctx, Eigen::MatrixXd& sensitivity) {
    const int n=static_cast<int>(fleet.units.size());
    Eigen::MatrixXd rhs(n,sensitivity.cols());
    for (int k=0;k<n;++k) {
        const auto& unit=fleet.units[k];
        const auto& d=fleet.partials[k];
        rhs.row(k)=unit.mass*(1.-d.dInX)*sensitivity.row(ctx.rowByVertex.at(unit.inlet));
        if (unit.tiColumn>=0) rhs(k,unit.tiColumn)-=unit.mass*d.dInT;
        if (unit.toColumn>=0) rhs(k,unit.toColumn)-=unit.mass*d.dOutT;
    }
    Eigen::FullPivLU<Eigen::MatrixXd> lu(fleet.jacobian);
    if (!lu.isInvertible()) return false;
    const Eigen::MatrixXd correction=lu.solve(rhs);
    if (!correction.allFinite()) return false;
    sensitivity.noalias()-=fleet.response*correction;
    return sensitivity.allFinite();
}

} // namespace core::humidity
