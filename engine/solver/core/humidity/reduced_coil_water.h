#pragma once

#include "core/humidity/coil_boundary.h"
#include "aircon/aircon_tolerances.h"
#include <Eigen/LU>

namespace core::humidity {

inline aircon::latent::LatentProcessResult evaluateReducedCoil(
        const VertexProperties& node, double inlet, double outlet,
        double x, double mass, bool enthalpy=true) {
    AirconValidationData data{};
    data.indoorTemp = inlet;
    data.airconTemp = outlet;
    data.indoorX = x;
    data.setTemp = node.current_pre_temp;
    // Same sensible input to the forward coil as calculateHeatCapacity.
    const double sensible = mass * archenv::SPECIFIC_HEAT_AIR * std::max(0.,inlet-outlet);
    return aircon::latent::estimateLatentProcess(data,OperationMode::Cooling,sensible,
                        mass/archenv::DENSITY_DRY_AIR,node,enthalpy);
}

struct CoilPartials {
    double dInT=0., dOutT=0., dInX=1., dMass=0.;
};

// The local condensate iteration needs only the inlet humidity derivative.
// Temperature and mass derivatives are required once, at its accepted root.
inline bool coilHumidityPartial(CoilPartials& result, const VertexProperties& node,
        double inlet, double outlet, double x, double mass, bool enthalpy=true) {
    const double hX = std::min(1e-8,.25*x);
    if (!(hX>0.)) return false;
    result.dInX=(evaluateReducedCoil(node,inlet,outlet,x+hX,mass,enthalpy).supplyX-
                 evaluateReducedCoil(node,inlet,outlet,x-hX,mass,enthalpy).supplyX)/(2*hX);
    return std::isfinite(result.dInX);
}

inline bool coilThermalMassPartials(CoilPartials& result, const VertexProperties& node,
        double inlet, double outlet, double x, double mass, bool variableMass, bool enthalpy=true) {
    // Differentiate the same forward equipment model, including its actual
    // saturation/coil laws. Do not duplicate the physical coil equations.
    constexpr double hT = 1e-5;
    auto supply = [&](double ti,double to,double m) {
        return evaluateReducedCoil(node,ti,to,x,m,enthalpy).supplyX;
    };
    result.dInT=(supply(inlet+hT,outlet,mass)-supply(inlet-hT,outlet,mass))/(2*hT);
    result.dOutT=(supply(inlet,outlet+hT,mass)-supply(inlet,outlet-hT,mass))/(2*hT);
    if (variableMass) {
        const double hm=std::min(1e-5,.25*mass);
        if (!(hm>0.)) return false;
        result.dMass=(supply(inlet,outlet,mass+hm)-supply(inlet,outlet,mass-hm))/(2*hm);
    }
    return std::isfinite(result.dInT) && std::isfinite(result.dOutT) &&
           std::isfinite(result.dMass);
}

// All coefficients refer to the same current P/T iterate and existing
// massless dry mixing rows. Direct-return circulation is fixed; duct
// circulation varies with pressure even when the fan setting is fixed.
struct CoolingWaterUnit {
    Vertex unit, inlet;
    double ti, to, mass;
    int tiColumn, toColumn;
    bool variableMass=false;
    bool enthalpy=true;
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
inline double fleetInletHumidity(const Graph& graph, const HumiditySolverContext& ctx,
        const CoolingWaterUnit& unit, const Eigen::VectorXd& x) {
    const auto it=ctx.rowByVertex.find(unit.inlet);
    return it==ctx.rowByVertex.end() ? graph[unit.inlet].current_x : x[it->second];
}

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
        const auto row=ctx.rowByVertex.find(unit.inlet);
        const double xi=fleetInletHumidity(graph,ctx,unit,x);
        if (!std::isfinite(xi) || xi<0.) return false;
        const auto& node=graph[unit.unit];
        auto& loads=fleet.loads[k];
        auto& d=fleet.partials[k];
        loads=evaluateReducedCoil(node,unit.ti,unit.to,xi,unit.mass,unit.enthalpy);
        d=CoilPartials{};
        if (row!=ctx.rowByVertex.end() && loads.condensationRateKgPerS>0. &&
            !coilHumidityPartial(d,node,unit.ti,unit.to,xi,unit.mass,unit.enthalpy)) return false;
        if (!std::isfinite(loads.condensationRateKgPerS) || loads.condensationRateKgPerS<0.) return false;
        residual[k]-=loads.condensationRateKgPerS;
        if (row!=ctx.rowByVertex.end())
            fleet.jacobian.row(k)+=unit.mass*(1.-d.dInX)*fleet.response.row(row->second);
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
    if (n<1 || n>ctx.solution.size() || !ctx.solver || !ctx.factorized) return {};
    ReducedFleetWater fleet;
    fleet.units=units;
    fleet.loads.resize(n);
    fleet.partials.resize(n);
    Eigen::MatrixXd impulses=Eigen::MatrixXd::Zero(ctx.solution.size(),n);
    for (int k=0;k<n;++k) {
        const auto& u=units[k];
        if (!(u.mass>1e-8) || !ctx.rowByVertex.count(u.unit) ||
            (!ctx.rowByVertex.count(u.inlet) && graph[u.inlet].calc_x) || u.inlet==u.unit ||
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
            // Only the final equilibrium needs cross-derivatives for P/T.
            // Delay them until acceptance, with no change to either residual
            // criterion or the finite-difference steps.
            for (int k=0;k<n;++k) {
                const auto& unit=units[k];
                if (fleet.loads[k].condensationRateKgPerS>0. &&
                    !coilThermalMassPartials(fleet.partials[k],graph[unit.unit],
                        unit.ti,unit.to,fleetInletHumidity(graph,ctx,unit,x),unit.mass,
                        unit.variableMass,unit.enthalpy)) return {};
            }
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

// dD = J^-1 [m(1-f_X)dX_in - m f_T dT + (D/m-m*f_m) dm].
// The same inverse water responses restore every eliminated X derivative.
inline bool applyReducedFleetSensitivity(const ReducedFleetWater& fleet,
        const HumiditySolverContext& ctx, Eigen::MatrixXd& sensitivity,
        const Eigen::MatrixXd* massSensitivity=nullptr) {
    const int n=static_cast<int>(fleet.units.size());
    Eigen::MatrixXd rhs(n,sensitivity.cols());
    for (int k=0;k<n;++k) {
        const auto& unit=fleet.units[k];
        const auto& d=fleet.partials[k];
        const auto inlet=ctx.rowByVertex.find(unit.inlet);
        rhs.row(k).setZero();
        if (inlet!=ctx.rowByVertex.end())
            rhs.row(k)=unit.mass*(1.-d.dInX)*sensitivity.row(inlet->second);
        if (unit.tiColumn>=0) rhs(k,unit.tiColumn)-=unit.mass*d.dInT;
        if (unit.toColumn>=0) rhs(k,unit.toColumn)-=unit.mass*d.dOutT;
        if (unit.variableMass) {
            if (!massSensitivity || massSensitivity->rows()!=n ||
                massSensitivity->cols()!=sensitivity.cols()) return false;
            const double partial=fleet.loads[k].condensationRateKgPerS/unit.mass-unit.mass*d.dMass;
            rhs.row(k)+=partial*massSensitivity->row(k);
        }
    }
    Eigen::FullPivLU<Eigen::MatrixXd> lu(fleet.jacobian);
    if (!lu.isInvertible()) return false;
    const Eigen::MatrixXd correction=lu.solve(rhs);
    if (!correction.allFinite()) return false;
    sensitivity.noalias()-=fleet.response*correction;
    return sensitivity.allFinite();
}

} // namespace core::humidity
