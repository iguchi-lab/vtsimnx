#pragma once

#include "core/humidity/coil_boundary.h"
#include "aircon/aircon_tolerances.h"
#include "core/thermal/moist_transport_jacobian.h"
#include <Eigen/LU>

namespace core::humidity {

using aircon::latent::CoilPartials;

// Chain rule for the positive processed enthalpy duty, using the same
// outlet humidity and partials as the water equation. No new coil law
// or extra perturbation of total heat is needed once f_X is available.
// Heating is passthrough: supplyX=x and supply=CoilPartials{}.
inline CoilPartials coilEnthalpyPartials(double inlet, double outlet, double x,
        double supplyX, double mass, const CoilPartials& supply, bool heating=false) {
    // Use the PTX transport law per unit mass. Apply mass only after
    // eliminating outlet X, preserving cancellation on a dry coil.
    const auto h = thermal_moist_air::linearizeTransport(inlet,x,outlet,supplyX,1.);
    const double sign = heating ? 1. : -1.;
    const double dh = sign*h.dMass;
    if (!(mass >= archenv::DENSITY_DRY_AIR*archenv::FLOW_RATE_MIN && dh > 0.))
        return {0.,0.,0.,0.};
    const double signedMass = sign*mass;
    return {
        signedMass*(h.dSourceT+h.dTargetX*supply.dInT),
        signedMass*(h.dTargetT+h.dTargetX*supply.dOutT),
        signedMass*(h.dSourceX+h.dTargetX*supply.dInX),
        dh+signedMass*h.dTargetX*supply.dMass
    };
}

// A frozen-inlet-X capacity trial needs the forward result and its
// T/mass derivatives only when the capacity row is active. Keep equipment
// evaluation out of the network row assembler; it owns only chain assembly.
struct CoolingCapacityTrial {
    aircon::latent::LatentProcessResult loads;
    CoilPartials heat{0.,0.,0.,0.};
};

inline std::optional<CoolingCapacityTrial> evaluateCoolingCapacityTrial(
        const VertexProperties& node, double inlet, double outlet, double x,
        double mass, bool linearize) {
    if (!(x >= 0.) || !std::isfinite(x)) return {};
    CoolingCapacityTrial result;
    CoilPartials supply;
    result.loads=aircon::latent::evaluateCoolingCoil(node,inlet,outlet,x,mass,true,linearize ? &supply : nullptr);
    if (!linearize) return result;
    auto& heat=result.heat;
    heat=coilEnthalpyPartials(inlet,outlet,x,result.loads.supplyX,mass,supply);
    if (!std::isfinite(heat.dInT) || !std::isfinite(heat.dOutT) || !std::isfinite(heat.dMass)) return {};
    return result;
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
    double prescribedInletX=0.;
    double supplyLimit=std::numeric_limits<double>::infinity();
    int limitColumn=-1;
    double limitSlope=0.;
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
        const int row=ctx.rowIndex(unit.inlet);
        const double inletX=row<0 ? unit.prescribedInletX : x[row];
        const auto& node=graph[unit.unit];
        auto& loads=fleet.loads[k];
        auto& d=fleet.partials[k];
        loads=aircon::latent::evaluateCoolingCoil(node,unit.ti,unit.to,inletX,unit.mass,unit.enthalpy,&d,unit.supplyLimit);
        if (!std::isfinite(d.dInX) || !std::isfinite(d.dInT) ||
            !std::isfinite(d.dOutT) || !std::isfinite(d.dMass)) return false;
        if (!std::isfinite(loads.condensationRateKgPerS) || loads.condensationRateKgPerS<0.) return false;
        residual[k]-=loads.condensationRateKgPerS;
        if (row>=0) fleet.jacobian.row(k)+=unit.mass*(1.-d.dInX)*fleet.response.row(row);
    }
    return residual.allFinite() && fleet.jacobian.allFinite();
}

// Reconstruct the water equation after elimination of the condensate rates.
inline bool waterBalanceWithin(const HumiditySolverContext& ctx, const Eigen::VectorXd& x,
                               const ReducedFleetWater* fleet, double tol) {
    Eigen::VectorXd residual=ctx.matrix*x-ctx.rhs;
    if (fleet) for (std::size_t k=0;k<fleet->units.size();++k)
        residual[ctx.rowAt(fleet->units[k].unit)]+=fleet->loads[k].condensationRateKgPerS;
    return residualWithin(residual.norm(), ctx.rhs.norm(), tol);
}

inline bool acceptedFleetWater(const HumiditySolverContext& ctx, const ReducedFleetWater& fleet,
        const Eigen::VectorXd& x, double tolerance) {
    for (std::size_t k=0;k<fleet.units.size();++k) {
        const auto& unit=fleet.units[k];
        const auto& loads=fleet.loads[k];
        const int row=ctx.rowAt(unit.unit);
        if (std::abs(x[row]-loads.supplyX)>aircon::tol::kSupplyX ||
            !aircon::latent::unsaturatedBeforeAndAfterSerialization(unit.to,x[row])) return false;
    }
    return waterBalanceWithin(ctx,x,&fleet,linearTolerance(tolerance));
}

// X(d + a p) = X(d) - a R p. Restrict the whole Newton segment
// to nonnegative humidity, including nodes downstream of the coils.
inline double feasibleWaterStep(const Eigen::VectorXd& x, const Eigen::VectorXd& decrease) {
    double step = 1.;
    for (Eigen::Index i=0; i<x.size(); ++i)
        if (decrease[i]>x[i]) step=std::min(step,x[i]/decrease[i]);
    return step;
}

inline std::optional<ReducedFleetWater> reduceCoolingFleet(
        const Graph& graph, const HumiditySolverContext& ctx,
        std::vector<CoolingWaterUnit> units, double tolerance,
        std::vector<double>& humidity, const char** failure = nullptr) {
    const auto reject = [failure](const char* reason) -> std::optional<ReducedFleetWater> {
        if (failure) *failure = reason;
        return {};
    };
    const int n=static_cast<int>(units.size());
    if (n<1 || n>ctx.solution.size() || !ctx.solver || !ctx.factorized) return reject("coil_water_system");
    ReducedFleetWater fleet;
    fleet.units=std::move(units);
    fleet.loads.resize(n);
    fleet.partials.resize(n);
    Eigen::MatrixXd impulses=Eigen::MatrixXd::Zero(ctx.solution.size(),n);
    for (int k=0;k<n;++k) {
        auto& u=fleet.units[k];
        if (!(u.mass>1e-8) || ctx.rowIndex(u.unit)<0 ||
            u.inlet>=humidity.size() || u.inlet==u.unit ||
            graph[u.unit].v!=0. || graph[u.unit].moisture_capacity!=0.) return reject("coil_water_topology");
        u.prescribedInletX=humidity[u.inlet];
        if (!std::isfinite(u.prescribedInletX) || u.prescribedInletX<0.) return reject("coil_water_boundary");
        const int row=ctx.rowAt(u.unit);
        if (impulses.row(row).sum()!=0.) return reject("coil_water_duplicate");
        impulses(row,k)=1.;
    }
    if (!ctx.solveSensitivity(impulses,fleet.response,linearTolerance(tolerance))) return reject("coil_water_sensitivity");
    Eigen::VectorXd drain=Eigen::VectorXd::Zero(n), x, residual;
    if (!evaluateFleetWater(graph,ctx,drain,fleet,x,residual)) return reject("coil_water_initial");
    // Local safeguarded Newton, with the same water balance tolerance
    // verified independently at acceptance. No negative condensation.
    // Check the last update too. The budget counts steps, not residual evaluations.
    for (int iter=0; ;++iter) {
        if (residual.lpNorm<Eigen::Infinity>()<=1e-14 &&
            acceptedFleetWater(ctx,fleet,x,tolerance)) {
            for (Vertex v : ctx.updateVertices) humidity[v]=x[ctx.rowAt(v)];
            return fleet;
        }
        if (iter==16) return reject("coil_iteration_limit");
        Eigen::FullPivLU<Eigen::MatrixXd> lu(fleet.jacobian);
        if (!lu.isInvertible()) return reject("coil_water_singular");
        // Project the endpoint once so the line search stays on one segment.
        const Eigen::VectorXd direction=lu.solve(-residual).cwiseMax(-drain);
        const double step=feasibleWaterStep(x,fleet.response*direction);
        bool accepted=false;
        const double previous=residual.norm();
        for (double alpha=step;alpha>=1./4096.;alpha*=.5) {
            Eigen::VectorXd candidate=drain+alpha*direction;
            if (!evaluateFleetWater(graph,ctx,candidate,fleet,x,residual)) continue;
            if (residual.norm()>=previous) continue;
            drain=std::move(candidate);
            accepted=true;
            break;
        }
        if (!accepted) return reject(previous<=1e-14 ? "coil_water_acceptance" : "coil_water_descent");
    }
}

// dD = J^-1 [m(1-f_X)dX_in - m f_T dT + (D/m-m*f_m) dm].
// The same inverse water responses restore every eliminated X derivative.
inline bool applyReducedFleetSensitivity(const ReducedFleetWater& fleet,
        const HumiditySolverContext& ctx, Eigen::MatrixXd& sensitivity,
        const Eigen::MatrixXd* massSensitivity=nullptr, bool fixedTemperature=false) {
    const int n=static_cast<int>(fleet.units.size());
    Eigen::MatrixXd rhs=Eigen::MatrixXd::Zero(n,sensitivity.cols());
    for (int k=0;k<n;++k) {
        const auto& unit=fleet.units[k];
        const auto& d=fleet.partials[k];
        const int row=ctx.rowIndex(unit.inlet);
        if (row>=0) rhs.row(k)=unit.mass*(1.-d.dInX)*sensitivity.row(row);
        if (!fixedTemperature && unit.tiColumn>=0) rhs(k,unit.tiColumn)-=unit.mass*d.dInT;
        if (!fixedTemperature && unit.toColumn>=0) rhs(k,unit.toColumn)-=unit.mass*d.dOutT;
        const auto& loads=fleet.loads[k];
        if (!fixedTemperature && unit.limitColumn>=0 && loads.saturationLimited &&
            unit.supplyLimit==loads.supplyXUpperBound && loads.supplyX==unit.supplyLimit)
            rhs(k,unit.limitColumn)-=unit.mass*unit.limitSlope;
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
