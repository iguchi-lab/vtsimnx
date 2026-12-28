#pragma once

#include "core/coupled_balance.h"
#include "aircon/aircon_saturation.h"
#include "hrv/hrv_controller.h"

namespace coupled_solver {
namespace {

struct Recovery {
    Vertex target, inlet, other, reverseInlet;
    double eta, etaX;
    Vertex supply;
    bool exhaust;
    MassTerms own, opposite;
};
bool bindRecovery(const Graph& vg, const Graph& tg, const ThermalNetwork& net,
                  Vertex v, bool withWater, std::vector<bool>& extra, std::vector<Recovery>& recovery) {
    const auto& keys = net.getKeyToVertex();
    const auto& unit = tg[v];
    if (unit.calc_t || extra[v]) return false;
    auto oa = keys.find(unit.outside_node), ra = keys.find(unit.in_node);
    if (oa == keys.end() || ra == keys.end()) return false;
    const auto params = hrv::readParams(unit);
    extra[v] = true;
    auto sa = keys.find(unit.set_node);
    auto exhaustOut = keys.find(params.exhaust_out);
    if (sa == keys.end()) sa = ra;
    if (exhaustOut == keys.end()) exhaustOut = oa;
    auto supplyTerms = massTerms(vg, unit.outside_node,unit.key);
    auto exhaustTerms = massTerms(vg, unit.in_node,params.exhaust_node);
    if (withWater && params.exhaust_node.empty()) return false;
    recovery.push_back({v,oa->second,ra->second,sa->second,params.eta_t,params.eta_x,v,false,supplyTerms,exhaustTerms});
    if (!params.exhaust_node.empty()) {
        auto ea = keys.find(params.exhaust_node);
        if (ea == keys.end() || extra[ea->second] || tg[ea->second].calc_t) return false;
        extra[ea->second] = true;
        recovery.push_back({ea->second,ra->second,oa->second,exhaustOut->second,
                            params.eta_t,params.eta_x,v,true,exhaustTerms,supplyTerms});
    }
    return true;
}

struct RecoveryEquation {
    double residual;
    hrv::AirState dDry, dOutlet;
};
static RecoveryEquation wetEquation(hrv::AirState dry, hrv::AirState outlet, bool wet) {
    if (!wet) return {outlet.t-dry.t,{-1.,0.},{1.,0.}};
    const auto e=hrv::liquidEnergyRow(dry,outlet);
    // Fixed temperature boundary rows have units K. Use the existing
    // reference heat capacity to express the new energy row in K too.
    constexpr double cp=archenv::SPECIFIC_HEAT_AIR;
    return {e.residual/cp,{e.dDry.t/cp,e.dDry.x/cp},{e.dOutlet.t/cp,e.dOutlet.x/cp}};
}

// Supply and exhaust share a phase set. Both assembly and the independent
// outlet check read this candidate only and never commit a trial state.
struct RecoveryRows {
    const std::vector<Recovery>& recovery;
    PressureRows flow;
    MoistHeatRows heat;
    bool enthalpy;

    bool addRecoveryHumidityRows(const Evaluation& ev) const {
        auto& terms = heat.water->terms;
        for (const auto& r : recovery) {
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto fraction = hrv::recoveryFraction(own,other,r.etaX);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            if (!terms.addRecoveryRow(heat.tg,r.target,inlet,r.other,fraction.value)) return false;
        }
        return true;
    }

    double recoveryTemperatureAt(const Vec& y, Vertex v) const {
        const int t=heat.plan.row[v];
        return t>=0 ? y[heat.np+t] : heat.tg[v].current_t;
    }

    template<class Temperature>
    hrv::DryOutletRow forwardDryRow(const Recovery& r, const Evaluation& ev,
                                    Temperature temperature) const {
        const auto oa=r.exhaust ? r.other : r.inlet;
        const auto ra=r.exhaust ? r.inlet : r.other;
        const double own=mass(r.own,ev), other=mass(r.opposite,ev);
        const auto rows=hrv::dryRecoveryRows({temperature(oa),ev.humidity[oa]},
            {temperature(ra),ev.humidity[ra]},r.exhaust ? other : own,
            r.exhaust ? own : other,r.eta,r.etaX);
        return r.exhaust ? rows.exhaust : rows.supply;
    }

    bool recoveryPhaseSet(const Vec& y, const Evaluation& ev, std::vector<bool>& wet) const {
        wet.assign(recovery.size(),false);
        if (!enthalpy) return true;
        const auto temperature=[&](Vertex v){return recoveryTemperatureAt(y,v);};
        for (std::size_t k=0;k<recovery.size();++k) {
            const auto& r=recovery[k];
            if (!(mass(r.own,ev)>0. && mass(r.opposite,ev)>0.)) continue;
            const auto dry=forwardDryRow(r,ev,temperature).state;
            if (!std::isfinite(dry.t) || !std::isfinite(dry.x) || dry.x<0.) return false;
            if (aircon::latent::unsaturatedBeforeAndAfterSerialization(dry.t,dry.x)) continue;
            // Only liquid water above freezing. A phase trial may not
            // introduce a new frost model or accept an invalid boundary.
            if (dry.t<=0.) {
                const auto eq=hrv::equilibrateLiquid(dry);
                if (eq.unsupportedFrozen || !(eq.liquid>0.) || !(eq.air.t>0.)) return false;
            }
            wet[k]=true;
        }
        return true;
    }

    bool recoveryFixedHumidity(const Vec& y, const Evaluation& ev,
                               std::unordered_map<Vertex,double>& fixed) const {
        fixed.clear();
        for (std::size_t k=0;k<recovery.size();++k) {
            if (!ev.wetRecovery[k]) continue;
            const auto v=recovery[k].target;
            const double t=recoveryTemperatureAt(y,v);
            if (!(t>0.)) return false;
            const double bound=aircon::latent::saturationHumidityUpperBound(t);
            if (!std::isfinite(bound) || bound<0.) return false;
            fixed.emplace(v,bound);
        }
        return true;
    }

    bool addRecoveryHumiditySensitivity(const Vec& y, const Evaluation& ev, Mat& rhs) const {
        const auto& ctx = heat.water->network.humiditySolverContext();
        for (std::size_t k=0;k<recovery.size();++k) {
            const auto& r=recovery[k];
            if (ev.wetRecovery[k]) {
                const int i=ctx.rowAt(r.target);
                const int t=heat.plan.row[r.target];
                const double temp=y[heat.np+t];
                if (!(temp>0.)) return false;
                const double d=aircon::latent::saturationHumidityUpperBoundSlope(temp);
                if (!std::isfinite(d)) return false;
                rhs(i,heat.np+t)=d;
                continue;
            }
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto fraction = hrv::recoveryFraction(own,other,r.etaX);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            const auto blend = hrv::recoveryBlend(ev.humidity[inlet],ev.humidity[r.other],fraction);
            const int i = ctx.rowAt(r.target);
            flow.addMassColumns(rhs,i,r.own,blend.dOwnMass,ev);
            flow.addMassColumns(rhs,i,r.opposite,blend.dOtherMass,ev);
        }
        return true;
    }

    struct RecoveryTemperature {
        double value=0., dOwn=0., dOther=0.;
        std::array<std::pair<Vertex,double>,3> t{}, x{};
    };

    // One boundary law for the Newton residual, analytic Jacobian, and
    // reconstructed full-network residual. Exhaust energy depends on
    // both outlet states when moist enthalpy is enabled.
    template<class Temperature>
    RecoveryTemperature recoveryTemperature(const Recovery& r, const Evaluation& ev,
                                             Temperature temperature) const {
        const double own = mass(r.own,ev), other = mass(r.opposite,ev);
        const auto fraction = hrv::recoveryFraction(own,other,r.eta);
        RecoveryTemperature result;
        if (enthalpy && r.exhaust && own > 0. && other > 0.) {
            const auto xe = hrv::recoveryFraction(own,other,r.etaX);
            const hrv::AirState oa{temperature(r.other),ev.humidity[r.other]};
            const hrv::AirState ra{temperature(r.inlet),ev.humidity[r.inlet]};
            const auto e = hrv::moistExhaustTemperature(oa,ra,temperature(r.supply),
                                                       ev.humidity[r.target],fraction,xe);
            result.value=e.temperature;
            result.dOwn=e.dOwnMass;
            result.dOther=e.dOtherMass;
            result.t={{{r.other,e.dOutdoor.t},{r.inlet,e.dReturn.t},{r.supply,e.dSupplyT}}};
            result.x={{{r.other,e.dOutdoor.x},{r.inlet,e.dReturn.x},{r.target,e.dExhaustX}}};
        } else {
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            const auto blend = hrv::recoveryBlend(temperature(inlet),temperature(r.other),fraction);
            result.value=blend.value;
            result.dOwn=blend.dOwnMass;
            result.dOther=blend.dOtherMass;
            result.t={{{inlet,blend.dInlet},{r.other,blend.dOther},{inlet,0.}}};
        }
        return result;
    }

    bool wetPair(const Evaluation& ev, std::size_t k) const {
        return !ev.wetRecovery.empty() &&
               (ev.wetRecovery[k] || ev.wetRecovery[k^1u]);
    }

    void addWetRecoveryRow(const Vec& y, Evaluation& out, const Mat* sensitivity,
                           std::size_t k) const {
        const auto& r=recovery[k];
        const auto oa=r.exhaust ? r.other : r.inlet;
        const auto ra=r.exhaust ? r.inlet : r.other;
        const auto i=heat.plan.row[r.target];
        const auto temperature=[&](Vertex v){return recoveryTemperatureAt(y,v);};
        const auto dry=forwardDryRow(r,out,temperature);
        const auto equation=wetEquation(dry.state,{y[heat.np+i],out.humidity[r.target]},out.wetRecovery[k]);
        auto chain=[&](hrv::AirState d){return equation.dDry.t*d.t+equation.dDry.x*d.x;};
        // Replace the identity outlet-temperature row, not any room balance.
        out.residual[heat.np+i]+=equation.residual-y[heat.np+i];
        out.frozen(i,i)+=equation.dOutlet.t-1.;
        auto addT=[&](Vertex v,hrv::AirState d) {
            const int t=heat.plan.row[v];
            if (t>=0) out.frozen(i,t)+=chain(d);
        };
        addT(oa,dry.dOutdoorT);
        addT(ra,dry.dReturnT);
        heat.addReducedHumidityColumn(out,sensitivity,heat.np+i,oa,chain(dry.dOutdoorX));
        heat.addReducedHumidityColumn(out,sensitivity,heat.np+i,ra,chain(dry.dReturnX));
        heat.addReducedHumidityColumn(out,sensitivity,heat.np+i,r.target,equation.dOutlet.x);
        flow.addMassColumns(out.jac,heat.np+i,r.own,chain(r.exhaust ? dry.dExhaustMass : dry.dSupplyMass),out,sensitivity);
        flow.addMassColumns(out.jac,heat.np+i,r.opposite,chain(r.exhaust ? dry.dSupplyMass : dry.dExhaustMass),out,sensitivity);
    }

    void addRecoveryRows(const Vec& y, Evaluation& out, const Mat* sensitivity=nullptr) const {
        for (std::size_t k=0;k<recovery.size();++k) {
            if (wetPair(out,k)) {
                addWetRecoveryRow(y,out,sensitivity,k);
                continue;
            }
            const auto& r=recovery[k];
            const int i = heat.plan.row[r.target];
            auto temperature = [&](Vertex v) {
                const int t = heat.plan.row[v];
                return t >= 0 ? y[heat.np+t] : heat.tg[v].current_t;
            };
            const auto boundaryState = recoveryTemperature(r,out,temperature);
            out.residual[heat.np+i] -= boundaryState.value;
            for (const auto& [v,coeff] : boundaryState.t) {
                const int t = heat.plan.row[v];
                if (t >= 0) out.frozen(i,t) -= coeff;
            }
            for (const auto& [v,coeff] : boundaryState.x)
                heat.addReducedHumidityColumn(out,sensitivity,heat.np+i,v,-coeff);
            flow.addMassColumns(out.jac,heat.np+i,r.own,-boundaryState.dOwn,out,sensitivity);
            flow.addMassColumns(out.jac,heat.np+i,r.opposite,-boundaryState.dOther,out,sensitivity);
        }
    }

    bool checkOutlets(const std::vector<double>& x, const Evaluation& ev,
                      std::vector<double>& residual, Result& result) const {
        result.wetRecoveryRows=0;
        for (std::size_t k=0;k<recovery.size();++k) {
            const auto& r=recovery[k];
            auto temperature = [&](Vertex v) {
                const int t = heat.plan.row[v];
                return t >= 0 ? x[t] : heat.tg[v].current_t;
            };
            const int i=heat.plan.row[r.target];
            if (wetPair(ev,k)) {
                const auto dry=forwardDryRow(r,ev,temperature);
                const hrv::AirState outlet{temperature(r.target),ev.humidity[r.target]};
                const bool wet=ev.wetRecovery[k];
                const auto eq=hrv::equilibrateLiquid(dry.state);
                // Independent forward phase reconstruction, no commit on
                // phase mismatch, negative drain or unsupported frost.
                if (eq.unsupportedFrozen || (eq.liquid>0.)!=wet ||
                    (wet && (!(outlet.t>0.) || dry.state.x<outlet.x)) ||
                    std::abs(outlet.t-eq.air.t)>heatTol ||
                    std::abs(outlet.x-eq.air.x)>heat.water->tolerance) return false;
                residual[i]+=wetEquation(dry.state,outlet,wet).residual-outlet.t;
                result.wetRecoveryRows+=static_cast<int>(wet);
            } else residual[i]-=recoveryTemperature(r,ev,temperature).value;
            if (heat.water && !aircon::latent::unsaturatedBeforeAndAfterSerialization(
                    temperature(r.target),ev.humidity[r.target])) return false;
        }
        return true;
    }
};

} // namespace
} // namespace coupled_solver
