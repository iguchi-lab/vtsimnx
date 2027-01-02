#pragma once

#include "core/coupled_solver.h"
#include "core/coupled_assembly.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/material_phase.h"
#include "aircon/aircon_latent.h"

namespace coupled_solver {
namespace {
using Assembly = ThermalSolverLinearDirect::detail::CoupledAssembly;
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
constexpr double massTol = 1e-9, heatTol = 1e-5;

struct Evaluation {
    explicit Evaluation(Eigen::Index size, const Mat& thermal = {})
        : residual(Vec::Zero(size)), jac(Mat::Zero(size,size)), frozen(thermal) {}

    Vec residual;
    Mat jac, frozen;
    // Only the evaluation paired with the accepted iterate reaches checkFull.
    // Keep branch order, including parallel and reverse-flow branches.
    std::vector<Flow> flows;
    double mass = 0., heat = 0.;
    const char* assemblyFailure = nullptr;
    bool checkAssembly(bool success, const char* reason) {
        if (!success) assemblyFailure = reason;
        return success;
    }
    double coilHeat = 0.;
    bool coolingFeasible = true;
    bool provisionalTemperature = false;
    aircon::latent::LatentProcessResult coolingLoads{};
    std::vector<double> humidity; // local, never committed during line search
    std::vector<bool> wetRecovery; // phase set local to this candidate
    std::vector<aircon::latent::LatentProcessResult> reducedCoolingLoads;
    double humidityAt(const Graph& tg, Vertex v) const {
        return humidity.empty() ? tg[v].current_x : humidity[v];
    }

    double norm() const { return std::max(mass / massTol, heat / heatTol); }
    bool converged(const SimulationConstants& constants) const {
        return norm() <= 1. &&
            mass <= constants.ventilationTolerance * archenv::DENSITY_DRY_AIR &&
            heat <= effectiveThermalBalanceToleranceW(constants);
    }
};

struct ReducedHumidity {
    std::unique_ptr<HumidityNetwork> scratch;
    HumidityNetwork& network;
    HumidityNetworkTerms& terms;
    std::vector<double>& base; // fixed boundary values shared by all candidates of this trial
    std::vector<double> storage;
    std::vector<unsigned char> mixing;
    double dt, tolerance;
    bool densityDependent;
    const std::vector<double>* appliedPhaseHeat = nullptr;
    ConstNodeStateView view;
    ReducedHumidity(ThermalNetwork& thermal, const SimulationConstants& constants,
                    HumidityNetwork* existing)
        : scratch(existing ? nullptr : std::make_unique<HumidityNetwork>()),
          network(existing ? *existing : *scratch), terms(network.termsBuffer()),
          base(network.humiditySolverContext().xIterate),
          dt(constants.timestep), tolerance(constants.humiditySolverTolerance),
          densityDependent(constants.ventilationMoistDensity), view(static_cast<const ThermalNetwork&>(thermal).nodeStateView()) {}

    // Only physical water balances receive transport forcing. Boundary
    // and held rows have their own constraint derivatives.
    int transportRow(Vertex v) const {
        const auto& ctx=network.humiditySolverContext();
        return terms.boundaryMix.count(v) || ctx.fixedHumidityVertices.count(v)
            ? -1 : ctx.rowIndex(v);
    }
    // For a pressure-unknown row, adding/subtracting X_i times the
    // air balance leaves the converged water equation unchanged.
    // Pure mixing rows always use their physical positive inflow, even
    // at trace flow. For storage and source rows only select a larger
    // diagonal beyond the pressure tolerance.
    void prepareMixingRows(const Graph& vg, const Graph& tg, const Assembly& plan) {
        mixing.assign(tg.vertexCount(),false);
        for (auto v : vg.vertices()) {
            if (plan.pi[v]<0) continue;
            const auto i=plan.thermalIndex[v];
            if (terms.inflow[i].empty() || terms.boundaryMix.count(i)) continue;
            double incoming=0.;
            for (const auto& link : terms.inflow[i]) incoming+=link.second;
            const bool pureMixing=!(tg[i].effectiveMoistureCapacity()>0.) &&
                terms.moistureLinks[i].empty() && !terms.genByVertex.count(i);
            // A storage-free mixing row is exact in the inflow basis even
            // with a small pressure defect. This also keeps trace-flow
            // humidity bounded between its physical inlet values.
            if (!pureMixing && incoming<=terms.outSum[i]+massTol) continue;
            mixing[i]=true;
            terms.outSum[i]=incoming;
        }
    }

    double storageCorrection(Vertex v, double t, const Evaluation& ev) const {
        const double hx=archenv::vapor_enthalpy(t);
        return storage[v]*(ev.humidity[v]-base[v])*hx;
    }
};

using MassTerms = std::vector<std::pair<std::size_t,double>>;
MassTerms massTerms(const Graph& vg, const std::string& from, const std::string& to, bool netFlow=true) {
    MassTerms terms;
    std::size_t k = 0;
    for (auto e : vg.edges()) {
        const auto& a = vg[vg.source(e)].key;
        const auto& b = vg[vg.target(e)].key;
        if (a == from && b == to) terms.emplace_back(k,1.);
        else if (netFlow && a == to && b == from) terms.emplace_back(k,-1.);
        ++k;
    }
    return terms;
}

// A direct return and supply share both endpoints. Only the intake
// contributes to the coil mass, while recovery uses signed net flow.
MassTerms coilIntake(const Graph& vg, const std::string& from, const std::string& to) {
    return massTerms(vg,from,to,false);
}

static double mass(const MassTerms& terms, const Evaluation& ev) {
    double m = 0.;
    for (const auto& [k,sign] : terms) m += sign * ev.flows[k].mass;
    return m;
}

// Non-owning view of one candidate. Only the optional fan column
// depends on equipment. Pressure initialization uses the same rows as PTX.
struct PressureRows {
    const Graph& vg;
    const Assembly& plan;
    int np, nt;
    const Edge* fan;
    const ReducedHumidity* water;
    const std::vector<std::pair<int,double>>& gauges;
    int unknownCount() const { return np+nt+(fan ? 2 : 0); }

    void addFlowColumns(Mat& jac, int row, std::size_t k, double factor,
                        const Evaluation& ev, const Mat* sensitivity=nullptr) const {
        const auto [a,b] = plan.ventilationLinks[k];
        const auto& f = ev.flows[k];
        addPressureColumns(jac,row,k,factor,ev);
        if (plan.ti[a] >= 0) jac(row,np+plan.ti[a]) += factor*f.ts;
        if (plan.ti[b] >= 0) jac(row,np+plan.ti[b]) += factor*f.tt;
        if (fan && f.speed!=0.) jac(row,np+nt+1) += factor*f.speed;
        if (!water || !water->densityDependent) return;
        // Water rows carry independent X columns until elimination. Heat
        // rows use the resulting total derivative dX/d(P,T).
        const auto& ctx=water->network.humiditySolverContext();
        auto addX=[&](Vertex v,double derivative) {
            if (derivative==0.) return;
            const int r=ctx.rowIndex(plan.thermalIndex[v]);
            if (r<0) return;
            const double d=factor*derivative;
            if (sensitivity) jac.row(row)+=d*sensitivity->row(r);
            else jac(row,unknownCount()+r)+=d;
        };
        addX(a,f.xs);
        addX(b,f.xt);
    }

    void addMassColumns(Mat& jac, int row, const MassTerms& terms,
                        double factor, const Evaluation& ev, const Mat* sensitivity=nullptr) const {
        if (factor==0.) return;
        for (const auto& [k,sign] : terms) addFlowColumns(jac,row,k,factor*sign,ev,sensitivity);
    }

    void addPressureColumns(Mat& jac, int row, std::size_t k, double factor, const Evaluation& ev) const {
        const auto [a,b] = plan.ventilationLinks[k];
        const auto& f = ev.flows[k];
        if (plan.pi[a] >= 0) jac(row,plan.pi[a]) += factor*f.dp;
        if (plan.pi[b] >= 0) jac(row,plan.pi[b]) -= factor*f.dp;
    }

    // Use the same incidence signs for residual, pressure seed and PT(X).
    // A stagnant branch can still have a nonzero pressure slope.
    template<class Add>
    void airBalanceRows(Vertex a, Vertex b, Add add) const {
        if (plan.pi[a]>=0) add(plan.pi[a], 1.);
        if (plan.pi[b]>=0) add(plan.pi[b],-1.);
    }

    double ventilationTemperature(const Vec& y, Vertex v) const {
        return plan.ti[v]>=0 ? y[np+plan.ti[v]] : vg[v].current_t;
    }

    static bool validWaterFlow(const Flow& f) {
        return std::isfinite(f.volume) && std::isfinite(f.mass) && std::isfinite(f.dp) &&
            std::isfinite(f.ts) && std::isfinite(f.tt) && std::isfinite(f.xs) && std::isfinite(f.xt) &&
            f.ratio>0. && std::isfinite(f.ratio) && std::isfinite(f.speed);
    }

    static Flow prescribedFlow(const EdgeProperties& e) {
        // Keep the prescribed transport state when pressure is disabled.
        Flow f{e.flow_rate, archenv::DENSITY_DRY_AIR * e.flow_rate * e.advection_density_ratio, 0., 0., 0.};
        f.ratio = e.advection_density_ratio;
        return f;
    }

    // Evaluate mass transport first. Heat and water rows use these same
    // flows; pressure initialization needs no thermal or water assembly.
    bool evaluateFlows(const Vec& y, Evaluation& out, std::vector<HumidityBranchFlow>* moisture) const {
        out.flows.clear();
        out.residual.head(np).setZero();
        const auto humidity = [&](Vertex v) {
            return out.humidity.empty() ? vg[v].current_x : out.humidity[plan.thermalIndex[v]];
        };
        for (auto e : vg.edges()) {
            const auto [a,b] = plan.ventilationLinks[out.flows.size()];
            const double pa=plan.pi[a]>=0 ? y[plan.pi[a]] : vg[a].current_p;
            const double pb=plan.pi[b]>=0 ? y[plan.pi[b]] : vg[b].current_p;
            const double ta=ventilationTemperature(y,a), tb=ventilationTemperature(y,b);
            const double xa=humidity(a), xb=humidity(b);
            const bool trialFan = fan && e==*fan;
            const double speed = trialFan ? y[np+nt+1] : 0.;
            const Flow f=plan.pressureEnabled ? branchFlow(vg[e],pa,pb,ta,tb,xa,xb,speed) : prescribedFlow(vg[e]);
            if (trialFan && (!(speed>0. && f.volume>archenv::FLOW_RATE_MIN) || !std::isfinite(f.speed)))
                return false;
            out.flows.push_back(f);
            airBalanceRows(a,b,[&](int row,double sign) { out.residual[row]+=sign*f.mass; });
            if (moisture) {
                if (!validWaterFlow(f)) return false;
                moisture->push_back({f.volume,f.ratio});
            }
        }
        return true;
    }

    // Each unanchored component has one arbitrary pressure datum. Keep
    // the original mass residual in the merit function and acceptance
    // check, even when its redundant equation is replaced by the datum.
    double constrainGauges(const Vec& y, Evaluation& out) const {
        const auto physical = out.residual.head(np);
        if (!physical.allFinite()) return INFINITY;
        double norm = np ? physical.lpNorm<Eigen::Infinity>() : 0.;
        for (const auto& [row,reference] : gauges) {
            out.residual[row]=y[row]-reference;
            out.jac.row(row).setZero();
            out.jac(row,row)=1.;
            norm=std::max(norm,std::abs(out.residual[row]));
        }
        return norm;
    }

    // The pressure-only initializer fixes T and X at the current trial.
    // It shares both the flow equations and pressure partials with PTX.
    Evaluation pressureSeed(const Vec& y, const std::vector<double>& humidity, Result& result) const {
        ++result.evaluations;
        Evaluation out(np);
        out.mass = INFINITY;
        out.humidity=humidity;
        if (!evaluateFlows(y,out,nullptr)) return out;
        for (std::size_t k=0;k<out.flows.size();++k) {
            const auto [a,b]=plan.ventilationLinks[k];
            airBalanceRows(a,b,[&](int row,double sign) { addPressureColumns(out.jac,row,k,sign,out); });
        }
        out.mass=constrainGauges(y,out);
        if (!out.jac.allFinite() || !out.residual.allFinite()) out.mass=INFINITY;
        return out;
    }
};

// Heat contributions from storage and phase change use the same reduced
// humidity response. A null sensitivity means X is held fixed.
struct MoistHeatRows {
    const Graph& tg;
    const Assembly& plan;
    int np;
    const ReducedHumidity* water;

    void addReducedHumidityColumn(Evaluation& ev, const Mat* sensitivity,
                                  int row, Vertex v, double coeff) const {
        if (!sensitivity || coeff==0.) return;
        const int r=water->network.humiditySolverContext().rowIndex(v);
        if (r>=0) ev.jac.row(row)+=coeff*sensitivity->row(r);
    }

    void addReducedStorage(const Vec& y, Evaluation& ev, const Mat& sensitivity) const {
        for (int i=0;i<plan.nt;++i) {
            const auto v=plan.vertexAtRow[i];
            const double rate=water->storage[v];
            if (rate==0.) continue;
            const double t=y[np+i];
            const double hx=archenv::vapor_enthalpy(t);
            ev.residual[np+i]+=water->storageCorrection(v,t,ev);
            ev.frozen(i,i)+=rate*(ev.humidity[v]-water->base[v])*archenv::SPECIFIC_HEAT_WATER_VAPOR;
            addReducedHumidityColumn(ev,&sensitivity,np+i,v,rate*hx);
        }
    }

    void addPhaseRows(const Vec& y, Evaluation& ev, const Mat& sensitivity) const {
        core::humidity::forEachPhaseHeat(tg,water->terms,
            [&](Vertex v){ return y[np+plan.row[v]]; },
            [&](Vertex v){ return ev.humidity[v]; },
            [&](Vertex a, Vertex m, const auto& q) {
                auto add=[&](int i,double sign) {
                    ev.residual[np+i]+=sign*q.watts;
                    ev.frozen(i,plan.row[q.fromAir ? a : m])+=sign*q.dDonorT;
                    addReducedHumidityColumn(ev,&sensitivity,np+i,a,sign*q.dAirX);
                    addReducedHumidityColumn(ev,&sensitivity,np+i,m,-sign*q.dAirX);
                };
                add(plan.row[a],1.);
                add(plan.row[m],-1.);
            });
    }
};

enum class HeatRow : unsigned char { Balance, Control, Idle };
// For a reversing branch use the forward heat derivative, as in the
// water balance. A control or idle row has no independent supply at
// zero flow. Keep its heat transfer inactive until flow is established.
inline int heatReceiver(Vertex a, Vertex b, const Flow& f, const std::vector<int>& ti,
                        const std::vector<HeatRow>& heatRows) {
    const int to=f.volume>=0. ? ti[b] : ti[a];
    if (to<0 || heatRows[to]==HeatRow::Control) return -1;
    if (std::abs(f.volume)>=archenv::FLOW_RATE_MIN) return to;
    if (f.volume!=0. || !f.hasDerivative()) return -1;
    return ti[a]<0 || heatRows[ti[a]]==HeatRow::Balance ? to : -1;
}

} // namespace
} // namespace coupled_solver
