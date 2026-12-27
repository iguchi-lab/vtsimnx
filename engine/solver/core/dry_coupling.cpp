#include "core/ventilation/air_density.h"
#include "aircon/heating_constraint.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_airflow.h"
#include "core/dry_coupling.h"
#include "core/dry_assembly.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/material_phase.h"
#include "core/humidity/reduced_coil_water.h"
#include "aircon/aircon_saturation.h"
#include "hrv/hrv_controller.h"
#include "core/newton_rac_trial.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_solver.h"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <optional>
#include <cmath>
#include <cstdlib>
#include <string_view>

#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_schur.h"
#include "core/thermal/thermal_moist_air.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/moist_transport_jacobian.h"

namespace ThermalSolverLinearDirect::detail {
struct DryWallCache {
    ThermalSchur schur;
    int rooms = 0;
    std::uint64_t revision = 0;
    std::vector<std::vector<double>> values;
    std::vector<std::vector<int>> columns;
};
}

namespace beta_coupling {

Flow branchFlow(const EdgeProperties& e, double ps, double pt, double ts, double tt,
                double xs, double xt, double fanSpeed) {
    using FlowCalculation::FlowLaw;
    const auto law = FlowCalculation::resolveFlowLaw(e);
    const double rs = ventilation::pressureDensity(ts,xs), rt = ventilation::pressureDensity(tt,xt);
    const double rds = ventilation::dryFromPressureDensity(rs,xs), rdt = ventilation::dryFromPressureDensity(rt,xt);
    const double ds = -rs / (ts + 273.15), dt = -rt / (tt + 273.15);
    const double z = (ps - ventilation::hydrostaticHead(rs, e.h_from))
                   - (pt - ventilation::hydrostaticHead(rt, e.h_to));
    const auto& tuning = ventilation::flow_curve::runtimeTuning();
    const double rk = ventilation::coefficientDensity(z, rs, rt);
    const auto [q, slope] = FlowCalculation::evaluateFlow<true>(z, e, law, rk);
    const double ratio = tuning.massBalance ? ventilation::massFlowRatio(law,q,rds,rdt) : 1.;
    const double rho = archenv::DENSITY_DRY_AIR * ratio;
    const double m = rho * q, dp = rho * slope;
    Flow f{q, m, dp, 0., 0.};
    f.ratio = ratio;
    if (fanSpeed>0. && law==FlowLaw::Fan)
        f.speed=rho*ventilation::flow_curve::FanCurve::speedSlope(z,e,fanSpeed,aircon::airflow::kShutoffP);
    // The mass flux follows the flow direction, the opening coefficient
    // follows the pressure difference. These signs can differ for a fan.
    const bool advect = tuning.massBalance && ventilation::usesUpwindMassDensity(law);
    const bool variableK = tuning.openingDensityUpwind &&
        (law == FlowLaw::SimpleOpening || law == FlowLaw::PressureLoss);
    auto differentiate = [&](double dRs, double dRt, double dDryS, double dDryT,
                             double& source, double& target) {
        source = -dp * archenv::GRAVITY * e.h_from * dRs;
        target =  dp * archenv::GRAVITY * e.h_to * dRt;
        if (!advect) return;
        if (q >= 0.) source += dDryS * q;
        else target += dDryT * q;
        if (!variableK) return;
        if (z >= 0.) source -= 0.5 * m * dRs / rk;
        else target -= 0.5 * m * dRt / rk;
    };
    differentiate(ds, dt, -rds / (ts + 273.15), -rdt / (tt + 273.15), f.ts, f.tt);
    if (tuning.moistDensity) {
        constexpr double eps = ventilation::waterAirMolarMassRatio;
        differentiate((eps-1.)*rds/(eps+xs), (eps-1.)*rdt/(eps+xt),
                      -rds/(eps+xs), -rdt/(eps+xt), f.xs, f.xt);
    }
    return f;
}

static bool isDirectMethod(Method method) {
    return method != Method::Newton;
}

namespace {
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
constexpr double massTol = 1e-9, heatTol = 1e-5;

struct Evaluation {
    Vec residual;
    Mat jac, frozen;
    // Only the evaluation paired with the accepted iterate reaches checkFull.
    // Keep branch order, including parallel and reverse-flow branches.
    std::vector<Flow> flows;
    double mass, heat;
    const char* assemblyFailure = nullptr;
    double coilHeat = 0.;
    bool coolingFeasible = true;
    aircon::latent::LatentProcessResult coolingLoads{};
    std::vector<double> humidity; // local, never committed during line search
    std::vector<bool> wetRecovery; // phase set local to this candidate
    std::vector<aircon::latent::LatentProcessResult> reducedCoolingLoads;
    double norm() const { return std::max(mass / massTol, heat / heatTol); }
    bool converged(bool direct, const SimulationConstants& constants) const {
        return norm() <= 1. && (!direct ||
            (mass <= constants.ventilationTolerance * archenv::DENSITY_DRY_AIR &&
             heat <= effectiveThermalBalanceToleranceW(constants)));
    }
};

// Non-overlapping wall-clock intervals, including unsuccessful trials.
// Only the CLI opt-in path creates a profile. No shared counters across runs.
struct NewtonProfile {
    using Clock = std::chrono::steady_clock;
    enum Phase { Assembly, Schur, Iteration, Verify, Commit, Control, Count };
    Clock::time_point last = Clock::now();
    double ms[Count]{};
    Phase phase = Assembly;
    void enter(Phase next) {
        auto now = Clock::now();
        ms[phase] += std::chrono::duration<double,std::milli>(now-last).count();
        last = now;
        phase = next;
    }
    void report(const Result& result, bool ok) {
        enter(Control);
        double total = 0;
        for (double value : ms) total += value;
        std::fprintf(stderr,"nxprof nx=%.6f assemble=%.6f schur=%.6f iterate=%.6f verify=%.6f commit=%.6f control=%.6f ok=%d evals=%d reuse=%d active=%d assembly_hit=%d\n",
            total,ms[Assembly],ms[Schur],ms[Iteration],ms[Verify],ms[Commit],ms[Control],
            int(ok),result.evaluations,int(result.reusedWallFactor),result.setpoints,int(result.reusedAssembly));
    }
};

struct Model {
    const VentilationNetwork& vent;
    const Graph& vg;
    const Graph& tg;
    using Assembly = ThermalSolverLinearDirect::detail::DryAssembly;
    static Assembly& workspace(ThermalNetwork& net, bool wet) {
        auto& ctx = net.directTContext();
        auto& saved = wet ? ctx.moistAssembly : ctx.dryAssembly;
        if (!saved) saved = std::make_shared<Assembly>();
        return *saved;
    }
    // Linear moisture elimination is an optional block of this same Newton
    // model, not an independently assembled heat or pressure solver.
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
    };
    std::unique_ptr<ReducedHumidity> water;
    thermal_moist_air::MoistAssembleContext moist;
    Assembly& plan;
    std::vector<int>& pi;
    std::vector<int>& ti;  // ventilation vertex -> independent pressure and temperature slots
    std::vector<Vertex>& vertexAtRow;
    struct Recovery {
        Vertex target, inlet, other, reverseInlet;
        double eta, etaX;
        Vertex supply;
        bool exhaust;
        using Terms = std::vector<std::pair<std::size_t,double>>;
        Terms own, opposite;
    };
    Recovery::Terms recoveryTerms(const std::string& from, const std::string& to) const {
        Recovery::Terms terms;
        std::size_t k = 0;
        for (auto e : vg.edges()) {
            const auto& a = vg[vg.source(e)].key;
            const auto& b = vg[vg.target(e)].key;
            if (a == from && b == to) terms.emplace_back(k,1.);
            else if (a == to && b == from) terms.emplace_back(k,-1.);
            ++k;
        }
        return terms;
    }

    static double mass(const Recovery::Terms& terms, const Evaluation& ev) {
        double m = 0.;
        for (const auto& [k,sign] : terms) m += sign * ev.flows[k].mass;
        return m;
    }
    void addPressureColumns(Mat& jac, int row, std::size_t k, double factor, const Evaluation& ev) const {
        const auto [a,b] = plan.ventilationLinks[k];
        const auto& f = ev.flows[k];
        if (pi[a] >= 0) jac(row,pi[a]) += factor*f.dp;
        if (pi[b] >= 0) jac(row,pi[b]) -= factor*f.dp;
    }

    void addFlowColumns(Mat& jac, int row, std::size_t k, double factor,
                        const Evaluation& ev, const Mat* sensitivity=nullptr) const {
        const auto [a,b] = plan.ventilationLinks[k];
        const auto& f = ev.flows[k];
        addPressureColumns(jac,row,k,factor,ev);
        if (ti[a] >= 0) jac(row,np+ti[a]) += factor*f.ts;
        if (ti[b] >= 0) jac(row,np+ti[b]) += factor*f.tt;
        if (duct && f.speed!=0.) jac(row,np+nt+1) += factor*f.speed;
        if (!water || !water->densityDependent) return;
        // Water rows carry independent X columns until elimination. Heat
        // rows use the resulting total derivative dX/d(P,T).
        const auto& ctx=water->network.humiditySolverContext();
        auto addX=[&](Vertex v,double derivative) {
            const int r=ctx.rowIndex(plan.thermalIndex[v]);
            if (r<0) return;
            const double d=factor*derivative;
            if (sensitivity) jac.row(row)+=d*sensitivity->row(r);
            else jac(row,unknownCount()+r)+=d;
        };
        addX(a,f.xs);
        addX(b,f.xt);
    }

    void addMassColumns(Mat& jac, int row, const Recovery::Terms& terms,
                        double factor, const Evaluation& ev, const Mat* sensitivity=nullptr) const {
        if (factor==0.) return;
        for (const auto& [k,sign] : terms) addFlowColumns(jac,row,k,factor*sign,ev,sensitivity);
    }

    std::vector<Recovery> recovery;
    std::vector<bool> boundary;
    std::vector<int> outlets;
    struct CoolingRow { int outlet, inlet; };
    std::vector<CoolingRow> reducedCooling;
    std::vector<std::pair<int,double>> idleAircon;
    std::vector<double> x;
    int np = 0, nt = 0;
    // Two additional unknowns, after p and T: load magnitude [W] and speed.
    // Neither replaces the controlled room's heat balance or its setpoint row.
    struct Duct {
        Edge fan;
        std::size_t branch;
        double sign, rated, minimum, maximum;
        bool capacityEnabled = false;
        bool humidHeating = false;
        bool limited = false;

        bool useLimitStartup() const {
            return capacityEnabled && (sign > 0. || limited);
        }

        AirconControlState duty(double load, double heat, double unmet) const {
            return aircon::capacity::dutyState(load, aircon::onoff::kLoadDeadbandW, heat, maximum,
                                               limited ? std::optional<double>(unmet) : std::nullopt);
        }

        double limitSpeed() const {
            return aircon::airflow::projectRunningFan(maximum, minimum, rated).load / rated;
        }
    };
    std::optional<Duct> duct;

    int unknownCount() const { return np+nt+(duct ? 2 : 0); }

    void restoreNetwork(Vec& y) const {
        for (auto v : vg.vertices())
            if (pi[v] >= 0) y[pi[v]] = vg[v].current_p;
        for (int i=0; i<nt; ++i)
            y[np+i] = tg[vertexAtRow[i]].current_t;
    }

    bool bindDuct(bool refresh, bool humidity) {
        if (outlets.size() != 1 || !idleAircon.empty()) return false;
        const auto& ac = tg[vertexAtRow[outlets.front()]];
        const bool heating = ac.current_mode == AirconRequestedMode::Heating;
        const bool capacityEnabled = heating ? aircon::airflow::ductHeatingLimitEnabled()
                                             : humidity && aircon::airflow::ductCoolingLimitEnabled();
        if (refresh && (!capacityEnabled ||
            ac.aircon_control_state != AirconControlState::CapacityLimited)) return false;
        // applyPreset can start the unit after updateForTimestep has set Off.
        const bool starting = capacityEnabled && ac.on && ac.aircon_control_state == AirconControlState::Off;
        if (!aircon::airflow::isDuctCentralModel(ac) || ac.in_node == ac.set_node ||
            ac.control_mode != AirconControlMode::TemperaturePriority ||
            (!refresh && !starting && ac.aircon_control_state != AirconControlState::SetpointControlled) ||
            (!refresh && ac.aircon_step.aircon_flow_unmet_boost) ||
            (!refresh && ac.current_pre_temp != ac.current_requested_pre_temp)) return false;
        if (!heating && ac.current_mode != AirconRequestedMode::Cooling) return false;
        const auto* spec = ac.getAirconSpec();
        if (!spec || !spec->V_inner) return false;
        const auto mode = heating ? "heating" : "cooling";
        const double rated = 1000 * spec->getCapacity(mode).value_or(0.);
        const double minimum = 1000 * spec->getMinProcess(mode).value_or(0.);
        const double maximum = 1000 * spec->getCapacity(mode,"max").value_or(rated/1000.);
        const double design = spec->V_inner->getValue(mode,"dsgn").value_or(0.);
        if (!(rated > minimum && minimum > 0 && maximum > 0 && design > 0) ||
            !std::isfinite(rated + maximum + design)) return false;
        // Remote setpoint only. Direct connections use a different load definition.
        for (auto e : tg.edges()) {
            const auto& a = tg[tg.source(e)].key;
            const auto& b = tg[tg.target(e)].key;
            if ((a == ac.key && b == ac.set_node) || (b == ac.key && a == ac.set_node)) return false;
        }
        int supply = 0;
        std::size_t branch = 0;
        for (auto e : vg.edges()) {
            const auto index=branch++;
            auto a = vg.source(e), b = vg.target(e);
            if (vg[a].key == ac.key) {
                if (vg[e].type == "fan" || vg[b].key == ac.in_node) return false;
                ++supply;
            }
            if (vg[b].key != ac.key) continue;
            const auto& fan = vg[e];
            if (duct || vg[a].key != ac.in_node || ti[a] < 0 || ti[b] != outlets.front() ||
                fan.type != "fan" || fan.subtype != "aircon" || !fan.fan_curve_rated ||
                !(fan.q_max_rated > 0 && fan.p_max_rated > 0)) return false;
            duct = Duct{e, index, heating ? 1. : -1., rated, minimum, maximum};
        }
        if (!duct || supply != 1) return false;
        duct->humidHeating = heating && humidity && capacityEnabled;
        duct->capacityEnabled = capacityEnabled && maximum > aircon::onoff::kLoadDeadbandW;
        if (refresh) {
            // The control row has no wall columns, so reduction leaves it unchanged.
            const int coil = outlets.front();
            load[coil] = full.b[coil] = ac.current_requested_pre_temp;
        }
        return true;
    }
    Mat conductance;
    Vec load;
    ThermalSolverLinearDirect::detail::LinearSystem& full;
    std::shared_ptr<ThermalSolverLinearDirect::detail::DryWallCache> cache;

    Model(const VentilationNetwork& ventilation, ThermalNetwork& thermal, bool eliminateWater)
        : vent(ventilation), vg(ventilation.getGraph()), tg(thermal.getGraph()),
          plan(workspace(thermal,eliminateWater)),
          pi(plan.pi), ti(plan.ti), vertexAtRow(plan.vertexAtRow), full(plan.full) {}

    bool prepareMoist(ThermalNetwork& net, const SimulationConstants& constants) {
        if (!(constants.timestep > 0) || !eligibleMoistState(net)) return false;
        if (constants.ventilationMoistDensity &&
            !ventilation::flow_curve::runtimeTuning().massBalance) return false;
        auto& ctx = net.directTContext();
        ThermalSolverLinearDirect::detail::ensureThermalTopology(net,ctx);
        if (!constants.moistEnthalpyEnabled) return true;
        const auto* xn = net.moistEnthalpyHumidityXn();
        const auto& airOnly = ctx.topology.vapourOnlyVertices;
        if (!airOnly.empty() && (!xn || xn->size() < tg.vertexCount() ||
            ctx.temperatureReferenceGraph != &tg ||
            ctx.unconstrainedTemperatureReference.size() < tg.vertexCount())) return false;
        for (auto edge : plan.airCapacityEdges(tg,net.getTopologyRevision())) {
            if (!tg[edge].current_enabled) continue;
            const auto air = thermal_edge_physics::airVertexOfCapacityEdge(tg,edge);
            const auto cap = thermal_edge_physics::capacityRefVertexOfEdge(tg,edge);
            if (tg[cap].calc_t || !xn || air >= xn->size()) return false;
        }
        ThermalSolverLinearDirect::detail::prepareMoistStorage(net,constants,ctx,tg,tg.vertexCount());
        moist = ctx.topology.moist;
        return true;
    }

    bool prepareReducedHumidity(ThermalNetwork& net, const SimulationConstants& constants,
                                HumidityNetwork* existing, const std::vector<double>* applied) {
        const auto* history=net.moistEnthalpyHumidityXn();
        const size_t count=tg.vertexCount();
        if (!history || history->size()!=count) return false;
        // Condensation rates and their energy terms are fixed within each
        // outer phase trial; buildTerms includes the same scheduled drain
        // used by the sequential solve. The ordinary outer phase checks
        // still update the rates and reject a saturated candidate.
        water=std::make_unique<ReducedHumidity>(net,constants,existing);
        if (constants.latentCouplingActive()) {
            if (!applied || applied->size()!=count) return false;
            water->appliedPhaseHeat=applied;
        }
        water->base.resize(count);
        water->storage.assign(count,0.);
        auto& ctx=water->network.humiditySolverContext();
        ctx.xN=*history;
        ctx.coupledTrialX.clear();
        if (moist.enabled) prepareWaterStorage(net);
        for (auto v : tg.vertices()) {
            water->base[v]=tg[v].current_x;
            if (!std::isfinite((*history)[v]) || (*history)[v]<0.) return false;
            if (water->storage[v] != 0. && tg[v].type == "layer") return false;
        }
        return true;
    }

    void prepareWaterStorage(ThermalNetwork& net) {
        const auto& topo=net.directTContext().topology;
        for (Vertex v : topo.vapourOnlyVertices) {
            water->storage[v]+=tg[v].effectiveMoistureCapacity()/water->dt;
        }
        // Use exactly the same storage coefficient and duplicate-capacity
        // suppression as the common DirectT assembly.
        for (auto e : plan.airCapacityEdges(tg,net.getTopologyRevision())) {
            if (!tg[e].current_enabled) continue;
            const auto air=thermal_edge_physics::airVertexOfCapacityEdge(tg,e);
            water->storage[air]+=thermal_edge_physics::airRhoVOverDt(tg,e,moist);
        }
    }

    bool addRecoveryHumidityRows(const Evaluation& ev) const {
        auto& terms = water->terms;
        for (const auto& r : recovery) {
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto fraction = hrv::recoveryFraction(own,other,r.etaX);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            if (!terms.addRecoveryRow(tg,r.target,inlet,r.other,fraction.value)) return false;
        }
        return true;
    }

    double recoveryTemperatureAt(const Vec& y, Vertex v) const {
        const int t=plan.row[v];
        return t>=0 ? y[np+t] : tg[v].current_t;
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
        if (!moist.enabled) return true;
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
        const auto& ctx = water->network.humiditySolverContext();
        for (std::size_t k=0;k<recovery.size();++k) {
            const auto& r=recovery[k];
            if (ev.wetRecovery[k]) {
                const int i=ctx.rowAt(r.target);
                const int t=plan.row[r.target];
                const double temp=y[np+t];
                if (!(temp>0.)) return false;
                const double d=aircon::latent::saturationHumidityUpperBoundSlope(temp);
                if (!std::isfinite(d)) return false;
                rhs(i,np+t)=d;
                continue;
            }
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto fraction = hrv::recoveryFraction(own,other,r.etaX);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            const auto blend = hrv::recoveryBlend(ev.humidity[inlet],ev.humidity[r.other],fraction);
            const int i = ctx.rowAt(r.target);
            addMassColumns(rhs,i,r.own,blend.dOwnMass,ev);
            addMassColumns(rhs,i,r.opposite,blend.dOtherMass,ev);
        }
        return true;
    }

    // A_X X=b_X with P,T held at this candidate. The SparseLU factors from
    // that solve are also used for the response to every P/T column.
    bool prepareCoolingWaterRow(const CoolingRow& row) const {
        auto& terms=water->terms;
        const auto coil=vertexAtRow[row.outlet], inlet=vertexAtRow[row.inlet];
        if (terms.inflow[coil].size()!=1 || terms.inflow[coil].front().first!=inlet ||
            !terms.moistureLinks[coil].empty() || terms.genByVertex.count(coil)) return false;
        const double mass=terms.inflow[coil].front().second;
        if (!(mass>1e-8)) return false;
        if (aircon::airflow::isDuctCentralModel(tg[coil])) {
            water->mixing[coil]=true;
            terms.outSum[coil]=mass;
        } else if (std::abs(terms.outSum[coil]-mass)>massTol) return false;
        // The previous outer state may have a fixed wet boundary. Always
        // use the dry mixing row as the reference for this local reduction.
        auto& rows=terms.updateVertices;
        if (std::find(rows.begin(),rows.end(),coil)==rows.end()) {
            rows.push_back(coil);
            std::sort(rows.begin(),rows.end(),[&](Vertex a,Vertex b){return tg[a].key<tg[b].key;});
        }
        return true;
    }

    static bool validWaterFlow(const Flow& f) {
        return std::isfinite(f.volume) && std::isfinite(f.mass) && std::isfinite(f.dp) &&
            std::isfinite(f.ts) && std::isfinite(f.tt) && std::isfinite(f.xs) && std::isfinite(f.xt) &&
            f.ratio>0. && std::isfinite(f.ratio) && std::isfinite(f.speed);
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
            const double pa=pi[a]>=0 ? y[pi[a]] : vg[a].current_p;
            const double pb=pi[b]>=0 ? y[pi[b]] : vg[b].current_p;
            const double ta=ventilationTemperature(y,a), tb=ventilationTemperature(y,b);
            const double xa=humidity(a), xb=humidity(b);
            Flow f;
            if (duct && e==duct->fan) {
                if (!sampleDuctFan(y,pa,pb,ta,tb,xa,xb,f)) return false;
            } else f=branchFlow(vg[e],pa,pb,ta,tb,xa,xb);
            out.flows.push_back(f);
            if (pi[a]>=0) out.residual[pi[a]]+=f.mass;
            if (pi[b]>=0) out.residual[pi[b]]-=f.mass;
            if (moisture) {
                if (!validWaterFlow(f)) return false;
                moisture->push_back({f.volume,f.ratio});
            }
        }
        return true;
    }

    // The pressure-only initializer fixes T and X at the current trial.
    // It shares both the flow equations and pressure partials with PTX.
    Evaluation pressureSeed(const Vec& y, const std::vector<double>& humidity, Result& result) const {
        ++result.evaluations;
        Evaluation out{Vec::Zero(np),Mat::Zero(np,np),{}, {}, INFINITY, 0.};
        out.humidity=humidity;
        if (!evaluateFlows(y,out,nullptr)) return out;
        for (std::size_t k=0;k<out.flows.size();++k) {
            const auto [a,b]=plan.ventilationLinks[k];
            if (pi[a]>=0) addPressureColumns(out.jac,pi[a],k,1.,out);
            if (pi[b]>=0) addPressureColumns(out.jac,pi[b],k,-1.,out);
        }
        out.mass=out.residual.lpNorm<Eigen::Infinity>();
        if (!out.jac.allFinite() || !out.residual.allFinite()) out.mass=INFINITY;
        return out;
    }

    // For a pressure-unknown row, adding/subtracting X_i times the
    // air balance leaves the converged water equation unchanged.
    // Choose the inflow diagonal only if it is larger outside the
    // pressure tolerance; never reduce the existing diagonal. Preserve
    // the special zero-outflow massless mixing row even at tiny flow.
    void prepareMixingRows() const {
        auto& terms=water->terms;
        water->mixing.assign(tg.vertexCount(),false);
        for (auto v : vg.vertices()) {
            if (pi[v]<0) continue;
            const auto i=plan.thermalIndex[v];
            if (terms.inflow[i].empty() || terms.boundaryMix.count(i)) continue;
            double incoming=0.;
            for (const auto& link : terms.inflow[i]) incoming+=link.second;
            const bool inletOnly=terms.outSum[i]==0. &&
                !(tg[i].effectiveMoistureCapacity()>0.) &&
                terms.moistureLinks[i].empty() && !terms.genByVertex.count(i);
            if (!inletOnly && incoming<=terms.outSum[i]+massTol) continue;
            water->mixing[i]=true;
            terms.outSum[i]=incoming;
        }
    }

    bool prepareWaterRows(const Vec& y, Evaluation& out, double maxNorm) const {
        std::vector<HumidityBranchFlow> flow;
        flow.reserve(vg.edgeCount());
        if (!evaluateFlows(y,out,&flow)) return false;
        // With X-independent density, the mass residual is final here.
        // Its scaled norm bounds the joint norm from below. A line search
        // needs strict improvement, even if every heat residual were zero.
        if (!water->densityDependent && np &&
            out.residual.head(np).lpNorm<Eigen::Infinity>()/massTol >= maxNorm) return false;
        water->network.buildTerms(water->view,vent,water->terms,&flow);
        // The common water matrix also handles stagnant rows (X = X_n)
        // and massless nodes connected by moisture conductance.
        if (!addRecoveryHumidityRows(out)) return false;
        prepareMixingRows();
        for (const auto& row : reducedCooling)
            if (!prepareCoolingWaterRow(row)) return false;
        return !water->terms.updateVertices.empty() &&
               water->terms.updateVertices.size()<=kReducedUnknownLimit;
    }

    using CoolingResponse = std::optional<core::humidity::ReducedFleetWater>;

    bool solveCoolingRows(const Vec& y, Evaluation& out, CoolingResponse& cooling) const {
        if (reducedCooling.empty()) return true;
        auto& ctx=water->network.humiditySolverContext();
        std::vector<core::humidity::CoolingWaterUnit> units;
        for (const auto& [i,j] : reducedCooling)
            units.push_back({vertexAtRow[i],vertexAtRow[j],y[np+j],y[np+i],
                             water->terms.inflow[vertexAtRow[i]].front().second,np+j,np+i,
                              aircon::airflow::isDuctCentralModel(tg[vertexAtRow[i]]),moist.enabled});
        cooling=core::humidity::reduceCoolingFleet(tg,ctx,units,water->tolerance,out.humidity);
        if (!cooling) return false;
        out.reducedCoolingLoads=cooling->loads;
        return true;
    }

    enum class DensityStep { Reject, Iterate, Converged };

    DensityStep resolveDensity(const Vec& y, Evaluation& out, Mat& sensitivity, const Vec& x,
                               const CoolingResponse& cooling, double tol) const {
        const auto& ctx=water->network.humiditySolverContext();
        const int n=static_cast<int>(x.size());
        Vec residual(n);
        for (Vertex v : ctx.updateVertices) {
            const int r=ctx.rowAt(v);
            residual[r]=out.humidity[v]-x[r];
        }
        const bool settled=residual.lpNorm<Eigen::Infinity>()<=std::min(1e-13,tol);
        if (!waterResponse(y,out,cooling,sensitivity,!settled)) return DensityStep::Reject;
        // Use the same implicit derivative for the nonlinear water
        // correction and for elimination into the P,T Jacobian.
        const Mat lhs=Mat::Identity(n,n)-sensitivity.rightCols(n);
        const auto lu=lhs.fullPivLu();
        if (!lu.isInvertible()) return DensityStep::Reject;
        if (settled) {
            if (!core::humidity::waterBalanceWithin(ctx,x,cooling ? &*cooling : nullptr,tol))
                return DensityStep::Reject;
            for (Vertex v : ctx.updateVertices) out.humidity[v]=x[ctx.rowAt(v)];
            const Mat direct=sensitivity.leftCols(y.size());
            sensitivity=lu.solve(direct);
            if (!sensitivity.allFinite() ||
                !core::humidity::residualWithin((lhs*sensitivity-direct).norm(),direct.norm(),tol))
                return DensityStep::Reject;
            return DensityStep::Converged;
        }
        const Vec delta=lu.solve(residual);
        if (!delta.allFinite()) return DensityStep::Reject;
        for (Vertex v : ctx.updateVertices) {
            const int r=ctx.rowAt(v);
            out.humidity[v]=std::max(0.,x[r]+delta[r]);
        }
        return DensityStep::Iterate;
    }

    bool restoreReducedHumidity(const Vec& y, Evaluation& out, Mat& sensitivity, Result& result, double maxNorm) const {
        auto& ctx=water->network.humiditySolverContext();
        const bool density=water->densityDependent;
        const double tol=core::humidity::linearTolerance(water->tolerance);
        out.humidity=water->base;
        Vec sampled;
        CoolingResponse cooling;
        out.wetRecovery.assign(recovery.size(),false);
        std::unordered_map<Vertex,double> fixed;
        // At fixed P/T solve the same water and condensate equations for
        // each density iterate. Never commit a lagged flow or phase.
        for (int iter=0;iter<(density ? 32 : 8);++iter) {
            if ((density || iter==0) && !prepareWaterRows(y,out,maxNorm)) return false;
            if (density && !recoveryPhaseSet(y,out,out.wetRecovery)) return false;
            if (!recoveryFixedHumidity(y,out,fixed)) return false;
            const auto stats=core::humidity::solveHumidityImplicitStep(
                tg,water->terms,water->dt,water->tolerance,ctx,fixed.empty() ? nullptr : &fixed);
            if (!stats.converged || !ctx.solver) {
                out.assemblyFailure="humidity_linear_solve";
                return false;
            }
            result.humidities=static_cast<int>(water->terms.updateVertices.size());
            // Equipment roles are fixed within this P/T trial. Only water rows
            // change, including the fixed-saturation rows of a wet exchanger.
            if (density) sampled.resize(result.humidities);
            for (Vertex v : ctx.updateVertices) {
                if (density) sampled[ctx.rowAt(v)]=out.humidity[v];
                out.humidity[v]=ctx.xSolved[v];
            }
            if (!solveCoolingRows(y,out,cooling)) return false;
            std::vector<bool> desired;
            if (!recoveryPhaseSet(y,out,desired)) return false;
            if (desired!=out.wetRecovery) {
                out.wetRecovery=std::move(desired);
                continue;
            }
            if (!density) return waterResponse(y,out,cooling,sensitivity,false);
            const auto step=resolveDensity(y,out,sensitivity,sampled,cooling,tol);
            if (step!=DensityStep::Iterate) return step==DensityStep::Converged;
        }
        return false;
    }

    // Compute F_PT and (for variable density) F_X of X = F(P,T,X).
    bool waterResponse(const Vec& y, const Evaluation& out,
            const CoolingResponse& cooling, Mat& sensitivity, bool densityOnly) const {
        auto& ctx=water->network.humiditySolverContext();
        const int n=static_cast<int>(ctx.updateVertices.size());
        const int cols=static_cast<int>(y.size())+(water->densityDependent ? n : 0);
        Mat rhs=Mat::Zero(n,cols);
        Mat massDerivative=Mat::Zero(cooling ? cooling->units.size() : 0,cols);
        if (cooling) for (std::size_t k=0;k<cooling->units.size();++k) {
            const auto& unit=cooling->units[k];
            if (!unit.variableMass) continue;
            const auto terms=recoveryTerms(tg[unit.inlet].key,tg[unit.unit].key);
            if (std::abs(mass(terms,out)-unit.mass)>massTol) return false;
            addMassColumns(massDerivative,static_cast<int>(k),terms,1.,out);
        }
        for (std::size_t branch=0;branch<out.flows.size();++branch) {
            const auto& f=out.flows[branch];
            const auto [a,b]=plan.ventilationLinks[branch];
            const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
            // Zero mass transport has a zero residual, not necessarily a
            // zero derivative. At exactly zero choose the forward one-sided
            // derivative, consistent with the upwind density in branchFlow.
            if (!f.hasDerivative()) continue;
            const double up=out.humidity[f.mass>=0. ? av : bv];
            auto add=[&](Vertex v,double sign) {
                const int r=water->transportRow(v);
                if (r<0) return;
                // For a mixer the outgoing column cancels identically.
                const double transported=water->mixing[v] ? up-out.humidity[v] : up;
                const double factor=-sign*core::humidity::waterRowScale(tg[v].effectiveMoistureCapacity(),water->dt)*transported;
                addFlowColumns(rhs,r,branch,factor,out);
            };
            add(av,1.);
            add(bv,-1.);
        }
        if (!addRecoveryHumiditySensitivity(y,out,rhs)) return false;
        const double tol=core::humidity::linearTolerance(water->tolerance);
        // P and T are held fixed during the density iteration. Only F_X
        // contributes to the correction. The final solve checks all columns.
        if (densityOnly) {
            rhs=rhs.rightCols(n).eval();
            if (cooling) massDerivative=massDerivative.rightCols(n).eval();
        }
        return ctx.solveSensitivity(rhs,sensitivity,tol) &&
               (!cooling || core::humidity::applyReducedFleetSensitivity(*cooling,ctx,sensitivity,&massDerivative,densityOnly));
    }

    double humidityAt(const Evaluation& ev, Vertex v) const {
        return ev.humidity.empty() ? tg[v].current_x : ev.humidity[v];
    }

    void addReducedHumidityColumn(Evaluation& ev, const Mat* sensitivity,
                                  int row, Vertex v, double coeff) const {
        if (!sensitivity || coeff==0.) return;
        const int r=water->network.humiditySolverContext().rowIndex(v);
        if (r>=0) ev.jac.row(row)+=coeff*sensitivity->row(r);
    }

    double storageCorrection(Vertex v, double t, const Evaluation& ev) const {
        const double hx=archenv::vapor_enthalpy(t);
        return water->storage[v]*(ev.humidity[v]-water->base[v])*hx;
    }

    void addReducedStorage(const Vec& y, Evaluation& ev, const Mat& sensitivity) const {
        for (int i=0;i<nt;++i) {
            const auto v=vertexAtRow[i];
            const double rate=water->storage[v];
            if (rate==0.) continue;
            const double t=y[np+i];
            const double hx=archenv::vapor_enthalpy(t);
            ev.residual[np+i]+=storageCorrection(v,t,ev);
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

    void addMoistSources(ThermalNetwork& net) {
        auto add = [&](Vertex v, double slope, double rhs) {
            const int i = plan.row[v];
            if (i < 0) return;
            full.A[i].push_back(slope);
            full.colIndices[i].push_back(i);
            full.b[i] += rhs;
        };
        const auto& topo = net.directTContext().topology;
        for (Vertex v : topo.vapourOnlyVertices) {
            const auto& term = topo.vapourOnly.at(v);
            add(v,term.slope,term.previousW);
        }
        // Before syncFlowRatesFromVentilationNetwork the schedule on the
        // thermal copy can be stale. Injection stays at the declared target.
        for (auto edge : vg.edges()) {
            const double rate = thermal_edge_physics::vapourInjectionRate(vg[edge]);
            if (rate == 0.) continue;
            add(plan.thermalIndex[vg.target(edge)],
                -rate * archenv::SPECIFIC_HEAT_WATER_VAPOR,
                rate * archenv::LATENT_HEAT_VAPORIZATION);
        }
    }

    // Index only the graph structure. Wet trials retain these indices and
    // row storage, but assemble all numerical terms from the live state.
    bool indexAssembly(ThermalNetwork& net, const std::vector<bool>& extra) {
        std::vector<bool> touchesVent(extra.size(), false);
        plan.extra = extra;
        pi.assign(vg.vertexCount(),-1);
        ti = pi;
        np = 0;
        const auto& keys = net.getKeyToVertex();
        for (auto v : vg.vertices()) {
            auto it = keys.find(vg[v].key);
            if (it == keys.end()) return false;
            plan.thermalIndex.push_back(it->second);
            if (vg[v].calc_p) pi[v] = np++;
        }
        for (auto e : vg.edges()) {
            touchesVent[plan.thermalIndex[vg.source(e)]] = true;
            touchesVent[plan.thermalIndex[vg.target(e)]] = true;
            plan.ventilationLinks.emplace_back(vg.source(e),vg.target(e));
        }
        plan.indexTemperatureRows(tg, vg, touchesVent);
        return true;
    }

    bool initializeAssemblyRows(Result& result) {
        nt = plan.nt;
        result.pressures = np;
        result.temperatures = nt;
        result.walls = static_cast<int>(plan.wallCount());
        if (!nt || nt > 256 || np > 256 || plan.wallCount() > 8000000u / nt) return false;
        const int total = nt + result.walls;
        full.A.resize(total);
        full.colIndices.resize(total);
        full.b.resize(total);
        for (int i = 0; i < total; ++i) {
            full.A[i].clear();
            full.colIndices[i].clear();
            plan.resetHeatSource(tg, i, water ? water->appliedPhaseHeat : nullptr);
        }
        return true;
    }

    void rememberDryHeatEdge(Edge e, Vertex a, Vertex b, const EdgeProperties& ep) {
        plan.links.push_back({a,b,ep.type,ep.conductance,ep.current_enabled});
        // Dynamic links must be read after the flow and HRV updates.
        auto& item = full.constantRows.balanceEdges.emplace_back();
        item.source = a;
        item.target = b;
        item.plainConduction = ep.type == "conductance" && ep.current_enabled;
        if (item.plainConduction) item.conductance = ep.conductance;
        else item.edge = e;
    }

    void addAirCapacity(Edge e, Vertex air) {
        const auto& row = plan.row;
        const int i = row[air];
        if (i < 0) return;
        thermal_edge_physics::assembleEdgeAtNode(tg,e,air,-1.,
            [&](Vertex v, double coeff) {
                if (row[v] < 0) full.b[i] -= coeff * tg[v].current_t;
                else {
                    full.A[i].push_back(coeff);
                    full.colIndices[i].push_back(row[v]);
                }
            }, [&](double rhs) { full.b[i] += rhs; }, &moist);
    }

    bool assembleHeatEdges() {
        const auto& row = plan.row;
        // Each parallel edge contributes separately; prepare() sums duplicate entries.
        for (auto e : tg.edges()) {
            const auto& ep = tg[e];
            const auto a = tg.source(e), b = tg.target(e);
            // Wet trials never consume the dry RHS/postprocess cache.
            if (!water) rememberDryHeatEdge(e,a,b,ep);
            else plan.wetLinks.push_back({a,b,ep.getTypeCode(),ep.conductance,ep.current_enabled,
                                          thermal_edge_physics::isAirCapacityEdge(tg,e)});
            if (ep.type == "advection" || !ep.current_enabled) continue;
            if (moist.enabled && thermal_edge_physics::isAirCapacityEdge(tg,e)) {
                const Vertex air = thermal_edge_physics::airVertexOfCapacityEdge(tg,e);
                addAirCapacity(e,air);
            } else if (ep.type == "heat_generation") {
                if (row[a] >= 0) full.b[row[a]] -= ep.current_heat_generation;
                if (row[b] >= 0) full.b[row[b]] += ep.current_heat_generation;
            } else if (ep.type == "conductance") {
                for (Vertex v : {a,b}) {
                    const int i = row[v];
                    if (i < 0) continue;
                    const Vertex w = v == a ? b : a;
                    full.A[i].push_back(ep.conductance);
                    full.colIndices[i].push_back(i);
                    if (row[w] >= 0) {
                        full.A[i].push_back(-ep.conductance);
                        full.colIndices[i].push_back(row[w]);
                    } else full.b[i] += ep.conductance * tg[w].current_t;
                }
            } else return false;
        }

        return true;
    }

    void rememberDryControlRows(const std::vector<bool>& extra) {
        for (int i=0; i<nt; ++i) {
            const auto v = vertexAtRow[i];
            if (plan.coil[v] || extra[v])
                plan.controlRows.push_back({i,full.A[i],full.colIndices[i]});
        }
    }

    // Same accumulation order as a full wet assembly, without the wall rows'
    // matrix. Any changed link, or a humidity term on a wall row, falls back.
    bool refreshWet(ThermalNetwork& net) {
        const auto& row = plan.row;
        const std::size_t count = tg.edgeCount();
        if (plan.wetLinks.size() != count || !plan.wetWalls) return false;
        const auto& topo = net.directTContext().topology;
        if (moist.enabled) {
            for (Vertex v : topo.vapourOnlyVertices) if (row[v] >= nt) return false;
            for (auto e : vg.edges())
                if (thermal_edge_physics::vapourInjectionRate(vg[e]) != 0. &&
                    row[plan.thermalIndex[vg.target(e)]] >= nt) return false;
        }
        for (int i = 0; i < nt; ++i) {
            full.A[i].clear();
            full.colIndices[i].clear();
        }
        for (std::size_t i = 0; i < vertexAtRow.size(); ++i)
            plan.resetHeatSource(tg, i, water->appliedPhaseHeat);
        if (moist.enabled) addMoistSources(net);
        using Type = EdgeProperties::TypeCode;
        std::size_t k = 0;
        for (auto e : tg.edges()) {
            const auto& s = plan.wetLinks[k++];
            const auto& ep = tg[e];
            if (s.a != tg.source(e) || s.b != tg.target(e) || s.type != ep.getTypeCode() ||
                s.enabled != ep.current_enabled) return false;
            if (s.type == Type::Advection || !s.enabled) continue;
            const int ia = row[s.a], ib = row[s.b];
            if (s.type == Type::HeatGeneration) {
                if (ia >= 0) full.b[ia] -= ep.current_heat_generation;
                if (ib >= 0) full.b[ib] += ep.current_heat_generation;
                continue;
            }
            if (s.coefficient != ep.conductance) return false;
            if (moist.enabled && s.airCapacity) {
                const Vertex air = thermal_edge_physics::airVertexOfCapacityEdge(tg,e);
                if (row[air] >= nt) return false;
                addAirCapacity(e,air);
                continue;
            }
            const auto side = [&](int i, int j, Vertex other) {
                if (i < 0) return;
                if (i < nt) {
                    full.A[i].push_back(s.coefficient);
                    full.colIndices[i].push_back(i);
                    if (j >= 0) {
                        full.A[i].push_back(-s.coefficient);
                        full.colIndices[i].push_back(j);
                    }
                }
                if (j < 0) full.b[i] += s.coefficient * tg[other].current_t;
            };
            side(ia,ib,s.b);
            side(ib,ia,s.a);
        }
        return true;
    }

    bool rebuild(ThermalNetwork& net, Result& result, const std::vector<bool>& extra) {
        if (!water || !plan.matchesTopology(vg,tg,extra)) {
            plan = Assembly{};
            if (!indexAssembly(net,extra)) return false;
            plan.np = np;
        }
        np = plan.np;
        plan.valid = false;
        plan.wetLinks.clear();
        plan.wetWalls.reset();
        // Clear every numerical row, retaining vector capacity on wet hits.
        if (!initializeAssemblyRows(result)) return false;
        if (moist.enabled) addMoistSources(net);
        if (!assembleHeatEdges()) return false;
        if (!water) rememberDryControlRows(extra);
        plan.valid = true;
        return true;
    }

    // A massless direct-return coil owns no separate storage
    // equation other than the common mixing row. Prove the actual topology
    // rather than inferring it from the equipment name alone.
    bool fixedDirectCirculation(Vertex coil) const {
        const auto& ac = tg[coil];
        double inlet = 0., supply = 0.;
        unsigned inCount = 0, outCount = 0;
        for (auto e : vg.edges()) {
            const auto& a = vg[vg.source(e)].key;
            const auto& b = vg[vg.target(e)].key;
            if (a != ac.key && b != ac.key) continue;
            const auto& branch = vg[e];
            const double flow = branch.current_enabled ? branch.current_vol : 0.;
            if (FlowCalculation::resolveFlowLaw(branch) != FlowCalculation::FlowLaw::FixedVolume ||
                (branch.current_enabled && branch.current_humidity_generation != 0.) ||
                !(flow >= 0.)) return false;
            if (a == ac.in_node && b == ac.key) {
                inlet += flow; ++inCount;
            } else if (a == ac.key && b == ac.set_node) {
                supply += flow; ++outCount;
            } else return false;
        }
        return inCount == 1 && outCount == 1 && inlet == supply && (!ac.on || inlet > 0.);
    }

    bool sourceFreeCoil(Vertex coil, const std::vector<Edge>& incident) const {
        if (tg[coil].heat_source!=0.) return false;
        for (auto e : incident) {
            if (tg[e].current_enabled && (tg[e].type != "advection" ||
                                          tg[e].moisture_conductance != 0.)) return false;
        }
        return true;
    }

    bool fixedDuctSetting(Vertex coil) const {
        const auto& ac=tg[coil];
        int fans=0, outlets=0;
        for (auto e : vg.edges()) {
            const auto& a=vg[vg.source(e)].key;
            const auto& b=vg[vg.target(e)].key;
            if (a!=ac.key && b!=ac.key) continue;
            const auto& branch=vg[e];
            if (!branch.current_enabled || branch.current_humidity_generation!=0.) return false;
            if (a==ac.in_node && b==ac.key && branch.type=="fan" && branch.subtype=="aircon" &&
                branch.q_max>0. && branch.p_max>0.) ++fans;
            else if (a==ac.key && b!=ac.in_node && branch.type!="fan") ++outlets;
            else return false;
        }
        return fans==1 && outlets>0;
    }

    bool moistAirconTopology(Vertex coil, const std::vector<Edge>& incident) const {
        if (!sourceFreeCoil(coil,incident)) return false;
        // Inactive coils have only transport rows, no controlled outlet.
        if (!tg[coil].on) return true;
        return aircon::airflow::isDuctCentralModel(tg[coil])
            ? fixedDuctSetting(coil) : fixedDirectCirculation(coil);
    }

    int airconInlet(int i, int room) const {
        const auto& ac=tg[vertexAtRow[i]];
        if (!aircon::airflow::isDuctCentralModel(ac)) return room;
        for (int j=0;j<nt;++j)
            if (tg[vertexAtRow[j]].key==ac.in_node && tg[vertexAtRow[j]].calc_x) return j;
        return -1;
    }

    bool prepareEquipment(ThermalNetwork& net, bool coupled, std::vector<bool>& extra) {
        for (auto e : vg.edges())
            if (FlowCalculation::resolveFlowLaw(vg[e]) == FlowCalculation::FlowLaw::Unknown) return false;
        const auto& keys = net.getKeyToVertex();
        for (auto v : net.nodeGroups().air) {
            const auto& unit = tg[v];
            if (unit.type == "aircon" &&
                (!unit.calc_t || !coupled || (water &&
                    !moistAirconTopology(v,net.directTContext().topology.incidentEdges[v])))) return false;
            if (unit.type != "hrv") continue;
            if (!coupled || unit.calc_t || extra[v]) return false;
            auto oa = keys.find(unit.outside_node), ra = keys.find(unit.in_node);
            if (oa == keys.end() || ra == keys.end()) return false;
            const auto params = hrv::readParams(unit);
            extra[v] = true;
            auto sa = keys.find(unit.set_node);
            auto exhaustOut = keys.find(params.exhaust_out);
            if (sa == keys.end()) sa = ra;
            if (exhaustOut == keys.end()) exhaustOut = oa;
            auto supplyTerms = recoveryTerms(unit.outside_node,unit.key);
            auto exhaustTerms = recoveryTerms(unit.in_node,params.exhaust_node);
            if (water && params.exhaust_node.empty()) return false;
            recovery.push_back({v,oa->second,ra->second,sa->second,params.eta_t,params.eta_x,v,false,supplyTerms,exhaustTerms});
            if (!params.exhaust_node.empty()) {
                auto ea = keys.find(params.exhaust_node);
                if (ea == keys.end() || extra[ea->second] || tg[ea->second].calc_t) return false;
                extra[ea->second] = true;
                recovery.push_back({ea->second,ra->second,oa->second,exhaustOut->second,
                                    params.eta_t,params.eta_x,v,true,exhaustTerms,supplyTerms});
            }
        }
        for (const auto& r : recovery)
            if (extra[r.inlet] || extra[r.other] || extra[r.reverseInlet]) return false;
        return true;
    }

    bool prepareThermalRows(ThermalNetwork& net, const std::vector<bool>& extra, Result& result) {
        const auto reuse = [&] {
            if (!water) return plan.matches(vg,tg,extra) && plan.refresh(tg);
            if (!plan.wetWalls || plan.wetWalls->revision != net.getTopologyRevision() ||
                !plan.matchesTopology(vg,tg,extra)) return false;
            nt = plan.nt;
            return refreshWet(net);
        };
        if (reuse()) {
            result.reusedAssembly = true;
            result.pressures = np = plan.np;
            result.temperatures = nt = plan.nt;
            result.walls = static_cast<int>(plan.wallCount());
        } else if (!rebuild(net,result,extra)) return false;
        if (water && np+nt > kReducedUnknownLimit) return false;
        return true;
    }

    bool applyControlRows(ThermalNetwork& net, const std::vector<bool>& extra, bool coupled, Result& result) {
        const auto& keys = net.getKeyToVertex();
        const auto& row = plan.row;

        // Keep room balances in place. Replace the coil's own balance with
        // T_room = T_set (a row permutation of the sequential thermal solve).
        boundary.assign(nt,false);
        std::vector<bool> controlled(nt,false);
        for (int i=0; i<nt; ++i) {
            const auto& ac = tg[vertexAtRow[i]];
            if (ac.type != "aircon") continue;
            if (!ac.on) {
                if (coupled && full.A[i].empty() && full.b[i]==0.)
                    idleAircon.emplace_back(i,net.directTContext().unconstrainedTemperature(tg,vertexAtRow[i]));
                continue;
            }
            if (ac.heat_source != 0.) return false;
            auto room = keys.find(ac.set_node);
            if (room == keys.end() || tg[room->second].type != "normal") return false;
            const int j = row[room->second];
            if (j<0 || j>=nt || controlled[j] || extra[room->second]) return false;
            controlled[j] = boundary[i] = true;
            outlets.push_back(i);
            if (water && ac.current_mode==AirconRequestedMode::Cooling) {
                const int inlet=airconInlet(i,j);
                if (inlet<0) return false;
                reducedCooling.push_back({i,inlet});
            }
            full.A[i] = {1.};
            full.colIndices[i] = {j};
            full.b[i] = ac.current_pre_temp;
        }
        // Supply and exhaust are auxiliary unknowns. Their equations include
        // the return temperature and therefore its Jacobian column.
        for (const auto& r : recovery) {
            const int i = row[r.target];
            if (i<0 || i>=nt || boundary[i] || row[r.inlet]>=nt ||
                row[r.other]>=nt || row[r.reverseInlet]>=nt) return false;
            boundary[i] = true;
            full.A[i] = {1.};
            full.colIndices[i] = {i};
            full.b[i] = 0.;
            // The inlet terms and mass-flow-dependent effectiveness are
            // added at each candidate evaluation (including their Jacobian).
        }
        result.setpoints = static_cast<int>(outlets.size());
        result.recoveryRows = static_cast<int>(recovery.size());
        return true;
    }

    bool eliminateWalls(ThermalNetwork& net, Result& result) {
        if (plan.wallCount() == 0) {
            conductance = Mat::Zero(nt,nt);
            load = Eigen::Map<const Vec>(full.b.data(),nt);
            for (int i=0; i<nt; ++i)
                for (std::size_t k=0; k<full.A[i].size(); ++k)
                    conductance(i,full.colIndices[i][k]) += full.A[i][k];
            return true;
        }
        auto& saved = net.directTContext().dryWallCache;
        // Check both W and B exactly. Changes to sources and fixed temperatures
        // affect only the RHS, which reduce() reads on every prediction.
        if (saved && water && result.reusedAssembly && plan.wetWalls == saved) {
            result.reusedWallFactor = true;
        } else if (saved && saved->rooms == nt && saved->revision == net.getTopologyRevision() &&
            std::equal(full.A.begin()+nt, full.A.end(), saved->values.begin(), saved->values.end()) &&
            std::equal(full.colIndices.begin()+nt, full.colIndices.end(),
                       saved->columns.begin(), saved->columns.end())) {
            result.reusedWallFactor = true;
        } else {
            auto fresh = std::make_shared<ThermalSolverLinearDirect::detail::DryWallCache>();
            if (!fresh->schur.prepare(full, [&](int i) { return i >= nt; })) return false;
            fresh->rooms = nt;
            fresh->revision = net.getTopologyRevision();
            fresh->values.assign(full.A.begin()+nt,full.A.end());
            fresh->columns.assign(full.colIndices.begin()+nt,full.colIndices.end());
            saved = std::move(fresh);
        }
        cache = saved;
        if (water) plan.wetWalls = saved;
        return cache->schur.reduce(full,conductance,load);
    }

    bool build(ThermalNetwork& net, Result& result, bool coupled, NewtonProfile* profile) {
        std::vector<bool> extra(tg.vertexCount(),false);
        if (!prepareEquipment(net,coupled,extra) || !prepareThermalRows(net,extra,result) ||
            !applyControlRows(net,extra,coupled,result)) return false;
        if (profile) profile->enter(NewtonProfile::Schur);
        return eliminateWalls(net,result);
    }

    struct BranchState {
        Vertex a, b;
        double ta, tb;
    };

    // PT and PTX use the same duty equation Q - H and projected fan row.
    // Only PTX has eliminated water columns. PT holds inlet X fixed.
    void assembleMassDuty(const Vec& y, Evaluation& out, double watts, double dMass,
                          double dIn, double dOut, const Mat* sensitivity=nullptr) const {
        const auto [a,b]=plan.ventilationLinks[duct->branch];
        const int q=np+nt;
        out.residual[q]=y[q]-watts;
        out.jac(q,q)=1.;
        addFlowColumns(out.jac,q,duct->branch,-dMass,out,sensitivity);
        out.jac(q,np+ti[a])-=dIn;
        out.jac(q,np+ti[b])-=dOut;
    }

    bool addCoilConstraint(const BranchState& state, const Vec& y, Evaluation& out,
                         const Flow& f) const {
        const auto& [a,b,ta,tb]=state;
        // The equipment limit is on actual processed heat, including
        // the same density correction used by calculateHeatCapacity.
        // The heating coil conserves x. Freeze return humidity for
        // this Jacobian, then refresh the limit after moisture solves.
        const double cpAir = duct->humidHeating
            ? thermal_moist_air::moistAirCp(tg[vertexAtRow[ti[a]]].current_x)
            : duct->sign * archenv::SPECIFIC_HEAT_AIR;
        double dMass = cpAir*(tb-ta);
        double dIn = -cpAir*f.mass, dOut = cpAir*f.mass;
        out.coilHeat = f.mass*dMass;
        if (duct->capacityEnabled && duct->sign < 0.) {
            // Eliminate supply humidity and condensate at the current
            // return humidity. The outer moisture solve updates it.
            const auto& ac = tg[vertexAtRow[ti[b]]];
            const double x = tg[vertexAtRow[ti[a]]].current_x;
            const auto trial=core::humidity::evaluateCoolingCapacityTrial(ac,ta,tb,x,f.mass,duct->limited);
            if (!trial) return false;
            out.coolingLoads=trial->loads;
            out.coilHeat=aircon::latent::totalHeatCapacity(trial->loads);
            out.coolingFeasible=ta>tb && std::isfinite(out.coilHeat) &&
                (!aircon::latent::usesPhysicalCoil(ac) || trial->loads.coilTemp>=ac.min_coil_temperature);
            dIn=trial->dIn;
            dOut=trial->dOut;
            dMass=trial->dMass;
        }
        if (duct->limited) {
            assembleMassDuty(y,out,out.coilHeat,dMass,dIn,dOut);
        } else {
            assembleVolumeDuty(state,y,out,f);
        }
        return true;
    }

    // Sample the same fan law in both pressure/heat and reduced-water
    // trials. During line search all fan properties are local copies.
    bool sampleDuctFan(const Vec& y, double pa, double pb, double ta, double tb,
                       double xa, double xb, Flow& f) const {
        const int s=np+nt+1;
        auto fan=vg[duct->fan];
        const double speed=y[s];
        aircon::airflow::applyFanAffinity(fan,speed);
        f=branchFlow(fan,pa,pb,ta,tb,xa,xb,speed);
        if (!(speed>0. && f.volume>archenv::FLOW_RATE_MIN)) return false;
        return std::isfinite(f.speed);
    }

    // Projection of the command onto the fan speed range. Both the dry and
    // water-eliminated trials use the same bounded sensible-load law.
    void applyDuctSpeedRow(const Vec& y, Evaluation& out) const {
        const int q=np+nt, s=q+1;
        const auto fan = aircon::airflow::projectRunningFan(y[q], duct->minimum, duct->rated);
        out.residual[s]=duct->rated*y[s]-fan.load;
        out.jac(s,s)=duct->rated;
        out.jac(s,q)=-fan.slope;
    }

    void assembleVolumeDuty(const BranchState& state, const Vec& y, Evaluation& out,
                            const Flow& f) const {
        const auto& [a,b,ta,tb]=state;
        const int i=pi[a], j=pi[b], q=np+nt, s=q+1;
        const auto& fan=vg[duct->fan];
        const double rho=archenv::DENSITY_DRY_AIR*f.ratio;
        // Match coilSignedSensibleHeatW (reference density times
        // volumetric flow). Network mass transport still uses rho.
        const double cp = duct->sign * archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR;
        const double k = cp*(tb-ta);
        out.residual[q] = y[q] - k*f.volume;
        out.jac(q,q) = 1.;
        out.jac(q,s) = -k*(f.speed/rho);
        if (i >= 0) out.jac(q,i) = -k*f.dp/rho;
        if (j >= 0) out.jac(q,j) =  k*f.dp/rho;
        const auto buoyancy = [&](double t, double h, double x) {
            return f.dp/rho * archenv::GRAVITY * h * ventilation::pressureDensity(t,x)/(t+273.15);
        };
        out.jac(q,np+ti[a]) = cp*f.volume - k*buoyancy(ta,fan.h_from,vg[a].current_x);
        out.jac(q,np+ti[b]) = -cp*f.volume + k*buoyancy(tb,fan.h_to,vg[b].current_x);
    }

    bool evaluateReducedDuct(const Vec& y, Evaluation& out,const Mat& sensitivity) const {
        // A moist setpoint trial uses the same sensible duty as the
        // ordinary controller, not the total coil enthalpy drop.
        const auto [a,b]=plan.ventilationLinks[duct->branch];
        const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
        const double xa=humidityAt(out,av), xb=humidityAt(out,bv);
        const double ta=ventilationTemperature(y,a), tb=ventilationTemperature(y,b);
        const double mass=out.flows[duct->branch].mass;
        if (!(mass>0.)) return false;
        // Supply X and its reduced derivative already contain the coil response.
        // Differentiating the equipment model here again would count it twice.
        auto heat=thermal_moist_air::linearizeTransport(ta,xa,tb,xb,mass);
        out.coilHeat=duct->sign*heat.residualW;
        if (!std::isfinite(out.coilHeat)) return false;
        if (!duct->limited) heat=thermal_moist_air::linearizeSensible(ta,xa,tb,xb,mass);
        const int q=np+nt;
        const double factor=-duct->sign;
        assembleMassDuty(y,out,duct->sign*heat.residualW,duct->sign*heat.dMass,
                         duct->sign*heat.dSourceT,duct->sign*heat.dTargetT,&sensitivity);
        addReducedHumidityColumn(out,&sensitivity,q,av,factor*heat.dSourceX);
        addReducedHumidityColumn(out,&sensitivity,q,bv,factor*heat.dTargetX);
        return true;
    }

    // Pressure, heat, moisture and equipment rows share dm/d(P,T,X,speed).
    // Only the fixed-mass temperature terms belong in the frozen heat matrix.
    auto branchHeat(const Evaluation& ev, Vertex a, Vertex b, double ta, double tb, double mass) const {
        const double xa=moist.enabled ? humidityAt(ev,plan.thermalIndex[a]) : 0.;
        const double xb=moist.enabled ? humidityAt(ev,plan.thermalIndex[b]) : 0.;
        return thermal_moist_air::linearizeTransport(ta,xa,tb,xb,mass,moist.enabled);
    }

    void addTransport(std::size_t k, double ta, double tb, Evaluation& out,
                      const Mat* sensitivity=nullptr) const {
        const auto [a,b]=plan.ventilationLinks[k];
        const auto& f=out.flows[k];
        if (pi[a]>=0) addFlowColumns(out.jac,pi[a],k,1.,out,sensitivity);
        if (pi[b]>=0) addFlowColumns(out.jac,pi[b],k,-1.,out,sensitivity);

        const int to=f.volume>0 ? ti[b] : ti[a];
        if (to<0 || boundary[to] || std::abs(f.volume)<archenv::FLOW_RATE_MIN) return;
        const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
        const auto heat=branchHeat(out,a,b,ta,tb,f.mass);
        const int row=np+to;
        out.residual[row]+=heat.residualW;
        addReducedHumidityColumn(out,sensitivity,row,av,heat.dSourceX);
        addReducedHumidityColumn(out,sensitivity,row,bv,heat.dTargetX);
        addFlowColumns(out.jac,row,k,heat.dMass,out,sensitivity);
        if (ti[a]>=0) out.frozen(to,ti[a])+=heat.dSourceT;
        if (ti[b]>=0) out.frozen(to,ti[b])+=heat.dTargetT;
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
        if (moist.enabled && r.exhaust && own > 0. && other > 0.) {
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

    void addWetRecoveryRow(const Vec& y, Evaluation& out, const Mat* sensitivity,
                           std::size_t k) const {
        const auto& r=recovery[k];
        const auto oa=r.exhaust ? r.other : r.inlet;
        const auto ra=r.exhaust ? r.inlet : r.other;
        const auto i=plan.row[r.target];
        const auto temperature=[&](Vertex v){return recoveryTemperatureAt(y,v);};
        const auto dry=forwardDryRow(r,out,temperature);
        const auto equation=wetEquation(dry.state,{y[np+i],out.humidity[r.target]},out.wetRecovery[k]);
        auto chain=[&](hrv::AirState d){return equation.dDry.t*d.t+equation.dDry.x*d.x;};
        // Replace the identity outlet-temperature row, not any room balance.
        out.residual[np+i]+=equation.residual-y[np+i];
        out.frozen(i,i)+=equation.dOutlet.t-1.;
        auto addT=[&](Vertex v,hrv::AirState d) {
            const int t=plan.row[v];
            if (t>=0) out.frozen(i,t)+=chain(d);
        };
        addT(oa,dry.dOutdoorT);
        addT(ra,dry.dReturnT);
        addReducedHumidityColumn(out,sensitivity,np+i,oa,chain(dry.dOutdoorX));
        addReducedHumidityColumn(out,sensitivity,np+i,ra,chain(dry.dReturnX));
        addReducedHumidityColumn(out,sensitivity,np+i,r.target,equation.dOutlet.x);
        addMassColumns(out.jac,np+i,r.own,chain(r.exhaust ? dry.dExhaustMass : dry.dSupplyMass),out,sensitivity);
        addMassColumns(out.jac,np+i,r.opposite,chain(r.exhaust ? dry.dSupplyMass : dry.dExhaustMass),out,sensitivity);
    }

    void addRecoveryRows(const Vec& y, Evaluation& out, const Mat* sensitivity=nullptr) const {
        for (std::size_t k=0;k<recovery.size();++k) {
            if (wetPair(out,k)) {
                addWetRecoveryRow(y,out,sensitivity,k);
                continue;
            }
            const auto& r=recovery[k];
            const int i = plan.row[r.target];
            auto temperature = [&](Vertex v) {
                const int t = plan.row[v];
                return t >= 0 ? y[np+t] : tg[v].current_t;
            };
            const auto boundaryState = recoveryTemperature(r,out,temperature);
            out.residual[np+i] -= boundaryState.value;
            for (const auto& [v,coeff] : boundaryState.t) {
                const int t = plan.row[v];
                if (t >= 0) out.frozen(i,t) -= coeff;
            }
            for (const auto& [v,coeff] : boundaryState.x)
                addReducedHumidityColumn(out,sensitivity,np+i,v,-coeff);
            addMassColumns(out.jac,np+i,r.own,-boundaryState.dOwn,out,sensitivity);
            addMassColumns(out.jac,np+i,r.opposite,-boundaryState.dOther,out,sensitivity);
        }
    }

    void applyEquipmentRows(const Vec& y, Evaluation& out) const {
        // As in DirectT, hold the start-of-step value only while both
        // row and column are unused. Recheck after every flow change.
        for (const auto& [i,reference] : idleAircon) {
            if (out.frozen.row(i).isZero(0.) && out.frozen.col(i).isZero(0.) &&
                out.jac.row(np+i).isZero(0.) && out.residual[np+i]==0.) {
                out.frozen(i,i) = 1.;
                out.residual[np+i] = y[np+i]-reference;
            }
        }
        out.jac.block(np,np,nt,nt) += out.frozen;
        if (duct && duct->limited) {
            // Only release Troom = Tset. The physical room balance is unchanged.
            const int row = np + outlets.front();
            out.jac.row(row).setZero();
            out.jac(row,np+nt) = 1.;
            out.residual[row] = y[np+nt] - duct->maximum;
        }
    }

    double ventilationTemperature(const Vec& y, Vertex v) const {
        return ti[v]>=0 ? y[np+ti[v]] : vg[v].current_t;
    }

    bool evaluateDuctFan(const Vec& y, Evaluation& out, const Mat* sensitivity) const {
        if (!duct) return true;
        applyDuctSpeedRow(y,out);
        if (sensitivity) return evaluateReducedDuct(y,out,*sensitivity);
        const auto [a,b]=plan.ventilationLinks[duct->branch];
        return addCoilConstraint({a,b,ventilationTemperature(y,a),ventilationTemperature(y,b)},
                                 y,out,out.flows[duct->branch]);
    }

    bool assembleTransport(const Vec& y, Evaluation& out, Result& result, double maxNorm) const {
        Mat sensitivity;
        if (water) {
            if (!restoreReducedHumidity(y,out,sensitivity,result,maxNorm)) return false;
            addReducedStorage(y,out,sensitivity);
            if (water->appliedPhaseHeat) addPhaseRows(y,out,sensitivity);
        } else if (!evaluateFlows(y,out,nullptr)) return false;
        const Mat* dx=water ? &sensitivity : nullptr;
        size_t k=0;
        for (const auto& [a,b] : plan.ventilationLinks)
            addTransport(k++,ventilationTemperature(y,a),ventilationTemperature(y,b),out,dx);
        addRecoveryRows(y,out,dx);
        return evaluateDuctFan(y,out,dx);
    }

    Evaluation evaluate(const Vec& y, Result& result, double maxNorm=INFINITY) const {
        ++result.evaluations;
        const int size = unknownCount();
        Evaluation out{Vec::Zero(size), Mat::Zero(size,size), conductance, {}, 0, 0};
        out.flows.reserve(vg.edgeCount());
        out.residual.segment(np,nt) = conductance * y.segment(np,nt) - load;
        if (!assembleTransport(y,out,result,maxNorm)) {
            if (!out.assemblyFailure) out.assemblyFailure="transport_assembly";
            out.mass=out.heat=INFINITY;
            return out;
        }
        applyEquipmentRows(y, out);
        out.mass = np ? out.residual.head(np).lpNorm<Eigen::Infinity>() : 0.;
        out.heat = out.residual.tail(size-np).lpNorm<Eigen::Infinity>();
        if (!out.residual.allFinite() || !out.jac.allFinite())
            out.mass = out.heat = INFINITY;
        return out;
    }

    bool checkFull(const Vec& y, const Evaluation& ev, Result& result, bool direct) {
        if (cache) {
            if (!cache->schur.expand(y.segment(np,nt),x)) return false;
        } else x.assign(y.data()+np, y.data()+np+nt);
        std::vector<double> residual(x.size());
        for (std::size_t i=0; i<x.size(); ++i) {
            if (!std::isfinite(x[i]) || x[i] <= -80 || x[i] >= 120) return false;
            residual[i] = ThermalSolverLinearDirect::detail::thermalRowResidual(full, x, i);
        }
        if (water) {
            if (water->appliedPhaseHeat) core::humidity::forEachPhaseHeat(tg,water->terms,
                [&](Vertex v){ return x[plan.row[v]]; },
                [&](Vertex v){ return ev.humidity[v]; },
                [&](Vertex a, Vertex m, const auto& q) {
                    residual[plan.row[a]]+=q.watts;
                    residual[plan.row[m]]-=q.watts;
                });
            for (int i=0;i<nt;++i) {
                const Vertex v=vertexAtRow[i];
                residual[i]+=storageCorrection(v,x[i],ev);
                // A fixed-drain trial can cross the dew point. The active
                // phase solve must see it before checking the final state.
                if (tg[v].calc_x && tg[v].type=="normal" && tg[v].v>0. &&
                    !aircon::latent::unsaturatedBeforeAndAfterSerialization(x[i],ev.humidity[v])) {
                    const auto& ctx=water->network.humiditySolverContext();
                    if (!ctx.roomCondensationActive || !tg[v].calc_t || ctx.rowIndex(v)<0) return false;
                }
            }
        }
        // DuctTrial selected the row before wall expansion. No controlled
        // room is eliminated. Check the physical capacity residual here.
        if (duct && duct->limited) residual[outlets.front()] = ev.coilHeat - duct->maximum;
        // Wall recovery only fills eliminated temperatures. No ventilation
        // endpoint is eliminated, so its mass flow is exactly the evaluated one.
        if (ev.flows.size() != vg.edgeCount()) return false;
        std::size_t k = 0;
        for (auto e : vg.edges()) {
            const auto a = vg.source(e), b = vg.target(e);
            const double ta = ti[a] >= 0 ? x[ti[a]] : vg[a].current_t;
            const double tb = ti[b] >= 0 ? x[ti[b]] : vg[b].current_t;
            const auto& f = ev.flows[k++];
            if (!std::isfinite(f.volume) || !std::isfinite(f.mass)) return false;
            if (direct && !std::isfinite(f.ratio)) return false;
            const int to = f.volume > 0 ? ti[b] : ti[a];
            if (to >= 0 && !boundary[to] && std::abs(f.volume) >= archenv::FLOW_RATE_MIN)
                residual[to] += branchHeat(ev,a,b,ta,tb,f.mass).residualW;
        }
        result.wetRecoveryRows=0;
        for (std::size_t k=0;k<recovery.size();++k) {
            const auto& r=recovery[k];
            auto temperature = [&](Vertex v) {
                const int t = plan.row[v];
                return t >= 0 ? x[t] : tg[v].current_t;
            };
            const int i=plan.row[r.target];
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
                    std::abs(outlet.x-eq.air.x)>water->tolerance) return false;
                residual[i]+=wetEquation(dry.state,outlet,wet).residual-outlet.t;
                result.wetRecoveryRows+=static_cast<int>(wet);
            } else residual[i]-=recoveryTemperature(r,ev,temperature).value;
            if (water && !aircon::latent::unsaturatedBeforeAndAfterSerialization(
                    temperature(r.target),ev.humidity[r.target])) return false;
        }
        for (double r : residual) {
            if (!std::isfinite(r)) return false;
            result.fullHeatResidual = std::max(result.fullHeatResidual,std::abs(r));
        }
        return result.fullHeatResidual <= heatTol;
    }
};

bool valid(const Vec& y, int nt, bool duct = false) {
    if (duct && !(y[y.size()-1] > 0 && y[y.size()-1] <= 1)) return false;
    const auto t = y.segment(y.size()-nt-(duct ? 2 : 0),nt);
    return y.allFinite() && t.minCoeff() > -80 && t.maxCoeff() < 120;
}

// Newton step. An empty vector means a singular Jacobian. Partial pivoting
// serves the regular case. It does not reveal rank, so a small pivot or a
// non-finite step is decided by the full-pivoting factorization as before.
Vec newtonStep(const Evaluation& ev, int size) {
    const Eigen::PartialPivLU<Mat> partial(ev.jac.topLeftCorner(size,size));
    const auto pivots = partial.matrixLU().diagonal().cwiseAbs();
    const double largest = pivots.maxCoeff();
    if (std::isfinite(largest) && pivots.minCoeff() > 1e-13 * largest) {
        Vec step = partial.solve(-ev.residual.head(size));
        if (step.allFinite()) return step;
    }
    const Eigen::FullPivLU<Mat> full(ev.jac.topLeftCorner(size,size));
    if (!full.isInvertible()) return {};
    return full.solve(-ev.residual.head(size));
}

template<class Evaluate, class Accept>
bool backtrack(const Model& model, Vec& y, Evaluation& ev, const Vec& d, int size,
               Evaluate evaluate, Accept accept) {
    for (double scale = 1.; scale >= 1./65536; scale *= 0.5) {
        Vec candidate = y;
        candidate.head(size) += scale*d;
        // The unconstrained setpoint trial can request more than rated
        // airflow. Stay on the fan curve while evaluating the required load.
        if (model.duct && model.duct->useLimitStartup())
            candidate[model.np+model.nt+1] = std::min(candidate[model.np+model.nt+1],1.);
        if (!valid(candidate, model.nt, model.duct.has_value())) continue;
        auto trial = evaluate(candidate);
        if (accept(trial)) {
            y.swap(candidate);
            ev = std::move(trial);
            return true;
        }
    }
    return false;
}

// Restore P at fixed T and X when a coupled row cannot yet be
// assembled or has lost its thermal anchor before flow balance.
bool seedPressure(const Model& model, Vec& y, const std::vector<double>& humidity,
                  Result& result, int& iterations, int budget) {
    Vec trial=y;
    auto p=model.pressureSeed(trial,humidity,result);
    while (std::isfinite(p.mass) && p.mass>massTol && iterations<budget) {
        const Vec d=newtonStep(p,model.np);
        if (!d.size() || !backtrack(model,trial,p,d,model.np,
                [&](const Vec& z) { return model.pressureSeed(z,humidity,result); },
                [&](const Evaluation& e) { return e.mass<p.mass; })) return false;
        ++iterations;
    }
    if (!(p.mass<=massTol)) return false;
    y.swap(trial);
    return true;
}

bool improve(const Model& model, Vec& y, Evaluation& ev, Result& result, int& iteration, int budget = 100) {
    const int size=static_cast<int>(y.size());
    const Vec d=newtonStep(ev,size);
    if (!d.size()) {
        if (!model.np || ev.mass<=massTol) return false;
        // A zero or reversed flow can leave an air/coil temperature
        // unanchored. Recover the pressure block, not the full state,
        // and reassemble using the same Newton iteration budget.
        int used=0;
        const bool initialized=seedPressure(model,y,ev.humidity,result,used,std::min(32,budget-iteration));
        iteration+=std::max(0,used-1);
        if (!initialized) return false;
        ev=model.evaluate(y,result);
        return true;
    }
    return backtrack(model,y,ev,d,size,
        [&](const Vec& trial) { return model.evaluate(trial,result,ev.norm()); },
        [&](const Evaluation& trial) { return trial.norm() < ev.norm(); });
}

// A duct trial can switch between a prescribed room temperature and a
// binding equipment capacity. All changes stay in the trial vector and Model.
struct DuctTrial {
    enum class Action { Verify, Reevaluate, Reject };

    Model& model;
    Vec& y;
    Result& result;
    const bool refresh;
    const int q = model.np + model.nt;
    const double initialSpeed = model.duct ? y[q+1] : 0.;
    bool testedLimit = false;
    bool failedSetpoint = false;

    void startLimit() {
        testedLimit = true;
        auto& d = *model.duct;
        d.limited = true;
        y[q] = d.maximum;
        y[q+1] = d.limitSpeed();
    }

    void warmStart() {
        if (!model.duct || !model.duct->capacityEnabled) return;
        const int coil = model.outlets.front();
        const int room = model.full.colIndices[coil].front();
        if (refresh || (!model.water && model.duct->sign*(y[model.np+room]-model.full.b[coil]) < -1e-5))
            startLimit();
    }

    bool tryLimit(Evaluation& ev) {
        if (!model.duct || !model.duct->capacityEnabled || testedLimit) return false;
        // PTX must first prove that the setpoint needs the maximum fan
        // command. Otherwise let the controller retry at higher speed.
        if (model.water && (failedSetpoint ||
            y[q+1] + aircon::airflow::kFanTrialRatioTol < model.duct->limitSpeed())) return false;
        // An infeasible cold outlet may be far from the physical branch.
        if (model.duct->sign < 0.) model.restoreNetwork(y);
        startLimit();
        ev = model.evaluate(y,result);
        return true;
    }

    Action reject(const char* reason) {
        result.rejection = reason;
        return Action::Reject;
    }

    Action releaseLimit(Evaluation& ev, int coil, int room) {
        auto& d = *model.duct;
        if (failedSetpoint && d.sign < 0.) return reject("newton_step");
        d.limited = false;
        if (d.sign < 0. && !refresh) {
            model.restoreNetwork(y);
            y[q] = initialSpeed*d.rated;
            y[q+1] = initialSpeed;
        } else {
            y[model.np+room] = model.full.b[coil];
        }
        ev = model.evaluate(y,result);
        return Action::Reevaluate;
    }

    Action check(Evaluation& ev) {
        auto& d = *model.duct;
        using State = AirconControlState;
        const int coil = model.outlets.front();
        const int room = model.full.colIndices[coil].front();
        const double unmet = d.sign*(model.full.b[coil]-y[model.np+room]);
        const auto next = d.duty(y[q],ev.coilHeat,unmet);
        // Only the controller may commit OFF (duration and airflow guards).
        if (next == State::Off) return reject("duct_load");
        if (!d.limited && d.capacityEnabled && next == State::CapacityLimited)
            return tryLimit(ev) ? Action::Reevaluate : reject("duct_load");
        if (d.limited && next == State::SetpointControlled)
            return releaseLimit(ev,coil,room);
        if (d.limited && std::abs(y[q+1]-d.limitSpeed()) > 1e-8) return reject("duct_speed");
        if (!d.limited && d.sign < 0. && !refresh &&
            model.tg[model.vertexAtRow[coil]].aircon_control_state == State::Off)
            return reject("duct_ineligible");
        if (!ev.coolingFeasible || (!d.limited && y[q] > d.maximum)) return reject("duct_load");
        return Action::Verify;
    }
};

// Short-lived view of one fully expanded candidate. Verification only reads
// the network. A rejected direct solve must not seed the sequential fallback.
struct TrialCandidate {
    const Model& model;
    const Vec& y;
    const Evaluation& ev;
    Result& result;
    bool* controlOnly;

    bool reject(const char* reason) const {
        result.rejection = reason;
        return false;
    }

    struct CoilFlow {
        double volume=0., equivalent=0., discharge=0.;
        bool reverse=false;

        bool oneWay() const {
            return !reverse && equivalent>aircon::tol::kHasFlowM3s &&
                   std::abs(discharge-equivalent)*archenv::DENSITY_DRY_AIR<=massTol;
        }
    };

    CoilFlow coilFlow(const VertexProperties& ac) const {
        const auto& keys = model.vent.getKeyToVertex();
        const auto inlet = keys.find(ac.in_node), coil = keys.find(ac.key);
        CoilFlow flow;
        if (inlet == keys.end() || coil == keys.end()) return flow;
        for (std::size_t k=0; k<ev.flows.size(); ++k) {
            const auto [from,to] = model.plan.ventilationLinks[k];
            const auto& f = ev.flows[k];
            if (from==coil->second) {
                flow.reverse |= f.volume<0.;
                flow.discharge += f.volume*f.ratio;
            }
            if ((from==inlet->second && to==coil->second && f.volume>0.) ||
                (to==inlet->second && from==coil->second && f.volume<0.)) {
                flow.volume += std::abs(f.volume);
                flow.equivalent += std::abs(f.volume)*f.ratio;
            }
        }
        return flow;
    }

    // Stage duty with the verified flow. A rejected trial never mutates equipment.
    std::vector<std::pair<Vertex,double>> duties{};

    bool verifyMoistAircon(int i, int room, const CoilFlow& flow) {
        const auto& ac = model.tg[model.vertexAtRow[i]];
        const int inlet=model.airconInlet(i,room);
        const bool duct = aircon::airflow::isDuctCentralModel(ac);
        if (inlet<0 || (duct && !flow.oneWay()))
            return reject("duct_transport");
        const double xi = model.humidityAt(ev,model.vertexAtRow[inlet]);
        const double xo = model.humidityAt(ev,model.vertexAtRow[i]);
        std::optional<double> checkedSupplyX;
        if (ac.current_mode==AirconRequestedMode::Cooling) {
            const auto it=std::find_if(model.reducedCooling.begin(),model.reducedCooling.end(),
                                      [i](const auto& r){return r.outlet==i;});
            if (it==model.reducedCooling.end()) return reject("cooling_water_row");
            const auto& loads=ev.reducedCoolingLoads[it-model.reducedCooling.begin()];
            if (model.moist.enabled) checkedSupplyX=loads.supplyX;
            if (std::abs(xo-loads.supplyX)>aircon::tol::kSupplyX ||
                !aircon::latent::unsaturatedBeforeAndAfterSerialization(model.x[i],xo) ||
                loads.reheatCapacity>0. || loads.humidityCapacityLimited ||
                (aircon::latent::usesPhysicalCoil(ac) && loads.coilTemp<ac.min_coil_temperature))
                return reject("cooling_water");
        } else if (std::abs(xi-xo)>aircon::tol::kSupplyX) return reject("heating_water");
        if (!feasibleRacTrial(ac,model.x[inlet],xi,model.x[i],flow.equivalent,true,
                              &result.rejection,controlOnly,checkedSupplyX)) return false;
        const auto heat = duct ? thermal_moist_air::signedSensibleHeatW : thermal_moist_air::signedProcessedHeatW;
        duties.emplace_back(model.vertexAtRow[i],heat(model.x[inlet],xi,model.x[i],xo,
            duct && !model.moist.enabled ? flow.volume : flow.equivalent,model.moist.enabled));
        return true;
    }

    bool verifyDirect(const SimulationConstants& constants) {
        // A zero residual alone does not identify an unanchored network.
        if (result.fullHeatResidual > effectiveThermalBalanceToleranceW(constants) ||
            !ev.jac.fullPivLu().isInvertible()) return reject("full_jacobian");
        for (int i : model.outlets) {
            const auto& ac = model.tg[model.vertexAtRow[i]];
            const bool constrained = model.outlets.size() == 1 &&
                aircon::capacity::heatingConstraintEnabled(ac);
            if (!model.water && !constrained && (ac.model!="RAC" || ac.in_node!=ac.set_node ||
                ac.control_mode!=AirconControlMode::TemperaturePriority)) continue;
            // The constraint column names the solved inlet, not the previous state.
            const int room = model.full.colIndices[i].front();
            const auto flow = coilFlow(ac);
            if (model.water) {
                if (!verifyMoistAircon(i,room,flow)) return false;
                continue;
            }
            if (constrained) {
                // The fixed-temperature Newton trial cannot enforce a
                // binding heat rate. Defer before committing any state.
                std::string source;
                const auto rating = aircon::capacity::resolveMaxHeatCapacity(
                    ac, OperationMode::Heating, source);
                const double cp = constants.humidityCalc
                    ? thermal_moist_air::moistAirCp(model.tg[model.vertexAtRow[room]].current_x)
                    : archenv::SPECIFIC_HEAT_AIR;
                const double load = thermal_moist_air::massFlowKgPerS(flow.equivalent) *
                    cp * (model.x[i] - model.x[room]);
                if (rating && load > *rating) return reject("heating_capacity");
                continue;
            }
            if (!feasibleRacTrial(ac,model.x[room],model.tg[model.vertexAtRow[room]].current_x,
                                  model.x[i],flow.equivalent,constants.humidityCalc,&result.rejection,controlOnly)) return false;
        }
        return true;
    }

    void prepareCommittedTopology(ThermalNetwork& thermal, bool coupled) const {
        auto& ctx = thermal.directTContext();
        if (model.moist.enabled) {
            ctx.topology.moist = model.moist;
            ctx.topology.rhsCoeffSig = 0;
        } else ctx.topology.moist.enabled = false;
        if (coupled) {
            ctx.topology.rhsCoeffSig = 0;
            ThermalSolverLinearDirect::detail::fillFixedRowAirconVertex(
                thermal.getGraph(),ctx.topology);
        }
    }

    void commitMoistAirconDuty(Graph& tg, const std::vector<Vertex>& aircons) const {
        if (!model.water) return;
        for (Vertex v : aircons) tg[v].required_heat_w = std::numeric_limits<double>::quiet_NaN();
        for (const auto& [v,heat] : duties) tg[v].required_heat_w = heat;
    }

    bool commitDirect(ThermalNetwork& thermal, Graph& graph, bool coupled, bool refresh) const {
        const int n = model.nt, np = model.np;
        auto& ctx = thermal.directTContext();
        ThermalSolverLinearDirect::detail::ensureThermalTopology(thermal,ctx);
        if (ctx.topology.parameterIndexToVertex.size()+model.recovery.size() != model.x.size()) return reject("topology");
        // No writes to either physical state until the full candidate is checked.
        // A Newton commit changes flow and room temperatures, not the
        // constant rows (no advection or controlled rooms). Preserve the
        // sequential Schur factor only for the same verified wall block.
        auto& plan = ctx.system.constantRows;
        if (plan.valid && (!result.reusedWallFactor ||
            !plan.matches(ctx.topology.parameterIndexToVertex.size(),
                ThermalSolverLinearDirect::detail::computeCoeffSignatureBreakdown(
                    thermal.getGraph(),ctx.topology).enableSig,model.moist.enabled))) {
            plan.valid = false;
            ctx.schur.reset();
        }
        ctx.solutionReuse.valid = false;
        ctx.postprocessReuse.valid = false;
        prepareCommittedTopology(thermal,coupled);
        auto& tg = thermal.getGraph();
        for (std::size_t i = 0; i < model.x.size(); ++i)
            tg[model.vertexAtRow[i]].current_t = model.x[i];
        commitMoistAirconDuty(tg,ctx.topology.airconVertices);
        if (model.duct && model.duct->limited) {
            const int coil = model.outlets.front();
            auto& ac = tg[model.vertexAtRow[coil]];
            ac.current_pre_temp = model.x[model.full.colIndices[coil].front()];
            ac.aircon_control_state = AirconControlState::CapacityLimited;
            result.ductHeatingLimited = model.duct->sign > 0.;
            result.ductCoolingLimited = model.duct->sign < 0.;
        } else if (refresh) {
            auto& ac = tg[model.vertexAtRow[model.outlets.front()]];
            ac.current_pre_temp = ac.current_requested_pre_temp;
            ac.aircon_control_state = AirconControlState::SetpointControlled;
        }
        if (model.duct)
            aircon::airflow::applyFanAffinity(graph[model.duct->fan],y[np+n+1]);
        // Use the traversal checked by checkFull. Edge IDs are insertion order.
        std::size_t k = 0;
        for (auto edge : graph.edges()) {
            const auto& f = ev.flows[k++];
            graph[edge].flow_rate = f.volume;
            graph[edge].advection_density_ratio = f.ratio;
        }
        return true;
    }

    void commitRecoveryHumidity(VentilationNetwork& vent, ThermalNetwork& thermal) const {
        if (!model.water) return;
        auto& tg = thermal.getGraph();
        auto& vg = vent.getGraph();
        const auto& keys = vent.getKeyToVertex();
        for (const auto& r : model.recovery) {
            tg[r.target].current_x=ev.humidity[r.target];
            const auto it=keys.find(tg[r.target].key);
            if (it!=keys.end()) vg[it->second].current_x=ev.humidity[r.target];
        }
    }

    void commit(VentilationNetwork& vent, ThermalNetwork& thermal,
                const SimulationConstants& constants, Method method, bool refresh) const {
        auto& graph = vent.getGraph();
        const bool direct = isDirectMethod(method);
        if (direct && !commitDirect(thermal, graph, method == Method::CoupledNewton, refresh)) return;
        const int np = model.np;
        for (auto v : graph.vertices()) {
            if (model.pi[v]>=0) graph[v].current_p=y[model.pi[v]];
            if (model.ti[v]>=0) graph[v].current_t=y[np+model.ti[v]];
        }
        if (direct) {
            // HRV outlet humidity is a boundary for the ordinary water
            // update; commit only these derived boundaries after all checks.
            commitRecoveryHumidity(vent,thermal);
            vent.refreshDensityCache();
            vent.setLastPressureConverged(true);
            thermal.syncFlowRatesFromVentilationNetwork(vent);
            for (std::size_t k=0;k<model.reducedCooling.size();++k) {
                const auto& ac=model.tg[model.vertexAtRow[model.reducedCooling[k].outlet]];
                aircon::latent::applySupplyHumidityToAirconNode(
                    thermal,ac.key,ev.reducedCoolingLoads[k],aircon::tol::kSupplyX,1.);
            }
            if (result.ductCoolingLimited && !model.water && !constants.moistureCouplingEnabled) {
                // Feed the solved boundary into the upcoming moisture
                // solve. The controller checks it again at the new return x.
                const auto& ac = model.tg[model.vertexAtRow[model.outlets.front()]];
                aircon::latent::applySupplyHumidityToAirconNode(
                    thermal, ac.key, ev.coolingLoads, aircon::tol::kSupplyX, 1.);
            }
            // The water-reduced trial does not apply room/material humidity
            // here. The ordinary humidity update reuses the matrix/solution
            // when the assembled system matches and applies X through its existing
            // state/diagnostic path before acceptance.
            // The outer accepted-state check computes heat rates and thermal diagnostics.
        }
        if (direct && model.water) {
            auto& ctx = model.water->network.humiditySolverContext();
            for (Vertex v : ctx.updateVertices) ctx.coupledTrialX.emplace_back(v,ev.humidity[v]);
        }
        result.accepted = true;
    }
};
} // namespace

static bool supportsTrial(const SimulationConstants& c, Method method, bool duct) {
    if (c.needsCoupledHumidity())
        return method == Method::CoupledNewton && (!duct || c.moistEnthalpyEnabled) && supportsWaterElimination(c);
    return c.pressureCalc && c.temperatureCalc && (!c.humidityCalc || method == Method::CoupledNewton);
}

struct TrialInputs {
    VentilationNetwork& vent;
    ThermalNetwork& thermal;
    const SimulationConstants& constants;
    Method method;
    NewtonProfile* profile;
    bool solveDuct = false;
    bool refresh = false;
    HumidityNetwork* humidity = nullptr;
    const std::vector<double>* appliedPhaseHeat = nullptr;
    bool* controlOnly = nullptr;
};

static Result solveTrial(const TrialInputs& inputs, bool eliminateWater, int budget) {
    const auto& [vent, thermal, constants, method, profile, solveDuct, refresh,
                 humidity, appliedPhaseHeat, controlOnly] = inputs;
    Result result;
    const auto reject = [&](const char* reason) {
        result.rejection = reason;
        return result;
    };
    const bool coupled = method == Method::CoupledNewton;
    auto& graph = vent.getGraph();
    const bool direct = isDirectMethod(method);
    Model model(vent,thermal,eliminateWater);
    if (eliminateWater && !model.prepareMoist(thermal,constants)) return reject("moist_ineligible");
    if (eliminateWater && !model.prepareReducedHumidity(thermal,constants,humidity,appliedPhaseHeat))
        return reject("humidity_elimination_ineligible");
    if (!model.build(thermal,result,coupled,profile)) return reject("model_build");
    if (profile) profile->enter(NewtonProfile::Iteration);
    const int n = model.nt, np = model.np;
    if (solveDuct && (!coupled || !model.bindDuct(refresh,constants.humidityCalc))) return reject("duct_ineligible");
    Vec y(model.unknownCount());
    if (solveDuct) {
        const auto& d = *model.duct;
        const auto& fan = graph[d.fan];
        const double speed = std::clamp(fan.q_max/fan.q_max_rated, d.minimum/d.rated, 1.);
        y[np+n] = speed*d.rated;
        y[np+n+1] = speed;
    }
    DuctTrial ductTrial{model, y, result, refresh};
    model.restoreNetwork(y);
    if (!valid(y,n,solveDuct)) return reject("initial_state");
    ductTrial.warmStart();
    auto ev = model.evaluate(y,result);
    int initialized=0;
    if (eliminateWater && ev.assemblyFailure && np &&
        ev.flows.size()==graph.edgeCount() &&
        ev.residual.head(np).allFinite() &&
        ev.residual.head(np).lpNorm<Eigen::Infinity>()>massTol &&
        seedPressure(model,y,model.water->base,result,initialized,std::min(32,budget)))
        ev=model.evaluate(y,result);
    for (int it=initialized; it<=budget; ++it) {
        result.iterations = it;
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (ev.assemblyFailure) return reject(ev.assemblyFailure);
        if (!std::isfinite(ev.norm())) return reject("nonfinite_residual");
        if (ev.converged(direct,constants)) {
            if (profile) profile->enter(NewtonProfile::Verify);
            if (solveDuct) {
                const auto action = ductTrial.check(ev);
                if (action == DuctTrial::Action::Reevaluate) continue;
                if (action == DuctTrial::Action::Reject) return result;
            }
            if (!model.checkFull(y,ev,result,direct)) return reject("full_balance");
            TrialCandidate candidate{model, y, ev, result, controlOnly};
            if (direct && !candidate.verifyDirect(constants)) return result;
            if (direct && profile) profile->enter(NewtonProfile::Commit);
            candidate.commit(vent, thermal, constants, method, refresh);
            return result;
        }
        if (it == budget) break;
        if (!improve(model,y,ev,result,it,budget)) {
            // An infeasible setpoint may require an invalid outlet
            // temperature. A bounded trial must still prove unmet demand.
            ductTrial.failedSetpoint = true;
            if (ductTrial.tryLimit(ev)) continue;
            return reject("newton_step");
        }
    }
    return reject("iteration_limit");
}

static Result solveWithHumidityPolicy(const TrialInputs& inputs) {
    constexpr int maxIterations = 100;
    const auto& c = inputs.constants;
    Result rejected;
    if (!supportsTrial(c, inputs.method, inputs.solveDuct)) {
        rejected.rejection = "unsupported_mode";
        return rejected;
    }
    if (isDirectMethod(inputs.method) && (!(c.ventilationTolerance > 0) ||
                                         !(effectiveThermalBalanceToleranceW(c) > 0))) {
        rejected.rejection = "invalid_tolerance";
        return rejected;
    }
    ventilation::flow_curve::applySimulationTuning(c);
    const bool coupledWater = c.needsCoupledHumidity();
    auto first = solveTrial(inputs, coupledWater, maxIterations);

    // Frozen inlet humidity can overstate total coil demand. Recheck the
    // same RAC setpoint once with X eliminated, sharing the Newton budget.
    if (coupledWater || inputs.solveDuct || inputs.method != Method::CoupledNewton ||
        !first.rejection || std::string_view(first.rejection) != "rac_capacity" ||
        first.iterations >= maxIterations || !supportsWaterElimination(c) ||
        !eligibleMoistState(inputs.thermal)) return first;

    if (inputs.controlOnly) *inputs.controlOnly = false;
    auto next = solveTrial(inputs, true, maxIterations - first.iterations);
    next.evaluations += first.evaluations;
    next.iterations += first.iterations;
    return next;
}

Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method) {
    return solveWithHumidityPolicy({vent, thermal, constants, method, nullptr});
}

std::optional<Method> TrialMode::method() const {
    if (coupled()) return Method::CoupledNewton;
    if (name == "newton_direct") return Method::DirectNewton;
    if (name == "newton") return Method::Newton;
    return std::nullopt;
}

bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs, TrialMode mode,
                   const char** rejection, bool solveDuct, bool* refreshLimit, HumidityNetwork* humidity,
                   const std::vector<double>* appliedPhaseHeat, bool* controlOnly) {
    const auto method = mode.method();
    if (!method) return false;
    const bool downstreamHumidity = *method == Method::CoupledNewton && !constants.needsCoupledHumidity();
    const bool direct = isDirectMethod(*method);
    std::optional<NewtonProfile> profile;
    const char* flag = std::getenv("VTSIMNX_NEWTON_PROFILE");
    if (flag && std::string_view(flag)=="1") profile.emplace();
    Result result;
    if (mode.moist() != constants.needsCoupledHumidity())
        result.rejection = "unsupported_mode";
    else
        result = solveWithHumidityPolicy({vent, thermal, constants, *method,
                                   profile ? &*profile : nullptr, solveDuct,
                                   refreshLimit && *refreshLimit, humidity, appliedPhaseHeat, controlOnly});
    if (profile) profile->enter(NewtonProfile::Control);
    if (downstreamHumidity && result.accepted) {
        // Update latent boundaries with the same eta_x and recovery mode as
        // the sequential path, then compute load before any fan/control trial.
        hrv::updateSupplyBoundaries(thermal,vent,false,logs,constants.logVerbosity,false,true);
        auto& ctx = thermal.directTContext();
        const auto& plan = *ctx.dryAssembly;
        auto& vg = vent.getGraph();
        const auto& tg = thermal.getGraph();
        for (auto v : vg.vertices())
            vg[v].current_t = tg[plan.thermalIndex[v]].current_t;
        ThermalSolverLinearDirect::detail::postprocessAndReport(
            thermal,thermal.getGraph(),ctx.topology,thermal.getGraph().vertexCount(),
            ctx.topology.parameterIndexToVertex.size(),constants,"HVAC-Newton",logs,
            std::chrono::high_resolution_clock::now(),ctx.stats,nullptr,false,&plan.full.constantRows);
        if (!thermal.getLastThermalConverged()) {
            result.accepted = false;
            result.rejection = "thermal_postprocess";
        }
    }
    if (rejection) *rejection = result.rejection;
    if (refreshLimit) *refreshLimit = result.accepted &&
        (result.ductCoolingLimited || (result.ductHeatingLimited && constants.humidityCalc));
    if (profile) profile->report(result,result.accepted);
    if (constants.logVerbosity > 0)
        logs << "[beta-coupling] " << mode.name << " accepted=" << result.accepted
             << " duct=" << solveDuct << " ductHeatingLimited=" << result.ductHeatingLimited
             << " ductCoolingLimited=" << result.ductCoolingLimited
             << " rejection=" << (result.rejection ? result.rejection : "none")
             << " iterations=" << result.iterations << " evaluations=" << result.evaluations
             << " method=" << (*method == Method::Newton ? std::string_view("newton") : mode.name)
             << " p=" << result.pressures << " t=" << result.temperatures
             << " xEliminated=" << result.humidities
             << " walls=" << result.walls << " reused=" << result.reusedWallFactor
             << " setpoints=" << result.setpoints << " recoveryRows=" << result.recoveryRows
             << " wetRecoveryRows=" << result.wetRecoveryRows
             << " controlOnly=" << (controlOnly && *controlOnly && result.accepted)
             << " fullHeat=" << result.fullHeatResidual << " direct=" << (direct && result.accepted) << '\n';
    return direct && result.accepted;
}
} // namespace beta_coupling

#ifdef VTSIMNX_TEST_REDUCED_JACOBIAN
#include "tests_cpp/reduced_jacobian_check.inc"
#endif
