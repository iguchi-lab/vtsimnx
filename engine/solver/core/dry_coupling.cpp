#include "core/ventilation/air_density.h"
#include "aircon/heating_constraint.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_airflow.h"
#include "core/dry_coupling.h"
#include "simulation_runner_helpers.h"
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
#include "core/ventilation/passive_dead_end_reduction.h"
#include <Eigen/Dense>
#include <boost/range/iterator_range.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <optional>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <sstream>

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

// Evaluate the same moist hydrostatic head without intermediate double
// rounding before subtracting nearly equal pressures. No change to the
// density law, physical balances, or acceptance tolerances.
static long double moistPressureHead(double p, double t, double x, double h) {
    const long double rhoDry=static_cast<long double>(archenv::STANDARD_ATMOSPHERIC_PRESSURE)/
        (static_cast<long double>(archenv::GAS_CONSTANT_DRY_AIR)*(static_cast<long double>(t)+273.15));
    const long double rhoAir=rhoDry/(1.L+static_cast<long double>(x)/static_cast<long double>(0.622))*(1.L+x);
    return static_cast<long double>(p)-rhoAir*static_cast<long double>(archenv::GRAVITY)*h;
}

static Flow evaluateFlow(const EdgeProperties& e, double ps, double pt, double ts, double tt, double& ratio, double xs = 0., double xt = 0.) {
    using FlowCalculation::FlowLaw;
    const auto law = FlowCalculation::resolveFlowLaw(e);
    const double rs = ventilation::pressureDensity(ts,xs), rt = ventilation::pressureDensity(tt,xt);
    const double rds = ventilation::dryFromPressureDensity(rs,xs), rdt = ventilation::dryFromPressureDensity(rt,xt);
    const double ds = -rs / (ts + 273.15), dt = -rt / (tt + 273.15);
    const auto& tuning = ventilation::flow_curve::runtimeTuning();
    const double z = tuning.moistDensity ? static_cast<double>(
        moistPressureHead(ps,ts,xs,e.h_from)-moistPressureHead(pt,tt,xt,e.h_to)) :
        (ps - rs * archenv::GRAVITY * e.h_from) - (pt - rt * archenv::GRAVITY * e.h_to);
    const double rk = ventilation::coefficientDensity(z, rs, rt);
    const double q = FlowCalculation::calculateUnifiedFlow(z, e, law, rk);
    const double slope = FlowJacobianCommon::calculateJacobian(z, e, law, rk);
    ratio = tuning.massBalance ? ventilation::massFlowRatio(law,q,rds,rdt) : 1.;
    const double rho = archenv::DENSITY_DRY_AIR * ratio;
    const double m = rho * q, dp = rho * slope;
    Flow f{q, m, dp, -dp * archenv::GRAVITY * e.h_from * ds,
                      dp * archenv::GRAVITY * e.h_to * dt};
    if (tuning.massBalance && law != FlowLaw::FixedVolume) {
        // Fan flow can be positive at negative pressure. Advected mass uses sign(q).
        if (q >= 0) f.ts += (-rds / (ts + 273.15)) * q;
        else f.tt += (-rdt / (tt + 273.15)) * q;
        if (tuning.openingDensityUpwind &&
            (law == FlowLaw::SimpleOpening || law == FlowLaw::PressureLoss)) {
            if (z >= 0) f.ts -= 0.5 * m * ds / rk;
            else f.tt -= 0.5 * m * dt / rk;
        }
    }
    if (tuning.moistDensity) {
        // rho_da = rho_dry(T)/(1+x/epsilon), rho_air = (1+x)*rho_da.
        // Hydrostatic pressure and coefficient density use rho_air;
        // transported dry-air mass uses rho_da, with its own upwind sign.
        constexpr double eps = 0.622;
        const double dxs = -rds/(eps+xs), dxt = -rdt/(eps+xt);
        const double dRs = (eps-1.)*rds/(eps+xs), dRt = (eps-1.)*rdt/(eps+xt);
        f.xs = -dp*archenv::GRAVITY*e.h_from*dRs;
        f.xt =  dp*archenv::GRAVITY*e.h_to*dRt;
        if (tuning.massBalance && law != FlowLaw::FixedVolume &&
            law != FlowLaw::Disabled && law != FlowLaw::Unknown) {
            if (q >= 0.) f.xs += dxs*q;
            else f.xt += dxt*q;
            if (tuning.openingDensityUpwind &&
                (law == FlowLaw::SimpleOpening || law == FlowLaw::PressureLoss)) {
                if (z >= 0.) f.xs -= .5*m*dRs/rk;
                else f.xt -= .5*m*dRt/rk;
            }
        }
    }
    return f;
}

Flow branchFlow(const EdgeProperties& e, double ps, double pt, double ts, double tt,
                double xs, double xt) {
    double ratio;
    return evaluateFlow(e,ps,pt,ts,tt,ratio,xs,xt);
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
    struct Transport { double volume, mass, ratio, dp, ts, tt, xs=0., xt=0.; };
    std::vector<Transport> flows;
    double mass, heat;
    double coilHeat = 0.;
    bool coolingFeasible = true;
    bool deferredTangent = false; // merit lower bound only; never commit
    aircon::latent::LatentProcessResult coolingLoads{};
    std::vector<double> humidity; // local, never committed during line search
    std::vector<bool> wetRecovery; // phase set local to this candidate
    std::vector<aircon::latent::LatentProcessResult> reducedCoolingLoads;
    double norm() const { return std::max(mass / massTol, heat / heatTol); }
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
    static Assembly& workspace(ThermalNetwork& net) {
        auto& saved = net.directTContext().dryAssembly;
        if (!saved) saved = std::make_shared<Assembly>();
        return *saved;
    }
    // A moist trial changes the assembly at every X iterate. Keep its
    // coefficients entirely separate from the reusable dry plan.
    std::unique_ptr<Assembly> scratch;
    // Linear moisture elimination is an optional block of this same Newton
    // model, not an independently assembled heat or pressure solver.
    struct ReducedHumidity {
        std::unique_ptr<HumidityNetwork> scratch;
        HumidityNetwork& network;
        HumidityNetworkTerms& terms;
        std::vector<double> base, storage;
        double dt, tolerance;
        bool densityDependent;
        const std::vector<double>* appliedPhaseHeat = nullptr;
        ConstNodeStateView view;
        ReducedHumidity(ThermalNetwork& thermal, const SimulationConstants& constants,
                        HumidityNetwork* existing)
            : scratch(existing ? nullptr : std::make_unique<HumidityNetwork>()),
              network(existing ? *existing : *scratch), terms(network.termsBuffer()),
              dt(constants.timestep), tolerance(constants.humiditySolverTolerance),
              densityDependent(constants.ventilationMoistDensity), view(static_cast<const ThermalNetwork&>(thermal).nodeStateView()) {}
    };
    std::unique_ptr<ReducedHumidity> water;
    thermal_moist_air::MoistAssembleContext moist;
    bool sensibleLiquidRecovery = false;
    Assembly& plan;
    std::vector<int>& pi;
    std::vector<int>& ti;  // ventilation vertex -> independent pressure and temperature slots
    std::vector<Vertex>& retained;
    std::vector<Vertex>& walls;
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
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto& a = vg[boost::source(e,vg)].key;
            const auto& b = vg[boost::target(e,vg)].key;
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
    void addFlowColumns(Mat& jac, int row, std::size_t k, double factor,
                        const Evaluation& ev, const Mat* sensitivity=nullptr) const {
        const auto [a,b] = plan.ventilationLinks[k];
        const auto& f = ev.flows[k];
        if (pi[a] >= 0) jac(row,pi[a]) += factor*f.dp;
        if (pi[b] >= 0) jac(row,pi[b]) -= factor*f.dp;
        if (ti[a] >= 0) jac(row,np+ti[a]) += factor*f.ts;
        if (ti[b] >= 0) jac(row,np+ti[b]) += factor*f.tt;
        if (!water || !water->densityDependent) return;
        // Water rows carry independent X columns until elimination. Heat
        // rows use the resulting total derivative dX/d(P,T).
        const auto& rows=water->network.humiditySolverContext().rowByVertex;
        auto addX=[&](Vertex v,double derivative) {
            const auto it=rows.find(plan.thermalIndex[v]);
            if (it==rows.end()) return;
            const double d=factor*derivative;
            if (sensitivity) jac.row(row)+=d*sensitivity->row(it->second);
            else jac(row,np+nt+it->second)+=d;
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
    double recoveryTol = heatTol;
    std::vector<bool> boundary;
    std::vector<int> outlets;
    struct EquipmentControl {
        int coil, room;
        Vertex inlet;
        Recovery::Terms supply;
        double rating, sign, target;
        bool humidity;

        // A return and its supply can share the same two nodes. Only
        // incoming dry-air mass crosses the equipment inlet.
        double inletMass(const Evaluation& ev) const {
            double total = 0.;
            for (const auto& [k,direction] : supply)
                total += std::max(0.,direction*ev.flows[k].mass);
            return total;
        }
    };
    std::vector<EquipmentControl> controls;
    struct CoolingRow { int outlet; Vertex inlet; };
    std::vector<CoolingRow> reducedCooling;
    std::vector<std::pair<int,double>> idleRows;
    std::vector<double> x;
    struct Transport { Edge edge; double volume, ratio; };
    std::vector<Transport> stagedFlows;
    int np = 0, nt = 0;
    // Two additional unknowns, after p and T: load magnitude [W] and speed.
    // Neither replaces the controlled room's heat balance or its setpoint row.
    struct Duct {
        Edge fan;
        double sign, rated, minimum, maximum;
        bool capacityEnabled = false;
        bool humidHeating = false;
        bool limited = false;

        bool useLimitStartup() const {
            return capacityEnabled && (sign > 0. || limited);
        }

        double limitSpeed() const {
            return std::clamp(maximum, minimum, rated) / rated;
        }
    };
    std::optional<Duct> duct;

    bool bindDuct(bool refresh, bool humidity) {
        if (outlets.size() != 1) return false;
        for (const auto& row : idleRows)
            if (tg[retained[row.first]].type == "aircon") return false;
        const auto& ac = tg[retained[outlets.front()]];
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
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            const auto& a = tg[boost::source(e,tg)].key;
            const auto& b = tg[boost::target(e,tg)].key;
            if ((a == ac.key && b == ac.set_node) || (b == ac.key && a == ac.set_node)) return false;
        }
        int supply = 0;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            auto a = boost::source(e,vg), b = boost::target(e,vg);
            if (vg[a].key == ac.key) {
                if (vg[e].type == "fan" || vg[b].key == ac.in_node) return false;
                ++supply;
            }
            if (vg[b].key != ac.key) continue;
            const auto& fan = vg[e];
            if (duct || vg[a].key != ac.in_node || ti[a] < 0 || ti[b] != outlets.front() ||
                fan.type != "fan" || fan.subtype != "aircon" || !fan.fan_curve_rated ||
                !(fan.q_max_rated > 0 && fan.p_max_rated > 0)) return false;
            duct = Duct{e, heating ? 1. : -1., rated, minimum, maximum};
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
          scratch(eliminateWater
                  ? std::make_unique<Assembly>() : nullptr),
          plan(scratch ? *scratch : workspace(thermal)),
          pi(plan.pi), ti(plan.ti), retained(plan.retained), walls(plan.walls), full(plan.full) {}

    bool prepareMoist(ThermalNetwork& net, const SimulationConstants& constants) {
        if (!(constants.timestep > 0) || !reducedMoistTopology(net)) return false;
        if (constants.ventilationMoistDensity &&
            !ventilation::flow_curve::runtimeTuning().massBalance) return false;
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            const auto& node = tg[v];
            if (!std::isfinite(node.current_x) || node.current_x < 0.) return false;
        }
        auto& ctx = net.directTContext();
        ThermalSolverLinearDirect::detail::ensureThermalTopology(net,ctx);
        if (!constants.moistEnthalpyEnabled) return true;
        const auto* xn = net.moistEnthalpyHumidityXn();
        const auto& airOnly = ctx.topology.vapourOnlyVertices;
        if (!airOnly.empty() && (!xn || xn->size() < boost::num_vertices(tg) ||
            ctx.temperatureReferenceGraph != &tg ||
            ctx.unconstrainedTemperatureReference.size() < boost::num_vertices(tg))) return false;
        for (auto edge : boost::make_iterator_range(boost::edges(tg))) {
            if (!tg[edge].current_enabled || !thermal_edge_physics::isAirCapacityEdge(tg,edge)) continue;
            const auto air = thermal_edge_physics::airVertexOfCapacityEdge(tg,edge);
            const auto cap = thermal_edge_physics::capacityRefVertexOfEdge(tg,edge);
            if (tg[cap].calc_t || !xn || air >= xn->size()) return false;
        }
        ThermalSolverLinearDirect::detail::prepareMoistStorage(net,constants,ctx,tg,boost::num_vertices(tg));
        moist = ctx.topology.moist;
        return true;
    }

    bool prepareReducedHumidity(ThermalNetwork& net, const SimulationConstants& constants,
                                HumidityNetwork* existing, const std::vector<double>* applied) {
        const auto* history=net.moistEnthalpyHumidityXn();
        const size_t count=boost::num_vertices(tg);
        if (!history || history->size()!=count) return false;
        // Condensation rates and their energy terms are fixed within each
        // outer phase trial; buildTerms includes the same scheduled drain
        // used by the sequential solve. The ordinary outer phase checks
        // still update the rates and reject a saturated candidate.
        water=std::make_unique<ReducedHumidity>(net,constants,existing);
        if (constants.latentCouplingMode == 2) {
            if (!applied || applied->size()!=count) return false;
            water->appliedPhaseHeat=applied;
        }
        water->base.resize(count);
        water->storage.assign(count,0.);
        auto& ctx=water->network.humiditySolverContext();
        ctx.xN=*history;
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            water->base[v]=tg[v].current_x;
            if (!std::isfinite((*history)[v]) || (*history)[v]<0.) return false;
        }
        if (!moist.enabled) return true;
        const auto& topo=net.directTContext().topology;
        for (Vertex v : topo.vapourOnlyVertices) {
            water->storage[v]+=tg[v].effectiveMoistureCapacity()/water->dt;
        }
        // Use exactly the same storage coefficient and duplicate-capacity
        // suppression as the common DirectT assembly.
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            if (!tg[e].current_enabled || !thermal_edge_physics::isAirCapacityEdge(tg,e)) continue;
            const auto air=thermal_edge_physics::airVertexOfCapacityEdge(tg,e);
            water->storage[air]+=thermal_edge_physics::airRhoVOverDt(tg,e,moist);
        }
        for (auto v : boost::make_iterator_range(boost::vertices(tg)))
            if (tg[v].type == "layer" && water->storage[v] != 0.) return false;
        return true;
    }

    bool addRecoveryHumidityRows(const Evaluation& ev) const {
        auto& terms = water->terms;
        for (const auto& r : recovery) {
            const auto& n = tg[r.target];
            // Boundary equations may replace only a massless, source-free,
            // fixed HRV outlet. No physical moisture row may be discarded.
            if (n.calc_x || n.v != 0. || n.moisture_capacity != 0. ||
                !terms.moistureLinks[r.target].empty() || terms.genByVertex.count(r.target))
                return false;
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto fraction = hrv::recoveryFraction(own,other,r.etaX);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            terms.boundaryMix[r.target] = {{inlet,1.-fraction.value},{r.other,fraction.value}};
            terms.updateVertices.push_back(r.target);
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
            r.exhaust ? own : other,r.eta,r.etaX,moist.enabled);
        return r.exhaust ? rows.exhaust : rows.supply;
    }

    bool recoveryPhaseSet(const Vec& y, const Evaluation& ev, std::vector<bool>& wet) const {
        wet.assign(recovery.size(),false);
        if (!moist.enabled && !sensibleLiquidRecovery) return true;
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
        const auto& rows = water->network.humiditySolverContext().rowByVertex;
        for (std::size_t k=0;k<recovery.size();++k) {
            const auto& r=recovery[k];
            if (ev.wetRecovery[k]) {
                const int i=rows.at(r.target);
                const int t=plan.row[r.target];
                const double temp=y[np+t], h=std::min(1e-5,0.25*temp);
                if (!(h>0.)) return false;
                // Same conservative saturation function as the forward
                // equilibrium; avoid crossing the freezing branch.
                const double d=(aircon::latent::saturationHumidityUpperBound(temp+h)-
                                aircon::latent::saturationHumidityUpperBound(temp-h))/(2*h);
                if (!std::isfinite(d)) return false;
                rhs(i,np+t)=d;
                continue;
            }
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto fraction = hrv::recoveryFraction(own,other,r.etaX);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            const auto blend = hrv::recoveryBlend(ev.humidity[inlet],ev.humidity[r.other],fraction);
            const int i = rows.at(r.target);
            addMassColumns(rhs,i,r.own,blend.dOwnMass,ev);
            addMassColumns(rhs,i,r.opposite,blend.dOtherMass,ev);
        }
        return true;
    }

    // A_X X=b_X with P,T held at this candidate. The SparseLU factors from
    // that solve are also used for the response to every P/T column.
    bool prepareCoolingWaterRow(const CoolingRow& row) const {
        auto& terms=water->terms;
        const auto coil=retained[row.outlet], inlet=row.inlet;
        if (terms.inflow[coil].size()!=1 || terms.inflow[coil].front().first!=inlet ||
            !terms.moistureLinks[coil].empty() || terms.genByVertex.count(coil)) return false;
        const double mass=terms.inflow[coil].front().second;
        if (!(mass>1e-8)) return false;
        if (aircon::airflow::isDuctCentralModel(tg[coil])) {
            // During a Newton trial the pressure residual may be nonzero.
            // Evaluate the equipment law on the inlet dry-air mass. Only
            // the coil row uses m_in for both coefficients; the pressure
            // row still enforces m_out=m_in before acceptance.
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

    // Match the production water equation: storage rows use dt/C,
    // algebraic mixing rows remain in kg/s.
    double waterRowScale(Vertex v) const {
        const double capacity=tg[v].effectiveMoistureCapacity();
        return capacity>0. ? water->dt/capacity : 1.;
    }

    bool prepareWaterRows(const Vec& y, Evaluation& out) const {
        std::vector<HumidityBranchFlow> flow;
        flow.reserve(boost::num_edges(vg));
        out.flows.clear();
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a=boost::source(e,vg), b=boost::target(e,vg);
            const double pa=pi[a]>=0 ? y[pi[a]] : vg[a].current_p;
            const double pb=pi[b]>=0 ? y[pi[b]] : vg[b].current_p;
            double ratio;
            const auto f=evaluateFlow(vg[e],pa,pb,ventilationTemperature(y,a),
                ventilationTemperature(y,b),ratio,out.humidity[plan.thermalIndex[a]],
                out.humidity[plan.thermalIndex[b]]);
            if (!std::isfinite(f.volume) || !std::isfinite(f.mass) ||
                !std::isfinite(f.dp) || !std::isfinite(f.ts) || !std::isfinite(f.tt) ||
                !std::isfinite(f.xs) || !std::isfinite(f.xt) ||
                !(ratio>0.) || !std::isfinite(ratio)) return false;
            out.flows.push_back({f.volume,f.mass,ratio,f.dp,f.ts,f.tt,f.xs,f.xt});
            flow.push_back({f.volume,ratio});
        }
        water->network.buildTerms(water->view,vent,water->terms,&flow);
        // The common water matrix also handles stagnant rows (X = X_n)
        // and massless nodes connected by moisture conductance.
        if (!addRecoveryHumidityRows(out)) return false;
        for (const auto& row : reducedCooling)
            if (!prepareCoolingWaterRow(row)) return false;
        return !water->terms.updateVertices.empty() &&
               water->terms.updateVertices.size()<=kReducedUnknownLimit;
    }

    bool densityWaterDefect(const Vec& x,
            const std::optional<core::humidity::ReducedFleetWater>& cooling, double tol) const {
        const auto& ctx=water->network.humiditySolverContext();
        Vec defect=ctx.matrix*x-ctx.rhs;
        if (cooling) for (std::size_t k=0;k<cooling->units.size();++k)
            defect[ctx.rowByVertex.at(cooling->units[k].unit)]+=cooling->loads[k].condensationRateKgPerS;
        const double norm=ctx.rhs.norm(), err=defect.norm();
        return std::isfinite(err) && !(err>(norm>0. ? tol*norm : tol));
    }

    bool deferConvergedDensityTangent(const Vec& x, Evaluation& out, Mat& sensitivity,
            std::vector<double>& sampled, double tol) const {
        // This path has no reduced cooling rows. Check the original water
        // equation before constructing a residual-only merit lower bound.
        if (!densityWaterDefect(x,std::nullopt,tol)) return false;
        out.humidity.swap(sampled);
        sensitivity=Mat::Zero(x.size(),np+nt);
        out.deferredTangent=true;
        return true;
    }

    bool restoreReducedHumidity(const Vec& y, Evaluation& out, Mat& sensitivity, Result& result,
                                bool deferTangent) const {
        // Diagnostic only: preserve the exact failure stage of a rejected water block.
        const auto fail = [&](const char* stage) {
            result.stalledRow = std::string("water:")+stage;
            return false;
        };
        auto& ctx=water->network.humiditySolverContext();
        const bool density=water->densityDependent;
        const double tol=water->tolerance>0. ? water->tolerance : 1e-9;
        // The previous merit-accepted P/T iterate may provide a local X seed.
        // Keep the physical time-step history (water->base) separate.
        if (out.humidity.empty()) out.humidity=water->base;
        std::vector<double> sampled;
        std::optional<core::humidity::ReducedFleetWater> cooling;
        out.wetRecovery.assign(recovery.size(),false);
        std::unordered_map<Vertex,double> fixed;
        // At fixed P/T solve the same water and condensate equations for
        // each density iterate. Never commit a lagged flow or phase.
        for (int iter=0;iter<(density ? 32 : 8);++iter) {
            if ((density || iter==0) && !prepareWaterRows(y,out)) return fail("prepare_rows");
            if (density) {
                sampled=out.humidity;
                if (!recoveryPhaseSet(y,out,out.wetRecovery)) return fail("initial_recovery_phase");
            }
            if (!recoveryFixedHumidity(y,out,fixed)) return fail("fixed_recovery_boundary");
            ctx.xIterate=water->base; // fixed boundaries and the accepted history
            const auto stats=core::humidity::solveHumidityImplicitStep(
                tg,water->terms,water->dt,water->tolerance,ctx,fixed.empty() ? nullptr : &fixed);
            if (!stats.converged || !ctx.solver) return fail("implicit_water_solve");
            result.humidities=static_cast<int>(water->terms.updateVertices.size());
            out.humidity=water->base;
            for (auto v : water->terms.updateVertices) out.humidity[v]=ctx.xSolved[v];
            if (!reducedCooling.empty()) {
                std::vector<core::humidity::CoolingWaterUnit> units;
                for (const auto& [i,inlet] : reducedCooling) {
                    const int j=plan.row[inlet];
                    units.push_back({retained[i],inlet,recoveryTemperatureAt(y,inlet),y[np+i],
                                      water->terms.inflow[retained[i]].front().second,j>=0 ? np+j : -1,np+i,
                                      aircon::airflow::isDuctCentralModel(tg[retained[i]]),moist.enabled});
                }
                cooling=core::humidity::reduceCoolingFleet(tg,ctx,units,water->tolerance,out.humidity);
                if (!cooling) return fail("coil_water_root");
                out.reducedCoolingLoads=cooling->loads;
            }
            std::vector<bool> desired;
            if (!recoveryPhaseSet(y,out,desired)) return fail("updated_recovery_phase");
            if (desired!=out.wetRecovery) {
                out.wetRecovery=std::move(desired);
                continue;
            }
            if (!density)
                return waterResponse(y,out,cooling,sensitivity) || fail("implicit_water_response");
            const int n=result.humidities;
            Vec x(n), residual(n);
            for (Vertex v : ctx.updateVertices) {
                const int r=ctx.rowByVertex.at(v);
                x[r]=sampled[v];
                residual[r]=out.humidity[v]-x[r];
            }
            const bool converged=residual.lpNorm<Eigen::Infinity>()<=std::min(1e-13,tol);
            if (deferTangent && converged)
                return deferConvergedDensityTangent(x,out,sensitivity,sampled,tol) ||
                    fail("density_water_defect");
            if (!waterResponse(y,out,cooling,sensitivity)) return fail("implicit_water_response");
            // Use the same implicit derivative for the nonlinear water
            // correction and for elimination into the P,T Jacobian.
            const Mat lhs=Mat::Identity(n,n)-sensitivity.rightCols(n);
            const auto lu=lhs.fullPivLu();
            if (!lu.isInvertible()) return fail("density_response_singular");
            if (converged) {
                if (!densityWaterDefect(x,cooling,tol)) return fail("density_water_defect");
                out.humidity.swap(sampled);
                const Mat direct=sensitivity.leftCols(np+nt);
                sensitivity=lu.solve(direct);
                const double error=(lhs*sensitivity-direct).norm(), scale=direct.norm();
                return (sensitivity.allFinite() && std::isfinite(error) && error<=(scale>0. ? tol*scale : tol)) ||
                    fail("density_sensitivity_defect");
            }
            const Vec delta=lu.solve(residual);
            if (!delta.allFinite()) return fail("density_response_nonfinite");
            for (Vertex v : ctx.updateVertices) {
                const int r=ctx.rowByVertex.at(v);
                out.humidity[v]=std::max(0.,x[r]+delta[r]);
            }
        }
        return fail("density_or_phase_iteration_limit");
    }

    // Compute F_PT and (for variable density) F_X of X = F(P,T,X).
    bool waterResponse(const Vec& y, const Evaluation& out,
            const std::optional<core::humidity::ReducedFleetWater>& cooling, Mat& sensitivity) const {
        auto& ctx=water->network.humiditySolverContext();
        const int n=static_cast<int>(ctx.updateVertices.size());
        const int cols=np+nt+(water->densityDependent ? n : 0);
        Mat rhs=Mat::Zero(n,cols);
        Mat massDerivative=Mat::Zero(cooling ? cooling->units.size() : 0,cols);
        std::vector<bool> inletMassRow(n,false);
        auto row=[&](Vertex v) -> int {
            const auto it=ctx.rowByVertex.find(v);
            return it==ctx.rowByVertex.end() ? -1 : it->second;
        };
        if (cooling) for (std::size_t k=0;k<cooling->units.size();++k) {
            const auto& unit=cooling->units[k];
            if (!unit.variableMass) continue;
            const auto terms=recoveryTerms(tg[unit.inlet].key,tg[unit.unit].key);
            if (std::abs(mass(terms,out)-unit.mass)>massTol) return false;
            addMassColumns(massDerivative,static_cast<int>(k),terms,1.,out);
            inletMassRow[row(unit.unit)]=true;
            rhs.row(row(unit.unit))+=(out.humidity[unit.inlet]-out.humidity[unit.unit])*massDerivative.row(k);
        }
        for (std::size_t branch=0;branch<out.flows.size();++branch) {
            const auto& f=out.flows[branch];
            const auto [a,b]=plan.ventilationLinks[branch];
            const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
            // Match buildTerms and the heat transport rows: a stagnant
            // branch carries no upstream state. Re-evaluate its direction
            // and the full balances on every Newton trial.
            if (f.mass==0.) continue;
            const double up=out.humidity[f.mass>0. ? av : bv];
            auto add=[&](Vertex v,double sign) {
                const int r=row(v);
                if (r<0 || inletMassRow[r] || water->terms.boundaryMix.count(v)) return;
                const double factor=-sign*waterRowScale(v)*up;
                addFlowColumns(rhs,r,branch,factor,out);
            };
            add(av,1.);
            add(bv,-1.);
        }
        if (!addRecoveryHumiditySensitivity(y,out,rhs)) return false;
        sensitivity=ctx.solver->solve(rhs);
        if (ctx.solver->info()!=Eigen::Success || !sensitivity.allFinite()) return false;
        const double norm=rhs.norm();
        const double err=(ctx.matrix*sensitivity-rhs).norm();
        const double tol=water->tolerance>0. ? water->tolerance : 1e-9;
        if (!std::isfinite(err) || err>(norm>0. ? tol*norm : tol)) return false;
        if (cooling && !core::humidity::applyReducedFleetSensitivity(*cooling,ctx,sensitivity,&massDerivative))
            return false;
        return true;
    }

    double humidityAt(const Evaluation& ev, Vertex v) const {
        return ev.humidity.empty() ? tg[v].current_x : ev.humidity[v];
    }

    void addReducedHumidityColumn(Evaluation& ev, const Mat* sensitivity,
                                  int row, Vertex v, double coeff) const {
        if (!sensitivity || coeff==0.) return;
        const auto& map=water->network.humiditySolverContext().rowByVertex;
        auto it=map.find(v);
        if (it!=map.end()) ev.jac.row(row)+=coeff*sensitivity->row(it->second);
    }

    double storageCorrection(Vertex v, double t, const Evaluation& ev) const {
        const double hx=archenv::LATENT_HEAT_VAPORIZATION+archenv::SPECIFIC_HEAT_WATER_VAPOR*t;
        return water->storage[v]*(ev.humidity[v]-water->base[v])*hx;
    }

    void addReducedStorage(const Vec& y, Evaluation& ev, const Mat& sensitivity) const {
        for (int i=0;i<nt;++i) {
            const auto v=retained[i];
            const double rate=water->storage[v];
            if (rate==0.) continue;
            const double t=y[np+i];
            const double hx=archenv::LATENT_HEAT_VAPORIZATION+archenv::SPECIFIC_HEAT_WATER_VAPOR*t;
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
        for (auto edge : boost::make_iterator_range(boost::edges(vg))) {
            const double rate = thermal_edge_physics::vapourInjectionRate(vg[edge]);
            if (rate == 0.) continue;
            add(plan.thermalIndex[boost::target(edge,vg)],
                -rate * archenv::SPECIFIC_HEAT_WATER_VAPOR,
                rate * archenv::LATENT_HEAT_VAPORIZATION);
        }
    }

    bool rebuild(ThermalNetwork& net, Result& result, const std::vector<bool>& extra) {
        plan = Assembly{};
        plan.extra = extra;
        plan.row.assign(extra.size(),-1);
        auto& row = plan.row;
        pi.assign(boost::num_vertices(vg),-1);
        ti = pi;
        np = 0;
        const auto& keys = net.getKeyToVertex();
        std::vector<bool> touchesVent(row.size(),false);
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            auto it = keys.find(vg[v].key);
            if (it == keys.end()) return false;
            plan.thermalIndex.push_back(it->second);
            if (vg[v].calc_p) pi[v] = np++;
        }
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            touchesVent[plan.thermalIndex[boost::source(e,vg)]] = true;
            touchesVent[plan.thermalIndex[boost::target(e,vg)]] = true;
            plan.ventilationLinks.emplace_back(boost::source(e,vg),boost::target(e,vg));
        }
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            plan.calculated.push_back(tg[v].calc_t);
            plan.layer.push_back(tg[v].type == "layer");
            plan.coil.push_back(tg[v].type == "aircon");
            if (!tg[v].calc_t && !extra[v]) continue;
            if (!touchesVent[v] && plan.layer[v])
                walls.push_back(v);
            else retained.push_back(v);
        }
        nt = static_cast<int>(retained.size());
        result.pressures = np;
        result.temperatures = nt;
        result.walls = static_cast<int>(walls.size());
        if (!nt || nt > 256 || np > 256 || walls.size() > 8000000u / nt) return false;
        const int total = nt + result.walls;
        full.A.resize(total);
        full.colIndices.resize(total);
        full.b.resize(total);
        for (int i = 0; i < total; ++i) {
            const auto v = i < nt ? retained[i] : walls[i-nt];
            full.A[i].clear();
            full.colIndices[i].clear();
            row[v] = i;
            full.b[i] = tg[v].heat_source;
            // Replace the lagged source exactly once in this private trial.
            if (water && water->appliedPhaseHeat) full.b[i] -= water->appliedPhaseHeat->at(v);
        }
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            const auto thermal = plan.thermalIndex[v];
            if (touchesVent[thermal]) ti[v] = row[thermal];
        }

        if (moist.enabled) addMoistSources(net);

        // Each parallel edge contributes separately; prepare() sums duplicate entries.
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            const auto& ep = tg[e];
            plan.links.push_back({boost::source(e,tg),boost::target(e,tg),ep.type,
                                  ep.conductance,ep.current_enabled});
            const auto a = boost::source(e,tg), b = boost::target(e,tg);
            // Use the same dry balance path as the sequential thermal solver.
            // Dynamic links must be read after the flow and HRV updates.
            auto& item = full.constantRows.balanceEdges.emplace_back();
            item.source = a;
            item.target = b;
            item.plainConduction = ep.type == "conductance" && ep.current_enabled;
            if (item.plainConduction) item.conductance = ep.conductance;
            else item.edge = e;
            if (ep.type == "advection" || !ep.current_enabled) continue;
            if (moist.enabled && thermal_edge_physics::isAirCapacityEdge(tg,e)) {
                const Vertex air = thermal_edge_physics::airVertexOfCapacityEdge(tg,e);
                const int i = row[air];
                if (i < 0) continue;
                thermal_edge_physics::assembleEdgeAtNode(tg,e,air,-1.,
                    [&](Vertex v, double coeff) {
                        if (row[v] < 0) full.b[i] -= coeff * tg[v].current_t;
                        else {
                            full.A[i].push_back(coeff);
                            full.colIndices[i].push_back(row[v]);
                        }
                    }, [&](double rhs) { full.b[i] += rhs; }, &moist);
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

        for (int i=0; i<nt; ++i) {
            const auto v = retained[i];
            if (plan.coil[v] || extra[v])
                plan.controlRows.push_back({i,full.A[i],full.colIndices[i]});
        }
        plan.np = np;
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
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto& a = vg[boost::source(e,vg)].key;
            const auto& b = vg[boost::target(e,vg)].key;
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

    bool sourceFreeCoil(Vertex coil) const {
        if (tg[coil].heat_source!=0.) return false;
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            if (boost::source(e,tg) != coil && boost::target(e,tg) != coil) continue;
            if (tg[e].current_enabled && (tg[e].type != "advection" ||
                                          tg[e].moisture_conductance != 0.)) return false;
        }
        return true;
    }

    bool fixedDuctSetting(Vertex coil) const {
        const auto& ac=tg[coil];
        int fans=0, outlets=0;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto& a=vg[boost::source(e,vg)].key;
            const auto& b=vg[boost::target(e,vg)].key;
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

    bool moistAirconTopology(Vertex coil) const {
        if (!sourceFreeCoil(coil)) return false;
        // Inactive coils have only transport rows, no controlled outlet.
        if (!tg[coil].on) return true;
        return aircon::airflow::isDuctCentralModel(tg[coil])
            ? fixedDuctSetting(coil) : fixedDirectCirculation(coil);
    }

    // The return is a physical graph vertex, not necessarily an unknown.
    // A prescribed return exchanges heat and water with the equipment
    // without acquiring a balance row or a Jacobian column of its own.
    std::optional<Vertex> airconInlet(int i, int room) const {
        const auto& ac=tg[retained[i]];
        if (!aircon::airflow::isDuctCentralModel(ac)) return retained[room];
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            if (tg[v].key!=ac.in_node) continue;
            const int row=plan.row[v];
            if (row>=nt || (row<0 && tg[v].calc_t)) return {};
            return v;
        }
        return {};
    }

    double restoredInletTemperature(Vertex v) const {
        const int row=plan.row[v];
        return row>=0 ? x[row] : tg[v].current_t;
    }

    bool build(ThermalNetwork& net, Result& result, bool coupled, NewtonProfile* profile) {
        for (auto e : boost::make_iterator_range(boost::edges(vg)))
            if (FlowCalculation::resolveFlowLaw(vg[e]) == FlowCalculation::FlowLaw::Unknown) return false;
        const auto& keys = net.getKeyToVertex();
        std::vector<bool> extra(boost::num_vertices(tg),false);
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            const auto& unit = tg[v];
            if (unit.type == "aircon" &&
                (!unit.calc_t || !coupled || (water && !moistAirconTopology(v)))) return false;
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
        if (plan.matches(vg,tg,extra) && plan.refresh(tg)) {
            result.reusedAssembly = true;
            result.pressures = np = plan.np;
            result.temperatures = nt = static_cast<int>(retained.size());
            result.walls = static_cast<int>(walls.size());
        } else if (!rebuild(net,result,extra)) return false;
        if (water && np+nt > kReducedUnknownLimit) return false;
        const auto& row = plan.row;

        // Keep room balances in place. Replace the coil's own balance with
        // T_room = T_set (a row permutation of the sequential thermal solve).
        boundary.assign(nt,false);
        std::vector<bool> controlled(nt,false);
        for (int i=0; i<nt; ++i) {
            const auto& ac = tg[retained[i]];
            if (ac.type != "aircon" || !ac.on) {
                if (coupled && !extra[retained[i]] && full.A[i].empty() && full.b[i]==0.)
                    idleRows.emplace_back(i,net.directTContext().unconstrainedTemperature(tg,retained[i]));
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
                const auto inlet=airconInlet(i,j);
                if (!inlet) return false;
                reducedCooling.push_back({i,*inlet});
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

        if (profile) profile->enter(NewtonProfile::Schur);
        if (walls.empty()) {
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
        if (saved && saved->rooms == nt && saved->revision == net.getTopologyRevision() &&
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
        return cache->schur.reduce(full,conductance,load);
    }

    struct BranchState {
        Vertex a, b;
        double pa, pb, ta, tb;
    };

    // The capacity equation replaces the sensible load row only at a binding limit.
    bool addCoilConstraint(const BranchState& state, const Flow& f, double rho, double dv,
                           const Vec& y, Evaluation& out) const {
        const auto a = state.a, b = state.b;
        const double ta = state.ta, tb = state.tb;
        const int i = pi[a], j = pi[b], q = np+nt, s = q+1;
        // The equipment limit is on actual processed heat, including
        // the same density correction used by calculateHeatCapacity.
        // The heating coil conserves x. Freeze return humidity for
        // this Jacobian, then refresh the limit after moisture solves.
        const double cpAir = duct->humidHeating
            ? thermal_moist_air::moistAirCp(tg[retained[ti[a]]].current_x)
            : duct->sign * archenv::SPECIFIC_HEAT_AIR;
        double dMass = cpAir*(tb-ta);
        double dIn = -cpAir*f.mass, dOut = cpAir*f.mass;
        out.coilHeat = f.mass*dMass;
        if (duct->capacityEnabled && duct->sign < 0.) {
            // Eliminate supply humidity and condensate at the current
            // return humidity. The outer moisture solve updates it.
            const auto& ac = tg[retained[ti[b]]];
            AirconValidationData data{};
            data.indoorX = tg[retained[ti[a]]].current_x;
            if (!(data.indoorX >= 0.) || !std::isfinite(data.indoorX)) {
                return false;
            }
            auto coil = [&](double in, double supply, double mass) {
                data.indoorTemp = in;
                data.airconTemp = supply;
                return aircon::latent::estimateLatentProcess(data, OperationMode::Cooling,
                    mass*archenv::SPECIFIC_HEAT_AIR*(in-supply),
                    mass/archenv::DENSITY_DRY_AIR, ac, /*moistEnthalpyEnabled=*/true);
            };
            out.coolingLoads = coil(ta,tb,f.mass);
            const auto& loads = out.coolingLoads;
            out.coilHeat = aircon::latent::totalHeatCapacity(loads);
            out.coolingFeasible = ta > tb && std::isfinite(out.coilHeat) &&
                (!aircon::latent::usesPhysicalCoil(ac) || loads.coilTemp >= ac.min_coil_temperature);
            if (duct->limited) {
                // Differentiate the same wet/dry coil law as the controller.
                auto total = [&](double in, double supply, double mass) {
                    return aircon::latent::totalHeatCapacity(coil(in,supply,mass));
                };
                constexpr double h = 1e-5;
                const double dm = h*f.mass;
                dIn = (total(ta+h,tb,f.mass)-total(ta-h,tb,f.mass))/(2*h);
                dOut = (total(ta,tb+h,f.mass)-total(ta,tb-h,f.mass))/(2*h);
                dMass = (total(ta,tb,f.mass+dm)-total(ta,tb,f.mass-dm))/(2*dm);
            }
        }
        if (duct->limited) {
            out.residual[q] = y[q] - out.coilHeat;
            out.jac(q,s) = -dMass*rho*dv;
            if (i >= 0) out.jac(q,i) = -dMass*f.dp;
            if (j >= 0) out.jac(q,j) =  dMass*f.dp;
            out.jac(q,np+ti[a]) = -dIn - dMass*f.ts;
            out.jac(q,np+ti[b]) = -dOut - dMass*f.tt;
        }
        return true;
    }

    bool evaluateDuctFan(const BranchState& state, const Vec& y, Evaluation& out,
                         Flow& f, double& ratio) const {
        const auto& [a,b,pa,pb,ta,tb] = state;
        const int i = pi[a], j = pi[b];
        const int q = np+nt, s = q+1;
        // Never mutate the graph in a line search. Differentiate the
        // actual piecewise fan law at fixed pressures and temperatures.
        auto fan = vg[duct->fan];
        auto sample = [&](double speed, double& densityRatio) {
            aircon::airflow::applyFanAffinity(fan,speed);
            return evaluateFlow(fan,pa,pb,ta,tb,densityRatio,vg[a].current_x,vg[b].current_x);
        };
        f = sample(y[s],ratio);
        if (!(f.volume > archenv::FLOW_RATE_MIN)) {
            return false;
        }
        const double lo = std::max(0.,y[s]-1e-6), hi = std::min(1.,y[s]+1e-6);
        double unused;
        const double upper = sample(hi,unused).volume;
        const double dv = (upper - sample(lo,unused).volume)/(hi-lo);
        const double rho = archenv::DENSITY_DRY_AIR * ratio;
        if (i >= 0) out.jac(i,s) += rho*dv;
        if (j >= 0) out.jac(j,s) -= rho*dv;

        // Match coilSignedSensibleHeatW (reference density times
        // volumetric flow). Network mass transport still uses rho.
        const double cp = duct->sign * archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR;
        const double k = cp*(tb-ta);
        out.residual[q] = y[q] - k*f.volume;
        out.jac(q,q) = 1.;
        out.jac(q,s) = -k*dv;
        if (i >= 0) out.jac(q,i) = -k*f.dp/rho;
        if (j >= 0) out.jac(q,j) =  k*f.dp/rho;
        const auto buoyancy = [&](double t, double h, double x) {
            return f.dp/rho * archenv::GRAVITY * h * ventilation::pressureDensity(t,x)/(t+273.15);
        };
        out.jac(q,np+ti[a]) = cp*f.volume - k*buoyancy(ta,fan.h_from,vg[a].current_x);
        out.jac(q,np+ti[b]) = -cp*f.volume + k*buoyancy(tb,fan.h_to,vg[b].current_x);
        if (!addCoilConstraint(state, f, rho, dv, y, out)) return false;
        // Scale both additional residuals in watts.
        out.residual[s] = duct->rated*y[s] - std::clamp(y[q],duct->minimum,duct->rated);
        out.jac(s,s) = duct->rated;
        if (y[q] > duct->minimum && y[q] < duct->rated) out.jac(s,q) = -1.;
        return true;
    }

    // Update both mass balance and downstream advection with the same signed flow.
    void addTransport(Vertex a, Vertex b, double ta, double tb, const Flow& f, Evaluation& out,
                      const Mat* sensitivity=nullptr) const {
        const int i = pi[a], j = pi[b];
        const int to = f.volume > 0 ? ti[b] : ti[a];
        const double xa = moist.enabled ? humidityAt(out,plan.thermalIndex[a]) : 0.;
        const double xb = moist.enabled ? humidityAt(out,plan.thermalIndex[b]) : 0.;
        const auto heat = thermal_moist_air::linearizeTransport(ta, xa, tb, xb, f.mass, moist.enabled);
        const double heatFactor = heat.dMass;
        const bool transport = to >= 0 && !boundary[to] && std::abs(f.volume) >= archenv::FLOW_RATE_MIN;
        if (transport) {
            out.residual[np+to] += heat.residualW;
            addReducedHumidityColumn(out,sensitivity,np+to,plan.thermalIndex[a],heat.dSourceX);
            addReducedHumidityColumn(out,sensitivity,np+to,plan.thermalIndex[b],heat.dTargetX);
        }
        if (i >= 0) out.residual[i] += f.mass;
        if (j >= 0) out.residual[j] -= f.mass;
        auto add = [&](int p, int t, double sign, double dT) {
            if (p >= 0) {
                if (i >= 0) out.jac(i,p) += sign*f.dp;
                if (j >= 0) out.jac(j,p) -= sign*f.dp;
                if (transport) out.jac(np+to,p) += heatFactor * sign*f.dp;
            }
            if (t >= 0) {
                if (i >= 0) out.jac(i,np+t) += dT;
                if (j >= 0) out.jac(j,np+t) -= dT;
                if (transport) {
                    out.jac(np+to,np+t) += heatFactor * dT;
                    out.frozen(to,t) += sign > 0 ? heat.dSourceT : heat.dTargetT;
                }
            }
        };
        add(i, ti[a], 1, f.ts);
        add(j, ti[b], -1, f.tt);
        if (sensitivity && water->densityDependent) {
            const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
            auto chain=[&](int row,double factor) {
                addReducedHumidityColumn(out,sensitivity,row,av,factor*f.xs);
                addReducedHumidityColumn(out,sensitivity,row,bv,factor*f.xt);
            };
            if (i>=0) chain(i,1.);
            if (j>=0) chain(j,-1.);
            if (transport) chain(np+to,heatFactor);
        }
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

    // Replace only the setpoint row. In signed coordinates both inequalities
    // must hold, with equality at either the target or the equipment limit.
    void prepareControls(const SimulationConstants& c, bool enabled) {
        if (!enabled) return;
        for (int i : outlets) {
            const auto& ac = tg[retained[i]];
            const bool humidistat = water && aircon::capacity::ptxHumidityCapacityRequested(ac);
            if (ac.control_mode != AirconControlMode::TemperaturePriority && !humidistat) continue;
            const int room = full.colIndices[i].front();
            const auto inlet = airconInlet(i,room);
            if (!inlet) continue;
            const bool heating = ac.current_mode == AirconRequestedMode::Heating;
            if (!heating && ac.current_mode != AirconRequestedMode::Cooling) continue;
            const auto mode = heating ? OperationMode::Heating : OperationMode::Cooling;
            std::string source;
            const auto rating = aircon::capacity::resolveMaxHeatCapacity(ac,mode,source);
            if (!rating || !(*rating > 0.01)) continue;
            const bool enthalpy = c.humidityCalc && (*inlet != retained[room] || c.moistEnthalpyEnabled ||
                aircon::capacity::usesRoomEnthalpy(ac) || humidistat);
            const double margin = *inlet != retained[room] ? 0.0005 : (enthalpy ? 0.01 : 0.0005);
            const double target = humidistat ? ac.aircon_step.ptx_humidity_capacity_target :
                (ac.aircon_control_state == AirconControlState::CapacityLimited ?
                 ac.current_requested_pre_temp : ac.current_pre_temp);
            controls.push_back({i,room,*inlet,recoveryTerms(ac.in_node,ac.key),
                                *rating-margin,heating ? 1. : -1.,target,enthalpy});
        }
    }

    double equipmentDefect(const EquipmentControl& c, double inlet, double supply,
                           double xi, double mdot) const {
        const auto& ac = tg[retained[c.coil]];
        const double g = mdot * archenv::SPECIFIC_HEAT_AIR;
        const double sensible = g * c.sign * (supply-inlet);
        double watts = sensible;
        double coilDefect = -INFINITY;
        if (c.humidity && sensible > 0.) {
            AirconValidationData data{};
            data.indoorTemp = inlet;
            data.indoorX = xi;
            data.airconTemp = supply;
            data.setTemp = c.target;
            const auto mode = c.sign > 0 ? OperationMode::Heating : OperationMode::Cooling;
            const auto loads = aircon::latent::estimateLatentProcess(
                data,mode,sensible,mdot/archenv::DENSITY_DRY_AIR,ac,true);
            watts = aircon::latent::totalHeatCapacity(loads);
            if (c.sign < 0 && aircon::latent::usesPhysicalCoil(ac))
                coilDefect = ac.min_coil_temperature - loads.coilTemp + heatTol;
        }
        const double excess = std::max((watts-c.rating)/g,coilDefect);
        if (ac.model != "RAC") return excess;
        // Keep the computed outlet inside the guard even at the Newton stopping residual.
        return std::max(excess,heatTol + (c.sign > 0 ? supply-60. : 5.-supply));
    }

    void applyControls(const Vec& y, Evaluation& out, const Mat& sensitivity) const {
        for (const auto& c : controls) {
            const int i=np+c.coil, j=plan.row[c.inlet];
            const double inletT=recoveryTemperatureAt(y,c.inlet);
            out.residual[i] = y[np+c.room] - c.target;
            const double m = c.inletMass(out);
            if (!(m > archenv::FLOW_RATE_MIN)) continue;
            const double xi = c.humidity ? humidityAt(out,c.inlet) : 0.;
            auto defect = [&](double t, double s, double xIn, double flow) {
                return equipmentDefect(c,t,s,xIn,flow);
            };
            const double excess = defect(inletT,y[i],xi,m);
            if (excess > c.sign*out.residual[i]) {
                constexpr double h = 1e-5, dx = 1e-8;
                const double dm = std::min(1e-7,0.25*m);
                out.residual[i] = c.sign*excess;
                out.jac.row(i).setZero();
                if (j>=0) out.jac(i,np+j) = c.sign*(defect(inletT+h,y[i],xi,m)-defect(inletT-h,y[i],xi,m))/(2*h);
                out.jac(i,i) = c.sign*(defect(inletT,y[i]+h,xi,m)-defect(inletT,y[i]-h,xi,m))/(2*h);
                const double dM = (defect(inletT,y[i],xi,m+dm)-defect(inletT,y[i],xi,m-dm))/(2*dm);
                for (const auto& [k,direction] : c.supply)
                    if (direction*out.flows[k].mass > 0.)
                        addFlowColumns(out.jac,i,k,c.sign*dM*direction,out,&sensitivity);
                if (water) {
                    const double dX = (defect(inletT,y[i],xi+dx,m)-excess)/dx;
                    addReducedHumidityColumn(out,&sensitivity,i,c.inlet,c.sign*dX);
                }
            }
            // Scale both branches of max(target defect, capacity defect)
            // identically, in W-equivalent units. Scaling only the capacity
            // branch creates a discontinuity right where the active row
            // changes. Include the derivative of the mass-dependent scale.
            constexpr double cp = archenv::SPECIFIC_HEAT_AIR;
            const double scale = std::max(1.,m*cp);
            const double unscaled = out.residual[i];
            out.residual[i] *= scale;
            out.jac.row(i) *= scale;
            if (m*cp>1.) for (const auto& [k,direction] : c.supply)
                if (direction*out.flows[k].mass > 0.)
                    addFlowColumns(out.jac,i,k,unscaled*cp*direction,out,&sensitivity);
        }
    }

    void commitControls(Graph& graph, Result& result) const {
        for (const auto& c : controls) {
            const bool limited = c.sign*(x[c.room]-c.target) < -heatTol;
            auto& ac = graph[retained[c.coil]];
            if (limited && aircon::airflow::isDuctCentralModel(ac)) {
                result.ductHeatingLimited |= c.sign > 0.;
                result.ductCoolingLimited |= c.sign < 0.;
            }
            ac.current_pre_temp = limited ? x[c.room] : c.target;
            ac.aircon_control_state = limited ? AirconControlState::CapacityLimited
                                              : AirconControlState::SetpointControlled;
        }
    }

    void applyEquipmentRows(const Vec& y, Evaluation& out, const Mat& sensitivity) const {
        // As in DirectT, hold the start-of-step value only while both
        // row and column are unused. Recheck after every flow change.
        // An idle hold can only add a nonzero residual to a zero row.
        // Omitting it in a deferred probe makes its merit a lower bound;
        // the full evaluation always restores the original hold test.
        if (!out.deferredTangent) for (const auto& [i,reference] : idleRows) {
            if (out.frozen.row(i).isZero(0.) && out.frozen.col(i).isZero(0.) &&
                out.jac.row(np+i).isZero(0.) && out.residual[np+i]==0.) {
                out.frozen(i,i) = 1.;
                out.residual[np+i] = y[np+i]-reference;
            }
        }
        out.jac.block(np,np,nt,nt) += out.frozen;
        applyControls(y,out,sensitivity);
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

    bool addReducedTransport(const Vec& y, Evaluation& out, Result& result, Mat& sensitivity,
                             bool deferTangent) const {
        if (!water) {
            addRecoveryRows(y,out);
            return true;
        }
        if (!restoreReducedHumidity(y,out,sensitivity,result,deferTangent)) return false;
        addReducedStorage(y,out,sensitivity);
        if (water->appliedPhaseHeat) addPhaseRows(y,out,sensitivity);
        size_t k=0;
        for (const auto& [a,b] : plan.ventilationLinks) {
            const auto& f=out.flows[k++];
            addTransport(a,b,ventilationTemperature(y,a),ventilationTemperature(y,b),
                         {f.volume,f.mass,f.dp,f.ts,f.tt,f.xs,f.xt},out,&sensitivity);
        }
        addRecoveryRows(y,out,&sensitivity);
        return true;
    }

    // Recovery boundary equations are temperatures (or moist energy
    // normalized to K), not room energy balances in W. Apply the already
    // required outer temperature tolerance within the coupled root solve
    // as well, so a PTX-accepted state cannot repeatedly miss that test.
    void scaleRecoveryRows(Evaluation& out) const {
        const double factor = heatTol/recoveryTol;
        for (const auto& r : recovery) {
            const int row = np + plan.row[r.target];
            out.residual[row] *= factor;
            out.jac.row(row) *= factor;
        }
    }

    static void resetEvaluationDiagnostic(Result& result, bool seed) {
        // Do not report a rejected intermediate probe as the final failure.
        if (!seed) {
            result.stalledRow.clear();
            result.stalledResidual = 0.;
        }
    }

    void seedLocalHumidity(Evaluation& out, const std::vector<double>* seed) const {
        // Reuse only the local merit-accepted iterate; rebuild every water
        // equation, phase test and sensitivity at the new P/T.
        if (water && water->densityDependent && seed &&
            seed->size()==water->base.size()) out.humidity=*seed;
    }

    bool canDeferMeritTangent() const {
        return water && water->densityDependent && reducedCooling.empty() && !duct;
    }

    static bool finiteEvaluation(const Evaluation& out) {
        return out.residual.allFinite() && (out.deferredTangent || out.jac.allFinite());
    }

    Evaluation evaluate(const Vec& y, Result& result, bool seed = false,
                        const std::vector<double>* humiditySeed = nullptr,
                        bool deferTangent = false) const {
        ++result.evaluations;
        resetEvaluationDiagnostic(result,seed);
        const int size = np+nt + (duct ? 2 : 0);
        Evaluation out{Vec::Zero(size), Mat::Zero(size,size), conductance, {}, 0, 0};
        out.flows.reserve(boost::num_edges(vg));
        out.residual.segment(np,nt) = conductance * y.segment(np,nt) - load;
        if (seed || !water) for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const int i = pi[a], j = pi[b];
            const double ta = ventilationTemperature(y,a);
            const double tb = ventilationTemperature(y,b);
            double ratio;
            const double pa = i >= 0 ? y[i] : vg[a].current_p;
            const double pb = j >= 0 ? y[j] : vg[b].current_p;
            Flow f;
            if (duct && e == duct->fan) {
                if (!evaluateDuctFan({a,b,pa,pb,ta,tb}, y, out, f, ratio)) {
                    out.mass = out.heat = INFINITY;
                    return out;
                }
            } else {
                f = evaluateFlow(vg[e],pa,pb,ta,tb,ratio,vg[a].current_x,vg[b].current_x);
            }
            out.flows.push_back({f.volume,f.mass,ratio,f.dp,f.ts,f.tt,f.xs,f.xt});
            addTransport(a, b, ta, tb, f, out);
        }
        if (seed) {
            out.mass = out.residual.head(np).lpNorm<Eigen::Infinity>();
            return out;
        }
        seedLocalHumidity(out,humiditySeed);
        Mat sensitivity;
        if (!addReducedTransport(y,out,result,sensitivity,deferTangent)) {
            out.mass=out.heat=INFINITY;
            return out;
        }
        applyEquipmentRows(y, out, sensitivity);
        scaleRecoveryRows(out);
        out.mass = np ? out.residual.head(np).lpNorm<Eigen::Infinity>() : 0.;
        out.heat = out.residual.tail(size-np).lpNorm<Eigen::Infinity>();
        if (!finiteEvaluation(out))
            out.mass = out.heat = INFINITY;
        return out;
    }

    bool checkFull(const Vec& y, const Evaluation& ev, Result& result, bool direct) {
        // Distinguish a physical reconstruction rejection from a converged
        // reduced residual. This is diagnostic only: every gate is unchanged.
        const auto failure = [&](const std::string& reason, double defect = 0.) {
            result.stalledRow = "full:" + reason;
            result.stalledResidual = defect;
            return false;
        };
        if (direct) stagedFlows.reserve(boost::num_edges(vg));
        if (cache) {
            if (!cache->schur.expand(y.segment(np,nt),x)) return failure("wall_recovery");
        } else x.assign(y.data()+np, y.data()+np+nt);
        std::vector<double> residual = full.b;
        for (std::size_t i=0; i<x.size(); ++i) {
            if (!std::isfinite(x[i]) || x[i] <= -80 || x[i] >= 120) return failure("temperature",x[i]);
            residual[i] *= -1;
            for (std::size_t k=0; k<full.A[i].size(); ++k)
                residual[i] += full.A[i][k] * x[full.colIndices[i][k]];
        }
        for (const auto& c : controls) {
            const double m = c.inletMass(ev);
            if (!(m > archenv::FLOW_RATE_MIN)) return failure("equipment_inlet_mass",m);
            const double excess=equipmentDefect(c,restoredInletTemperature(c.inlet),x[c.coil],humidityAt(ev,c.inlet),m);
            if (!std::isfinite(excess)) return failure("equipment_defect",excess);
            residual[c.coil] = std::max(c.sign*(x[c.room]-c.target),excess) *
                std::max(1.,m*archenv::SPECIFIC_HEAT_AIR);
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
                const Vertex v=retained[i];
                residual[i]+=storageCorrection(v,x[i],ev);
                // A fixed-drain trial can cross the dew point. The active
                // phase solve must see it before checking the final state.
                if (tg[v].calc_x && tg[v].type=="normal" && tg[v].v>0. &&
                    !aircon::latent::unsaturatedBeforeAndAfterSerialization(x[i],ev.humidity[v])) {
                    const auto& ctx=water->network.humiditySolverContext();
                    if (!ctx.roomCondensationActive || !tg[v].calc_t || !ctx.rowByVertex.count(v))
                        return failure("room_saturation:"+tg[v].key,ev.humidity[v]);
                }
            }
        }
        if (duct && duct->limited) {
            const int coil = outlets.front(), room = full.colIndices[coil].front();
            if (duct->sign*(x[room]-full.b[coil]) >= 0. || !std::isfinite(ev.coilHeat) ||
                std::abs(y[np+nt+1]-duct->limitSpeed()) > 1e-8) return failure("duct_limit",ev.coilHeat);
            residual[coil] = ev.coilHeat - duct->maximum;
        }
        // Wall recovery only fills eliminated temperatures. No ventilation
        // endpoint is eliminated, so its mass flow is exactly the evaluated one.
        if (ev.flows.size() != boost::num_edges(vg)) return failure("flow_count",ev.flows.size());
        std::size_t k = 0;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const double ta = ti[a] >= 0 ? x[ti[a]] : vg[a].current_t;
            const double tb = ti[b] >= 0 ? x[ti[b]] : vg[b].current_t;
            const auto& f = ev.flows[k++];
            if (!std::isfinite(f.volume) || !std::isfinite(f.mass)) return failure("flow_nonfinite",f.volume);
            if (direct) {
                if (!std::isfinite(f.ratio)) return failure("flow_density",f.ratio);
                stagedFlows.push_back({e,f.volume,f.ratio});
            }
            const int to = f.volume > 0 ? ti[b] : ti[a];
            if (to >= 0 && !boundary[to] && std::abs(f.volume) >= archenv::FLOW_RATE_MIN)
                residual[to] += moist.enabled
                    ? f.mass * (archenv::total_enthalpy_from_x(tb,humidityAt(ev,plan.thermalIndex[b])) -
                                archenv::total_enthalpy_from_x(ta,humidityAt(ev,plan.thermalIndex[a])))
                    : f.mass * archenv::SPECIFIC_HEAT_AIR * (tb-ta);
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
                    std::abs(outlet.t-eq.air.t)>recoveryTol ||
                    std::abs(outlet.x-eq.air.x)>water->tolerance)
                    return failure("hrv_phase:"+tg[r.target].key+":wet="+std::to_string(wet)+
                        ":frozen="+std::to_string(eq.unsupportedFrozen)+
                        ":dT="+std::to_string(outlet.t-eq.air.t),outlet.x-eq.air.x);
                residual[i]+=wetEquation(dry.state,outlet,wet).residual-outlet.t;
                result.wetRecoveryRows+=static_cast<int>(wet);
            } else residual[i]-=recoveryTemperature(r,ev,temperature).value;
            residual[i] *= heatTol/recoveryTol;
            if (water && !aircon::latent::unsaturatedBeforeAndAfterSerialization(
                    temperature(r.target),ev.humidity[r.target]))
                return failure("hrv_saturation:"+tg[r.target].key+":T="+
                    std::to_string(temperature(r.target)),ev.humidity[r.target]);
        }
        for (double r : residual) {
            if (!std::isfinite(r)) return failure("heat_nonfinite",r);
            result.fullHeatResidual = std::max(result.fullHeatResidual,std::abs(r));
        }
        if (result.fullHeatResidual > heatTol) return failure("heat_residual",result.fullHeatResidual);
        return true;
    }
};

bool valid(const Vec& y, int nt, bool duct = false) {
    if (duct && !(y[y.size()-1] > 0 && y[y.size()-1] <= 1)) return false;
    const auto t = y.segment(y.size()-nt-(duct ? 2 : 0),nt);
    return y.allFinite() && t.minCoeff() > -80 && t.maxCoeff() < 120;
}

// Inspect the rejected linearization without changing the iterate, physical
// residual, fan demand, or control state. Equilibration uses the same linear
// scales as improve(). The raw Newton step is a diagnostic, never a solution.
std::string rejectedLinearization(const Model& model, const Vec& y,
                                  const Evaluation& ev,
                                  const Eigen::FullPivLU<Mat>& lu) {
    std::ostringstream out;
    Mat scaled = ev.jac;
    for (int i=0; i<scaled.rows(); ++i)
        scaled.row(i) /= std::max(1e-12,scaled.row(i).cwiseAbs().maxCoeff());
    for (int j=0; j<scaled.cols(); ++j)
        scaled.col(j) /= std::max(1.,scaled.col(j).norm());
    const auto eq = scaled.fullPivLu();
    out << " n=" << y.size() << " rank=" << lu.rank()
        << " rcond=" << lu.rcond() << " eqRank=" << eq.rank()
        << " eqRcond=" << eq.rcond() << " mass=" << ev.mass
        << " heat=" << ev.heat << " outlets=" << model.outlets.size();
    if (lu.isInvertible() && model.nt > 0) {
        const Vec step = lu.solve(-ev.residual);
        const Vec proposed = y + step;
        const auto currentT = y.segment(model.np,model.nt);
        const auto proposedT = proposed.segment(model.np,model.nt);
        out << " dpNorm=" << step.head(model.np).norm()
            << " dTNorm=" << step.segment(model.np,model.nt).norm()
            << " currentTrange=" << currentT.minCoeff() << "," << currentT.maxCoeff()
            << " predictedTrange=" << proposedT.minCoeff() << "," << proposedT.maxCoeff()
            << " linearResidual=" << (ev.jac*step+ev.residual).norm();
        for (int i : model.outlets)
            out << " outlet=" << model.tg[model.retained[i]].key
                << ":" << y[model.np+i] << "->" << proposed[model.np+i];
    }
    return out.str();
}

// A rejected PTX iterate has no physical signed load. Report only the
// affected controlled units; the outer controller may choose a bounded
// numerical fan probe, or reject if its search already owns the command.
void recordNumericalRetry(const Model& model, const Vec& y, const Evaluation& ev, Result& result) {
    const char* trace = std::getenv("VTSIMNX_PTX_REJECTION_DIAGNOSTIC");
    if (trace && std::string_view(trace) == "1")
        result.rejectedLinearization = rejectedLinearization(model,y,ev,ev.jac.fullPivLu());
    for (int i : model.outlets) {
        const auto v = model.retained[i];
        if (aircon::airflow::isDuctCentralModel(model.tg[v]))
            result.retryUnits.push_back(v);
    }
}

// Only ordinary zero-storage mixing rows, never a controlled or recovery row.
bool passiveMixingRow(const Model& model, const Evaluation& ev, int i) {
    const auto& node = model.tg[model.retained[i]];
    return node.type=="normal" && node.v==0. && ev.frozen(i,i)>0.;
}

// In an enthalpy row, retain the entire reduced water response (including
// the density chain). Remove only the explicit fixed-X mass-flow derivative
// already added by addTransport. No residual or evaluated Jacobian changes.
void passiveEnthalpyDirectionRows(const Model& model, const Vec& y,
                                  const Evaluation& ev, Mat& jac) {
    if (!model.water || ev.flows.size()!=model.plan.ventilationLinks.size()) return;
    std::vector<bool> eligible(model.nt,false);
    for (const auto& [i,reference] : model.idleRows)
        eligible[i] = passiveMixingRow(model,ev,i);
    for (std::size_t k=0; k<ev.flows.size(); ++k) {
        const auto [a,b] = model.plan.ventilationLinks[k];
        const auto& f = ev.flows[k];
        const int to = f.volume>0. ? model.ti[b] : model.ti[a];
        if (to<0 || !eligible[to] || model.boundary[to] ||
            !(std::abs(f.volume)>=archenv::FLOW_RATE_MIN)) continue;
        const auto heat = thermal_moist_air::linearizeTransport(
            model.ventilationTemperature(y,a),model.humidityAt(ev,model.plan.thermalIndex[a]),
            model.ventilationTemperature(y,b),model.humidityAt(ev,model.plan.thermalIndex[b]),
            f.mass,true);
        const int row = model.np+to;
        auto remove = [&](Vertex v, double sign, double derivative) {
            if (model.pi[v]>=0) jac(row,model.pi[v]) -= heat.dMass*sign*f.dp;
            if (model.ti[v]>=0) jac(row,model.np+model.ti[v]) -= heat.dMass*derivative;
        };
        remove(a,1.,f.ts);
        remove(b,-1.,f.tt);
    }
}

void passiveMixingDirectionRows(const Model& model, const Vec& y,
                                const Evaluation& ev, Mat& jac) {
    if (model.duct || !model.outlets.empty()) return;
    if (model.moist.enabled) {
        passiveEnthalpyDirectionRows(model,y,ev,jac);
        return;
    }
    // Keep the full water-response chain for moist-density sensible transport.
    if (ventilation::flow_curve::runtimeTuning().moistDensity) return;
    for (const auto& entry : model.idleRows) {
        const int i = entry.first;
        if (!passiveMixingRow(model,ev,i)) continue;
        const int row = model.np+i;
        jac.row(row).setZero();
        jac.block(row,model.np,1,model.nt) = ev.frozen.row(i);
    }
}

// Eliminate non-adjacent algebraic passive pressure rows at fixed other P/T.
// Keep the full vector and full physical evaluation for the independent
// acceptance/commit paths; only the coupled LM unknowns and rows are reduced.
// Dry density makes each of these scalar mass roots independent of X.
// No projection of controlled outlets, humidity, or temperatures.
struct LocalPressureReduction {
    struct Row {
        Vertex vertex;
        int slot;
        std::vector<Edge> edges;
    };
    const Model& model;
    std::vector<Row> rows;
    std::vector<int> kept;

    LocalPressureReduction(const Model& m, bool enabled) : model(m) {
        using FlowCalculation::FlowLaw;
        using namespace ventilation::flow_curve;
        if (!enabled || model.duct || runtimeTuning().moistDensity) return;
        const auto& graph=model.vg;
        std::vector<std::vector<Edge>> incident(boost::num_vertices(graph));
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            if (FlowCalculation::resolveFlowLaw(graph[e])==FlowLaw::Disabled) continue;
            incident[boost::source(e,graph)].push_back(e);
            incident[boost::target(e,graph)].push_back(e);
        }
        std::vector<bool> blocked(incident.size(),false), eliminated(model.np,false);
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            const int i=model.pi[v];
            const auto& node=model.tg[model.plan.thermalIndex[v]];
            if (i<0 || blocked[v] || node.type!="normal" || node.v!=0. ||
                incident[v].size()<2) continue;
            bool eligible=true;
            for (auto e : incident[v]) {
                const auto& branch=graph[e];
                const auto a=boost::source(e,graph), b=boost::target(e,graph);
                if (a==b || branch.h_from!=0. || branch.h_to!=0.) { eligible=false; break; }
                const auto law=FlowCalculation::resolveFlowLaw(branch);
                double coefficient=0.;
                if (law==FlowLaw::PressureLoss) coefficient=pressureLossCoefficient(branch).value_or(0.);
                else if (law==FlowLaw::SimpleOpening) coefficient=openingCoefficient(branch);
                else if (law==FlowLaw::Gap && std::isfinite(branch.n) && branch.n>=0.) coefficient=branch.a;
                if (!(coefficient>0.) || !std::isfinite(coefficient)) { eligible=false; break; }
            }
            if (!eligible) continue;
            rows.push_back({v,i,std::move(incident[v])});
            eliminated[i]=true;
            // Select an independent set: no local root depends on another
            // eliminated pressure. The original topology and edges remain.
            for (auto e : rows.back().edges) {
                blocked[boost::source(e,graph)]=true;
                blocked[boost::target(e,graph)]=true;
            }
        }
        if (rows.empty()) return;
        for (int i=0;i<model.np+model.nt;++i)
            if (i>=model.np || !eliminated[i]) kept.push_back(i);
    }

    bool project(Vec& y, Result& result) const {
        for (const auto& row : rows)
            if (!root(row,y,result)) return false;
        return true;
    }

    bool root(const Row& row, Vec& y, Result& result) const {
        const auto& graph=model.vg;
        const auto pressure=[&](Vertex v) {
            return model.pi[v]>=0 ? y[model.pi[v]] : graph[v].current_p;
        };
        const auto evaluate=[&](double p) {
            ++result.pressureRootEvaluations;
            double residual=0., slope=0.;
            for (auto e : row.edges) {
                const auto a=boost::source(e,graph), b=boost::target(e,graph);
                double ratio;
                const auto f=evaluateFlow(graph[e],a==row.vertex ? p : pressure(a),
                    b==row.vertex ? p : pressure(b),model.ventilationTemperature(y,a),
                    model.ventilationTemperature(y,b),ratio,0.,0.);
                if (!std::isfinite(f.mass) || !std::isfinite(f.dp) || !(f.dp>0.))
                    return std::pair<double,double>{INFINITY,0.};
                residual+=(a==row.vertex ? 1. : -1.)*f.mass;
                slope+=f.dp;
            }
            return std::pair<double,double>{residual,slope};
        };
        double lo=INFINITY, hi=-INFINITY;
        for (auto e : row.edges) {
            const auto a=boost::source(e,graph), b=boost::target(e,graph);
            const double p=pressure(a==row.vertex ? b : a);
            if (!std::isfinite(p)) return false;
            lo=std::min(lo,p); hi=std::max(hi,p);
        }
        const auto finite=[](const auto& f) {
            return std::isfinite(f.first) && std::isfinite(f.second) && f.second>0.;
        };
        // Reuse a bracket evaluation only at exactly the same pressure,
        // including its zero sign. No root tolerance or trajectory changes.
        const auto samePressure=[](double a, double b) {
            return a==b && std::signbit(a)==std::signbit(b);
        };
        const auto left=evaluate(lo), right=samePressure(lo,hi) ? left : evaluate(hi);
        if (!finite(left) || !finite(right) || left.first>0. || right.first<0.) return false;
        double best=std::abs(left.first)<=std::abs(right.first) ? lo : hi;
        double defect=std::min(std::abs(left.first),std::abs(right.first));
        double p=std::clamp(y[row.slot],lo,hi);
        // Monotone scalar root with the original branch law. Start from the
        // current projection, safeguard Newton by bisection, and converge
        // to representable precision. The original full mass tolerance is
        // mandatory; the 200-step bound is only for this eliminated scalar.
        // Plain Newton cycles between both sides of a square-root flow law
        // near zero pressure difference, so bisect unless |F| halves.
        double previous=INFINITY;
        for (int k=0;k<200 && defect!=0.;++k) {
            const auto f=k==0 && samePressure(p,lo) ? left :
                         k==0 && samePressure(p,hi) ? right : evaluate(p);
            if (!finite(f)) return false;
            if (std::abs(f.first)<defect) { best=p; defect=std::abs(f.first); }
            if (defect==0.) break;
            if (f.first<0.) lo=p; else hi=p;
            if (!(lo<hi) || std::nextafter(lo,hi)==hi) break;
            double next=p-f.first/f.second;
            if (next==p && std::abs(f.first)<=massTol) {
                // Newton's correction is below the representable pressure.
                break;
            }
            const bool slow=std::abs(f.first)>.5*previous;
            previous=std::abs(f.first);
            if (slow || !(next>lo && next<hi) || !std::isfinite(next))
                next=lo+(hi-lo)*.5;
            if (next==lo || next==hi) break;
            p=next;
        }
        if (defect>massTol) return false;
        y[row.slot]=best;
        return true;
    }

    // R(z,p(z)) has derivative R_z-R_p F_p^{-1} F_z. F_p is
    // diagonal by construction, and the exact full physical mass rows
    // supply F_z (including the dry density T derivative).
    bool reduce(Vec& r, Mat& jac, const Evaluation& ev) const {
        if (rows.empty()) return true;
        const int n=static_cast<int>(kept.size());
        Vec reducedResidual(n);
        Mat reducedJac(n,n);
        for (const auto& row : rows) {
            const double diagonal=ev.jac(row.slot,row.slot);
            if (!(diagonal>0.) || !std::isfinite(diagonal) ||
                std::abs(ev.residual[row.slot])>massTol) return false;
            for (const auto& other : rows)
                if (other.slot!=row.slot && ev.jac(row.slot,other.slot)!=0.) return false;
        }
        for (int i=0;i<n;++i) {
            const int a=kept[i];
            reducedResidual[i]=r[a];
            for (int j=0;j<n;++j)
                reducedJac(i,j)=jac(a,kept[j]);
        }
        Vec column(n), tangent(n);
        for (const auto& row : rows) {
            const double diagonal=ev.jac(row.slot,row.slot);
            for (int i=0;i<n;++i) {
                column[i]=jac(kept[i],row.slot);
                tangent[i]=ev.jac(row.slot,kept[i])/diagonal;
            }
            reducedJac.noalias()-=column*tangent.transpose();
        }
        r.swap(reducedResidual);
        jac.swap(reducedJac);
        return r.allFinite() && jac.allFinite();
    }
};

// A rejected merit lower bound cannot improve after the exact idle hold
// and full tangent checks. A possible improvement must be re-evaluated
// from the original merit-accepted X seed, not from the deferred probe.
Evaluation evaluateMeritTrial(const Model& model, const Vec& candidate,
                              const Evaluation& ev, bool coupled,
                              double target, Result& result) {
    const auto* humiditySeed=coupled ? &ev.humidity : nullptr;
    auto trial=model.evaluate(candidate,result,!coupled,humiditySeed,
                              coupled && model.canDeferMeritTangent());
    if (trial.deferredTangent && trial.norm()<target)
        return model.evaluate(candidate,result,!coupled,humiditySeed);
    return trial;
}

// LM on the same PTX equations from the first iteration. Equilibrate
// Jacobian rows and columns for the linearized least-squares step. Do not
// use nonlinear acceptance tolerances as linear-system conditioning scales:
// stiff mass and heat rows can differ by many orders of magnitude.
bool improve(const Model& model, Vec& y, Evaluation& ev, int size, Result& result, double& damping,
             const LocalPressureReduction* local = nullptr) {
    const bool coupled = size == y.size();
    Vec r = ev.residual.head(size);
    Mat jac = ev.jac.topLeftCorner(size,size);
    if (!r.allFinite() || !jac.allFinite()) return false;
    if (coupled) passiveMixingDirectionRows(model,y,ev,jac);
    const bool reduced=coupled && local && !local->rows.empty();
    if (reduced) {
        if (!local->reduce(r,jac,ev)) return false;
        size=static_cast<int>(r.size());
    }
    for (int i=0; i<size; ++i) {
        const double scale = std::max(1e-12,jac.row(i).cwiseAbs().maxCoeff());
        r[i] /= scale;
        jac.row(i) /= scale;
    }
    Vec scales(size);
    for (int j=0; j<size; ++j) {
        scales[j] = std::max(jac.col(j).norm(),1.);
        jac.col(j) /= scales[j];
    }
    const double before = coupled ? ev.norm() : ev.mass / massTol;
    if (!r.allFinite() || !std::isfinite(before) || !(before > 0.)) return false;
    // Positive damping from the first solve; augmented QR avoids J^T J.
    // The maximum normalized physical residual remains the line-search
    // merit; only the linear-system equilibration changes.
    Mat augmented = Mat::Zero(2*size,size);
    augmented.topRows(size) = jac;
    Vec rhs = Vec::Zero(2*size);
    rhs.head(size) = -r;
    for (int attempt=0; attempt<16; ++attempt) {
        augmented.bottomRows(size).diagonal().setConstant(std::sqrt(damping));
        const Vec step = augmented.colPivHouseholderQr().solve(rhs).cwiseQuotient(scales);
        for (double scale=1.; scale>=1./65536; scale*=.5) {
            Vec candidate = y;
            if (reduced) {
                for (int i=0;i<size;++i) candidate[local->kept[i]]+=scale*step[i];
            } else candidate.head(size) += scale*step;
            if (model.duct && model.duct->useLimitStartup())
                candidate[model.np+model.nt+1] = std::min(candidate[model.np+model.nt+1],1.);
            if (!valid(candidate,model.nt,model.duct.has_value())) continue;
            if (reduced && !local->project(candidate,result)) continue;
            const double target=(1.-.1*scale)*before;
            auto trial = evaluateMeritTrial(model,candidate,ev,coupled,target,result);
            const double after = coupled ? trial.norm() : trial.mass / massTol;
            if (after < target && !trial.deferredTangent) {
                y.swap(candidate);
                ev = std::move(trial);
                damping = std::max(1e-28,std::min(1e-16,damping*.01));
                return true;
            }
        }
        damping = std::min(1e12,damping*100.);
    }
    return false;
}

struct LmProgress {
    double damping = 1e-20;
};

bool updateLm(const Model& model, Vec& y, Evaluation& ev, int size, Result& result, LmProgress& state,
              const LocalPressureReduction* local = nullptr) {
    return improve(model,y,ev,size,result,state.damping,local);
}

// At stagnant or reversed initial flows a mixing or transport row may not
// exist yet. Seed only P using the same PTX mass rows at the current T,X.
// Neither this iterate nor its residual can be committed as a solution.
bool seedPressure(const Model& model, Vec& y, Evaluation& ev, Result& result,
                  const LocalPressureReduction& local) {
    if (!model.np) return false;
    Vec seed = y;
    auto mass = model.evaluate(seed,result,true);
    if (!std::isfinite(mass.mass) || mass.mass <= massTol) return false;
    LmProgress progress;
    for (int k=0; k<32 && mass.mass>massTol; ++k)
        if (!updateLm(model,seed,mass,model.np,result,progress)) break;
    if (!local.project(seed,result)) return false;
    auto trial = model.evaluate(seed,result);
    if (!std::isfinite(trial.norm()) || !(trial.mass < ev.mass)) return false;
    y.swap(seed);
    ev = std::move(trial);
    return true;
}

Evaluation initialEvaluation(const Model& model, Vec& y, Result& result,
                             const LocalPressureReduction& local) {
    auto ev = model.evaluate(y,result);
    if (ev.mass > massTol || !std::isfinite(ev.norm())) seedPressure(model,y,ev,result,local);
    return ev;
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

    void restoreNetwork() {
        for (auto v : boost::make_iterator_range(boost::vertices(model.vg)))
            if (model.pi[v] >= 0) y[model.pi[v]] = model.vg[v].current_p;
        for (int i=0; i<model.nt; ++i)
            y[model.np+i] = model.tg[model.retained[i]].current_t;
    }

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
        if (refresh || model.duct->sign*(y[model.np+room]-model.full.b[coil]) < -1e-5)
            startLimit();
    }

    bool tryLimit(Evaluation& ev) {
        if (!model.duct || !model.duct->capacityEnabled || testedLimit) return false;
        // An infeasible cold outlet may be far from the physical branch.
        if (model.duct->sign < 0.) restoreNetwork();
        startLimit();
        ev = model.evaluate(y,result);
        return true;
    }

    Action reject(const char* reason) {
        result.rejection = reason;
        return Action::Reject;
    }

    Action check(Evaluation& ev) {
        auto& d = *model.duct;
        if (d.limited) {
            const int coil = model.outlets.front();
            const int room = model.full.colIndices[coil].front();
            if (d.sign*(y[model.np+room]-model.full.b[coil]) >= 0.) {
                if (failedSetpoint && d.sign < 0.) return reject("newton_step");
                d.limited = false;
                if (d.sign < 0. && !refresh) {
                    // A wet start does not prove capacity is binding.
                    restoreNetwork();
                    y[q] = initialSpeed*d.rated;
                    y[q+1] = initialSpeed;
                } else {
                    // Seed the restored Dirichlet row exactly before checking heat residuals.
                    y[model.np+room] = model.full.b[coil];
                }
                ev = model.evaluate(y,result);
                return Action::Reevaluate;
            }
        } else if (d.capacityEnabled && ev.coilHeat > d.maximum) {
            return tryLimit(ev) ? Action::Reevaluate : reject("duct_load");
        }
        if (!d.limited && d.sign < 0. && !refresh &&
            model.tg[model.retained[model.outlets.front()]].aircon_control_state ==
                AirconControlState::Off) return reject("duct_ineligible");
        if (!ev.coolingFeasible || !(y[q] > aircon::onoff::kLoadDeadbandW) ||
            (!d.limited && y[q] > d.maximum)) return reject("duct_load");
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

    PressureMap expanded = {};

    // Recover exactly stagnant branches at the candidate T,X before any
    // network writes, then verify mass balance on the original graph.
    bool expandPressure(std::optional<ventilation::PassiveDeadEndReduction>& reduction,
                        const SimulationConstants& c) {
        if (!reduction || reduction->empty()) return true;
        PressureSolveResult pressure;
        pressure.accepted = true;
        const auto& g = model.vg;
        for (auto v : boost::make_iterator_range(boost::vertices(g))) {
            const int i = model.pi[v];
            pressure.pressures[g[v].key] = i < 0 ? g[v].current_p : y[i];
            pressure.balances[g[v].key] = 0.;
        }
        for (const auto& f : model.stagedFlows) {
            const auto& a = g[boost::source(f.edge,g)].key;
            const auto& b = g[boost::target(f.edge,g)].key;
            pressure.flows[{a,b}] += f.volume;
            pressure.balances[a] -= f.volume*f.ratio;
            pressure.balances[b] += f.volume*f.ratio;
        }
        reduction->expand(pressure,c.ventilationTolerance,effectiveVentilationBalanceRelativeTolerance(c),
            [&](Vertex v) {
                return ventilation::pressureDensity(model.ventilationTemperature(y,v),
                    model.humidityAt(ev,model.plan.thermalIndex[v]));
            });
        expanded = std::move(pressure.pressures);
        return pressure.accepted || reject("expanded_pressure");
    }

    double directInletFlow(const VertexProperties& ac, bool equivalent) const {
        const auto& graph = model.vg;
        double flow = 0.;
        for (const auto& f : model.stagedFlows) {
            const auto& a = graph[boost::source(f.edge,graph)].key;
            const auto& b = graph[boost::target(f.edge,graph)].key;
            const double q=thermal_moist_air::coilDutyFlow(f.volume,f.ratio,equivalent);
            if (a==ac.in_node && b==ac.key && f.volume>0.) flow += q;
            if (b==ac.in_node && a==ac.key && f.volume<0.) flow -= q;
        }
        return flow;
    }

    bool ductOneWay(const VertexProperties& ac, double flow) const {
        double out=0.;
        const auto& graph=model.vg;
        for (const auto& f : model.stagedFlows) {
            if (graph[boost::source(f.edge,graph)].key!=ac.key) continue;
            if (f.volume<0.) return false;
            out+=f.volume*f.ratio;
        }
        return flow>aircon::tol::kHasFlowM3s &&
               std::abs(out-flow)*archenv::DENSITY_DRY_AIR<=massTol;
    }

    bool verifyMoistAircon(int i, int room, double flow) const {
        const auto& ac = model.tg[model.retained[i]];
        const auto inlet=model.airconInlet(i,room);
        if (!inlet || (aircon::airflow::isDuctCentralModel(ac) && !ductOneWay(ac,flow)))
            return reject("duct_transport");
        const double xi = model.humidityAt(ev,*inlet);
        const double xo = model.humidityAt(ev,model.retained[i]);
        if (ac.current_mode==AirconRequestedMode::Cooling) {
            const auto it=std::find_if(model.reducedCooling.begin(),model.reducedCooling.end(),
                                      [i](const auto& r){return r.outlet==i;});
            if (it==model.reducedCooling.end()) return reject("cooling_water_row");
            const auto& loads=ev.reducedCoolingLoads[it-model.reducedCooling.begin()];
            if (std::abs(xo-loads.supplyX)>aircon::tol::kSupplyX ||
                !aircon::latent::unsaturatedBeforeAndAfterSerialization(model.x[i],xo) ||
                loads.reheatCapacity>0. || loads.humidityCapacityLimited ||
                (aircon::latent::usesPhysicalCoil(ac) && loads.coilTemp<ac.min_coil_temperature))
                return reject("cooling_water");
        } else if (std::abs(xi-xo)>aircon::tol::kSupplyX) return reject("heating_water");
        return feasibleRacTrial(ac,model.restoredInletTemperature(*inlet),xi,model.x[i],flow,true,&result.rejection,controlOnly,&result.provisional);
    }

    bool verifyDirect(const SimulationConstants& constants) const {
        // A zero residual alone does not identify an unanchored network.
        if (result.fullHeatResidual > effectiveThermalBalanceToleranceW(constants) ||
            !ev.jac.fullPivLu().isInvertible()) return reject("full_jacobian");
        for (int i : model.outlets) {
            const auto& ac = model.tg[model.retained[i]];
            const bool constrained = model.outlets.size() == 1 &&
                aircon::capacity::heatingConstraintEnabled(ac);
            if (!model.water && !constrained && (ac.model!="RAC" || ac.in_node!=ac.set_node ||
                ac.control_mode!=AirconControlMode::TemperaturePriority)) continue;
            // The constraint column names the solved inlet, not the previous state.
            const int room = model.full.colIndices[i].front();
            const double flow = directInletFlow(ac,true);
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
                    ? thermal_moist_air::moistAirCp(model.tg[model.retained[room]].current_x)
                    : archenv::SPECIFIC_HEAT_AIR;
                const double load = thermal_moist_air::massFlowKgPerS(flow) *
                    cp * (model.x[i] - model.x[room]);
                if (rating && load > *rating) return reject("heating_capacity");
                continue;
            }
            if (!feasibleRacTrial(ac,model.x[room],model.tg[model.retained[room]].current_x,
                                  model.x[i],flow,constants.humidityCalc && aircon::capacity::usesRoomEnthalpy(ac),
                                  &result.rejection,controlOnly,&result.provisional)) return false;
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
        // Use the same required-load convention as the common thermal
        // postprocess: direct-room enthalpy duty, or actual return-to-coil
        // sensible duty for a variable-flow duct. No fan law changes.
        if (!model.water) return;
        for (Vertex v : aircons) tg[v].required_heat_w = std::numeric_limits<double>::quiet_NaN();
        for (int i : model.outlets) {
            auto& ac = tg[model.retained[i]];
            const auto inlet = model.airconInlet(i,model.full.colIndices[i].front()).value();
            const bool duct = aircon::airflow::isDuctCentralModel(ac);
            const auto heat = duct
                ? thermal_moist_air::signedSensibleHeatW : thermal_moist_air::signedProcessedHeatW;
            ac.required_heat_w = heat(
                model.restoredInletTemperature(inlet),model.humidityAt(ev,inlet),
                model.x[i],model.humidityAt(ev,model.retained[i]),
                directInletFlow(ac,model.moist.enabled || !duct),
                model.moist.enabled);
        }
    }

    bool commitDirect(ThermalNetwork& thermal, Graph& graph, bool coupled, bool solveDuct, bool refresh) const {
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
                    thermal.getGraph(),ctx.topology).enableSig,false))) {
            plan.valid = false;
            ctx.schur.reset();
        }
        ctx.solutionReuse.valid = false;
        ctx.postprocessReuse.valid = false;
        prepareCommittedTopology(thermal,coupled);
        auto& tg = thermal.getGraph();
        for (int i=0; i<n; ++i) tg[model.retained[i]].current_t = model.x[i];
        for (std::size_t i=0; i<model.walls.size(); ++i)
            tg[model.walls[i]].current_t = model.x[n+i];
        model.commitControls(tg,result);
        commitMoistAirconDuty(tg,ctx.topology.airconVertices);
        if (solveDuct && model.duct->limited) {
            const int coil = model.outlets.front();
            auto& ac = tg[model.retained[coil]];
            ac.current_pre_temp = model.x[model.full.colIndices[coil].front()];
            ac.aircon_control_state = AirconControlState::CapacityLimited;
            result.ductHeatingLimited = model.duct->sign > 0.;
            result.ductCoolingLimited = model.duct->sign < 0.;
        } else if (solveDuct && refresh) {
            auto& ac = tg[model.retained[model.outlets.front()]];
            ac.current_pre_temp = ac.current_requested_pre_temp;
            ac.aircon_control_state = AirconControlState::SetpointControlled;
        }
        if (solveDuct)
            aircon::airflow::applyFanAffinity(graph[model.duct->fan],y[np+n+1]);
        for (const auto& f : model.stagedFlows) {
            graph[f.edge].flow_rate = f.volume;
            graph[f.edge].advection_density_ratio = f.ratio;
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

    void finish(VentilationNetwork& vent, ThermalNetwork& thermal,
                const SimulationConstants& constants, bool direct) const {
        auto& graph = vent.getGraph();
        const int np = model.np;
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            if (!expanded.empty()) graph[v].current_p = expanded.at(graph[v].key);
            else if (model.pi[v]>=0) graph[v].current_p=y[model.pi[v]];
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
                const auto& ac=model.tg[model.retained[model.reducedCooling[k].outlet]];
                aircon::latent::applySupplyHumidityToAirconNode(
                    thermal,ac.key,ev.reducedCoolingLoads[k],aircon::tol::kSupplyX,1.);
            }
            if (model.duct && result.ductCoolingLimited && !constants.moistureCouplingEnabled) {
                // Feed the solved boundary into the upcoming moisture
                // solve. The controller checks it again at the new return x.
                const auto& ac = model.tg[model.retained[model.outlets.front()]];
                aircon::latent::applySupplyHumidityToAirconNode(
                    thermal, ac.key, ev.coolingLoads, aircon::tol::kSupplyX, 1.);
            }
            // The water-reduced trial does not apply room/material humidity
            // here. The ordinary humidity update reuses the matrix/solution
            // when signatures match and applies X through its existing
            // state/diagnostic path before acceptance.
            // The outer accepted-state check computes heat rates and thermal diagnostics.
        }
        result.accepted = true;
    }
};
} // namespace

static bool isDirectMethod(Method method) {
    return method != Method::Newton;
}

// X is downstream only if neither transport nor an active equipment
// constraint depends on it. A sensible room heat balance does not make
// the coil's return humidity and capacity independent. Use the existing
// exact water-block elimination wherever the topology supports it, even
// if the independent room heat equation uses dry specific heat.
static bool eliminateWaterForTrial(const SimulationConstants& c, const ThermalNetwork& thermal,
                                   Method method, bool duct, bool controls) {
    if (c.needsCoupledHumidity()) return true;
    if (!controls || duct || method!=Method::CoupledNewton || !c.humidityCalc ||
        !reducedMoistTopology(thermal)) return false;
    if (c.moistureCouplingEnabled && hrv::hasRecovery(thermal)) return true;
    const auto& g=thermal.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(g))) {
        const auto& ac=g[v];
        if (ac.type=="aircon" && ac.on &&
            (ac.in_node!=ac.set_node || aircon::capacity::usesRoomEnthalpy(ac) ||
             aircon::capacity::ptxHumidityCapacityRequested(ac))) return true;
    }
    return false;
}

static bool supportsTrial(const SimulationConstants& c, Method method, bool duct) {
    if (c.needsCoupledHumidity())
        return method == Method::CoupledNewton && !duct && supportsWaterElimination(c);
    return c.pressureCalc && c.temperatureCalc && (!c.humidityCalc || method == Method::CoupledNewton);
}

// Report the largest normalized equation on a failed full PTX update.
// This is diagnostic only and does not alter the candidate or acceptance.
void recordStalledRow(const Model& model, const Evaluation& ev, Result& result) {
    if (ev.residual.size()==0 || !ev.residual.allFinite()) return;
    Vec normalized = ev.residual.cwiseAbs();
    normalized.head(model.np) /= massTol;
    normalized.tail(normalized.size()-model.np) /= heatTol;
    Eigen::Index row;
    normalized.maxCoeff(&row);
    result.stalledResidual = ev.residual[row];
    if (row<model.np) {
        for (auto v : boost::make_iterator_range(boost::vertices(model.vg)))
            if (model.pi[v]==row) { result.stalledRow = "P:" + model.vg[v].key; break; }
    } else if (row<model.np+model.nt)
        result.stalledRow = "T:" + model.tg[model.retained[row-model.np]].key;
    else result.stalledRow = "equipment";
}

// Keep the original convergence criteria in one place for both accepted
// iterates and optional accuracy polishing.
bool acceptableResidual(const Evaluation& ev, const SimulationConstants& c, bool direct) {
    return ev.norm() <= 1. && (!direct ||
        (ev.mass <= c.ventilationTolerance * archenv::DENSITY_DRY_AIR &&
         ev.heat <= effectiveThermalBalanceToleranceW(c)));
}

enum class PolishAction { Keep, Refined, Invalid };

PolishAction polishAccepted(const Model& model, Vec& y, Evaluation& ev, Result& result,
                            LmProgress& progress, const SimulationConstants& c, bool direct, int iteration,
                            const LocalPressureReduction& local) {
    if (iteration >= 100 || ev.norm() <= 1e-3) return PolishAction::Keep;
    const Vec accepted = y;
    if (updateLm(model,y,ev,y.size(),result,progress,&local) && acceptableResidual(ev,c,direct))
        return PolishAction::Refined;
    // Failed polishing may change humidity scratch or the active set.
    // Restore and re-evaluate the accepted vector before the full audit.
    y = accepted;
    ev = model.evaluate(y,result);
    result.massResidual = ev.mass;
    result.heatResidual = ev.heat;
    return acceptableResidual(ev,c,direct) ? PolishAction::Keep : PolishAction::Invalid;
}

static bool sensibleLiquidRecoveryEnabled(bool eliminateWater, const bool* controlOnly,
                                           const SimulationConstants& c) {
    return eliminateWater && controlOnly && c.humidityCalc && c.moistureCouplingEnabled;
}

static Result solveTrial(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method, NewtonProfile* profile, bool solveDuct = false,
               bool refresh = false, HumidityNetwork* humidity = nullptr,
               const std::vector<double>* appliedPhaseHeat = nullptr, bool* controlOnly = nullptr) {
    Result result;
    const auto reject = [&](const char* reason) {
        result.rejection = reason;
        return result;
    };
    const bool coupled = method == Method::CoupledNewton;
    const bool eliminateWater = eliminateWaterForTrial(constants,thermal,method,solveDuct,controlOnly != nullptr);
    if (!supportsTrial(constants,method,solveDuct)) return reject("unsupported_mode");
    auto& graph = vent.getGraph();
    const bool direct = isDirectMethod(method);
    if (direct && (!(constants.ventilationTolerance > 0) ||
                   !(effectiveThermalBalanceToleranceW(constants) > 0))) return reject("invalid_tolerance");
    ventilation::flow_curve::applySimulationTuning(constants);
    std::optional<ventilation::PassiveDeadEndReduction> reduction;
    if (controlOnly) reduction.emplace(graph,true);
    Model model(vent,thermal,eliminateWater);
    model.sensibleLiquidRecovery = sensibleLiquidRecoveryEnabled(eliminateWater,controlOnly,constants);
    const double recoveryTemperatureTolerance = simulation::detail::couplingTemperatureTol(constants);
    if (recoveryTemperatureTolerance > 0.)
        model.recoveryTol = std::min(heatTol,recoveryTemperatureTolerance);
    if (eliminateWater && !model.prepareMoist(thermal,constants)) return reject("moist_ineligible");
    if (eliminateWater && !model.prepareReducedHumidity(thermal,constants,humidity,appliedPhaseHeat))
        return reject("humidity_elimination_ineligible");
    if (!model.build(thermal,result,coupled,profile)) return reject("model_build");
    model.prepareControls(constants,controlOnly != nullptr);
    if (profile) profile->enter(NewtonProfile::Iteration);
    const int n = model.nt, np = model.np;
    if (solveDuct && (!coupled || !model.bindDuct(refresh,constants.humidityCalc))) return reject("duct_ineligible");
    Vec y(np+n+(solveDuct ? 2 : 0));
    if (solveDuct) {
        const auto& d = *model.duct;
        const auto& fan = graph[d.fan];
        const double speed = std::clamp(fan.q_max/fan.q_max_rated, d.minimum/d.rated, 1.);
        y[np+n] = speed*d.rated;
        y[np+n+1] = speed;
    }
    DuctTrial ductTrial{model, y, result, refresh};
    ductTrial.restoreNetwork();
    if (!valid(y,n,solveDuct)) return reject("initial_state");
    ductTrial.warmStart();
    LocalPressureReduction local(model,coupled && controlOnly != nullptr);
    result.pressureEliminated=static_cast<int>(local.rows.size());
    if (!local.project(y,result)) return reject("passive_pressure_root");
    auto ev = initialEvaluation(model,y,result,local);
    LmProgress progress;
    for (int it=0; it<=100; ++it) {
        result.iterations = it;
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (!std::isfinite(ev.norm())) return reject("nonfinite_residual");
        if (acceptableResidual(ev,constants,direct)) {
            const auto polish = polishAccepted(model,y,ev,result,progress,constants,direct,it,local);
            if (polish == PolishAction::Refined) continue;
            if (polish == PolishAction::Invalid) return reject("full_balance");
            if (profile) profile->enter(NewtonProfile::Verify);
            if (solveDuct) {
                progress = LmProgress();
                const auto action = ductTrial.check(ev);
                if (action == DuctTrial::Action::Reevaluate) continue;
                if (action == DuctTrial::Action::Reject) return result;
            }
            if (!model.checkFull(y,ev,result,direct)) return reject("full_balance");
            TrialCandidate candidate{model, y, ev, result, controlOnly};
            if (direct) {
                if (!candidate.verifyDirect(constants) || !candidate.expandPressure(reduction,constants)) return result;
                if (profile) profile->enter(NewtonProfile::Commit);
                if (!candidate.commitDirect(thermal, graph, coupled, solveDuct, refresh)) return result;
            }
            candidate.finish(vent, thermal, constants, direct);
            return result;
        }
        if (it == 100) break;
        if (!updateLm(model,y,ev,y.size(),result,progress,&local)) {
            progress = LmProgress();
            if (ev.mass > massTol && seedPressure(model,y,ev,result,local)) continue;
            // An infeasible setpoint may require an invalid outlet
            // temperature. A bounded trial must still prove unmet demand.
            ductTrial.failedSetpoint = true;
            if (ductTrial.tryLimit(ev)) continue;
            recordStalledRow(model,ev,result);
            recordNumericalRetry(model,y,ev,result);
            return reject("newton_step");
        }
    }
    recordStalledRow(model,ev,result);
    recordNumericalRetry(model,y,ev,result);
    return reject("iteration_limit");
}

Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method) {
    return solveTrial(vent,thermal,constants,method,nullptr);
}

std::optional<Method> TrialMode::method() const {
    if (coupled()) return Method::CoupledNewton;
    if (name == "newton_direct") return Method::DirectNewton;
    // Historical comparison-mode names are accepted as warm-start aliases.
    if (name == "newton" || name == "anderson" || name == "picard") return Method::Newton;
    return std::nullopt;
}

static void finalizeDryTransport(ThermalNetwork& thermal, VentilationNetwork& vent,
                                 const SimulationConstants& constants, std::ostream& logs, Result& result) {
    // Reduced sensible-equipment trials have already committed the water block.
    if (result.humidities > 0) return;
    // Update latent boundaries with the same eta_x and recovery mode as
    // the sequential path, then compute load before any fan/control trial.
    hrv::updateSupplyBoundaries(thermal,vent,false,logs,constants.logVerbosity,false,true);
    auto& ctx = thermal.directTContext();
    const auto& plan = *ctx.dryAssembly;
    auto& vg = vent.getGraph();
    const auto& tg = thermal.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(vg)))
        vg[v].current_t = tg[plan.thermalIndex[v]].current_t;
    ThermalSolverLinearDirect::detail::postprocessAndReport(
        thermal,thermal.getGraph(),ctx.topology,boost::num_vertices(thermal.getGraph()),
        ctx.topology.parameterIndexToVertex.size(),constants,"HVAC-Newton",logs,
        std::chrono::high_resolution_clock::now(),ctx.stats,nullptr,false,&plan.full.constantRows);
    if (!thermal.getLastThermalConverged()) {
        result.accepted = false;
        result.rejection = "thermal_postprocess";
    }
}

// Reporting is independent of trial selection, physical acceptance and control.
static void logTrialResult(std::ostream& logs, TrialMode mode, Method method,
                           const Result& result, bool solveDuct, bool direct,
                           const bool* controlOnly) {
    logs << "[beta-coupling] " << mode.name << " accepted=" << result.accepted
             << " duct=" << solveDuct << " ductHeatingLimited=" << result.ductHeatingLimited
             << " ductCoolingLimited=" << result.ductCoolingLimited
             << " rejection=" << (result.rejection ? result.rejection : "none")
             << " iterations=" << result.iterations << " evaluations=" << result.evaluations
             << " method=" << (method == Method::Newton ? std::string_view("newton") : mode.name)
             << " p=" << result.pressures << " t=" << result.temperatures
             << " xEliminated=" << result.humidities
             << " walls=" << result.walls << " reused=" << result.reusedWallFactor
             << " setpoints=" << result.setpoints << " recoveryRows=" << result.recoveryRows
             << " wetRecoveryRows=" << result.wetRecoveryRows
             << " controlOnly=" << (controlOnly && *controlOnly && result.accepted)
             << " provisional=" << (result.provisional ? result.provisional : "none")
             << " mass=" << result.massResidual << " heat=" << result.heatResidual
             << " fullHeat=" << result.fullHeatResidual << " direct=" << (direct && result.accepted)
             << " stalledRow=" << result.stalledRow << " stalledResidual=" << result.stalledResidual
             << " pEliminated=" << result.pressureEliminated
             << " pressureRootEvals=" << result.pressureRootEvaluations << '\n';
    if (!result.rejectedLinearization.empty())
        logs << "[PTX rejection linearization]" << result.rejectedLinearization << '\n';
}
 
bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs, TrialMode mode,
                   const char** rejection, bool solveDuct, bool* refreshLimit, HumidityNetwork* humidity,
                   const std::vector<double>* appliedPhaseHeat, bool* controlOnly, TrialRetryUnits* retryUnits) {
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
        result = solveTrial(vent, thermal, constants, *method,
                                   profile ? &*profile : nullptr, solveDuct,
                                   refreshLimit && *refreshLimit, humidity, appliedPhaseHeat, controlOnly);
    if (profile) profile->enter(NewtonProfile::Control);
    if (downstreamHumidity && result.accepted)
        finalizeDryTransport(thermal,vent,constants,logs,result);
    if (retryUnits) *retryUnits = std::move(result.retryUnits);
    if (rejection) *rejection = result.rejection;
    if (refreshLimit) *refreshLimit = result.accepted &&
        (result.ductCoolingLimited || (result.ductHeatingLimited && constants.humidityCalc));
    if (profile) profile->report(result,result.accepted);
    if (constants.logVerbosity > 0)
        logTrialResult(logs, mode, *method, result, solveDuct, direct, controlOnly);
    return direct && result.accepted;
}
} // namespace beta_coupling
