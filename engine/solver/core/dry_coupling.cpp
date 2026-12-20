#include "core/ventilation/air_density.h"
#include "aircon/heating_constraint.h"
#include "aircon/fixed_return_cooling.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_airflow.h"
#include "core/dry_coupling.h"
#include "core/dry_assembly.h"
#include "simulation_runtime_state.h"
#include "hrv/hrv_controller.h"
#include "core/newton_rac_trial.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_solver.h"
#include <Eigen/Dense>
#include <boost/range/iterator_range.hpp>
#include <algorithm>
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

static Flow evaluateFlow(const EdgeProperties& e, double ps, double pt, double ts, double tt, double& ratio, double xs = 0., double xt = 0.) {
    using FlowCalculation::FlowLaw;
    const auto law = FlowCalculation::resolveFlowLaw(e);
    const double rs = ventilation::pressureDensity(ts,xs), rt = ventilation::pressureDensity(tt,xt);
    const double rds = ventilation::dryFromPressureDensity(rs,xs), rdt = ventilation::dryFromPressureDensity(rt,xt);
    const double ds = -rs / (ts + 273.15), dt = -rt / (tt + 273.15);
    const double z = (ps - rs * archenv::GRAVITY * e.h_from)
                   - (pt - rt * archenv::GRAVITY * e.h_to);
    const auto& tuning = ventilation::flow_curve::runtimeTuning();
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
    return f;
}

Flow branchFlow(const EdgeProperties& e, double ps, double pt, double ts, double tt) {
    double ratio;
    return evaluateFlow(e,ps,pt,ts,tt,ratio);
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
    struct Transport { double volume, mass, ratio, dp, ts, tt; };
    std::vector<Transport> flows;
    std::vector<int> signs;
    double mass, heat;
    double coilHeat = 0.;
    bool coolingFeasible = true;
    aircon::latent::LatentProcessResult coolingLoads{};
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
        std::fprintf(stderr,"nxprof nx=%.6f assemble=%.6f schur=%.6f iterate=%.6f verify=%.6f commit=%.6f control=%.6f ok=%d evals=%d reuse=%d active=%d assembly_hit=%d recovery=%d reason=%s\n",
            total,ms[Assembly],ms[Schur],ms[Iteration],ms[Verify],ms[Commit],ms[Control],
            int(ok),result.evaluations,int(result.reusedWallFactor),result.setpoints,int(result.reusedAssembly),result.recoveryRows,result.rejection ? result.rejection : "none");
    }
};

enum class MoistEquipmentMode { None, Heating, Cooling, Multiple, DuctHeating, DuctCooling, RecoveryOnly };

struct Model {
    const Graph& vg;
    const bool anderson;
    const Graph& tg;
    using Assembly = ThermalSolverLinearDirect::detail::DryAssembly;
    static Assembly& workspace(ThermalNetwork& net) {
        auto& saved = net.directTContext().dryAssembly;
        if (!saved) saved = std::make_shared<Assembly>();
        return *saved;
    }
    static Assembly& moistWorkspace(ThermalNetwork& net) {
        auto& saved = net.directTContext().moistAssembly;
        if (!saved) saved = std::make_shared<Assembly>();
        return *saved;
    }
    static bool reuseMoistLayout() {
        const char* flag = std::getenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE");
        return flag && std::string_view(flag) == "1";
    }
    // Cache only row mapping and storage allocation in the experimental
    // moist workspace. All matrix/RHS entries are rebuilt at the current X.
    std::unique_ptr<Assembly> scratch;
    thermal_moist_air::MoistAssembleContext moist;
    Assembly& plan;
    std::vector<int>& pi;
    std::vector<int>& ti;  // ventilation vertex -> independent pressure and temperature slots
    std::vector<Vertex>& retained;
    std::vector<Vertex>& walls;
    struct Recovery {
        Vertex target, inlet, other, reverseInlet;
        double eta, etaX;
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
    std::vector<Recovery> recovery;
    std::vector<bool> boundary;
    std::vector<int> outlets;
    std::vector<int> idleAircon;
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
    std::optional<Duct> duct, fixedDuct;

    bool bindDuct(bool refresh, bool humidity) {
        if (outlets.size() != 1 || !idleAircon.empty()) return false;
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
    bool bindTrialDuct(bool solveDuct, bool hvac, bool refresh, bool humidity, MoistEquipmentMode mode) {
        if (solveDuct) return hvac && bindDuct(refresh,humidity);
        if (mode != MoistEquipmentMode::DuctCooling) return true;
        if (!bindDuct(false,humidity)) return false;
        fixedDuct = std::move(duct);
        duct.reset();
        return true;
    }

    Mat conductance;
    Vec load;
    ThermalSolverLinearDirect::detail::LinearSystem& full;
    std::shared_ptr<ThermalSolverLinearDirect::detail::DryWallCache> cache;

    Model(const Graph& vent, ThermalNetwork& thermal, Method method)
        : vg(vent), anderson(method == Method::Anderson), tg(thermal.getGraph()),
          scratch(method == Method::MoistNewton && !reuseMoistLayout() ? std::make_unique<Assembly>() : nullptr),
          plan(scratch ? *scratch : (method == Method::MoistNewton ? moistWorkspace(thermal) : workspace(thermal))),
          pi(plan.pi), ti(plan.ti), retained(plan.retained), walls(plan.walls), full(plan.full) {}

    // Direct-return CRIEPI with prescribed airflow.
    // Capacity-limited states still require the sequential control solver.
    bool eligibleMoistEquipment(const VertexProperties& ac, MoistEquipmentMode mode) const {
        if (mode == MoistEquipmentMode::DuctHeating || mode == MoistEquipmentMode::DuctCooling)
            return ac.calc_t && ac.on && aircon::airflow::isDuctCentralModel(ac) &&
                   ac.current_mode == (mode == MoistEquipmentMode::DuctHeating
                       ? AirconRequestedMode::Heating : AirconRequestedMode::Cooling) &&
                   ac.control_mode == AirconControlMode::TemperaturePriority;
        const bool supportedModel = ac.model == "CRIEPI" ||
            (mode == MoistEquipmentMode::Multiple && ac.model == "RAC");
        if (!ac.calc_t || !supportedModel || ac.in_node.empty() ||
            ac.in_node != ac.set_node || ac.control_mode != AirconControlMode::TemperaturePriority)
            return false;
        if (ac.on) {
            if (ac.current_mode != AirconRequestedMode::Cooling &&
                ac.current_mode != AirconRequestedMode::Heating) return false;
            if ((mode == MoistEquipmentMode::Cooling && ac.current_mode != AirconRequestedMode::Cooling) ||
                (mode == MoistEquipmentMode::Heating && ac.current_mode != AirconRequestedMode::Heating) ||
                ac.aircon_control_state != AirconControlState::SetpointControlled ||
                ac.current_pre_temp != ac.current_requested_pre_temp) return false;
        } else if (ac.heat_source != 0. || mode != MoistEquipmentMode::Multiple) return false;
        unsigned inlet = 0, outlet = 0;
        double inletFlow = 0., outletFlow = 0.;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto& a = vg[boost::source(e,vg)].key;
            const auto& b = vg[boost::target(e,vg)].key;
            if (a != ac.key && b != ac.key) continue;
            const auto law = FlowCalculation::resolveFlowLaw(vg[e]);
            if (law != FlowCalculation::FlowLaw::FixedVolume &&
                (ac.on || law != FlowCalculation::FlowLaw::Disabled)) return false;
            const double flow = law == FlowCalculation::FlowLaw::Disabled ? 0. : vg[e].current_vol;
            if (!std::isfinite(flow) || flow < 0.) return false;
            if (a == ac.in_node && b == ac.key) { ++inlet; inletFlow += flow; }
            else if (a == ac.key && b == ac.in_node) { ++outlet; outletFlow += flow; }
            else return false;
        }
        // A stopped fixed-flow unit may retain its prescribed recirculation.
        // Do not silently turn it off: retain the passive coil energy row
        // (or pin it only if both branches actually carry no flow).
        return inlet == 1 && outlet == 1 && std::abs(inletFlow-outletFlow) <= 1e-9;
    }

    bool prepareMoist(ThermalNetwork& net, const SimulationConstants& constants, MoistEquipmentMode mode) {
        if (constants.ventilationMoistDensity || constants.concentrationCalc ||
            !(constants.timestep > 0)) return false;
        // Count only the dense retained unknowns, not the fixed storage
        // references or dry wall layers eliminated by the existing Schur
        // solver. Its own dimensions and full-balance checks still apply.
        unsigned unknowns = 0;
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            if (vg[v].calc_p && (++unknowns > 64 || vg[v].type == "layer")) return false;
        }
        for (auto e : boost::make_iterator_range(boost::edges(vg)))
            if (vg[boost::source(e,vg)].type == "layer" || vg[boost::target(e,vg)].type == "layer")
                return false;
        unsigned units = 0;
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            const auto& node = tg[v];
            if (!std::isfinite(node.current_x) || node.current_x < 0.) return false;
            if (node.type == "hrv") {
                // Four-port boundary: add its supply and exhaust T unknowns.
                if (mode == MoistEquipmentMode::None ||
                    hrv::readParams(node).exhaust_node.empty() || (unknowns += 2) > 64) return false;
            } else if (node.type == "layer") {
                if (node.calc_x || node.v > 0. || node.moisture_capacity > 0.) return false;
            } else if (node.calc_t && ++unknowns > 64) return false;
            if (node.type == "aircon") {
                ++units;
                if (mode == MoistEquipmentMode::None || mode == MoistEquipmentMode::RecoveryOnly ||
                    (mode != MoistEquipmentMode::Multiple && units > 1) ||
                    !eligibleMoistEquipment(node,mode)) return false;
                if (node.on && node.current_mode == AirconRequestedMode::Cooling &&
                    !aircon::capacity::directCapacityEnabled()) return false;
                for (auto e : boost::make_iterator_range(boost::edges(tg)))
                    if ((boost::source(e,tg) == v || boost::target(e,tg) == v) &&
                        tg[e].type != "advection") return false;
            }
        }
        if (mode != MoistEquipmentMode::None && mode != MoistEquipmentMode::RecoveryOnly && units == 0) return false;
        auto& ctx = net.directTContext();
        ThermalSolverLinearDirect::detail::ensureThermalTopology(net,ctx);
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
            row[v] = i;
        }
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            const auto thermal = plan.thermalIndex[v];
            if (touchesVent[thermal]) ti[v] = row[thermal];
        }
        plan.np = np;
        return assembleRows(net, true);
    }

    bool assembleRows(ThermalNetwork& net, bool recordLayout) {
        plan.valid = false;
        const auto& row = plan.row;
        for (int i = 0; i < nt + static_cast<int>(walls.size()); ++i) {
            const auto v = i < nt ? retained[i] : walls[i-nt];
            full.A[i].clear();
            full.colIndices[i].clear();
            full.b[i] = tg[v].heat_source;
        }

        if (moist.enabled) addMoistSources(net);

        // Each parallel edge contributes separately; prepare() sums duplicate entries.
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            const auto& ep = tg[e];
            const auto a = boost::source(e,tg), b = boost::target(e,tg);
            if (recordLayout) {
                plan.links.push_back({a,b,ep.type,ep.conductance,ep.current_enabled});
                // Dry postprocessing uses cached balance edges. The moist
                // path reads actual edges and does not use this plan.
                auto& item = full.constantRows.balanceEdges.emplace_back();
                item.source = a;
                item.target = b;
                item.plainConduction = ep.type == "conductance" && ep.current_enabled;
                if (item.plainConduction) item.conductance = ep.conductance;
                else item.edge = e;
            }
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

        if (recordLayout) {
            for (int i=0; i<nt; ++i) {
                const auto v = retained[i];
                if (plan.coil[v] || plan.extra[v])
                    plan.controlRows.push_back({i,full.A[i],full.colIndices[i]});
            }
        }
        plan.valid = true;
        return true;
    }

    bool build(ThermalNetwork& net, Result& result, bool hvac, NewtonProfile* profile) {
        for (auto e : boost::make_iterator_range(boost::edges(vg)))
            if (FlowCalculation::resolveFlowLaw(vg[e]) == FlowCalculation::FlowLaw::Unknown) return false;
        const auto& keys = net.getKeyToVertex();
        std::vector<bool> extra(boost::num_vertices(tg),false);
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            const auto& unit = tg[v];
            if (unit.type == "aircon" && (!hvac || !unit.calc_t)) return false;
            if (unit.type != "hrv") continue;
            if (!hvac || unit.calc_t || extra[v]) return false;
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
            recovery.push_back({v,oa->second,ra->second,sa->second,params.eta_t,params.eta_x,false,supplyTerms,exhaustTerms});
            if (!params.exhaust_node.empty()) {
                auto ea = keys.find(params.exhaust_node);
                if (ea == keys.end() || extra[ea->second] || tg[ea->second].calc_t) return false;
                extra[ea->second] = true;
                recovery.push_back({ea->second,ra->second,oa->second,exhaustOut->second,params.eta_t,params.eta_x,true,exhaustTerms,supplyTerms});
            }
        }
        for (const auto& r : recovery)
            if (extra[r.inlet] || extra[r.other] || extra[r.reverseInlet]) return false;
        if (plan.matches(vg,tg,extra) && (moist.enabled || plan.refresh(tg))) {
            result.reusedAssembly = true;
            result.pressures = np = plan.np;
            result.temperatures = nt = static_cast<int>(retained.size());
            result.walls = static_cast<int>(walls.size());
            if (moist.enabled && !assembleRows(net, false)) return false;
        } else if (!rebuild(net,result,extra)) return false;
        const auto& row = plan.row;

        // Keep room balances in place. Replace the coil's own balance with
        // T_room = T_set (a row permutation of the sequential thermal solve).
        boundary.assign(nt,false);
        std::vector<bool> controlled(nt,false);
        for (int i=0; i<nt; ++i) {
            const auto& ac = tg[retained[i]];
            if (ac.type != "aircon") continue;
            if (!ac.on) {
                if (hvac && full.A[i].empty() && full.b[i]==0.) idleAircon.push_back(i);
                continue;
            }
            if (ac.heat_source != 0.) return false;
            auto room = keys.find(ac.set_node);
            if (room == keys.end() || tg[room->second].type != "normal") return false;
            const int j = row[room->second];
            if (j<0 || j>=nt || controlled[j] || extra[room->second]) return false;
            controlled[j] = boundary[i] = true;
            outlets.push_back(i);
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
    void addTransport(Vertex a, Vertex b, double ta, double tb, const Flow& f, Evaluation& out) const {
        const int i = pi[a], j = pi[b];
        const int to = f.volume > 0 ? ti[b] : ti[a];
        const auto heat = moist.enabled
            ? thermal_moist_air::linearizeTransport(ta, tg[plan.thermalIndex[a]].current_x,
                                                   tb, tg[plan.thermalIndex[b]].current_x, f.mass)
            : thermal_moist_air::TransportLinearization{0., archenv::SPECIFIC_HEAT_AIR*(tb-ta),
                -archenv::SPECIFIC_HEAT_AIR*f.mass, archenv::SPECIFIC_HEAT_AIR*f.mass};
        const double heatFactor = heat.dMass;
        const bool transport = to >= 0 && !boundary[to] && std::abs(f.volume) >= archenv::FLOW_RATE_MIN;
        if (transport) out.residual[np+to] += f.mass * heatFactor;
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
    }

    hrv::Fraction recoveryTemperatureFraction(const Recovery& r, double own, double other) const {
        if (!moist.enabled || !r.exhaust || !(own > 0. && other > 0.))
            return hrv::recoveryFraction(own,other,r.eta);
        return hrv::moistExhaustTemperatureFraction(
            own,other,r.eta,r.etaX,tg[r.inlet].current_x,tg[r.other].current_x);
    }

    void addRecoveryRows(const Vec& y, Evaluation& out) const {
        // Recovery rows: Tout - Tin - eta_eff*(Tother-Tin) = 0.
        // Differentiate the signed mass flows of the two inlet branches.
        for (const auto& r : recovery) {
            const int i = plan.row[r.target];
            const double own = mass(r.own,out), other = mass(r.opposite,out);
            const auto fraction = recoveryTemperatureFraction(r,own,other);
            const Vertex inlet = own < 0. ? r.reverseInlet : r.inlet;
            auto temperature = [&](Vertex v) {
                const int t = plan.row[v];
                return t >= 0 ? y[np+t] : tg[v].current_t;
            };
            const double tin = temperature(inlet), dt = temperature(r.other)-tin;
            out.residual[np+i] -= tin + fraction.value*dt;
            auto tempColumn = [&](Vertex v,double value) {
                const int t = plan.row[v];
                if (t >= 0) out.frozen(i,t) -= value;
            };
            tempColumn(inlet,1.-fraction.value);
            tempColumn(r.other,fraction.value);
            auto massColumns = [&](const Recovery::Terms& terms,double factor) {
                if (factor == 0.) return;
                for (const auto& [k,sign] : terms) {
                    const auto [a,b] = plan.ventilationLinks[k];
                    const auto& f = out.flows[k];
                    const double d = -dt*factor*sign;
                    if (pi[a] >= 0) out.jac(np+i,pi[a]) += d*f.dp;
                    if (pi[b] >= 0) out.jac(np+i,pi[b]) -= d*f.dp;
                    if (ti[a] >= 0) out.jac(np+i,np+ti[a]) += d*f.ts;
                    if (ti[b] >= 0) out.jac(np+i,np+ti[b]) += d*f.tt;
                }
            };
            massColumns(r.own,fraction.dOwn);
            massColumns(r.opposite,fraction.dOther);
        }
    }

    void applyEquipmentRows(const Vec& y, Evaluation& out) const {
        // A stopped coil with no incident heat or advective transport has no
        // temperature equation. Only pin an entirely unused unknown, never an
        // active room or a row with an unmatched source. Recheck every trial.
        for (int i : idleAircon) {
            if (out.frozen.row(i).isZero(0.) && out.frozen.col(i).isZero(0.) &&
                out.jac.row(np+i).isZero(0.) && out.residual[np+i]==0.) {
                out.frozen(i,i) = 1.;
                out.residual[np+i] = y[np+i]-tg[retained[i]].current_t;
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

    Evaluation evaluate(const Vec& y, Result& result) const {
        ++result.evaluations;
        const int size = np+nt + (duct ? 2 : 0);
        Evaluation out{Vec::Zero(size), Mat::Zero(size,size), conductance, {}, {}, 0, 0};
        out.flows.reserve(boost::num_edges(vg));
        if (anderson) out.signs.reserve(boost::num_edges(vg));
        out.residual.segment(np,nt) = conductance * y.segment(np,nt) - load;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const int i = pi[a], j = pi[b];
            const double ta = ti[a] >= 0 ? y[np+ti[a]] : vg[a].current_t;
            const double tb = ti[b] >= 0 ? y[np+ti[b]] : vg[b].current_t;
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
            out.flows.push_back({f.volume,f.mass,ratio,f.dp,f.ts,f.tt});
            if (anderson) out.signs.push_back((f.volume > 0) - (f.volume < 0));
            addTransport(a, b, ta, tb, f, out);
        }
        addRecoveryRows(y, out);
        applyEquipmentRows(y, out);
        out.mass = np ? out.residual.head(np).lpNorm<Eigen::Infinity>() : 0.;
        out.heat = out.residual.tail(size-np).lpNorm<Eigen::Infinity>();
        if (!out.residual.allFinite() || !out.jac.allFinite())
            out.mass = out.heat = INFINITY;
        return out;
    }

    bool checkFull(const Vec& y, const Evaluation& ev, Result& result, bool direct) {
        if (direct) stagedFlows.reserve(boost::num_edges(vg));
        if (cache) {
            if (!cache->schur.expand(y.segment(np,nt),x)) return false;
        } else x.assign(y.data()+np, y.data()+np+nt);
        std::vector<double> residual = full.b;
        for (std::size_t i=0; i<x.size(); ++i) {
            if (!std::isfinite(x[i]) || x[i] <= -80 || x[i] >= 120) return false;
            residual[i] *= -1;
            for (std::size_t k=0; k<full.A[i].size(); ++k)
                residual[i] += full.A[i][k] * x[full.colIndices[i][k]];
        }
        if (duct && duct->limited) {
            const int coil = outlets.front(), room = full.colIndices[coil].front();
            if (duct->sign*(x[room]-full.b[coil]) >= 0. || !std::isfinite(ev.coilHeat) ||
                std::abs(y[np+nt+1]-duct->limitSpeed()) > 1e-8) return false;
            residual[coil] = ev.coilHeat - duct->maximum;
        }
        // Wall recovery only fills eliminated temperatures. No ventilation
        // endpoint is eliminated, so its mass flow is exactly the evaluated one.
        if (ev.flows.size() != boost::num_edges(vg)) return false;
        std::size_t k = 0;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const double ta = ti[a] >= 0 ? x[ti[a]] : vg[a].current_t;
            const double tb = ti[b] >= 0 ? x[ti[b]] : vg[b].current_t;
            const auto& f = ev.flows[k++];
            if (!std::isfinite(f.volume) || !std::isfinite(f.mass)) return false;
            if (direct) {
                if (!std::isfinite(f.ratio)) return false;
                stagedFlows.push_back({e,f.volume,f.ratio});
            }
            const int to = f.volume > 0 ? ti[b] : ti[a];
            if (to >= 0 && !boundary[to] && std::abs(f.volume) >= archenv::FLOW_RATE_MIN)
                residual[to] += moist.enabled
                    ? f.mass * (archenv::total_enthalpy_from_x(tb,tg[plan.thermalIndex[b]].current_x) -
                                archenv::total_enthalpy_from_x(ta,tg[plan.thermalIndex[a]].current_x))
                    : f.mass * archenv::SPECIFIC_HEAT_AIR * (tb-ta);
        }
        for (const auto& r : recovery) {
            const double own = mass(r.own,ev), other = mass(r.opposite,ev);
            const auto f = recoveryTemperatureFraction(r,own,other);
            auto temperature = [&](Vertex v) {
                const int t = plan.row[v];
                return t >= 0 ? x[t] : tg[v].current_t;
            };
            const double tin = temperature(own < 0. ? r.reverseInlet : r.inlet);
            residual[plan.row[r.target]] -= tin + f.value*(temperature(r.other)-tin);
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

bool improve(const Model& model, Vec& y, Evaluation& ev, int size, Result& result) {
    Eigen::FullPivLU<Mat> lu(ev.jac.topLeftCorner(size,size));
    if (!lu.isInvertible()) {
        // At duct startup the supply can have zero flow and no thermal
        // anchor until a pressure differential is established.
        // A stopped coil may temporarily have outflow but no inflow while
        // pressures are unbalanced. Restore flow directions at fixed T before
        // retrying the full system. Never accept this pressure-only iterate.
        if (size != y.size() || model.np == 0 || ev.mass <= massTol ||
            (model.idleAircon.empty() && !(model.duct && model.duct->useLimitStartup()))) return false;
        if (model.duct && model.duct->useLimitStartup()) {
            // One damped pressure step at zero flow can still leave branches
            // reversed. Restore mass balance before updating the temperatures.
            for (int k = 0; k < 32 && ev.mass > massTol; ++k)
                if (!improve(model,y,ev,model.np,result)) return false;
            return ev.mass <= massTol;
        }
        return improve(model, y, ev, model.np, result);
    }
    const Vec d = lu.solve(-ev.residual.head(size));
    const bool coupled = size == y.size();
    for (double scale = 1.; scale >= 1./65536; scale *= 0.5) {
        Vec candidate = y;
        candidate.head(size) += scale*d;
        // The unconstrained setpoint trial can request more than rated
        // airflow. Stay on the fan curve while evaluating the required load.
        if (model.duct && model.duct->useLimitStartup())
            candidate[model.np+model.nt+1] = std::min(candidate[model.np+model.nt+1],1.);
        if (!valid(candidate, model.nt, model.duct.has_value())) continue;
        auto trial = model.evaluate(candidate,result);
        if (coupled ? trial.norm() < ev.norm() : trial.mass < ev.mass) {
            y.swap(candidate);
            ev = std::move(trial);
            return true;
        }
    }
    return false;
}
// Picard and Anderson are comparison methods. Keep their history local to
// one solve and discard it whenever a branch changes direction.
struct FixedPointSteps {
    struct Point { Vec g, r; };
    std::vector<Point> history;
    std::vector<int> previous;

    bool accelerate(const Model& model, const Vec& r, Vec& plain, Evaluation& next,
                    const std::vector<int>& signs, Result& result) {
        const int n = model.nt;
        if (previous != signs) history.clear();
        previous = signs;
        history.push_back({plain.tail(n), r});
        if (history.size() > 3) history.erase(history.begin());
        const int m = static_cast<int>(history.size()) - 1;
        if (m == 0) return false;

        Mat dr(n,m), dg(n,m);
        for (int k=0; k<m; ++k) {
            dr.col(k) = history[k+1].r - history[k].r;
            dg.col(k) = history[k+1].g - history[k].g;
        }
        auto qr = dr.colPivHouseholderQr();
        qr.setThreshold(1e-10);
        Vec trial = plain;
        trial.tail(n) -= dg * qr.solve(r);
        if (valid(trial,n)) {
            auto test = model.evaluate(trial,result);
            if (test.signs == previous && test.norm() < next.norm()) {
                plain.swap(trial);
                next = std::move(test);
                return true;
            }
        }
        history.clear();
        return false;
    }

    bool advance(const Model& model, Vec& y, Evaluation& ev, Result& result) {
        const int np = model.np, n = model.nt;
        for (int k=0; ev.mass > massTol; ++k)
            if (k >= 50 || !improve(model,y,ev,np,result)) return false;
        Eigen::FullPivLU<Mat> lu(ev.frozen);
        if (!lu.isInvertible()) return false;
        Vec r = lu.solve(-ev.residual.tail(n));
        Vec plain = y;
        plain.tail(n) += r;
        if (!valid(plain,n)) return false;
        auto next = model.evaluate(plain,result);
        if (model.anderson && accelerate(model, r, plain, next, ev.signs, result))
            ++result.accelerated;
        y.swap(plain);
        ev = std::move(next);
        return true;
    }
};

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

    bool reject(const char* reason) const {
        result.rejection = reason;
        return false;
    }

    struct CoolingCommit {
        int index;
        double temperature, humidity, condensate;
    };
    std::vector<CoolingCommit> cooling;
    TrialCandidate(const Model& m, const Vec& candidate, const Evaluation& evaluation, Result& r)
        : model(m), y(candidate), ev(evaluation), result(r) {}

    std::optional<double> directReturnFlow(const VertexProperties& ac) const {
        double inlet = 0., outlet = 0.;
        const auto& graph = model.vg;
        for (const auto& f : model.stagedFlows) {
            const auto& a = graph[boost::source(f.edge,graph)].key;
            const auto& b = graph[boost::target(f.edge,graph)].key;
            if (a == ac.in_node && b == ac.key) inlet += f.volume * f.ratio;
            if (a == ac.key && b == ac.in_node) outlet += f.volume * f.ratio;
        }
        if (!(inlet > archenv::FLOW_RATE_MIN && outlet > archenv::FLOW_RATE_MIN) ||
            std::abs(inlet-outlet) > 1e-9) return {};
        return inlet;
    }

    bool verifyMoistHeating(int i) const {
        const int room = model.full.colIndices[i].front();
        const auto& ac = model.tg[model.retained[i]];
        const double inletX = model.tg[model.retained[room]].current_x;
        const auto flow = directReturnFlow(ac);
        const double lift = model.x[i] - model.x[room];
        if (!flow || !(lift > 0.) || model.x[i] > 60.) return reject("moist_rac_circuit");
        std::string source;
        const auto limit = aircon::capacity::resolveMaxHeatCapacity(ac, OperationMode::Heating, source);
        const double load = thermal_moist_air::massFlowKgPerS(*flow) *
            thermal_moist_air::moistAirCp(inletX) * lift;
        const double actual = thermal_moist_air::signedProcessedHeatW(
            model.x[room],inletX,model.x[i],ac.current_x,*flow,true);
        // Match DirectT's heating limit including its artifact-rounding margin.
        // A stale humidity boundary also must not exceed the equipment limit.
        if (!limit || !std::isfinite(*limit) || !std::isfinite(load) ||
            !std::isfinite(actual) || actual <= 0. || std::max(load,actual) > *limit - 0.01)
            return reject("moist_rac_capacity");
        return true;
    }

    bool stageMoistCooling(int i, const SimulationConstants& constants) {
        const int room = model.full.colIndices[i].front();
        const auto& ac = model.tg[model.retained[i]];
        const auto flow = directReturnFlow(ac);
        if (!flow) return reject("moist_rac_circuit");
        const double tr = model.x[room], xr = model.tg[model.retained[room]].current_x;
        const double q = -thermal_moist_air::signedProcessedHeatW(tr,xr,model.x[i],ac.current_x,*flow,true);
        std::string source;
        const auto limit = aircon::capacity::resolveMaxHeatCapacity(ac,OperationMode::Cooling,source);
        if (!limit || !std::isfinite(*limit) || !(q > 0.) || q > *limit - 0.01)
            return reject("moist_rac_capacity");
        const aircon::latent::FixedReturnCoolingLaw law{
            ac,xr,*flow,thermal_moist_air::massFlowKgPerS(*flow)*archenv::SPECIFIC_HEAT_AIR};
        // The frozen-X PT trial fixes the delivered enthalpy. Repartition
        // the discharge into T and X with the sequential coil inverse.
        // Both AC branches are fixed-volume and touch just this room, so
        // preserving supply enthalpy preserves its heat balance and airflow.
        const double ts = law.discharge(tr,q);
        const auto loads = law.loads(tr,ts);
        if (!(ts > -80. && ts < 120.) || !std::isfinite(loads.supplyX) || loads.supplyX < 0. ||
            loads.supplyX > xr || loads.reheatCapacity != 0. ||
            !std::isfinite(loads.condensationRateKgPerS) || loads.condensationRateKgPerS < 0. ||
            !law.feasible(tr,ts,loads,*limit-.01,aircon::latent::usesPhysicalCoil(ac)))
            return reject("moist_rac_coil");
        const double actual = -thermal_moist_air::signedProcessedHeatW(tr,xr,ts,loads.supplyX,*flow,true);
        const double tolerance = std::min(heatTol,effectiveThermalBalanceToleranceW(constants));
        if (!std::isfinite(actual) || std::abs(actual-q) > tolerance ||
            std::abs(aircon::latent::totalHeatCapacity(loads)-q) > tolerance)
            return reject("moist_rac_enthalpy");
        cooling.push_back(CoolingCommit{i, ts, loads.supplyX, loads.condensationRateKgPerS});
        return true;
    }

    bool verifyMoistDuct(const SimulationConstants& constants) const {
        if ((!model.duct && !model.fixedDuct) || model.outlets.size() != 1)
            return reject("moist_duct_circuit");
        const auto& d = model.duct ? *model.duct : *model.fixedDuct;
        const auto inlet = boost::source(d.fan,model.vg);
        const int i = model.outlets.front(), r = model.ti[inlet];
        if (r < 0 || !(d.sign*(model.x[i]-model.x[r]) > 0.) ||
            (d.sign > 0. ? model.x[i] > 60. : model.x[i] < 5.))
            return reject("moist_duct_circuit");
        const auto& ac = model.tg[model.retained[i]];
        const auto& ret = model.tg[model.retained[r]];
        const auto flow = std::find_if(model.stagedFlows.begin(),model.stagedFlows.end(),
                       [&](const Model::Transport& f) { return f.edge == d.fan; });
        if (flow == model.stagedFlows.end() || !(flow->volume > 0.))
            return reject("moist_duct_circuit");
        const double actual = d.sign * thermal_moist_air::signedProcessedHeatW(
            model.x[r],ret.current_x,model.x[i],ac.current_x,flow->volume*flow->ratio,true);
        const double limitTol = effectiveThermalBalanceToleranceW(constants);
        // The existing duct coil law checks load, fan and wet/dry feasibility
        // with the frozen return X. The actual frozen outlet enthalpy must
        // also satisfy the limit. For a binding limit require the same rate;
        // otherwise defer to the sequential controller. Unlike fixed-flow
        // direct return, changing the outlet T/X after the solve would
        // change the duct buoyancy/PQ operating point, so never do that here.
        if (!std::isfinite(actual) || actual <= 0. || actual > d.maximum + limitTol ||
            (d.limited && std::abs(actual-d.maximum) > limitTol))
            return reject("moist_duct_capacity");
        if (model.fixedDuct) {
            // The existing sensible-load fan controller owns the fan curve.
            // Test wet-coil feasibility at its solved operating point, but
            // leave the humidity boundary and speed to the ordinary updates.
            AirconValidationData data{};
            data.indoorX = ret.current_x;
            data.indoorTemp = model.x[r];
            data.airconTemp = model.x[i];
            const double volume = flow->volume*flow->ratio;
            const auto loads = aircon::latent::estimateLatentProcess(data, OperationMode::Cooling,
                volume*archenv::DENSITY_DRY_AIR*archenv::SPECIFIC_HEAT_AIR*(data.indoorTemp-data.airconTemp),
                volume, ac, true);
            const double total = aircon::latent::totalHeatCapacity(loads);
            if (!std::isfinite(total) || total > d.maximum + limitTol ||
                (aircon::latent::usesPhysicalCoil(ac) && loads.coilTemp < ac.min_coil_temperature))
                return reject("moist_duct_coil");
        }
        return true;
    }

    bool verifyMoistEquipment(const SimulationConstants& constants, MoistEquipmentMode mode) {
        if (mode == MoistEquipmentMode::None || mode == MoistEquipmentMode::RecoveryOnly) return true;
        if (mode == MoistEquipmentMode::DuctHeating || mode == MoistEquipmentMode::DuctCooling)
            return verifyMoistDuct(constants);
        if (mode != MoistEquipmentMode::Multiple && model.outlets.size() != 1)
            return reject("moist_rac_setpoint");
        // All unit limits must pass before ANY coil state is committed.
        for (int i : model.outlets) {
            const auto& ac = model.tg[model.retained[i]];
            if (ac.current_mode == AirconRequestedMode::Cooling) {
                if (!stageMoistCooling(i,constants)) return false;
            } else if (!verifyMoistHeating(i)) return false;
        }
        return true;
    }

    void commitCooling(Graph& graph) const {
        for (const auto& coil : cooling) {
            auto& ac = graph[model.retained[coil.index]];
            ac.current_t = coil.temperature;
            ac.current_x = coil.humidity;
            ac.aircon_moisture_removal_kg_s = coil.condensate;
        }
    }

    bool verifyDirect(const SimulationConstants& constants) const {
        const auto& graph = model.vg;
        // A zero residual alone does not identify an unanchored network.
        if (result.fullHeatResidual > effectiveThermalBalanceToleranceW(constants) ||
            !ev.jac.fullPivLu().isInvertible()) return reject("full_jacobian");
        for (int i : model.outlets) {
            const auto& ac = model.tg[model.retained[i]];
            const bool constrained = model.outlets.size() == 1 &&
                aircon::capacity::heatingConstraintEnabled(ac);
            if (!constrained && (ac.model!="RAC" || ac.in_node!=ac.set_node ||
                ac.control_mode!=AirconControlMode::TemperaturePriority)) continue;
            // The constraint column names the solved inlet, not the previous state.
            const int room = model.full.colIndices[i].front();
            double flow = 0.;
            for (const auto& f : model.stagedFlows) {
                const auto& a = graph[boost::source(f.edge,graph)].key;
                const auto& b = graph[boost::target(f.edge,graph)].key;
                if (a==ac.in_node && b==ac.key && f.volume>0.) flow += f.volume*f.ratio;
                if (b==ac.in_node && a==ac.key && f.volume<0.) flow -= f.volume*f.ratio;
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
                                  model.x[i],flow,constants.humidityCalc,&result.rejection)) return false;
        }
        return true;
    }

    void prepareCommittedTopology(ThermalNetwork& thermal) const {
        auto& ctx = thermal.directTContext();
        if (model.moist.enabled) {
            ctx.topology.moist = model.moist;
            ctx.topology.rhsCoeffSig = 0;
        } else ctx.topology.moist.enabled = false;
    }

    bool commitDirect(ThermalNetwork& thermal, Graph& graph, bool hvac, bool solveDuct, bool refresh) const {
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
        prepareCommittedTopology(thermal);
        if (hvac) {
            ctx.topology.rhsCoeffSig = 0;
            ThermalSolverLinearDirect::detail::fillFixedRowAirconVertex(
                thermal.getGraph(),ctx.topology);
        }
        auto& tg = thermal.getGraph();
        for (int i=0; i<n; ++i) tg[model.retained[i]].current_t = model.x[i];
        for (std::size_t i=0; i<model.walls.size(); ++i)
            tg[model.walls[i]].current_t = model.x[n+i];
        commitCooling(tg);
        if (solveDuct && model.duct->limited) {
            const int coil = model.outlets.front();
            auto& ac = tg[model.retained[coil]];
            ac.current_pre_temp = model.x[model.full.colIndices[coil].front()];
            ac.aircon_control_state = AirconControlState::CapacityLimited;
            result.ductHeatingLimited = model.duct->sign > 0.;
            result.ductCoolingLimited = model.duct->sign < 0.;
        } else if (refresh) {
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

    void finish(VentilationNetwork& vent, ThermalNetwork& thermal,
                const SimulationConstants& constants, bool direct) const {
        auto& graph = vent.getGraph();
        const int np = model.np;
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            if (model.pi[v]>=0) graph[v].current_p=y[model.pi[v]];
            if (model.ti[v]>=0) graph[v].current_t=y[np+model.ti[v]];
            for (const auto& coil : cooling)
                if (model.ti[v] == coil.index) graph[v].current_t = coil.temperature;
        }
        if (direct) {
            vent.refreshDensityCache();
            vent.setLastPressureConverged(true);
            thermal.syncFlowRatesFromVentilationNetwork(vent);
            if (result.ductCoolingLimited && !constants.moistureCouplingEnabled) {
                // Feed the solved boundary into the upcoming moisture
                // solve. The controller checks it again at the new return x.
                const auto& ac = model.tg[model.retained[model.outlets.front()]];
                aircon::latent::applySupplyHumidityToAirconNode(
                    thermal, ac.key, ev.coolingLoads, aircon::tol::kSupplyX, 1.);
            }
            // The outer accepted-state check computes heat rates and thermal diagnostics.
        }
        result.accepted = true;
    }
};
} // namespace

static bool isDirectMethod(Method method) {
    return method == Method::HvacNewton || method == Method::DirectNewton ||
           method == Method::MoistNewton;
}

static bool supportsTrial(const SimulationConstants& c, Method method, bool duct, MoistEquipmentMode equipment) {
    if (!c.pressureCalc || !c.temperatureCalc) return false;
    if (method == Method::MoistNewton)
        return c.humidityCalc && c.moistEnthalpyEnabled && c.moistureCouplingEnabled &&
               c.temperatureRelaxation == 1. && c.humidityRelaxation == 1. &&
               duct == (equipment == MoistEquipmentMode::DuctHeating);
    return !c.moistEnthalpyEnabled && (!c.humidityCalc || method == Method::HvacNewton);
}

static Result solveTrial(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method, NewtonProfile* profile, bool solveDuct = false,
               bool refresh = false, MoistEquipmentMode moistRac = MoistEquipmentMode::None) {
    Result result;
    const auto reject = [&](const char* reason) {
        result.rejection = reason;
        return result;
    };
    const bool hvac = method == Method::HvacNewton || moistRac != MoistEquipmentMode::None;
    const bool moistTrial = method == Method::MoistNewton;
    if (!supportsTrial(constants,method,solveDuct,moistRac)) return reject("unsupported_mode");
    auto& graph = vent.getGraph();
    const bool direct = isDirectMethod(method);
    if (direct && (!(constants.ventilationTolerance > 0) ||
                   !(effectiveThermalBalanceToleranceW(constants) > 0))) return reject("invalid_tolerance");
    ventilation::flow_curve::applySimulationTuning(constants);
    Model model(graph,thermal,method);
    if (moistTrial && !model.prepareMoist(thermal,constants,moistRac)) return reject("moist_ineligible");
    if (!model.build(thermal,result,hvac,profile)) return reject("model_build");
    if (profile) profile->enter(NewtonProfile::Iteration);
    const int n = model.nt, np = model.np;
    if (!model.bindTrialDuct(solveDuct,hvac,refresh,constants.humidityCalc,moistRac))
        return reject("duct_ineligible");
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
    auto ev = model.evaluate(y,result);
    FixedPointSteps fixedPoint;
    for (int it=0; it<=100; ++it) {
        result.iterations = it;
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (!std::isfinite(ev.norm())) return reject("nonfinite_residual");
        const bool withinPressure = !direct ||
            ev.mass <= constants.ventilationTolerance * archenv::DENSITY_DRY_AIR;
        const bool withinHeat = !direct || ev.heat <= effectiveThermalBalanceToleranceW(constants);
        if (ev.norm() <= 1. && withinPressure && withinHeat) {
            if (profile) profile->enter(NewtonProfile::Verify);
            if (solveDuct) {
                const auto action = ductTrial.check(ev);
                if (action == DuctTrial::Action::Reevaluate) continue;
                if (action == DuctTrial::Action::Reject) return result;
            }
            if (!model.checkFull(y,ev,result,direct)) return reject("full_balance");
            TrialCandidate candidate(model, y, ev, result);
            if (direct) {
                if (!candidate.verifyDirect(constants)) return result;
                if (!candidate.verifyMoistEquipment(constants,moistRac)) return result;
                if (profile) profile->enter(NewtonProfile::Commit);
                if (!candidate.commitDirect(thermal, graph, hvac, solveDuct, refresh)) return result;
            }
            candidate.finish(vent, thermal, constants, direct);
            return result;
        }
        if (it == 100) break;
        if (method == Method::Newton || direct) {
            if (!improve(model,y,ev,y.size(),result)) {
                // An infeasible setpoint may require an invalid outlet
                // temperature. A bounded trial must still prove unmet demand.
                ductTrial.failedSetpoint = true;
                if (ductTrial.tryLimit(ev)) continue;
                return reject("newton_step");
            }
            continue;
        }
        if (!fixedPoint.advance(model, y, ev, result)) return result;
    }
    return reject("iteration_limit");
}

Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method) {
    return solveTrial(vent,thermal,constants,method,nullptr);
}

namespace {

std::optional<Method> predictionMethod(std::string_view mode) {
    if (mode == "auto_hvac" || mode == "newton_hvac") return Method::HvacNewton;
    if (mode == "newton_direct") return Method::DirectNewton;
    if (mode == "newton_moist" || mode == "newton_moist_repeat" || mode == "newton_moist_rac" || mode == "newton_moist_rac_cool" || mode == "newton_moist_rac_multi" || mode == "newton_moist_duct_heat" || mode == "newton_moist_duct_cool" || mode == "newton_moist_hrv")
        return Method::MoistNewton;
    if (mode == "newton") return Method::Newton;
    if (mode == "anderson") return Method::Anderson;
    if (mode == "picard") return Method::Picard;
    return std::nullopt;
}

MoistEquipmentMode moistEquipmentMode(std::string_view mode) {
    if (mode == "newton_moist_hrv") return MoistEquipmentMode::RecoveryOnly;
    if (mode == "newton_moist_duct_heat") return MoistEquipmentMode::DuctHeating;
    if (mode == "newton_moist_duct_cool") return MoistEquipmentMode::DuctCooling;
    if (mode == "newton_moist_rac_multi") return MoistEquipmentMode::Multiple;
    if (mode == "newton_moist_rac_cool") return MoistEquipmentMode::Cooling;
    if (mode == "newton_moist_rac") return MoistEquipmentMode::Heating;
    return MoistEquipmentMode::None;
}

// Only the explicit moist equipment experiment needs a runtime snapshot.
// Keep its rollback and diagnostics outside the common prediction dispatcher.
struct MoistEquipmentRollback {
    simulation::detail::CoupledNetworkRuntimeState before;
    bool pressureOk, thermalOk;
    double thermalRmse, thermalMax;
    std::string thermalMethod;
    MoistEquipmentRollback(VentilationNetwork& vent, ThermalNetwork& thermal)
        : pressureOk(vent.getLastPressureConverged()), thermalOk(thermal.getLastThermalConverged()),
          thermalRmse(thermal.getLastThermalRmseBalance()), thermalMax(thermal.getLastThermalMaxBalance()),
          thermalMethod(thermal.getLastThermalMethod()) {
        before.capture(thermal.getGraph(), vent.getGraph());
    }
    void restore(VentilationNetwork& vent, ThermalNetwork& thermal) const {
        before.restore(thermal.getGraph(), vent.getGraph());
        vent.refreshDensityCache();
        vent.setLastPressureConverged(pressureOk);
        thermal.syncFlowRatesFromVentilationNetwork(vent);
        thermal.setLastThermalConvergence(thermalOk,thermalRmse,thermalMax,thermalMethod);
    }
};

bool postprocessPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                           const SimulationConstants& constants, std::ostream& logs,
                           bool hvac, const std::optional<MoistEquipmentRollback>& rollback,
                           const char** rejection, std::string_view mode, bool recovery) {
    if (!hvac && !rollback) return true;
    auto& ctx = thermal.directTContext();
    const ThermalSolverLinearDirect::detail::ConstantRowPlan* balancePlan = nullptr;
    if (hvac) {
        // Existing dry HVAC: preserve the latent boundary update and cached
        // constant rows. Moist HVAC uses the frozen-X assembly.
        hrv::updateSupplyBoundaries(thermal,vent,false,logs,constants.logVerbosity,false,true);
        const auto& plan = *ctx.dryAssembly;
        auto& vg = vent.getGraph();
        const auto& tg = thermal.getGraph();
        for (auto v : boost::make_iterator_range(boost::vertices(vg)))
            vg[v].current_t = tg[plan.thermalIndex[v]].current_t;
        balancePlan = &plan.full.constantRows;
    }
    // required_heat_w must be computed before airflow/latent/controller trials.
    ThermalSolverLinearDirect::detail::postprocessAndReport(
        thermal,thermal.getGraph(),ctx.topology,boost::num_vertices(thermal.getGraph()),
        ctx.topology.parameterIndexToVertex.size(),constants,
        hvac ? "HVAC-Newton" : "Moist-Equipment-Newton",logs,
        std::chrono::high_resolution_clock::now(),ctx.stats,nullptr,false,balancePlan);
    if (thermal.getLastThermalConverged()) {
        // Keep the PT solve and heat check on the frozen-X state. Then
        // update the recovery humidity boundary before the ordinary moisture
        // solver. Its boundary-error check drives the next outer X iterate.
        if (recovery && rollback) {
            hrv::updateSupplyBoundaries(thermal,vent,true,logs,constants.logVerbosity,false,true);
            vent.syncTransportState(static_cast<const ThermalNetwork&>(thermal).nodeStateView());
        }
        return true;
    }
    if (rollback) {
        rollback->restore(vent,thermal);
        if (constants.logVerbosity > 0)
            logs << "[beta-coupling] " << mode << " accepted=0 rejection=moist_rac_postprocess\n";
    }
    if (rejection) *rejection = rollback ? "moist_rac_postprocess" : "thermal_postprocess";
    return false;
}

} // namespace

bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs,
                   const char** rejection, bool solveDuct, bool* refreshLimit) {
    const char* raw = selectedMode(vent, thermal, constants);
    if (!raw) return false;
    const std::string_view mode(raw);
    const auto method = predictionMethod(mode);
    if (!method) return false;
    const bool hvac = *method == Method::HvacNewton;
    const auto moistRac = moistEquipmentMode(mode);
    std::optional<MoistEquipmentRollback> rollback;
    if (moistRac != MoistEquipmentMode::None) rollback.emplace(vent,thermal);
    const bool direct = isDirectMethod(*method);
    std::optional<NewtonProfile> profile;
    const char* flag = std::getenv("VTSIMNX_NEWTON_PROFILE");
    if (flag && std::string_view(flag)=="1") profile.emplace();
    const auto result = solveTrial(vent, thermal, constants, *method,
                                   profile ? &*profile : nullptr, solveDuct,
                                   refreshLimit && *refreshLimit, moistRac);
    if (refreshLimit) *refreshLimit = false;
    if (rejection) *rejection = result.rejection;
    if (profile) profile->enter(NewtonProfile::Control);
    if (result.accepted && !postprocessPrediction(vent,thermal,constants,logs,hvac,rollback,rejection,mode,result.recoveryRows > 0)) {
        if (profile) profile->report(result,false);
        return false;
    }
    if (refreshLimit) *refreshLimit = result.accepted &&
        (result.ductCoolingLimited || (result.ductHeatingLimited && constants.humidityCalc));
    if (profile) profile->report(result,result.accepted);
    if (constants.logVerbosity > 0)
        logs << "[beta-coupling] " << mode << " accepted=" << result.accepted
             << " duct=" << solveDuct << " ductHeatingLimited=" << result.ductHeatingLimited
             << " ductCoolingLimited=" << result.ductCoolingLimited
             << " rejection=" << (result.rejection ? result.rejection : "none")
             << " iterations=" << result.iterations << " evaluations=" << result.evaluations
             << " accelerated=" << result.accelerated
             << " p=" << result.pressures << " t=" << result.temperatures
             << " walls=" << result.walls << " reused=" << result.reusedWallFactor
             << " assembly=" << result.reusedAssembly
             << " setpoints=" << result.setpoints << " recoveryRows=" << result.recoveryRows
             << " fullHeat=" << result.fullHeatResidual << " direct=" << (direct && result.accepted) << '\n';
    return direct && result.accepted;
}
} // namespace beta_coupling
