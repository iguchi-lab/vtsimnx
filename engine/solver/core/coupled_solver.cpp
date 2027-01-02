#include "simulation_runner_helpers.h"
#include "simulation_error.h"
#include "core/people.h"
#include "core/coupled_equipment.h"
#include "core/ventilation/air_density.h"
#include "aircon/heating_constraint.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_airflow.h"
#include "core/coupled_duct.h"
#include "aircon/aircon_network_utils.h"
#include "core/coupled_solver.h"
#include "core/coupled_newton.h"
#include "core/coupled_balance.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/material_phase.h"
#include "core/humidity/reduced_coil_water.h"
#include "aircon/aircon_saturation.h"
#include "core/coupled_water_response.h"
#include "core/newton_rac_trial.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_solver.h"
#include "core/ventilation/pressure_components.h"
#include "core/ventilation/passive_dead_end_reduction.h"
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
#include "core/coupled_walls.h"
#include "core/thermal/thermal_moist_air.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/moist_transport_jacobian.h"

namespace coupled_solver {

VolumeDuty volumeSensibleDuty(const Flow& f, const EdgeProperties& fan,
                              double inlet, double outlet, double inletX, double outletX) {
    // The PT control law depends on actual volume. Differentiate its
    // hydrostatic head directly, avoiding subtraction of density terms.
    const double rho = archenv::DENSITY_DRY_AIR * f.ratio;
    const double cp = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR;
    const double k = cp * (outlet - inlet);
    const auto buoyancy = [&](double t, double h, double x) {
        return f.dp/rho * archenv::GRAVITY * h * ventilation::pressureDensity(t,x)/(t+273.15);
    };
    return {k*f.volume, k*f.dp/rho, k*(f.speed/rho),
            -cp*f.volume + k*buoyancy(inlet,fan.h_from,inletX),
             cp*f.volume - k*buoyancy(outlet,fan.h_to,outletX)};
}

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
    double speedSlope=0.;
    const auto [q, slope] = [&] {
        if (law!=FlowLaw::Fan || !(fanSpeed>0.))
            return FlowCalculation::evaluateFlow<true>(z, e, law, rk);
        const auto points=ventilation::flow_curve::FanPoints::atSpeed(e,fanSpeed);
        speedSlope=ventilation::flow_curve::FanCurve::speedSlope(z,points,fanSpeed);
        return FlowCalculation::evaluateFan<true>(z,points);
    }();
    const double ratio = tuning.massBalance ? ventilation::massFlowRatio(law,q,rds,rdt) : 1.;
    const double rho = archenv::DENSITY_DRY_AIR * ratio;
    const double m = rho * q, dp = rho * slope;
    Flow f{q, m, dp, 0., 0.};
    f.ratio = ratio;
    f.speed=rho*speedSlope;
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

namespace {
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

// Shared pressure/thermal Newton system. The humidity block is optional
// for sensible heat and moist enthalpy uses the same assembly.
struct CoupledSystem {
    const VentilationNetwork& vent;
    const Graph& vg;
    const Graph& tg;
    const bool pressureEnabled, temperatureEnabled;
    const double stepScale;
    static Assembly& workspace(ThermalNetwork& net, bool wet) {
        auto& ctx = net.directTContext();
        auto& saved = wet ? ctx.moistAssembly : ctx.dryAssembly;
        if (!saved) saved = std::make_shared<Assembly>();
        return *saved;
    }
    std::unique_ptr<ReducedHumidity> water;
    thermal_moist_air::MoistAssembleContext moist;
    Assembly& plan;
    std::vector<int>& pi;
    std::vector<int>& ti;  // ventilation vertex -> independent pressure and temperature slots
    std::vector<Vertex>& vertexAtRow;
    std::vector<Recovery> recovery;
    RecoveryRows recoveryRows() const { return {recovery,pressureRows(),moistHeat(),moist.enabled}; }

    std::vector<HeatRow> heatRows;
    std::vector<int> outlets;
    struct CoolingRow {
        int outlet;
        Vertex inlet;
        std::vector<aircon::network_utils::SupplyOutlet> outlets;
    };
    std::vector<CoolingRow> reducedCooling;
    struct CapacityRow {
        int outlet, room;
        Vertex inlet;
        double rating, target, sign;
        std::optional<std::size_t> cooling;
        bool reheat, moistDuty;
        MassTerms intake;
    };
    std::vector<CapacityRow> capacityRows;

    // A single signed MCP row replaces the setpoint equation of each
    // eligible coil. The room balance and water equations do not change.
    void bindCapacityRow(ThermalNetwork& net, int i,
                         std::optional<std::size_t> cooling, bool humidity) {
        const auto v=vertexAtRow[i];
        const auto& ac=tg[v];
        const bool heating=ac.current_mode==AirconRequestedMode::Heating;
        const auto mode=heating ? OperationMode::Heating : OperationMode::Cooling;
        const auto rating=aircon::capacity::resolveMaxHeatCapacity(ac,mode);
        const bool reheat=cooling && aircon::humidity_control::simultaneous(ac) &&
            aircon::airflow::isDuctCentralModel(ac);
        // A prescribed fan may still have an active capacity row. Let the
        // outer airflow controller select it; never approximate its duty
        // by an effective temperature guessed from a loose bracket.
        const bool ductCommand=aircon::airflow::ductTemperatureControl(ac);
        const bool fixedTemperatureCommand =
            (!ac.calc_p && (ac.control_mode==AirconControlMode::TemperaturePriority || ductCommand)) ||
            (ductCommand && ac.aircon_control_state==AirconControlState::CapacityLimited);
        if ((!fixedTemperatureCommand && !reheat) ||
            !rating || !(aircon::capacity::coupledCapacityTargetW(*rating)>0.) || !std::isfinite(ac.current_requested_pre_temp) ||
            (ac.aircon_control_state!=AirconControlState::CapacityLimited &&
             ac.current_pre_temp!=ac.current_requested_pre_temp)) return;
        // The water model has already proved this topology. A dry trial
        // must establish the same source-free fixed circulation before
        // the coil heat equation can be replaced by a capacity constraint.
        if (!water && !EquipmentTopology{vg,tg}.moistAirconTopology(v,
            net.incidentEdges(v))) return;
        const int room=full.colIndices[i].front();
        const auto inlet=airconInlet(i);
        if (!inlet) return;
        capacityRows.push_back({i,room,*inlet,aircon::capacity::coupledCapacityTargetW(*rating),
            ac.current_requested_pre_temp,heating ? 1. : -1.,cooling,reheat,humidity,coilIntake(vg,ac.in_node,ac.key)});
    }

    void bindCapacityConstraints(ThermalNetwork& net, bool humidity) {
        // The coupled path always enforces equipment bounds. A legacy
        // comparison switch cannot bypass its physical equations.
        for (std::size_t k=0;k<reducedCooling.size();++k) {
            const auto& row=reducedCooling[k];
            bindCapacityRow(net,row.outlet,k,humidity);
        }
        for (int i : outlets) {
            const auto mode=tg[vertexAtRow[i]].current_mode;
            if (mode==AirconRequestedMode::Heating ||
                (mode==AirconRequestedMode::Cooling && !humidity && !water))
                bindCapacityRow(net,i,std::nullopt,humidity);
        }
    }
    std::vector<std::pair<int,double>> unconstrainedRows;
    std::vector<double> x;
    int np = 0, nt = 0;
    std::optional<Duct> duct;
    std::vector<std::pair<int,double>> pressureGauges;

    PressureRows pressureRows() const { return {vg,plan,np,nt,duct ? &duct->fan : nullptr,water.get(),pressureGauges}; }

    void bindPressureGauges() {
        if (!np) return;
        for (const auto& [root,component] : ventilation::pressureComponents(vg,pi)) {
            if (component.hasFixedPressure || component.anchorParam<0) continue;
            pressureGauges.emplace_back(component.anchorParam,vg[component.anchorVertex].current_p);
        }
    }

    int unknownCount() const { return pressureRows().unknownCount(); }

    void restoreNetwork(Vec& y) const {
        for (auto v : vg.vertices())
            if (pi[v] >= 0) y[pi[v]] = vg[v].current_p;
        for (int i=0; i<nt; ++i)
            y[np+i] = tg[vertexAtRow[i]].current_t;
    }

    bool bindDuct(ThermalNetwork& net, bool refresh, bool humidity) {
        if (outlets.size() != 1 || std::any_of(unconstrainedRows.begin(),unconstrainedRows.end(),
            [&](const auto& row) { return tg[vertexAtRow[row.first]].type=="aircon"; })) return false;
        const int coil = outlets.front();
        duct = selectDuct(vg,net,plan,coil,refresh,humidity);
        if (!duct) return false;
        // Only fixed-command trials need provisional zero-flow rows.
        unconstrainedRows.clear();
        // The control row has no wall columns, so reduction leaves it unchanged.
        if (refresh) walls.load[coil] = full.b[coil] = tg[vertexAtRow[coil]].current_requested_pre_temp;
        return true;
    }

    WallReduction walls;
    ThermalSolverLinearDirect::detail::LinearSystem& full;

    CoupledSystem(const VentilationNetwork& ventilation, ThermalNetwork& thermal,
                  bool eliminateWater, bool solvePressure = true, bool solveTemperature = true,
                  double temperatureStep = 1.)
        : vent(ventilation), vg(ventilation.getGraph()), tg(thermal.getGraph()),
          pressureEnabled(solvePressure), temperatureEnabled(solveTemperature),
          stepScale(solveTemperature ? temperatureStep : 1.),
          plan(workspace(thermal,eliminateWater)),
          pi(plan.pi), ti(plan.ti), vertexAtRow(plan.vertexAtRow), full(plan.full) {}

    bool prepareMoist(ThermalNetwork& net, const SimulationConstants& constants,
                      FanCommand command = FanCommand::Prescribed) {
        if (!(constants.timestep > 0) || !eligibleMoistState(net, command)) return false;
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
        for (const auto& [air, edge] : ctx.topology.airCapacityEdges) {
            if (!tg[edge].current_enabled) continue;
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
        // The reduced enthalpy equations replace the previously applied
        // material phase source by the current donor enthalpy. The sensible
        // energy equation instead retains its material-only latent source,
        // which the common outer residual updates and verifies.
        water=std::make_unique<ReducedHumidity>(net,constants,existing);
        if (constants.latentCouplingActive() && constants.moistEnthalpyEnabled) {
            if (!applied || applied->size()!=count) return false;
            water->appliedPhaseHeat=applied;
        }
        water->base.resize(count);
        water->storage.assign(count,0.);
        auto& ctx=water->network.humiditySolverContext();
        ctx.xN=*history;
        ctx.coupledTrialX.clear();
        if (moist.enabled)
            ThermalSolverLinearDirect::detail::addVapourStorageRates(tg, net.directTContext().topology, water->storage);
        for (auto v : tg.vertices()) {
            water->base[v]=tg[v].current_x;
            if (!std::isfinite((*history)[v]) || (*history)[v]<0.) return false;
            if (water->storage[v] != 0. && tg[v].type == "layer") return false;
        }
        return true;
    }

    // A_X X=b_X with P,T held at this candidate. The SparseLU factors from
    // that solve are also used for the response to every P/T column.
    bool prepareCoolingWaterRow(const CoolingRow& row) const {
        auto& terms=water->terms;
        const auto coil=vertexAtRow[row.outlet], inlet=row.inlet;
        if (terms.inflow[coil].size()!=1 || terms.inflow[coil].front().first!=inlet ||
            !terms.moistureLinks[coil].empty() || terms.genByVertex.count(coil)) return false;
        const double mass=terms.inflow[coil].front().second;
        if (!(mass>1e-8)) return false;
        if (tg[coil].calc_p) {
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

    bool prepareWaterRows(const RecoveryRows& exchanger, const Vec& y, Evaluation& out, double maxNorm) const {
        std::vector<HumidityBranchFlow> flow;
        flow.reserve(vg.edgeCount());
        if (!exchanger.flow.evaluateFlows(y,out,&flow)) return false;
        // With X-independent density, the mass residual is final here.
        // Its scaled norm bounds the joint norm from below. A line search
        // needs strict improvement, even if every heat residual were zero.
        if (!water->densityDependent && np &&
            out.residual.head(np).lpNorm<Eigen::Infinity>()/massTol >= maxNorm) return false;
        water->network.buildTerms(water->view,vent,water->terms,&flow);
        // buildTerms used the accepted room temperature. Replace only the
        // occupant increment with its current Newton trial value.
        for (const auto& source : people::sources()) {
            if (!source.n) continue;
            const int i = plan.row[source.room];
            if (i < 0) continue; // buildTerms already uses the prescribed temperature.
            if (i >= nt) return false;
            water->terms.genByVertex[source.room] +=
                people::water(source, y[np + i]) - people::water(source, tg[source.room].current_t);
        }
        // The common water matrix also handles stagnant rows (X = X_n)
        // and massless nodes connected by moisture conductance.
        if (!exchanger.addRecoveryHumidityRows(out)) return false;
        water->prepareMixingRows(vg,tg,plan);
        for (const auto& row : reducedCooling)
            if (!prepareCoolingWaterRow(row)) return false;
        return !water->terms.updateVertices.empty() &&
               water->terms.updateVertices.size()<=kReducedUnknownLimit;
    }


    // Eliminate a purely advective outlet on its heat and water balances.
    // At saturation Xac = r Xsat(Tp) and h(Tac,Xac) = h(Tp,Xsat(Tp)).
    // At equal mass flows the two saturation surfaces are the same row.
    static bool bindPassiveLimit(core::humidity::CoolingWaterUnit& unit, double ratio) {
        using namespace aircon::latent;
        if (ratio>=1.) return true;
        double t=unit.to;
        for (int iter=0;iter<16;++iter) {
            const double x=saturationHumidityUpperBound(t);
            const double dx=saturationHumidityUpperBoundSlope(t);
            const auto heat=thermal_moist_air::linearizeTransport(
                unit.to,ratio*x,t,x,1.,unit.enthalpy);
            const double slope=heat.dTargetT+(heat.dTargetX+ratio*heat.dSourceX)*dx;
            // Difference form avoids subtracting two nearly equal enthalpies.
            const double step=((t-unit.to)*heat.dTargetT+heat.dSourceX*(ratio-1.)*x)/slope;
            if (std::abs(step)<=8.*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(t))) {
                if (ratio*x<unit.supplyLimit) {
                    unit.supplyLimit=ratio*x;
                    unit.limitSlope=-ratio*dx*heat.dSourceT/slope;
                }
                return true;
            }
            t-=step;
        }
        return false;
    }

    bool appendCoolingUnit(const CoolingRow& row, const Vec& y,
                           std::vector<core::humidity::CoolingWaterUnit>& units) const {
        const auto& [i,inlet,plenums]=row;
        core::humidity::CoolingWaterUnit unit{
            vertexAtRow[i],inlet,temperatureAt(inlet,y,np),y[np+i],
            water->terms.inflow[vertexAtRow[i]].front().second,temperatureColumn(inlet,np),np+i,
            tg[vertexAtRow[i]].calc_p,moist.enabled};
        double ratio=1.;
        for (const auto& outlet : plenums) {
            if (!outlet.supplyXUpperBound) continue;
            if (tg[outlet.vertex].calc_t) ratio=std::min(ratio,outlet.massRatio);
            else unit.supplyLimit=std::min(unit.supplyLimit,*outlet.supplyXUpperBound);
        }
        if (!bindPassiveLimit(unit,ratio)) return false;
        units.push_back(unit);
        return true;
    }

    bool solveCoolingRows(const Vec& y, Evaluation& out, CoolingResponse& cooling) const {
        if (reducedCooling.empty()) return true;
        auto& ctx=water->network.humiditySolverContext();
        std::vector<core::humidity::CoolingWaterUnit> units;
        units.reserve(reducedCooling.size());
        for (const auto& row : reducedCooling)
            if (!appendCoolingUnit(row,y,units)) return false;
        cooling=core::humidity::reduceCoolingFleet(tg,ctx,std::move(units),water->tolerance,out.humidity,&out.assemblyFailure);
        return cooling.has_value();
    }

    enum class DensityStep { Reject, Iterate, Converged };

    DensityStep resolveDensity(const RecoveryRows& exchanger, const Vec& y, Evaluation& out, Mat& sensitivity, const Vec& x,
                               const CoolingResponse& cooling, double tol) const {
        const auto& ctx=water->network.humiditySolverContext();
        const int n=static_cast<int>(x.size());
        Vec residual(n);
        for (Vertex v : ctx.updateVertices) {
            const int r=ctx.rowAt(v);
            residual[r]=out.humidity[v]-x[r];
        }
        const bool settled=residual.lpNorm<Eigen::Infinity>()<=std::min(1e-13,tol);
        if (!waterResponse(exchanger,y,out,cooling,sensitivity,!settled)) return DensityStep::Reject;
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
        CoolingResponse cooling;
        if (!solveWaterBalance(y,out,sensitivity,result,maxNorm,cooling)) return false;
        // The density iteration needs the full fleet until the final derivative check.
        if (cooling) out.reducedCoolingLoads=std::move(cooling->loads);
        return true;
    }

    bool solveWaterBalance(const Vec& y, Evaluation& out, Mat& sensitivity, Result& result,
                           double maxNorm, CoolingResponse& cooling) const {
        auto& ctx=water->network.humiditySolverContext();
        const bool density=water->densityDependent;
        const double tol=core::humidity::linearTolerance(water->tolerance);
        out.humidity=water->base;
        Vec sampled;
        const auto exchanger = recoveryRows();
        out.wetRecovery.assign(recovery.size(),false);
        std::unordered_map<Vertex,double> fixed;
        // At fixed P/T solve the same water and condensate equations for
        // each density iterate. Never commit a lagged flow or phase.
        for (int iter=0;iter<(density ? 32 : 8);++iter) {
            if ((density || iter==0) && !prepareWaterRows(exchanger,y,out,maxNorm)) return out.checkAssembly(false, "water_rows");
            if (density && !exchanger.recoveryPhaseSet(y,out,out.wetRecovery)) return out.checkAssembly(false, "recovery_phase");
            if (!exchanger.recoveryFixedHumidity(y,out,fixed)) return out.checkAssembly(false, "recovery_boundary");
            const auto stats=core::humidity::solveHumidityImplicitStep(
                tg,water->terms,water->dt,water->tolerance,ctx,fixed.empty() ? nullptr : &fixed);
            if (!stats.converged || !ctx.solver) return out.checkAssembly(false, "humidity_linear_solve");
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
            if (!exchanger.recoveryPhaseSet(y,out,desired)) return out.checkAssembly(false, "recovery_phase");
            if (desired!=out.wetRecovery) {
                out.wetRecovery=std::move(desired);
                continue;
            }
            if (!density)
                return out.checkAssembly(waterResponse(exchanger,y,out,cooling,sensitivity,false),
                                         "water_sensitivity");
            const auto step=resolveDensity(exchanger,y,out,sensitivity,sampled,cooling,tol);
            if (step!=DensityStep::Iterate)
                return out.checkAssembly(step==DensityStep::Converged, "water_density");
        }
        return out.checkAssembly(false, "water_iteration_limit");
    }

    // Compute F_PT and (for variable density) F_X of X = F(P,T,X).
    MoistHeatRows moistHeat() const { return {tg,plan,np,water.get()}; }

    // Retain wall rows on a wet cache hit and overwrite only their source slots.
    // Every receiver has one source slot, preceding the edge terms.
    // PT keeps all rows, PTX rebuilds the room rows, and a miss rebuilds all.
    bool updateSourceColumns(int rebuiltRows) {
        if (!temperatureEnabled) return true;
        // Full positive-sign balance before Schur elimination, including surfaces.
        for (const auto& source : people::sources()) {
            const int column = plan.row[source.room];
            if (column < 0) return false;
            for (auto [v, weight] : source.weights) {
                const int row = plan.row[v];
                if (row < 0) return false;
                if (row < rebuiltRows) {
                    full.A[row].push_back(weight * source.slope);
                    full.colIndices[row].push_back(column);
                } else {
                    if (full.colIndices[row].at(0) != column) return false;
                    full.A[row][0] = weight * source.slope;
                }
            }
        }
        return true;
    }

    bool resetThermalRows(ThermalNetwork& net, int rows) {
        for (int i=0; i<rows; ++i) {
            full.A[i].clear();
            full.colIndices[i].clear();
        }
        for (std::size_t i=0; i<vertexAtRow.size(); ++i)
            plan.resetHeatSource(tg,i,water ? water->appliedPhaseHeat : nullptr);
        if (!updateSourceColumns(rows)) return false;
        if (!moist.enabled) return true;
        auto add = [&](Vertex v, double slope, double rhs) {
            const int i = plan.row[v];
            if (i < 0) return true;
            if (i >= rows) return false;
            full.A[i].push_back(slope);
            full.colIndices[i].push_back(i);
            full.b[i] += rhs;
            return true;
        };
        const auto& topo = net.directTContext().topology;
        for (Vertex v : topo.vapourOnlyVertices) {
            const auto& term = topo.vapourOnly.at(v);
            if (!add(v,term.slope,term.previousW)) return false;
        }
        // Before syncFlowRatesFromVentilationNetwork the schedule on the
        // thermal copy can be stale. Injection stays at the declared target.
        for (auto edge : vg.edges()) {
            const double rate = thermal_edge_physics::vapourInjectionRate(vg[edge]);
            if (rate == 0.) continue;
            if (!add(plan.thermalIndex[vg.target(edge)],
                -rate * archenv::SPECIFIC_HEAT_WATER_VAPOR,
                rate * archenv::LATENT_HEAT_VAPORIZATION)) return false;
        }
        return true;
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
            if (pressureEnabled && vg[v].calc_p) pi[v] = np++;
        }
        for (auto e : vg.edges()) {
            touchesVent[plan.thermalIndex[vg.source(e)]] = true;
            touchesVent[plan.thermalIndex[vg.target(e)]] = true;
            plan.ventilationLinks.emplace_back(vg.source(e),vg.target(e));
        }
        plan.indexTemperatureRows(tg, vg, touchesVent);
        return true;
    }

    void recordDimensions(Result& result) {
        np = plan.np;
        nt = plan.nt;
        result.pressures = np;
        result.temperatures = nt;
        result.walls = static_cast<int>(plan.wallCount());
    }

    bool initializeAssemblyRows(ThermalNetwork& net, Result& result) {
        recordDimensions(result);
        if ((!nt && !np) || nt > 256 || np > 256 ||
            (nt && plan.wallCount() > 8000000u / nt)) return false;
        const int total = nt + result.walls;
        full.A.resize(total);
        full.colIndices.resize(total);
        full.b.resize(total);
        return resetThermalRows(net,total);
    }

    bool assembleHeatEdges() {
        using Type = EdgeProperties::TypeCode;
        plan.links.reserve(tg.edgeCount());
        // Each parallel edge contributes separately; prepare() sums duplicate entries.
        for (auto e : tg.edges()) {
            const auto& ep = tg[e];
            const auto a = tg.source(e), b = tg.target(e);
            // Wet trials never consume the dry RHS/postprocess cache.
            if (!water) full.constantRows.recordBalanceEdge(tg, e, false);
            const auto type = ep.getTypeCode();
            plan.links.push_back({a, b, ep.conductance, type, ep.current_enabled,
                                  water && thermal_edge_physics::isAirCapacityEdge(tg,e)});
            if (type == Type::Advection || !ep.current_enabled) continue;
            if (type != Type::Conductance && type != Type::HeatGeneration) return false;
            plan.addHeatEdge(tg, e, plan.links.back(), static_cast<int>(vertexAtRow.size()), water ? &moist : nullptr);
        }

        return true;
    }

    void rememberDryControlRows(const std::vector<bool>& extra) {
        for (int i=0; i<nt; ++i) {
            const auto v = vertexAtRow[i];
            if (plan.nodes[v].type == VertexProperties::TypeCode::Aircon || extra[v])
                plan.controlRows.push_back({i,full.A[i],full.colIndices[i]});
        }
    }

    bool rebuild(ThermalNetwork& net, Result& result, const std::vector<bool>& extra, bool indexed) {
        if (!water || !indexed) {
            plan = Assembly{};
            plan.pressureEnabled = pressureEnabled;
            plan.temperatureEnabled = temperatureEnabled;
            if (!indexAssembly(net,extra)) return false;
            plan.np = np;
        }
        plan.valid = false;
        plan.links.clear();
        plan.wallFactor.reset();
        // Clear every numerical row, retaining vector capacity on wet hits.
        if (!initializeAssemblyRows(net,result) || !assembleHeatEdges()) return false;
        if (!water) rememberDryControlRows(extra);
        plan.valid = true;
        return true;
    }

    std::optional<Vertex> airconInlet(int i) const {
        const auto& keys=vent.getKeyToVertex();
        const auto key=keys.find(tg[vertexAtRow[i]].in_node);
        if (key==keys.end()) return {};
        const Vertex v=plan.thermalIndex[key->second];
        // A prescribed temperature has no Newton column; an eliminated
        // wall is not an equipment air node.
        if (plan.row[v]>=nt) return {};
        return v;
    }

    int temperatureColumn(Vertex v, int offset=0) const {
        const int j=plan.row[v];
        return j<0 ? -1 : offset+j;
    }

    template<class Values>
    double temperatureAt(Vertex v, const Values& values, int offset=0) const {
        const int j=temperatureColumn(v,offset);
        return j<0 ? tg[v].current_t : values[j];
    }

    bool eligibleTransport(const EdgeProperties& e) const {
        using Law = FlowCalculation::FlowLaw;
        const auto law = FlowCalculation::resolveFlowLaw(e);
        return law != Law::Unknown && (pressureEnabled || law == Law::FixedVolume || law == Law::Disabled);
    }

    bool prepareEquipment(ThermalNetwork& net, bool coupled, std::vector<bool>& extra) {
        for (auto e : vg.edges())
            if (!eligibleTransport(vg[e])) return false;
        const EquipmentTopology equipment{vg,tg};
        const auto& groups=net.nodeGroups();
        if (!coupled) return groups.aircons.empty() && groups.recovery.empty();
        for (auto v : groups.aircons) {
            if (!temperatureEnabled || !tg[v].calc_t || (water &&
                !equipment.moistAirconTopology(v,net.incidentEdges(v)))) return false;
        }
        for (auto v : groups.recovery)
            if (!bindRecovery(vg,tg,net,v,water != nullptr,extra,recovery)) return false;
        for (const auto& r : recovery)
            if (extra[r.inlet] || extra[r.other] || extra[r.reverseInlet]) return false;
        return true;
    }

    bool prepareThermalRows(ThermalNetwork& net, const std::vector<bool>& extra, Result& result) {
        const bool indexed = plan.matchesTopology(vg,tg,extra,pressureEnabled,temperatureEnabled);
        if (indexed && plan.links.size() == tg.edgeCount()) {
            recordDimensions(result);
            result.reusedAssembly = !water ? plan.refresh(tg) && updateSourceColumns(0) :
                plan.wallFactor && plan.wallFactor->revision == net.getTopologyRevision() &&
                resetThermalRows(net,nt) && plan.refreshEdges(tg,&moist);
        }
        if (!result.reusedAssembly && !rebuild(net,result,extra,indexed)) return false;
        return !water || np+nt <= kReducedUnknownLimit;
    }

    bool applyControlRows(ThermalNetwork& net, const std::vector<bool>& extra, bool coupled, Result& result) {
        const auto& keys = net.getKeyToVertex();
        const auto& row = plan.row;

        // Keep room balances in place. Replace the coil's own balance with
        // T_room = T_set (a row permutation of the sequential thermal solve).
        heatRows.assign(nt,HeatRow::Balance);
        std::vector<bool> controlled(nt,false);
        const auto constrain = [&](int i, int column, double value) {
            heatRows[i] = HeatRow::Control;
            full.A[i] = {1.};
            full.colIndices[i] = {column};
            full.b[i] = value;
        };
        for (int i=0; i<nt; ++i) {
            const auto& ac = tg[vertexAtRow[i]];
            if (ac.type != "aircon" || !ac.on) {
                if (coupled && full.A[i].empty() && ac.type!="hrv") {
                    auto reference = net.directTContext().unconstrainedTemperature(tg, vertexAtRow[i], full.b[i], 0.);
                    if (reference) {
                        if (ac.type=="aircon") heatRows[i]=HeatRow::Idle;
                        unconstrainedRows.emplace_back(i, *reference);
                    }
                }
                continue;
            }
            if (ac.heat_source != 0.) return false;
            auto room = keys.find(ac.set_node);
            if (room == keys.end() || tg[room->second].type != "normal") return false;
            const int j = row[room->second];
            if (j<0 || j>=nt || controlled[j] || extra[room->second]) return false;
            controlled[j] = true;
            outlets.push_back(i);
            // Ideal loads remove moisture in the room, without a physical coil.
            if (water && ac.current_mode==AirconRequestedMode::Cooling &&
                !aircon::humidity_control::idealRoomLoad(ac)) {
                const auto inlet=airconInlet(i);
                if (!inlet) return false;
                // Retain flow ratios, but evaluate saturation at each trial temperature.
                reducedCooling.push_back({i,*inlet,aircon::network_utils::supplyOutlets(net,ac)});
            }
            constrain(i,j,ac.current_pre_temp);
        }
        // Supply and exhaust are auxiliary unknowns. Their equations include
        // the return temperature and therefore its Jacobian column.
        for (const auto& r : recovery) {
            const int i = row[r.target];
            if (i<0 || i>=nt || heatRows[i]==HeatRow::Control || row[r.inlet]>=nt ||
                row[r.other]>=nt || row[r.reverseInlet]>=nt) return false;
            constrain(i,i,0.);
            // The inlet terms and mass-flow-dependent effectiveness are
            // added at each candidate evaluation (including their Jacobian).
        }
        result.setpoints = static_cast<int>(outlets.size());
        result.recoveryRows = static_cast<int>(recovery.size());
        return true;
    }

    bool build(ThermalNetwork& net, Result& result, bool coupled, NewtonProfile* profile) {
        std::vector<bool> extra(tg.vertexCount(),false);
        if (!prepareEquipment(net,coupled,extra) || !prepareThermalRows(net,extra,result) ||
            !applyControlRows(net,extra,coupled,result)) return false;
        bindPressureGauges();
        if (profile) profile->enter(NewtonProfile::Schur);
        return walls.eliminateWalls(net,plan,result);
    }

    // Keep the summation order of each physical row. Heat transport adds
    // humidity before flow, equipment adds it after the fixed-mass terms.
    void addTransportHumidity(Evaluation& out, int row, std::size_t k, const Duty& heat,
                              double factor, const Mat* dx) const {
        const auto [a,b]=plan.ventilationLinks[k];
        moistHeat().addReducedHumidityColumn(out,dx,row,plan.thermalIndex[a],factor*heat.dSourceX);
        moistHeat().addReducedHumidityColumn(out,dx,row,plan.thermalIndex[b],factor*heat.dTargetX);
    }

    // Projected total duty and running sensible demand share the same
    // control row. PT uses actual volume, PTX uses dry-air mass flow.
    void assembleDuty(const BranchState& state, const Vec& y, Evaluation& out,
                      const Duty& total, const Mat* dx) const {
        const auto& [a,b,ta,tb]=state;
        const int q=np+nt;
        const double factor=-duct->sign;
        const auto& f=out.flows[duct->branch];
        out.jac(q,q)=1.;
        if (!duct->limited && !water) {
            const auto heat=volumeSensibleDuty(f,vg[duct->fan],ta,tb,vg[a].current_x,vg[b].current_x);
            out.residual[q]=y[q]+factor*heat.watts;
            if (pi[a]>=0) out.jac(q,pi[a])=factor*heat.dPressure;
            if (pi[b]>=0) out.jac(q,pi[b])=-factor*heat.dPressure;
            out.jac(q,q+1)=factor*heat.dSpeed;
            out.jac(q,np+ti[a])=factor*heat.dInletT;
            out.jac(q,np+ti[b])=factor*heat.dOutletT;
            return;
        }
        const auto heat=duct->limited ? total : thermal_moist_air::linearizeSensible(
            ta,out.humidityAt(tg,plan.thermalIndex[a]),tb,out.humidityAt(tg,plan.thermalIndex[b]),f.mass);
        out.residual[q]=y[q]+factor*heat.residualW;
        pressureRows().addFlowColumns(out.jac,q,duct->branch,factor*heat.dMass,out,dx);
        out.jac(q,np+ti[a])+=factor*heat.dSourceT;
        out.jac(q,np+ti[b])+=factor*heat.dTargetT;
        addTransportHumidity(out,q,duct->branch,heat,factor,dx);
    }

    auto capacityDuty(const CapacityRow& cap, const Vec& y, const Evaluation& ev) const {
        const double xi=ev.humidityAt(tg,cap.inlet);
        const double xo=water ? ev.humidityAt(tg,vertexAtRow[cap.outlet]) : xi;
        return thermal_moist_air::linearizeTransport(temperatureAt(cap.inlet,y,np),xi,
            y[np+cap.outlet],xo,mass(cap.intake,ev),cap.moistDuty);
    }

    // Min formulation: unmet room temperature >= 0, all available
    // capacity margins >= 0, and at least one vanishes. Scale K to W
    // for the common residual test; reserve a feasible-side floor.
    void addCapacityRow(const CapacityRow& cap, const Vec& y, Evaluation& ev, const Mat* dx) const {
        const int i=cap.outlet, j=temperatureColumn(cap.inlet,np), r=np+i;
        const auto& ac=tg[vertexAtRow[i]];
        const auto* loads=cap.cooling ? &ev.reducedCoolingLoads[*cap.cooling] : nullptr;
        const double ti=temperatureAt(cap.inlet,y,np), to=y[np+i];
        const auto h=capacityDuty(cap,y,ev);
        constexpr double scale=100.;
        constexpr double reserve=2.*heatTol/scale;
        const double outletBound=cap.reheat ? ac.min_coil_temperature : (cap.sign>0. ? 60. : 5.);
        const double outletMargin=cap.reheat && ti<=outletBound ? INFINITY :
            scale*(cap.sign*(outletBound-to)-reserve);
        const double surfaceMargin=loads && aircon::latent::usesPhysicalCoil(ac) ?
            scale*(loads->coilTemp-ac.min_coil_temperature-reserve) : INFINITY;
        const std::array<double,4> margins{scale*cap.sign*(cap.target-y[np+cap.room]),
            cap.rating-cap.sign*h.residualW,outletMargin,surfaceMargin};
        const int active=static_cast<int>(std::min_element(margins.begin(),margins.end())-margins.begin());
        ev.residual[r]=margins[active];
        ev.frozen.row(i).setZero();
        ev.jac.row(r).setZero();
        const auto heat=moistHeat();
        if (active==0) ev.jac(r,np+cap.room)=-scale*cap.sign;
        else if (active==1) {
            const double s=-cap.sign;
            if (j>=0) ev.jac(r,j)=s*h.dSourceT;
            ev.jac(r,np+i)=s*h.dTargetT;
            heat.addReducedHumidityColumn(ev,dx,r,cap.inlet,s*h.dSourceX);
            heat.addReducedHumidityColumn(ev,dx,r,vertexAtRow[i],s*h.dTargetX);
            pressureRows().addMassColumns(ev.jac,r,cap.intake,s*h.dMass,ev,dx);
        } else if (active==2) ev.jac(r,np+i)=-scale*cap.sign;
        else {
            const auto& d=loads->surfacePartials;
            if (j>=0) ev.jac(r,j)=scale*d.dInT;
            ev.jac(r,np+i)=scale*d.dOutT;
            heat.addReducedHumidityColumn(ev,dx,r,cap.inlet,scale*d.dInX);
            pressureRows().addMassColumns(ev.jac,r,cap.intake,scale*d.dMass,ev,dx);
        }
    }

    void addCapacityRows(const Vec& y, Evaluation& out, const Mat* dx) const {
        for (const auto& cap : capacityRows) addCapacityRow(cap,y,out,dx);
    }

    // Pressure, heat, moisture and equipment rows share dm/d(P,T,X,speed).
    // Only the fixed-mass temperature terms belong in the frozen heat matrix.
    auto branchHeat(const Evaluation& ev, Vertex a, Vertex b, double ta, double tb, double mass) const {
        const double xa=moist.enabled ? transportHumidity(moistHeat(),ev,plan.thermalIndex[a],mass) : 0.;
        const double xb=moist.enabled ? ev.humidityAt(tg,plan.thermalIndex[b]) : 0.;
        return thermal_moist_air::linearizeTransport(ta,xa,tb,xb,mass,moist.enabled);
    }

    void addTransport(const PressureRows& rows, std::size_t k, const Vec& y, Evaluation& out,
                      const Mat* sensitivity=nullptr) const {
        const auto [a,b]=plan.ventilationLinks[k];
        const auto& f=out.flows[k];
        rows.airBalanceRows(a,b,[&](int row,double sign) { rows.addFlowColumns(out.jac,row,k,sign,out,sensitivity); });

        const int to=heatReceiver(a,b,f,ti,heatRows);
        if (to<0) return;
        const auto heat=branchHeat(out,a,b,rows.ventilationTemperature(y,a),
                                   rows.ventilationTemperature(y,b),f.mass);
        const int row=np+to;
        out.residual[row]+=heat.residualW;
        addTransportHumidity(out,row,k,heat,1.,sensitivity);
        rows.addFlowColumns(out.jac,row,k,heat.dMass,out,sensitivity);
        if (ti[a]>=0) out.frozen(to,ti[a])+=heat.dSourceT;
        if (ti[b]>=0) out.frozen(to,ti[b])+=heat.dTargetT;
    }

    void applyEquipmentRows(const Vec& y, Evaluation& out) const {
        // A row with no thermal equation can hold its start-of-step value.
        // Recheck after every flow change and reject provisional final rows.
        for (const auto& [i,reference] : unconstrainedRows) {
            if (out.frozen.row(i).isZero(0.) && out.residual[np+i]==0.) {
                // With outflow but no inflow an unbalanced pressure trial
                // has no temperature equation. Hold its previous value
                // only to let Newton restore mass balance; never accept
                // a provisional row that still has physical outflow.
                out.provisionalTemperature |= !out.frozen.col(i).isZero(0.);
                out.jac.row(np+i).setZero();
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

    // Capacity uses total heat. Below the limit, sensible demand sets fan
    // speed using actual volume (PT) or dry-air mass (PTX).
    bool addCoilConstraint(const BranchState& state, const Vec& y, Evaluation& out,
                           const Mat* sensitivity) const {
        const auto& f=out.flows[duct->branch];
        const auto heat=duct->coilDuty(state,out,f.mass,plan,tg,water != nullptr);
        if (!heat || !std::isfinite(heat->residualW)) return false;
        out.coilHeat=duct->sign*heat->residualW;
        assembleDuty(state,y,out,*heat,sensitivity);
        return true;
    }

    bool evaluateDuctFan(const Vec& y, Evaluation& out, const Mat* sensitivity) const {
        if (!duct) return true;
        duct->applyDuctSpeedRow(np+nt,y,out);
        const auto [a,b]=plan.ventilationLinks[duct->branch];
        const auto rows = pressureRows();
        return addCoilConstraint({a,b,rows.ventilationTemperature(y,a),rows.ventilationTemperature(y,b)},
                                 y,out,sensitivity);
    }

    bool assembleTransport(const Vec& y, Evaluation& out, Result& result, double maxNorm) const {
        Mat sensitivity;
        const auto rows = pressureRows();
        if (water) {
            if (!restoreReducedHumidity(y,out,sensitivity,result,maxNorm)) return false;
            const auto heat = moistHeat();
            heat.addReducedStorage(y,out,sensitivity);
            if (water->appliedPhaseHeat) heat.addPhaseRows(y,out,sensitivity);
        } else if (!rows.evaluateFlows(y,out,nullptr)) return false;
        const Mat* dx=water ? &sensitivity : nullptr;
        for (std::size_t k=0;k<plan.ventilationLinks.size();++k)
            addTransport(rows,k,y,out,dx);
        recoveryRows().addRecoveryRows(y,out,dx);
        addCapacityRows(y,out,dx);
        return evaluateDuctFan(y,out,dx);
    }

    Evaluation evaluate(const Vec& y, Result& result, double maxNorm=INFINITY) const {
        ++result.evaluations;
        const int size = unknownCount();
        Evaluation out(size, walls.conductance);
        out.flows.reserve(vg.edgeCount());
        out.residual.segment(np,nt) = walls.conductance * y.segment(np,nt) - walls.load;
        if (!assembleTransport(y,out,result,maxNorm)) {
            if (!out.assemblyFailure) out.assemblyFailure="transport_assembly";
            out.mass=out.heat=INFINITY;
            return out;
        }
        applyEquipmentRows(y, out);
        const auto maxAbs=[](const auto& block) {
            return block.size() ? block.template lpNorm<Eigen::Infinity>() : 0.;
        };
        out.mass = pressureRows().constrainGauges(y,out);
        out.heat = maxAbs(out.residual.tail(size-np));
        if (!out.residual.allFinite() || !out.jac.allFinite())
            out.mass = out.heat = INFINITY;
        return out;
    }

    bool addMoistBalance(const Evaluation& ev, std::vector<double>& residual) const {
        if (water->appliedPhaseHeat) core::humidity::forEachPhaseHeat(tg,water->terms,
            [&](Vertex v){ return x[plan.row[v]]; },
            [&](Vertex v){ return ev.humidity[v]; },
            [&](Vertex a, Vertex m, const auto& q) {
                residual[plan.row[a]]+=q.watts;
                residual[plan.row[m]]-=q.watts;
            });
        const auto& ctx=water->network.humiditySolverContext();
        for (int i=0;i<nt;++i) {
            const Vertex v=vertexAtRow[i];
            residual[i]+=water->storageCorrection(v,x[i],ev);
            // Saturation is a constraint of the enabled room phase model.
            // Its outer solve must see a fixed-drain trial crossing the dew point.
            if (ctx.roomCondensationActive && tg[v].calc_x && tg[v].type=="normal" && tg[v].v>0. &&
                !aircon::latent::unsaturatedBeforeAndAfterSerialization(x[i],ev.humidity[v]) &&
                (!tg[v].calc_t || ctx.rowIndex(v)<0)) return false;
        }
        return true;
    }

    bool addTransportBalance(const Evaluation& ev, std::vector<double>& residual) const {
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
            if (!std::isfinite(f.ratio)) return false;
            const int to=heatReceiver(a,b,f,ti,heatRows);
            if (to>=0) residual[to] += branchHeat(ev,a,b,ta,tb,f.mass).residualW;
        }
        return true;
    }

    bool checkFull(const Vec& y, const Evaluation& ev, Result& result) {
        if (!walls.expand(y,np,nt,x)) return false;
        std::vector<double> residual(x.size());
        for (std::size_t i=0; i<x.size(); ++i) {
            if (!std::isfinite(x[i]) || x[i] <= -80 || x[i] >= 120) return false;
            residual[i] = ThermalSolverLinearDirect::detail::thermalRowResidual(full, x, i);
        }
        if (water && !addMoistBalance(ev, residual)) return false;
        // DuctTrial selected the row before wall expansion. No controlled
        // room is eliminated. Check the physical capacity residual here.
        if (duct && duct->limited) residual[outlets.front()] = ev.coilHeat - duct->maximum;
        for (const auto& cap : capacityRows)
            residual[cap.outlet]=ev.residual[np+cap.outlet];
        if (!addTransportBalance(ev, residual)) return false;
        if (!recoveryRows().checkOutlets(x,ev,residual,result)) return false;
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
    return y.allFinite() && (!nt || (t.minCoeff() > simulation::detail::kCouplingTemperatureAbsMin &&
        t.maxCoeff() < simulation::detail::kCouplingTemperatureAbsMax));
}

// The pressure block and full system share trial bounds and projection.
// The residual used to accept a step depends on which system was assembled.
template<class Evaluate, class Accept>
bool tryDirection(const CoupledSystem& model, Vec& y, Evaluation& ev, const Vec& d,
                  Evaluate evaluate, Accept accept, double initialScale = 1.) {
    return newton::backtrack(y,d,[&](Vec& candidate, double scale) {
        if (model.duct && model.duct->useLimitStartup())
            candidate[model.np+model.nt+1] = std::min(candidate[model.np+model.nt+1],1.);
        if (!valid(candidate, model.nt, model.duct.has_value())) return false;
        auto trial = evaluate(candidate);
        if (!accept(trial,scale)) return false;
        // Near zero flow a square-root opening can flip almost the
        // entire mass defect. In that case try the ordinary half step.
        if (scale == 1. && model.np && ev.mass/massTol >= ev.heat/heatTol &&
            trial.mass > massTol && trial.mass > 0.5*ev.mass) {
            Eigen::Index row;
            ev.residual.head(model.np).cwiseAbs().maxCoeff(&row);
            if (ev.residual[row]*trial.residual[row] < -0.5*ev.mass*ev.mass) return false;
        }
        ev = std::move(trial);
        return true;
    },initialScale);
}

// Water elimination can fail before the full residual is available.
bool needsPressureSeed(const CoupledSystem& model, const Evaluation& ev) {
    if (!model.water || !ev.assemblyFailure || !model.np || ev.flows.size() != model.vg.edgeCount()) return false;
    const auto mass = ev.residual.head(model.np);
    return mass.allFinite() && mass.lpNorm<Eigen::Infinity>() > massTol;
}

// Restore pressure at fixed T,X before retrying the same coupled system.
// Both initialization and recovery spend the remaining Newton budget.
bool seedPressure(const CoupledSystem& model, Vec& y, const std::vector<double>& humidity,
                  Result& result, int& iterations, int budget, bool partial=false) {
    const int limit=std::min(32,budget);
    Vec trial=y;
    const auto rows=model.pressureRows();
    auto p=rows.pressureSeed(trial,humidity,result);
    const double initial=p.mass;
    while (std::isfinite(p.mass) && p.mass>massTol && iterations<limit) {
        const Vec d=newton::direction(p.jac,p.residual);
        if (!d.size() || !tryDirection(model,trial,p,d,
                [&](const Vec& z) { return rows.pressureSeed(z,humidity,result); },
                [&](const Evaluation& e,double scale) { return newton::sufficientDecrease(p.mass,e.mass,scale); })) break;
        ++iterations;
    }
    if (!(p.mass<=massTol) && !(partial && p.mass<initial)) return false;
    y.swap(trial);
    return true;
}

bool tryCoupledStep(const CoupledSystem& model, Vec& y, Evaluation& ev, Result& result, const Vec& d) {
    return d.size() && tryDirection(model,y,ev,d,
        [&](const Vec& trial) { return model.evaluate(trial,result,ev.norm()); },
        [&](const Evaluation& trial,double scale) { return newton::sufficientDecrease(ev.norm(),trial.norm(),scale); },
        model.stepScale);
}

// A rejected Newton segment can cross a flow, coil or equipment active
// set. Try its tangent once as a coupled predictor-corrector. Acceptance
// still requires a decrease from the original fully assembled residual.
bool tryTrialTangent(const CoupledSystem& model, Vec& y, Evaluation& ev, Result& result,
                     const Vec& d, int& iteration, int budget) {
    if (!d.size() || iteration+1>=budget) return false;
    const Vec probe=y+d;
    if (!valid(probe,model.nt,model.duct.has_value())) return false;
    ++iteration;
    const auto other=model.evaluate(probe,result);
    if (!std::isfinite(other.norm())) return false;
    const Vec correction=newton::direction(other.jac,other.residual);
    return correction.size() && tryCoupledStep(model,y,ev,result,d+correction);
}

bool improve(const CoupledSystem& model, Vec& y, Evaluation& ev, Result& result, int& iteration, int budget) {
    const Vec d=newton::direction(ev.jac,ev.residual);
    if (tryCoupledStep(model,y,ev,result,d)) return true;

    // Keep pressure recovery within the same iteration budget. When
    // pressure is already settled, regularize the full coupled direction
    // instead of repeating the same non-descent Newton segment.
    if (model.np && ev.mass>massTol) {
        int used=d.size()?1:0;
        const bool initialized=seedPressure(model,y,ev.humidity,result,used,budget-iteration);
        iteration+=std::max(0,used-1);
        if (initialized) {
            ev=model.evaluate(y,result);
            return true;
        }
    }
    if (tryTrialTangent(model,y,ev,result,d,iteration,budget)) return true;
    if (iteration+1>=budget) return false;
    ++iteration;
    // Try the scaled QR recovery with and without Tikhonov damping. Both
    // directions use the same physical residual decrease gate; no case-specific
    // fallback or tolerance is introduced.
    const auto damped=newton::recoveryDirection(ev.jac,ev.residual,true);
    if (tryCoupledStep(model,y,ev,result,damped)) return true;
    if (iteration+1>=budget) return false;
    ++iteration;
    const auto full=newton::recoveryDirection(ev.jac,ev.residual,false);
    return tryCoupledStep(model,y,ev,result,full);
}

// A duct trial can switch between a prescribed room temperature and a
// binding equipment capacity. All changes stay in the trial vector and CoupledSystem.
struct DuctTrial {
    enum class Action { Verify, Reevaluate, Reject };

    CoupledSystem& model;
    Vec& y;
    Result& result;
    const bool refresh;
    const int q = model.np + model.nt;
    bool testedLimit = false;
    bool failedSetpoint = false;

    // Until commit the network still holds the original fan command.
    void restoreInitialState() {
        model.restoreNetwork(y);
        if (!model.duct) return;
        const auto& d = *model.duct;
        const auto& fan = model.vg[d.fan];
        const double speed = std::clamp(fan.q_max/fan.q_max_rated, d.minimum/d.rated, 1.);
        y[q] = speed*d.rated;
        y[q+1] = speed;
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
            restoreInitialState();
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
// the network. A rejected solve must not modify the physical state.
struct TrialCandidate {
    const CoupledSystem& model;
    const Vec& y;
    const Evaluation& ev;
    Result& result;
    bool* controlOnly;

    bool reject(const char* reason) const {
        result.rejection = reason;
        return false;
    }

    struct CoilFlow : aircon::network_utils::ProcessFlow {
        double discharge=0.;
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
            if (from==inlet->second && to==coil->second) flow.addInlet(f.volume, f.ratio);
            if (to==inlet->second && from==coil->second) flow.addInlet(-f.volume, f.ratio);
        }
        return flow;
    }

    // Stage duty with the verified flow. A rejected trial never mutates equipment.
    std::vector<std::pair<Vertex,double>> duties{};

    // A fixed duct command may need a different flow or setpoint.
    // Only its owner may use a balanced but infeasible trial, and
    // evaluateAcceptedState refuses the trial until it is solved again.
    bool deferCoilLimit(const VertexProperties& ac, const char* reason) {
        return deferEquipmentBound(ac,controlOnly,aircon::airflow::isDuctCentralModel(ac)) || reject(reason);
    }

    bool verifyCoolingLimits(const VertexProperties& ac, const aircon::latent::LatentProcessResult& loads,
                             double inlet, bool reheat) {
        if (!reheat) {
            if (loads.reheatCapacity>0. || loads.humidityCapacityLimited)
                return reject("cooling_coil_bound");
            if (aircon::latent::usesPhysicalCoil(ac) && loads.coilTemp<ac.min_coil_temperature)
                return deferCoilLimit(ac, "cooling_coil_bound");
            return true;
        }
        const auto limit=aircon::capacity::resolveMaxHeatCapacity(ac,OperationMode::Cooling);
        const double gross=aircon::latent::totalHeatCapacity(loads);
        if (!limit || !std::isfinite(gross) || !std::isfinite(loads.reheatCapacity))
            return reject("reheat_invalid_duty");
        const bool active=loads.sensibleHeatCapacity>1. || loads.condensationRateKgPerS>0.;
        // The simultaneous control model explicitly accounts for the
        // heater even when the cooling coil is dry. This is not an
        // unreported reverse duty: gross coil and reheat are separate.
        const bool feasible=gross<=*limit && loads.reheatCapacity>=0. &&
            (!active || inlet<=ac.min_coil_temperature || loads.coilTemp>=ac.min_coil_temperature);
        return feasible || deferCoilLimit(ac, "reheat_capacity");
    }

    bool verifyMoistAircon(int i, const CoilFlow& flow) {
        const auto& ac = model.tg[model.vertexAtRow[i]];
        const auto inlet=model.airconInlet(i);
        const bool duct = aircon::airflow::isDuctCentralModel(ac);
        if (!inlet || !flow.oneWay()) return reject("duct_transport");
        const double ti=model.temperatureAt(*inlet,model.x);
        const double xi = ev.humidityAt(model.tg,*inlet);
        const double xo = ev.humidityAt(model.tg,model.vertexAtRow[i]);
        if (aircon::humidity_control::idealRoomLoad(ac)) {
            duties.emplace_back(model.vertexAtRow[i],thermal_moist_air::signedSensibleHeatW(
                ti,xi,model.x[i],xi,flow.equivalent,model.moist.enabled));
            return true;
        }
        std::optional<double> checkedSupplyX;
        const bool reheat=ac.current_mode==AirconRequestedMode::Cooling && aircon::humidity_control::simultaneous(ac);
        if (ac.current_mode==AirconRequestedMode::Cooling) {
            const auto it=std::find_if(model.reducedCooling.begin(),model.reducedCooling.end(),
                                      [i](const auto& r){return r.outlet==i;});
            if (it==model.reducedCooling.end()) return reject("cooling_water_row");
            const auto& loads=ev.reducedCoolingLoads[it-model.reducedCooling.begin()];
            checkedSupplyX=loads.supplyX;
            if (std::abs(xo-loads.supplyX)>aircon::tol::kSupplyX ||
                !aircon::latent::unsaturatedBeforeAndAfterSerialization(model.x[i],xo))
                return reject("cooling_water");
            if (!verifyCoolingLimits(ac,loads,ti,reheat)) return false;
        } else if (std::abs(xi-xo)>aircon::tol::kSupplyX) return reject("heating_water");
        if (!reheat && !feasibleRacTrial(ac,ti,xi,model.x[i],flow.equivalent,true,
                              &result.rejection,controlOnly,checkedSupplyX)) return false;
        const auto heat = duct ? thermal_moist_air::signedSensibleHeatW : thermal_moist_air::signedProcessedHeatW;
        duties.emplace_back(model.vertexAtRow[i],heat(ti,xi,model.x[i],xo,
            duct && !model.moist.enabled ? flow.volume : flow.equivalent,model.moist.enabled));
        return true;
    }

    bool verifyDirect(const SimulationConstants& constants) {
        // A zero residual alone does not identify an unanchored network.
        if (result.fullHeatResidual > effectiveThermalBalanceToleranceW(constants)) return reject("full_heat");
        if (!newton::fullRank(ev.jac)) return reject("full_jacobian");
        for (int i : model.outlets) {
            const auto& ac = model.tg[model.vertexAtRow[i]];
            if (!model.water && (aircon::humidity_control::idealRoomLoad(ac) ||
                (ac.calc_p && !aircon::capacity::directRoomUnit(ac)))) continue;
            const auto flow = coilFlow(ac);
            if (model.water) {
                if (!verifyMoistAircon(i,flow)) return false;
                continue;
            }
            const auto inlet=model.airconInlet(i);
            if (!inlet || !flow.oneWay()) return reject("coil_transport");
            if (!feasibleRacTrial(ac,model.temperatureAt(*inlet,model.x),model.tg[*inlet].current_x,
                                  model.x[i],flow.equivalent,constants.humidityCalc,&result.rejection,controlOnly)) return false;
        }
        return true;
    }

    void prepareCommittedTopology(ThermalNetwork& thermal, bool coupled) const {
        auto& ctx = thermal.directTContext();
        if (model.moist.enabled) ctx.topology.moist = model.moist;
        else ctx.topology.moist.enabled = false;
        if (model.moist.enabled || coupled) ctx.topology.rhsCoeffSig = 0;
        if (coupled) {
            ThermalSolverLinearDirect::detail::fillFixedRowAirconVertex(
                thermal.getGraph(),ctx.topology);
        }
    }

    void commitMoistAirconDuty(Graph& tg, const std::vector<Vertex>& aircons) const {
        if (!model.water) return;
        for (Vertex v : aircons) tg[v].required_heat_w = std::numeric_limits<double>::quiet_NaN();
        for (const auto& [v,heat] : duties) tg[v].required_heat_w = heat;
    }

    void commitEquipmentState(Graph& tg, Graph& vg, bool refresh) const {
        for (const auto& cap : model.capacityRows) {
            auto& ac=tg[model.vertexAtRow[cap.outlet]];
            const double room=model.x[cap.room];
            const bool limited=cap.sign*(cap.target-room)>aircon::tol::kSetpointK;
            ac.current_pre_temp=limited ? room : cap.target;
            ac.aircon_control_state=limited ? AirconControlState::CapacityLimited : AirconControlState::SetpointControlled;
            // The scalar outer duct command is owned only for one active
            // coil, and only when rated duty (not an outlet floor) binds.
            if (limited && model.outlets.size()==1 && ac.calc_p &&
                aircon::airflow::ductTemperatureControl(ac) &&
                std::abs(cap.rating-cap.sign*model.capacityDuty(cap,y,ev).residualW)<=heatTol) {
                result.ductHeatingLimited=cap.sign>0.;
                result.ductCoolingLimited=cap.sign<0.;
            }
        }
        if (!model.duct) return;
        const auto& duct=*model.duct;
        const int coil=model.outlets.front();
        auto& ac=tg[model.vertexAtRow[coil]];
        if (duct.limited || refresh) {
            ac.current_pre_temp=duct.limited ? model.x[model.full.colIndices[coil].front()]
                                               : ac.current_requested_pre_temp;
            ac.aircon_control_state=duct.limited ? AirconControlState::CapacityLimited
                                                 : AirconControlState::SetpointControlled;
        }
        if (duct.limited) {
            result.ductHeatingLimited=duct.sign>0.;
            result.ductCoolingLimited=duct.sign<0.;
        }
        aircon::airflow::applyFanAffinity(vg[duct.fan],y[model.np+model.nt+1]);
    }

    bool commitDirect(ThermalNetwork& thermal, Graph& graph, bool coupled, bool refresh) const {
        auto& ctx = thermal.directTContext();
        ThermalSolverLinearDirect::detail::ensureThermalTopology(thermal,ctx);
        const auto calculated = model.temperatureEnabled ? ctx.topology.parameterIndexToVertex.size() : 0;
        if (calculated+model.recovery.size() != model.x.size()) return reject("topology");
        // No writes to either physical state until the full candidate is checked.
        // A Newton commit changes flow and room temperatures, not the
        // constant rows (no advection or controlled rooms). Preserve the
        // Schur factor only for the same verified wall block.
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
        if (model.temperatureEnabled) prepareCommittedTopology(thermal,coupled);
        auto& tg = thermal.getGraph();
        for (std::size_t i = 0; i < model.x.size(); ++i)
            tg[model.vertexAtRow[i]].current_t = model.x[i];
        commitMoistAirconDuty(tg,ctx.topology.airconVertices);
        commitEquipmentState(tg,graph,refresh);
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

    bool recoverPressure(ventilation::PassiveDeadEndReduction& reduction, PressureMap& expanded,
                         double tolerance) const {
        auto& vg=model.vg;
        for (auto v : vg.vertices())
            expanded[vg[v].key]=model.pi[v]>=0 ? y[model.pi[v]] : vg[v].current_p;
        return reduction.expandPressures(expanded,tolerance,[&](Vertex v) {
            const double t=model.ti[v]>=0 ? y[model.np+model.ti[v]] : vg[v].current_t;
            const double x=ev.humidity.empty() ? vg[v].current_x : ev.humidity[model.plan.thermalIndex[v]];
            return ventilation::pressureDensity(t,x);
        });
    }

    void commit(VentilationNetwork& vent, ThermalNetwork& thermal,
                const SimulationConstants& constants, Method method, bool refresh,
                const PressureMap* expanded=nullptr) const {
        auto& graph = vent.getGraph();
        if (!commitDirect(thermal, graph, method == Method::CoupledNewton, refresh)) return;
        const int np = model.np;
        for (auto v : graph.vertices()) {
            if (expanded) graph[v].current_p=expanded->at(graph[v].key);
            else if (model.pi[v]>=0) graph[v].current_p=y[model.pi[v]];
            if (model.ti[v]>=0) graph[v].current_t=y[np+model.ti[v]];
        }
        // HRV outlet humidity is a boundary for the ordinary water
        // update; commit only these derived boundaries after all checks.
        commitRecoveryHumidity(vent,thermal);
        if (constants.pressureCalc) {
            vent.refreshDensityCache();
            vent.setLastPressureConverged(true);
        }
        thermal.syncFlowRatesFromVentilationNetwork(vent);
        // A solved PTX coil is the boundary of the following water solve.
        // A conventional equipment deadband may exceed the requested
        // coupling tolerance, so publish its solved value in that case.
        const double xTol=constants.couplingHumidityTolerance;
        const double supplyTol=model.water && xTol>0. && xTol<aircon::tol::kSupplyX
            ? std::numeric_limits<double>::epsilon() : aircon::tol::kSupplyX;
        for (std::size_t k=0;k<model.reducedCooling.size();++k) {
            const auto& ac=model.tg[model.vertexAtRow[model.reducedCooling[k].outlet]];
            aircon::latent::applySupplyHumidityToAirconNode(
                thermal,ac.key,ev.reducedCoolingLoads[k],supplyTol,1.);
        }
        if (model.duct && result.ductCoolingLimited && !model.water && !constants.moistureCouplingEnabled) {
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
        if (model.water) {
            auto& ctx = model.water->network.humiditySolverContext();
            for (Vertex v : ctx.updateVertices) ctx.coupledTrialX.emplace_back(v,ev.humidity[v]);
        }
        result.accepted = true;
    }
};
} // namespace

static bool supportsTrial(const SimulationConstants& c, Method method, bool duct) {
    if (c.needsCoupledHumidity() || !c.pressureCalc || !c.temperatureCalc)
        return method == Method::CoupledNewton && (!duct || (c.pressureCalc && c.moistEnthalpyEnabled)) &&
               supportsWaterElimination(c);
    return !c.humidityCouplingActive() || method == Method::CoupledNewton;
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
    FanCommand fanCommand() const {
        if (!solveDuct) return FanCommand::Prescribed;
        return refresh ? FanCommand::RefreshLimit : FanCommand::Joint;
    }
};

// Eligibility and assembly failures precede Newton iteration. Preserve the
// rejection code so the caller can decide whether a different trial is valid.
static const char* prepareTrial(const TrialInputs& in, CoupledSystem& model,
                                Result& result, bool eliminateWater) {
    const bool coupled = in.method == Method::CoupledNewton;
    if (eliminateWater) {
        if (!model.prepareMoist(in.thermal, in.constants, in.fanCommand()))
            return "moist_ineligible";
        if (!model.prepareReducedHumidity(in.thermal, in.constants, in.humidity, in.appliedPhaseHeat))
            return "humidity_elimination_ineligible";
    }
    if (!model.build(in.thermal, result, coupled, in.profile)) return "model_build";
    if (!in.solveDuct && coupled) model.bindCapacityConstraints(in.thermal,in.constants.humidityCalc);
    if (in.profile) in.profile->enter(NewtonProfile::Iteration);
    if (in.solveDuct && (!coupled || !model.bindDuct(in.thermal, in.refresh, in.constants.humidityCalc)))
        return "duct_ineligible";
    return nullptr;
}

// All trials pass through one full-state verification and commit path.
static void verifyAndCommit(const TrialInputs& in, TrialCandidate& candidate,
                            ventilation::PassiveDeadEndReduction* reduction) {
    const auto& c=in.constants;
    if (!candidate.verifyDirect(c)) return;
    if (in.profile) in.profile->enter(NewtonProfile::Commit);
    PressureMap expanded;
    if (reduction && !reduction->empty() &&
        !candidate.recoverPressure(*reduction,expanded,c.ventilationTolerance)) {
        candidate.reject("pressure_recovery");
        return;
    }
    candidate.commit(in.vent,in.thermal,c,in.method,in.refresh,
                     expanded.empty() ? nullptr : &expanded);
}

static bool retryPressureSeed(const CoupledSystem& model, Vec& y, Evaluation& ev,
                              Result& result, int& iteration, int budget) {
    if (iteration >= budget || !needsPressureSeed(model, ev)) return false;
    int used = 0;
    if (!seedPressure(model, y, model.water->base, result, used, budget - iteration, true))
        return false;
    iteration += used;
    result.iterations = iteration;
    ev = model.evaluate(y, result);
    return used > 0 && needsPressureSeed(model, ev);
}

// The line search never commits a temperature outside its domain. Give
// the controller the same reverse-duty signal as the thermal domain check.
// The independent OFF solve must still prove that the room needs no load.
static void checkRejectedState(const TrialInputs& in, const CoupledSystem& model,
                                const Vec& y, const Evaluation& ev) {
    if (!in.controlOnly || in.solveDuct) return;
    const Vec d = newton::direction(ev.jac,ev.residual);
    if (!d.size()) return;
    for (int i = 0; i < model.nt; ++i) {
        const auto& unit = model.tg[model.vertexAtRow[i]];
        const int j = model.np+i;
        const double t = y[j]+d[j];
        if (!simulation::detail::couplingTemperatureUnphysical(t)) continue;
        const auto detail = "node=" + unit.key + ", Newton trial T_C=" + std::to_string(t);
        if (aircon::airflow::oppositeOutlet(unit,t,
                simulation::detail::kCouplingTemperatureAbsMin,simulation::detail::kCouplingTemperatureAbsMax))
            throw simulation::OppositeModeOutletTemperatureError(detail,unit.key);
        if (model.outlets.empty()) throw simulation::ThermalDomainError(detail);
    }
}

static Result solveTrial(const TrialInputs& inputs, bool eliminateWater, int budget) {
    const auto& constants = inputs.constants;
    auto* profile = inputs.profile;
    Result result;
    const auto reject = [&](const char* reason) {
        result.rejection = reason;
        return result;
    };
    // Fixed-command pressure trials share the ventilation solver's exact
    // dead-end reduction; a variable fan must retain its full topology.
    auto& vg=inputs.vent.getGraph();
    std::optional<ventilation::PassiveDeadEndReduction> reduction;
    if (constants.pressureCalc && !inputs.solveDuct) reduction.emplace(vg);
    CoupledSystem model(inputs.vent, inputs.thermal, eliminateWater,
                        constants.pressureCalc, constants.temperatureCalc, constants.temperatureRelaxation);
    if (auto reason = prepareTrial(inputs, model, result, eliminateWater)) return reject(reason);
    Vec y(model.unknownCount());
    DuctTrial ductTrial{model, y, result, inputs.refresh};
    ductTrial.restoreInitialState();
    if (!valid(y, model.nt, inputs.solveDuct)) return reject("initial_state");
    ductTrial.warmStart();
    auto ev = model.evaluate(y,result);
    for (int it=0; it<=budget; ++it) {
        result.iterations = it;
        if (retryPressureSeed(model, y, ev, result, it, budget)) {
            --it; // The pressure iterations have already been charged.
            continue;
        }
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (ev.assemblyFailure) return reject(ev.assemblyFailure);
        if (!std::isfinite(ev.norm())) return reject("nonfinite_residual");
        if (ev.converged(constants)) {
            if (profile) profile->enter(NewtonProfile::Verify);
            if (inputs.solveDuct) {
                const auto action = ductTrial.check(ev);
                if (action == DuctTrial::Action::Reevaluate) continue;
                if (action == DuctTrial::Action::Reject) return result;
            }
            if (ev.provisionalTemperature || !model.checkFull(y,ev,result))
                return reject("full_balance");
            TrialCandidate candidate{model, y, ev, result, inputs.controlOnly};
            verifyAndCommit(inputs,candidate,reduction ? &*reduction : nullptr);
            return result;
        }
        if (it == budget) break;
        if (!improve(model,y,ev,result,it,budget)) {
            // An infeasible setpoint may require an invalid outlet
            // temperature. A bounded trial must still prove unmet demand.
            ductTrial.failedSetpoint = true;
            if (ductTrial.tryLimit(ev)) continue;
            checkRejectedState(inputs,model,y,ev);
            return reject("newton_step");
        }
    }
    return reject("iteration_limit");
}

static bool coolingNeedsWater(const TrialInputs& inputs) {
    // Choose once, for a running direct cooling coil whose total duty
    // depends on the return humidity even with sensible heat transport.
    const auto& units = inputs.thermal.nodeGroups().aircons;
    const auto& graph = inputs.thermal.getGraph();
    return std::any_of(units.begin(),units.end(),[&](auto v) {
        const auto& ac=graph[v];
        return ac.on && ac.current_mode==AirconRequestedMode::Cooling &&
            (!ac.calc_p ||
             (aircon::airflow::isDuctCentralModel(ac) && aircon::humidity_control::simultaneous(ac)));
    });
}

static bool validTrialTolerance(const SimulationConstants& c) {
    return c.ventilationTolerance>0. && effectiveThermalBalanceToleranceW(c)>0. &&
           (!c.temperatureCalc || (c.temperatureRelaxation>0. && c.temperatureRelaxation<=1.));
}

static Result solveWithHumidityPolicy(const TrialInputs& inputs) {
    constexpr int maxIterations = 100;
    const auto& c = inputs.constants;
    Result rejected;
    if (!supportsTrial(c, inputs.method, inputs.solveDuct)) {
        rejected.rejection = "unsupported_mode";
        return rejected;
    }
    if (!validTrialTolerance(c)) {
        rejected.rejection = "invalid_tolerance";
        return rejected;
    }
    ventilation::flow_curve::applySimulationTuning(c);
    const bool coupledWater = c.needsCoupledHumidity() || !c.pressureCalc || !c.temperatureCalc ||
        (inputs.humidity && coolingNeedsWater(inputs) && inputs.method == Method::CoupledNewton && !inputs.solveDuct &&
         supportsWaterElimination(c) && eligibleMoistState(inputs.thermal));
    return solveTrial(inputs, coupledWater, maxIterations);
}

Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method) {
    return solveWithHumidityPolicy({vent, thermal, constants, method, nullptr});
}

// The sensible trial has one accepted-state postprocessor, independent
// of whether the water block was eliminated inside Newton.
static void postprocessSensibleTrial(VentilationNetwork& vent, ThermalNetwork& thermal,
                                     const SimulationConstants& constants, std::ostream& logs,
                                     Result& result) {
    // Only unsolved recovery humidity boundaries need a forward update.
    if (!result.humidities)
        hrv::updateSupplyBoundaries(thermal,vent,false,logs,constants.logVerbosity,false,true);
    if (!constants.temperatureCalc) return;
    auto& ctx = thermal.directTContext();
    vent.syncTemperaturesFromThermalNetwork(thermal);
    const auto* balancePlan = result.humidities ? nullptr : &ctx.dryAssembly->full.constantRows;
    ThermalSolverLinearDirect::detail::postprocessAndReport(
        thermal,thermal.getGraph(),ctx.topology,thermal.getGraph().vertexCount(),
        ctx.topology.parameterIndexToVertex.size(),constants,"HVAC-Newton",logs,
        std::chrono::high_resolution_clock::now(),ctx.stats,nullptr,false,balancePlan);
    if (!thermal.getLastThermalConverged()) {
        result.accepted = false;
        result.rejection = "thermal_postprocess";
    }
}

bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs, TrialMode mode,
                   const char** rejection, bool solveDuct, bool* refreshLimit, HumidityNetwork* humidity,
                   const std::vector<double>* appliedPhaseHeat, bool* controlOnly) {
    const auto method = mode.method();
    if (!method) return false;
    if (humidity) humidity->humiditySolverContext().coupledTrialX.clear();
    const bool coupledWater = constants.needsCoupledHumidity();
    std::optional<NewtonProfile> profile;
    const char* flag = std::getenv("VTSIMNX_NEWTON_PROFILE");
    if (flag && std::string_view(flag)=="1") profile.emplace();
    Result result;
    if (mode.moist() != coupledWater)
        result.rejection = "unsupported_mode";
    else
        result = solveWithHumidityPolicy({vent, thermal, constants, *method,
                                   profile ? &*profile : nullptr, solveDuct,
                                   refreshLimit && *refreshLimit, humidity, appliedPhaseHeat, controlOnly});
    if (profile) profile->enter(NewtonProfile::Control);
    if (result.accepted && !coupledWater)
        postprocessSensibleTrial(vent,thermal,constants,logs,result);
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
             << " method=" << mode.name
             << " p=" << result.pressures << " t=" << result.temperatures
             << " xEliminated=" << result.humidities
             << " walls=" << result.walls << " reused=" << result.reusedWallFactor
             << " setpoints=" << result.setpoints << " recoveryRows=" << result.recoveryRows
             << " wetRecoveryRows=" << result.wetRecoveryRows
             << " controlOnly=" << (controlOnly && *controlOnly && result.accepted)
             << " fullHeat=" << result.fullHeatResidual << " direct=" << result.accepted << '\n';
    return result.accepted;
}
} // namespace coupled_solver

#ifdef VTSIMNX_TEST_REDUCED_JACOBIAN
#include "tests_cpp/reduced_jacobian_check.inc"
#endif
