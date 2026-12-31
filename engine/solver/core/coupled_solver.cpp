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

static bool isDirectMethod(Method method) {
    return method != Method::Newton;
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
    const bool pressureEnabled;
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
    struct CoolingRow { int outlet, inlet; };
    std::vector<CoolingRow> reducedCooling;
    std::vector<std::pair<int,double>> idleAircon;
    std::vector<double> x;
    int np = 0, nt = 0;
    std::optional<Duct> duct;

    PressureRows pressureRows() const { return {vg,plan,np,nt,duct ? &duct->fan : nullptr,water.get()}; }

    int unknownCount() const { return pressureRows().unknownCount(); }

    void restoreNetwork(Vec& y) const {
        for (auto v : vg.vertices())
            if (pi[v] >= 0) y[pi[v]] = vg[v].current_p;
        for (int i=0; i<nt; ++i)
            y[np+i] = tg[vertexAtRow[i]].current_t;
    }

    bool bindDuct(bool refresh, bool humidity) {
        if (outlets.size() != 1 || !idleAircon.empty()) return false;
        const int coil = outlets.front();
        duct = selectDuct(vg,tg,plan,coil,refresh,humidity);
        if (!duct) return false;
        // The control row has no wall columns, so reduction leaves it unchanged.
        if (refresh) walls.load[coil] = full.b[coil] = tg[vertexAtRow[coil]].current_requested_pre_temp;
        return true;
    }

    WallReduction walls;
    ThermalSolverLinearDirect::detail::LinearSystem& full;

    CoupledSystem(const VentilationNetwork& ventilation, ThermalNetwork& thermal,
                  bool eliminateWater, bool solvePressure = true)
        : vent(ventilation), vg(ventilation.getGraph()), tg(thermal.getGraph()), pressureEnabled(solvePressure),
          plan(workspace(thermal,eliminateWater)),
          pi(plan.pi), ti(plan.ti), vertexAtRow(plan.vertexAtRow), full(plan.full) {}

    bool prepareMoist(ThermalNetwork& net, const SimulationConstants& constants, bool refreshDuctLimit = false) {
        if (!(constants.timestep > 0) || !eligibleMoistState(net, refreshDuctLimit, !pressureEnabled)) return false;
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
            if (i < 0 || i >= nt) return false;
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


    bool solveCoolingRows(const Vec& y, Evaluation& out, CoolingResponse& cooling) const {
        if (reducedCooling.empty()) return true;
        auto& ctx=water->network.humiditySolverContext();
        std::vector<core::humidity::CoolingWaterUnit> units;
        units.reserve(reducedCooling.size());
        for (const auto& [i,j] : reducedCooling)
            units.push_back({vertexAtRow[i],vertexAtRow[j],y[np+j],y[np+i],
                             water->terms.inflow[vertexAtRow[i]].front().second,np+j,np+i,
                              aircon::airflow::isDuctCentralModel(tg[vertexAtRow[i]]),moist.enabled});
        cooling=core::humidity::reduceCoolingFleet(tg,ctx,std::move(units),water->tolerance,out.humidity);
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
            if ((density || iter==0) && !prepareWaterRows(exchanger,y,out,maxNorm)) return false;
            if (density && !exchanger.recoveryPhaseSet(y,out,out.wetRecovery)) return false;
            if (!exchanger.recoveryFixedHumidity(y,out,fixed)) return false;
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
            if (!exchanger.recoveryPhaseSet(y,out,desired)) return false;
            if (desired!=out.wetRecovery) {
                out.wetRecovery=std::move(desired);
                continue;
            }
            if (!density) return waterResponse(exchanger,y,out,cooling,sensitivity,false);
            const auto step=resolveDensity(exchanger,y,out,sensitivity,sampled,cooling,tol);
            if (step!=DensityStep::Iterate) return step==DensityStep::Converged;
        }
        return false;
    }

    // Compute F_PT and (for variable density) F_X of X = F(P,T,X).
    MoistHeatRows moistHeat() const { return {tg,plan,np,water.get()}; }

    // Retain wall rows on a wet cache hit and overwrite only their source slots.
    // Every receiver has one source slot, preceding the edge terms.
    // PT keeps all rows, PTX rebuilds the room rows, and a miss rebuilds all.
    bool updateSourceColumns(int rebuiltRows) {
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
        if (!nt || nt > 256 || np > 256 || plan.wallCount() > 8000000u / nt) return false;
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
            if (!indexAssembly(net,extra)) return false;
            plan.np = np;
            plan.pressureEnabled = pressureEnabled;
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

    int airconInlet(int i, int room) const {
        const auto& ac=tg[vertexAtRow[i]];
        if (!aircon::airflow::isDuctCentralModel(ac)) return room;
        for (int j=0;j<nt;++j)
            if (tg[vertexAtRow[j]].key==ac.in_node && tg[vertexAtRow[j]].calc_x) return j;
        return -1;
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
        for (auto v : net.nodeGroups().air) {
            const auto& unit = tg[v];
            if (unit.type == "aircon" &&
                (!unit.calc_t || !coupled || (water &&
                    !equipment.moistAirconTopology(v,net.directTContext().topology.incidentEdges[v])))) return false;
            if (unit.type != "hrv") continue;
            if (!coupled || !bindRecovery(vg, tg, net, v, water != nullptr, extra, recovery)) return false;
        }
        for (const auto& r : recovery)
            if (extra[r.inlet] || extra[r.other] || extra[r.reverseInlet]) return false;
        return true;
    }

    bool prepareThermalRows(ThermalNetwork& net, const std::vector<bool>& extra, Result& result) {
        const bool indexed = plan.matchesTopology(vg,tg,extra,pressureEnabled);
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
            if (ac.type != "aircon") continue;
            if (!ac.on) {
                if (coupled && full.A[i].empty()) {
                    auto reference = net.directTContext().unconstrainedTemperature(tg, vertexAtRow[i], full.b[i], 0.);
                    if (reference) {
                        heatRows[i]=HeatRow::Idle;
                        idleAircon.emplace_back(i, *reference);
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
            if (water && ac.current_mode==AirconRequestedMode::Cooling) {
                const int inlet=airconInlet(i,j);
                if (inlet<0) return false;
                reducedCooling.push_back({i,inlet});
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

    // The same complementarity row keeps the room heat balance intact:
    // meet its trial setpoint or bind the physical coil/duty limit. The
    // pressure-disabled direct units have prescribed circulation, just
    // as the existing fixed-command humidity-priority duct.
    bool fixedCoilEligible(std::size_t k) const {
        const auto& ac=tg[vertexAtRow[reducedCooling[k].outlet]];
        const bool physical=aircon::latent::usesPhysicalCoil(ac);
        // Direct recirculation is prescribed even when room pressures
        // vary. Test the sensible PTX retry with the shared coil duty.
        if (aircon::capacity::directRoomUnit(ac) && (!pressureEnabled || !moist.enabled))
            return (!pressureEnabled && ac.control_mode==AirconControlMode::HumidityPriority) ||
                   (physical && ac.control_mode==AirconControlMode::TemperaturePriority);
        if (!physical || !moist.enabled) return false;
        return outlets.size()==1 && reducedCooling.size()==1 &&
            ac.control_mode==AirconControlMode::HumidityPriority &&
            aircon::airflow::isDuctCentralModel(ac);
    }

    static double surfaceSlack(const VertexProperties& ac, const aircon::latent::LatentProcessResult& loads) {
        // The tiny interior target preserves the existing strict physical check.
        return loads.coilTemp-(ac.min_coil_temperature+aircon::tol::kCoilHitK);
    }

    void fixedCapacityRow(Evaluation& out, const Mat* dx, int i, int j,
                          const MassTerms& terms, const Duty& heat) const {
        const int row=np+i;
        out.jac(row,np+j)=heat.dSourceT;
        out.jac(row,np+i)=heat.dTargetT;
        moistHeat().addReducedHumidityColumn(out,dx,row,vertexAtRow[j],heat.dSourceX);
        moistHeat().addReducedHumidityColumn(out,dx,row,vertexAtRow[i],heat.dTargetX);
        pressureRows().addMassColumns(out.jac,row,terms,heat.dMass,out,dx);
    }

    void fixedSurfaceRow(Evaluation& out, const Mat* dx, int i, int j,
                         const MassTerms& terms, const aircon::latent::SurfacePartials& d) const {
        const int row=np+i;
        out.jac(row,np+j)=d.dInT;
        out.jac(row,np+i)=d.dOutT;
        moistHeat().addReducedHumidityColumn(out,dx,row,vertexAtRow[j],d.dInX);
        pressureRows().addMassColumns(out.jac,row,terms,d.dMass,out,dx);
    }

    MassTerms fixedInletTerms(int i, int j, const Evaluation& ev) const {
        const auto& ac=tg[vertexAtRow[i]];
        const auto& inlet=tg[vertexAtRow[j]].key;
        if (aircon::capacity::directRoomUnit(ac))
            return inletMassTerms(vg,inlet,ac.key,ev);
        return massTerms(vg,inlet,ac.key);
    }

    bool applyFixedCoilLimit(std::size_t k, const Vec& y, Evaluation& out, const Mat* dx) const {
        const auto [i,j] = reducedCooling[k];
        const auto& ac=tg[vertexAtRow[i]];
        const auto maximum=aircon::capacity::resolveMaxHeatCapacity(ac,OperationMode::Cooling);
        if (!maximum || !std::isfinite(*maximum) || !(*maximum>0.)) return false;
        const auto& loads=out.reducedCoolingLoads[k];
        const auto terms=fixedInletTerms(i,j,out);
        // prepareCoolingWaterRow already verified the sole water inlet.
        const double m=water->terms.inflow[vertexAtRow[i]].front().second;
        if (!(m>0.) || std::abs(mass(terms,out)-m)>massTol) return false;
        const auto heat=thermal_moist_air::linearizeTransport(y[np+j],out.humidityAt(tg,vertexAtRow[j]),
            y[np+i],loads.supplyX,m);
        const double capacityW=aircon::capacity::boundedSearchTargetW(*maximum)+heat.residualW;
        // Select the most restrictive row in comparable temperature units.
        // Once selected, the duty residual is in watts, as for the variable fan.
        // A prescribed direct inlet has constant m. Express all three
        // competing rows in watts so their minimum is continuous when
        // the active constraint switches. Never weaken a K tolerance.
        const double mcp=m*archenv::SPECIFIC_HEAT_AIR;
        const double weight=pressureEnabled ? 1. : std::max(1.,mcp);
        const double capacityK=capacityW/(pressureEnabled ? mcp : weight);
        const double floorK=surfaceSlack(ac,loads), targetK=y[np+full.colIndices[i].front()]-full.b[i];
        out.fixedLimitFeasible &= loads.coilTemp>=ac.min_coil_temperature && -heat.residualW<=*maximum;
        if (std::min(floorK,capacityK)>=targetK) {
            out.frozen.row(i)*=weight;
            out.jac.row(np+i)*=weight;
            out.residual[np+i]*=weight;
            return true;
        }
        if (out.fixedLimits.empty())
            out.fixedLimits.resize(reducedCooling.size(),Evaluation::FixedLimit::None);
        out.frozen.row(i).setZero();
        out.jac.row(np+i).setZero();
        if (capacityK<floorK) {
            out.fixedLimits[k]=Evaluation::FixedLimit::Capacity;
            out.residual[np+i]=capacityW;
            fixedCapacityRow(out,dx,i,j,terms,heat);
        } else {
            out.fixedLimits[k]=Evaluation::FixedLimit::Surface;
            out.residual[np+i]=weight*floorK;
            fixedSurfaceRow(out,dx,i,j,terms,loads.surfacePartials);
            out.jac.row(np+i)*=weight;
        }
        return true;
    }

    bool applyFixedCoilLimits(const Vec& y, Evaluation& out, const Mat* dx) const {
        if (!water || duct) return true;
        if (out.reducedCoolingLoads.size()!=reducedCooling.size()) return false;
        for (std::size_t k=0; k<reducedCooling.size(); ++k)
            if (fixedCoilEligible(k) && !applyFixedCoilLimit(k,y,out,dx)) return false;
        return true;
    }

    double fixedLimitResidual(const Evaluation& ev, std::size_t k) const {
        const auto [i,j]=reducedCooling[k];
        const auto& ac=tg[vertexAtRow[i]];
        const auto& loads=ev.reducedCoolingLoads[k];
        const auto terms=fixedInletTerms(i,j,ev);
        if (ev.fixedLimits[k]==Evaluation::FixedLimit::Surface) {
            const double weight=pressureEnabled ? 1. :
                std::max(1.,mass(terms,ev)*archenv::SPECIFIC_HEAT_AIR);
            return weight*std::min(x[full.colIndices[i].front()]-full.b[i],surfaceSlack(ac,loads));
        }
        const auto maximum=aircon::capacity::resolveMaxHeatCapacity(ac,OperationMode::Cooling);
        const auto heat=thermal_moist_air::linearizeTransport(x[j],ev.humidityAt(tg,vertexAtRow[j]),
            x[i],loads.supplyX,mass(terms,ev));
        return aircon::capacity::boundedSearchTargetW(*maximum)+heat.residualW;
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
        return applyFixedCoilLimits(y,out,dx) && evaluateDuctFan(y,out,dx);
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
        out.mass = np ? out.residual.head(np).lpNorm<Eigen::Infinity>() : 0.;
        out.heat = out.residual.tail(size-np).lpNorm<Eigen::Infinity>();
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
        for (int i=0;i<nt;++i) {
            const Vertex v=vertexAtRow[i];
            residual[i]+=water->storageCorrection(v,x[i],ev);
            // A fixed-drain trial can cross the dew point. The active
            // phase solve must see it before checking the final state.
            if (tg[v].calc_x && tg[v].type=="normal" && tg[v].v>0. &&
                !aircon::latent::unsaturatedBeforeAndAfterSerialization(x[i],ev.humidity[v])) {
                const auto& ctx=water->network.humiditySolverContext();
                if (!ctx.roomCondensationActive || !tg[v].calc_t || ctx.rowIndex(v)<0) return false;
            }
        }
        return true;
    }

    bool addTransportBalance(const Evaluation& ev, bool direct, std::vector<double>& residual) const {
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
            const int to=heatReceiver(a,b,f,ti,heatRows);
            if (to>=0) residual[to] += branchHeat(ev,a,b,ta,tb,f.mass).residualW;
        }
        return true;
    }

    bool checkFull(const Vec& y, const Evaluation& ev, Result& result, bool direct) {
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
        for (std::size_t k=0; k<ev.fixedLimits.size(); ++k)
            if (ev.fixedLimits[k]!=Evaluation::FixedLimit::None)
                residual[reducedCooling[k].outlet]=fixedLimitResidual(ev,k);
        if (!addTransportBalance(ev, direct, residual)) return false;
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
    return y.allFinite() && t.minCoeff() > -80 && t.maxCoeff() < 120;
}

// The pressure block and full system share trial bounds and projection.
// The residual used to accept a step depends on which system was assembled.
template<class Evaluate, class Accept>
bool tryDirection(const CoupledSystem& model, Vec& y, Evaluation& ev, const Vec& d,
                  Evaluate evaluate, Accept accept) {
    return newton::backtrack(y,d,[&](Vec& candidate) {
        if (model.duct && model.duct->useLimitStartup())
            candidate[model.np+model.nt+1] = std::min(candidate[model.np+model.nt+1],1.);
        if (!valid(candidate, model.nt, model.duct.has_value())) return false;
        auto trial = evaluate(candidate);
        if (!accept(trial)) return false;
        ev = std::move(trial);
        return true;
    });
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
                  Result& result, int& iterations, int budget) {
    const int limit=std::min(32,budget);
    Vec trial=y;
    const auto rows=model.pressureRows();
    auto p=rows.pressureSeed(trial,humidity,result);
    while (std::isfinite(p.mass) && p.mass>massTol && iterations<limit) {
        const Vec d=newton::direction(p.jac,p.residual);
        if (!d.size() || !tryDirection(model,trial,p,d,
                [&](const Vec& z) { return rows.pressureSeed(z,humidity,result); },
                [&](const Evaluation& e) { return e.mass<p.mass; })) return false;
        ++iterations;
    }
    if (!(p.mass<=massTol)) return false;
    y.swap(trial);
    return true;
}

// When the pressure rows have already settled, a non-descent direction
// across a flow/condensation switch can be recovered in the reduced
// temperature-water block. This is only a candidate direction: the same
// joint residual, line search and final physical checks remain authoritative.
// Charge the rejected full-direction attempt to the original Newton budget.
bool recoverThermalBlock(const CoupledSystem& model, Vec& y, Evaluation& ev,
                         Result& result, int& iteration, int budget) {
    // Any fixed-command PTX system can use this block direction. The
    // variable-fan system has additional unknowns and stays on full Newton.
    if (!model.water || model.duct || model.nt==0 || iteration+1>=budget || ev.mass>massTol) return false;
    ++iteration;
    const Vec dt=newton::direction(ev.jac.bottomRightCorner(model.nt,model.nt),ev.residual.tail(model.nt));
    if (dt.size()!=model.nt) return false;
    Vec step=Vec::Zero(y.size());
    step.tail(model.nt)=dt;
    const bool recovered=tryDirection(model,y,ev,step,
        [&](const Vec& trial) { return model.evaluate(trial,result,ev.norm()); },
        [&](const Evaluation& trial) { return trial.norm()<ev.norm(); });
    if (recovered && std::getenv("VTSIMNX_PROBE_SEQUENTIAL"))
        std::fprintf(stderr,"MCP_BLOCK_RECOVERED\t%d\t%.17g\t%.17g\n",iteration,ev.mass,ev.heat);
    return recovered;
}

bool improve(const CoupledSystem& model, Vec& y, Evaluation& ev, Result& result, int& iteration, int budget) {
    const Vec d=newton::direction(ev.jac,ev.residual);
    if (d.size() && tryDirection(model,y,ev,d,
        [&](const Vec& trial) { return model.evaluate(trial,result,ev.norm()); },
        [&](const Evaluation& trial) { return trial.norm() < ev.norm(); })) return true;

    if (recoverThermalBlock(model,y,ev,result,iteration,budget)) return true;
    if (!model.np || ev.mass<=massTol) return false;
    // Recover pressure at fixed T,X on a singular or non-descent step,
    // charging both the failed search and the pressure solves to the budget.
    int used=d.size()?1:0;
    const bool initialized=seedPressure(model,y,ev.humidity,result,used,budget-iteration);
    iteration+=std::max(0,used-1);
    if (initialized) {
        ev=model.evaluate(y,result);
        return true;
    }
    // Preserve the original variable-fan capacity switch and pressure
    // recovery. Only a fixed-command wet trial with a singular Jacobian
    // can attempt a least-squares direction after pressure recovery fails.
    if (d.size() || !model.water || model.duct || iteration+1>=budget) return false;
    ++iteration;
    const Vec recovery=newton::recoveryDirection(ev.jac,ev.residual);
    return recovery.size() && tryDirection(model,y,ev,recovery,
        [&](const Vec& trial) { return model.evaluate(trial,result,ev.norm()); },
        [&](const Evaluation& trial) { return trial.norm()<ev.norm(); });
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
// the network. A rejected direct solve must not seed the sequential fallback.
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

    bool verifyMoistAircon(int i, int room, const CoilFlow& flow) {
        const auto& ac = model.tg[model.vertexAtRow[i]];
        const int inlet=model.airconInlet(i,room);
        const bool duct = aircon::airflow::isDuctCentralModel(ac);
        if (inlet<0 || (duct && !flow.oneWay()))
            return reject("duct_transport");
        const double xi = ev.humidityAt(model.tg,model.vertexAtRow[inlet]);
        const double xo = ev.humidityAt(model.tg,model.vertexAtRow[i]);
        std::optional<double> checkedSupplyX;
        if (ac.current_mode==AirconRequestedMode::Cooling) {
            const auto it=std::find_if(model.reducedCooling.begin(),model.reducedCooling.end(),
                                      [i](const auto& r){return r.outlet==i;});
            if (it==model.reducedCooling.end()) return reject("cooling_water_row");
            const auto& loads=ev.reducedCoolingLoads[it-model.reducedCooling.begin()];
            if (model.moist.enabled) checkedSupplyX=loads.supplyX;
            if (std::abs(xo-loads.supplyX)>aircon::tol::kSupplyX)
                return reject("cooling_water_supply");
            if (!aircon::latent::unsaturatedBeforeAndAfterSerialization(model.x[i],xo))
                return reject("cooling_water_saturation");
            if (loads.reheatCapacity>0. || loads.humidityCapacityLimited)
                return reject("cooling_water_capacity");
            if (aircon::latent::usesPhysicalCoil(ac) && loads.coilTemp<ac.min_coil_temperature)
                return reject("cooling_water_surface");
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
                const auto rating = aircon::capacity::resolveMaxHeatCapacity(
                    ac, OperationMode::Heating);
                const double conductance = aircon::capacity::heatingConductance(
                    flow.equivalent, model.tg[model.vertexAtRow[room]].current_x, constants.humidityCalc);
                const double load = conductance * (model.x[i] - model.x[room]);
                if (rating && aircon::capacity::runningState(load, *rating) == AirconControlState::CapacityLimited)
                    return reject("heating_capacity");
                continue;
            }
            if (!feasibleRacTrial(ac,model.x[room],model.tg[model.vertexAtRow[room]].current_x,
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

    void commitFixedLimits(Graph& tg) const {
        for (std::size_t k=0; k<ev.fixedLimits.size(); ++k) {
            if (ev.fixedLimits[k]==Evaluation::FixedLimit::None) continue;
            const int i=model.reducedCooling[k].outlet;
            auto& ac=tg[model.vertexAtRow[i]];
            ac.current_pre_temp=model.x[model.full.colIndices[i].front()];
            ac.aircon_control_state=AirconControlState::CapacityLimited;
        }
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
        } else if (!ev.fixedLimits.empty()) {
            commitFixedLimits(tg);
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
            if (constants.pressureCalc) {
                vent.refreshDensityCache();
                vent.setLastPressureConverged(true);
            }
            thermal.syncFlowRatesFromVentilationNetwork(vent);
            for (std::size_t k=0;k<model.reducedCooling.size();++k) {
                const auto& ac=model.tg[model.vertexAtRow[model.reducedCooling[k].outlet]];
                // A fully solved PTX coil is a boundary for the subsequent
                // water solve. Do not keep an older value within the usual
                // equipment deadband when a refined water boundary is needed.
                const double boundaryTol=constants.couplingHumidityTolerance;
                const double supplyTol=boundaryTol>0. && boundaryTol<aircon::tol::kSupplyX
                    ? std::numeric_limits<double>::epsilon() : aircon::tol::kSupplyX;
                aircon::latent::applySupplyHumidityToAirconNode(
                    thermal,ac.key,ev.reducedCoolingLoads[k],supplyTol,1.);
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
        return method == Method::CoupledNewton && (!duct || (c.pressureCalc && c.moistEnthalpyEnabled)) &&
               supportsWaterElimination(c);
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

// Eligibility and assembly failures precede Newton iteration. Preserve the
// rejection code so the caller can decide whether a different trial is valid.
static const char* prepareTrial(const TrialInputs& in, CoupledSystem& model,
                                Result& result, bool eliminateWater) {
    const bool coupled = in.method == Method::CoupledNewton;
    if (eliminateWater) {
        if (!model.prepareMoist(in.thermal, in.constants, in.solveDuct && in.refresh))
            return "moist_ineligible";
        if (!model.prepareReducedHumidity(in.thermal, in.constants, in.humidity, in.appliedPhaseHeat))
            return "humidity_elimination_ineligible";
    }
    if (!model.build(in.thermal, result, coupled, in.profile)) return "model_build";
    if (in.profile) in.profile->enter(NewtonProfile::Iteration);
    if (in.solveDuct && (!coupled || !model.bindDuct(in.refresh, in.constants.humidityCalc)))
        return "duct_ineligible";
    return nullptr;
}

static Result solveTrial(const TrialInputs& inputs, bool eliminateWater, int budget) {
    const auto& constants = inputs.constants;
    auto* profile = inputs.profile;
    Result result;
    const auto reject = [&](const char* reason) {
        result.rejection = reason;
        return result;
    };
    const bool direct = isDirectMethod(inputs.method);
    CoupledSystem model(inputs.vent, inputs.thermal, eliminateWater, constants.pressureCalc);
    if (auto reason = prepareTrial(inputs, model, result, eliminateWater)) return reject(reason);
    Vec y(model.unknownCount());
    DuctTrial ductTrial{model, y, result, inputs.refresh};
    ductTrial.restoreInitialState();
    if (!valid(y, model.nt, inputs.solveDuct)) return reject("initial_state");
    ductTrial.warmStart();
    auto ev = model.evaluate(y,result);
    int initialized=0;
    if (needsPressureSeed(model, ev) && seedPressure(model, y, model.water->base, result, initialized, budget))
        ev = model.evaluate(y, result);
    for (int it=initialized; it<=budget; ++it) {
        result.iterations = it;
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (ev.assemblyFailure) return reject(ev.assemblyFailure);
        if (!std::isfinite(ev.norm())) return reject("nonfinite_residual");
        if (ev.converged(direct,constants)) {
            if (profile) profile->enter(NewtonProfile::Verify);
            if (inputs.solveDuct) {
                const auto action = ductTrial.check(ev);
                if (action == DuctTrial::Action::Reevaluate) continue;
                if (action == DuctTrial::Action::Reject) return result;
            }
            if (!model.checkFull(y,ev,result,direct)) return reject("full_balance");
            TrialCandidate candidate{model, y, ev, result, inputs.controlOnly};
            if (direct && !candidate.verifyDirect(constants)) return result;
            if (direct && profile) profile->enter(NewtonProfile::Commit);
            candidate.commit(inputs.vent, inputs.thermal, constants, inputs.method, inputs.refresh);
            return result;
        }
        if (it == budget) break;
        if (!improve(model,y,ev,result,it,budget)) {
            // An infeasible setpoint may require an invalid outlet
            // temperature. A bounded trial must still prove unmet demand.
            ductTrial.failedSetpoint = true;
            if (ductTrial.tryLimit(ev)) continue;
            // Validation-only diagnostic: does the failure reflect the
            // active surface equation, strict feasibility, or another row?
            if (std::getenv("VTSIMNX_PROBE_SEQUENTIAL") && model.water &&
                model.reducedCooling.size()==1 && ev.reducedCoolingLoads.size()==1) {
                const int coil=model.reducedCooling.front().outlet;
                const auto& ac=model.tg[model.vertexAtRow[coil]];
                if (ac.control_mode==AirconControlMode::HumidityPriority)
                    std::fprintf(stderr,"MCP_FAIL\t%d\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\n",
                        it,ev.fixedLimits.empty()?0:int(ev.fixedLimits.front()),int(ev.fixedLimitFeasible),ev.mass,ev.heat,
                        ev.reducedCoolingLoads.front().coilTemp-ac.min_coil_temperature,
                        y[model.np+model.full.colIndices[coil].front()]-model.full.b[coil]);
            }
            if (std::getenv("VTSIMNX_PROBE_SEQUENTIAL") && model.water) {
                Eigen::Index peak;
                ev.residual.tail(ev.residual.size()-model.np).cwiseAbs().maxCoeff(&peak);
                const auto d=newton::direction(ev.jac,ev.residual);
                const char* key=peak<model.nt ? model.tg[model.vertexAtRow[peak]].key.c_str() : "duct_fan";
                std::fprintf(stderr,"NEWTON_PROBE\t%d\t%d\t%d\t%d\t%.17g\t%.17g\t%s\t%d\t%.17g\n",
                    it,int(bool(model.duct)),model.np,model.nt,ev.mass,ev.heat,key,int(d.size()),
                    d.size()?d.cwiseAbs().maxCoeff():0.);
            }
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

bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs, TrialMode mode,
                   const char** rejection, bool solveDuct, bool* refreshLimit, HumidityNetwork* humidity,
                   const std::vector<double>* appliedPhaseHeat, bool* controlOnly) {
    const auto method = mode.method();
    if (!method) return false;
    const bool coupledWater = constants.needsCoupledHumidity();
    const bool direct = isDirectMethod(*method);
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
    if (result.accepted && *method == Method::CoupledNewton && !coupledWater) {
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
             << " method=" << mode.name
             << " p=" << result.pressures << " t=" << result.temperatures
             << " xEliminated=" << result.humidities
             << " walls=" << result.walls << " reused=" << result.reusedWallFactor
             << " setpoints=" << result.setpoints << " recoveryRows=" << result.recoveryRows
             << " wetRecoveryRows=" << result.wetRecoveryRows
             << " controlOnly=" << (controlOnly && *controlOnly && result.accepted)
             << " fullHeat=" << result.fullHeatResidual << " direct=" << (direct && result.accepted) << '\n';
    return direct && result.accepted;
}
} // namespace coupled_solver

#ifdef VTSIMNX_TEST_REDUCED_JACOBIAN
#include "tests_cpp/reduced_jacobian_check.inc"
#endif
