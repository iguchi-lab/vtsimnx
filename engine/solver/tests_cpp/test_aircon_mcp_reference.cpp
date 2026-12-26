// #769 verification only: no changes to production solver or defaults.
#include "aircon/aircon_mcp_reference.h"
#include "aircon/aircon_mcp_thermal.h"
#include "aircon/heating_constraint.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_onoff.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/thermal_network.h"
#include "archenv/include/archenv.h"
#include <array>
#include <sstream>
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

using Eigen::MatrixXd;
using Eigen::VectorXd;
using AirconMcpReference::solve;
using AirconMcpReference::Result;
using AirconMcpReference::solveCoordinate;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
double maxAbs(const VectorXd& v) { return v.cwiseAbs().maxCoeff(); }
struct Check {
    double heatW = 0., loadW = 0., temperatureK = 0.;
    int iterations = 0, cases = 0;
    int coordinateCases = 0, coordinateNonconverged = 0, coordinateIterations = 0;
};
// Independent audit: use physical heat balance in original A and signed
// inequalities, not the solver's projection residual. A capacity of zero
// fixes that mode and therefore imposes no temperature inequality.
void audit(const MatrixXd& a, const VectorXd& b, const VectorXd& t,
           const VectorXd& q, const VectorXd& th, const VectorXd& tc,
           const VectorXd& hmax, const VectorXd& cmax, Check& stats) {
    constexpr double wtol = 1e-6, ktol = 1e-8;
    const double balance = maxAbs(a * t - b - q);
    require(balance <= wtol, "heat balance W");
    stats.heatW = std::max(stats.heatW, balance);
    for (Eigen::Index i = 0; i < q.size(); ++i) {
        const double h = std::max(q[i], 0.);
        const double c = std::max(-q[i], 0.);
        const auto checkMode = [&](double load, double cap, double f) {
            require(load >= -wtol && load <= cap + wtol, "capacity W");
            if (cap == 0.) return;
            if (load > wtol) require(f <= ktol, "wrong-direction load");
            if (load < cap - wtol) require(f >= -ktol, "unmet setting with spare capacity");
        };
        checkMode(h, hmax[i], t[i] - th[i]);
        checkMode(c, cmax[i], tc[i] - t[i]);
    }
}
void known(const MatrixXd& a, const VectorXd& expectedT, const VectorXd& expectedQ,
           const VectorXd& th, const VectorXd& tc, const VectorXd& hmax,
           const VectorXd& cmax, const VectorXd& initial, Check& stats) {
    const int n = static_cast<int>(a.rows());
    const auto lu = a.partialPivLu();
    const MatrixXd response = lu.solve(MatrixXd::Identity(n, n));
    const VectorXd b = a * expectedT - expectedQ;
    const VectorXd freeT = lu.solve(b);
    const Result result = solve(freeT, response, th, tc, hmax, cmax, initial);
    require(result.converged, "MCP known case nonconvergence");
    const VectorXd t = lu.solve(b + result.loadW);
    audit(a, b, t, result.loadW, th, tc, hmax, cmax, stats);
    const double dq = maxAbs(result.loadW - expectedQ);
    const double dt = maxAbs(t - expectedT);
    require(dq < 1e-5 && dt < 1e-8, "known solution mismatch");
    stats.loadW = std::max(stats.loadW, dq);
    stats.temperatureK = std::max(stats.temperatureK, dt);
    stats.iterations = std::max(stats.iterations, result.iterations);
    ++stats.cases;
    const Result coordinate = solveCoordinate(freeT, response, th, tc, hmax, cmax, initial);
    if (!coordinate.converged) {
        ++stats.coordinateNonconverged;
        return; // Record nonconvergence; do not extend the iteration limit or accept it.
    }
    const VectorXd ct = lu.solve(b + coordinate.loadW);
    audit(a, b, ct, coordinate.loadW, th, tc, hmax, cmax, stats);
    require(maxAbs(coordinate.loadW-expectedQ)<1e-5 && maxAbs(ct-expectedT)<1e-8,
            "coordinate known solution mismatch");
    ++stats.coordinateCases;
    stats.coordinateIterations=std::max(stats.coordinateIterations,coordinate.iterations);
}
void knownCases(Check& stats) {
    // One-room exact five states, boundary and disabled cases.
    const MatrixXd a = MatrixXd::Constant(1, 1, 200.);
    const VectorXd th = VectorXd::Constant(1,20.), tc = VectorXd::Constant(1,27.);
    const VectorXd h = VectorXd::Constant(1,1000.), c = VectorXd::Constant(1,800.);
    for (const auto& pair : {std::pair<double,double>{23.,0.}, {20.,400.}, {18.,1000.},
                             {27.,-500.}, {30.,-800.}, {20.,0.}, {27.,0.}, {20.,1000.}}) {
        for (double init : {-800.,0.,1000.})
            known(a, VectorXd::Constant(1,pair.first), VectorXd::Constant(1,pair.second),
                  th, tc, h, c, VectorXd::Constant(1,init), stats);
    }
    known(a, VectorXd::Constant(1,18.), VectorXd::Zero(1), th, tc,
          VectorXd::Zero(1), VectorXd::Zero(1), h, stats);
    // Both rooms would need heat in the all-off trial, but only A needs heat
    // in the simultaneous result (B is warmed by A).
    MatrixXd two(2,2); two << 300.,-100.,-100.,300.;
    VectorXd t(2), q(2);
    t << 20., 19.9+1./3.; q << 800./3.,0.;
    known(two, t, q, VectorXd::Constant(2,20.), VectorXd::Constant(2,27.),
          VectorXd::Constant(2,1000.), VectorXd::Constant(2,1000.),
          VectorXd::Zero(2), stats);
    // Backward-Euler capacity and a balanced directed advection ring.
    // For each matrix construct a known solution from chosen physical states,
    // then independently rebuild original heat balance and audit inequalities.
    std::mt19937 rng(769);
    std::uniform_real_distribution<double> u(0.,1.);
    for (int n : {2,4,8,16,32,64}) {
        for (double dt : {60.,300.,600.,3600.}) {
            for (int k = 0; k < 40; ++k) {
                MatrixXd m = MatrixXd::Zero(n,n);
                VectorXd hmax(n), cmax(n), ts(n), qs(n), start(n);
                for (int i=0; i<n; ++i) {
                    m(i,i) = 5.+195.*u(rng) + (1e4+9.9e5*u(rng))/dt;
                    hmax[i]=100.+4900.*u(rng); cmax[i]=100.+3900.*u(rng);
                    if (k%7==0 && i%3==0) hmax[i]=0.;
                    if (k%11==0 && i%3==1) cmax[i]=0.;
                    switch (rng()%5) {
                    case 0: ts[i]=20.-5.*u(rng); qs[i]=hmax[i]; break;
                    case 1: ts[i]=20.; qs[i]=hmax[i]*(.1+.8*u(rng)); break;
                    case 2: ts[i]=20.+7.*u(rng); qs[i]=0.; break;
                    case 3: ts[i]=27.; qs[i]=-cmax[i]*(.1+.8*u(rng)); break;
                    default: ts[i]=27.+5.*u(rng); qs[i]=-cmax[i]; break;
                    }
                    start[i]=-cmax[i]+(hmax[i]+cmax[i])*u(rng);
                }
                for (int i=0;i<n;++i) for (int j=i+1;j<n;++j) {
                    if ((rng()%4)==0) {
                        const double g=2.+198.*u(rng);
                        m(i,i)+=g; m(j,j)+=g; m(i,j)-=g; m(j,i)-=g;
                    }
                }
                if (k%2==0) for (int i=0;i<n;++i) {
                    const int j=(i+1)%n;
                    m(i,i)+=80.; m(j,i)-=80.;
                }
                known(m,ts,qs,VectorXd::Constant(n,20.),VectorXd::Constant(n,27.),
                      hmax,cmax,start,stats);
            }
        }
    }
    // Explicit failure rather than silently returning an invalid solution.
    const Result invalid = solve(th, MatrixXd::Zero(1,1), th, tc, h, c, h);
    require(!invalid.converged, "invalid response accepted");
    const Result exhausted = solve(VectorXd::Constant(1,18.), MatrixXd::Constant(1,1,.005),
                                   th, tc, h, c, VectorXd::Zero(1),1e-7,0);
    require(!exhausted.converged, "iteration limit accepted");
    require(!solveCoordinate(th, MatrixXd::Zero(1,1), th, tc, h, c, h).converged,
            "coordinate invalid response accepted");
    require(!solveCoordinate(VectorXd::Constant(1,18.), MatrixXd::Constant(1,1,.005),
                             th,tc,h,c,VectorXd::Zero(1),1e-7,0).converged,
            "coordinate iteration limit accepted");
}

// Exercise the actual production thermal assembly with non-collocated
// coil heat input B and room selection S, at strictly fixed circulation.
// This test alone does not implement an operational HVAC control path.
void assembledNetwork() {
    using namespace ThermalSolverLinearDirect::detail;
    constexpr double cpv = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR;
    const VectorXd th=VectorXd::Constant(2,20.), tc=VectorXd::Constant(2,27.);
    VectorXd h(2),c(2); h<<1200.,1500.; c<<800.,1100.;
    std::array<int,5> states{};
    int cases=0, catalogueCases=0, catalogueLimited=0, cataloguePartial=0;
    double catalogueT=0.,catalogueQ=0.;
    double maxBalance=0.,maxT=0.,maxQ=0.;
    double newtonMs=0., coordinateMs=0., directMs=0.;
    int thermalRhs=0;
    for (double outside : {-15.,0.,15.,22.,32.,45.}) {
        for (const std::array<double,2>& previous : {std::array<double,2>{17.,19.},
                {20.,28.},{29.,31.}}) for (double gain : {0.,300.,900.}) {
            const double oldWall=(previous[0]+previous[1])*.5;
            ThermalNetwork net;
            auto node=[&](const std::string& key,bool calc,double temp,const std::string& type="normal") {
                VertexProperties v{};v.key=key;v.type=type;v.calc_t=calc;v.current_t=temp;
                net.addNode(v);
            };
            node("out",false,outside);node("old0",false,previous[0]);node("old1",false,previous[1]);
            node("oldW",false,oldWall);node("R0",true,previous[0]);node("R1",true,previous[1]);
            node("W",true,oldWall,"layer");node("AC0",true,previous[0],"aircon");node("AC1",true,previous[1],"aircon");
            for (int i=0;i<2;++i) {
                const auto suffix=std::to_string(i);
                auto& ac=net.getNode("AC"+suffix);
                ac.in_node=ac.set_node="R"+suffix;
                ac.on=false;
            }
            net.getNode("R0").heat_source=gain;
            net.getNode("R1").heat_source=gain*.4;
            auto edge=[&](const std::string& a,const std::string& b,double k,bool adv,bool inlet=false) {
                EdgeProperties e{}; e.key=e.unique_id=a+"->"+b+(adv?":flow":":heat");e.source=a;e.target=b;
                e.type=adv?"advection":"conductance";e.current_enabled=true;
                e.is_aircon_inflow=inlet;
                if (adv) {e.flow_rate=k;e.advection_density_ratio=1.;}
                else {e.conductance=k;e.subtype="conduction";}
                net.addEdge(e);
            };
            edge("out","R0",50.,false);edge("out","R1",60.,false);
            edge("R0","W",100.,false);edge("R1","W",70.,false);
            edge("old0","R0",150.,false);edge("old1","R1",180.,false);edge("oldW","W",80.,false);
            edge("out","R0",.02,true);edge("R0","R1",.02,true);edge("R1","out",.02,true);
            edge("R0","AC0",.12,true,true);edge("AC0","R0",.12,true);
            edge("R1","AC1",.15,true,true);edge("AC1","R1",.15,true);
            // Fix distinct thermal-edge keys for the two outdoor transfers.
            // ThermalNetwork permits distinct branch records, including parallel edges.
            auto& graph=net.getGraph();
            DirectTSolverContext ctx;
            ensureThermalTopology(net,ctx);
            ctx.system.initWithPattern(ctx.topology.rowColsPattern);
            buildLinearSystemAbsoluteFast(graph,ctx.topology,
                computeCoeffSignatureBreakdown(graph,ctx.topology).enableSig,ctx.system);
            auto index=[&](const std::string& key) {
                return ctx.topology.vertexToParameterIndex[net.getKeyToVertex().at(key)];
            };
            const int n=static_cast<int>(ctx.system.b.size());
            require(n==5,"expected all-off room, wall and coil rows");
            require(std::none_of(ctx.system.unconstrainedRows.begin(),ctx.system.unconstrainedRows.end(),
                                 [](bool v){return v;}),"fixed flow must anchor every thermal row");
            // Non-symmetric physical coefficients from directed advection.
            const auto coeff=[&](int i,int j) {
                const auto& cols=ctx.system.colIndices[i];
                const auto it=std::find(cols.begin(),cols.end(),j);
                return it==cols.end()?0.:ctx.system.A[i][static_cast<size_t>(it-cols.begin())];
            };
            require(std::abs(coeff(index("R0"),index("R1"))-coeff(index("R1"),index("R0")))>1e-8,
                    "directed physical advection is nonsymmetric");
            const std::vector<AirconMcpReference::Control> controls{
                {index("AC0"),index("R0"),th[0],tc[0],h[0],c[0],0.},
                {index("AC1"),index("R1"),th[1],tc[1],h[1],c[1],0.}};
            SimulationConstants constants{};constants.timestep=3600;
            constants.temperatureCalc=true;constants.thermalTolerance=1e-6;
            if(cases==0) {
                DirectTSolverContext invalidFactor;
                std::ostringstream log;
                auto duplicate=controls;duplicate.push_back(controls.front());
                require(!AirconMcpReference::solveThermal(ctx.system,invalidFactor,duplicate,
                    AirconMcpReference::Method::Coordinate,constants,log).converged,
                    "duplicate controlled row rejected");
                auto moist=constants;moist.moistEnthalpyEnabled=true;
                require(!AirconMcpReference::solveThermal(ctx.system,invalidFactor,controls,
                    AirconMcpReference::Method::Newton,moist,log).converged,
                    "moist path explicitly excluded");
            }
            AirconMcpReference::ThermalResult result, coordinate;
            auto trial=[&](AirconMcpReference::Method method, double& elapsed) {
                DirectTSolverContext factor;
                std::ostringstream log;
                const auto begin=std::chrono::steady_clock::now();
                auto value=AirconMcpReference::solveThermal(ctx.system,factor,controls,method,constants,log);
                elapsed+=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-begin).count();
                require(value.converged,"MCP with existing sparse thermal factorization");
                require(value.thermalRhs==4,"one base, two response, one final RHS");
                thermalRhs+=value.thermalRhs;
                return value;
            };
            // Alternate order with separate fresh factorizations.
            if ((cases/2)%2==0) {
                result=trial(AirconMcpReference::Method::Newton,newtonMs);
                coordinate=trial(AirconMcpReference::Method::Coordinate,coordinateMs);
            } else {
                coordinate=trial(AirconMcpReference::Method::Coordinate,coordinateMs);
                result=trial(AirconMcpReference::Method::Newton,newtonMs);
            }
            const VectorXd q=result.control.loadW;
            const Eigen::Map<const VectorXd> T(result.temperatures.data(),n);
            const Eigen::Map<const VectorXd> Tc(coordinate.temperatures.data(),n);
            require(maxAbs(q-coordinate.control.loadW)<1e-5 &&
                    maxAbs(T-Tc)<1e-8,"assembled MCP matches coordinate update");
            const double r0=T[index("R0")],r1=T[index("R1")],w=T[index("W")];
            const double a0=T[index("AC0")],a1=T[index("AC1")];
            // Independently sum physical room, wall and coil heat flows.
            VectorXd balance(5);
            balance<<gain+50.*(outside-r0)+100.*(w-r0)+150.*(previous[0]-r0)+cpv*(.02*(outside-r0)+.12*(a0-r0)),
                     gain*.4+60.*(outside-r1)+70.*(w-r1)+180.*(previous[1]-r1)+cpv*(.02*(r0-r1)+.15*(a1-r1)),
                     100.*(r0-w)+70.*(r1-w)+80.*(oldWall-w),
                     q[0]+cpv*.12*(r0-a0),q[1]+cpv*.15*(r1-a1);
            maxBalance=std::max(maxBalance,maxAbs(balance));
            require(maxAbs(balance)<1e-6,"independent assembled-network heat balance");
            VectorXd roomT(2);roomT<<r0,r1;
            // Check the bounded control conditions independently of the projection.
            for(int i=0;i<2;++i) {
                const double heat=std::max(q[i],0.),cool=std::max(-q[i],0.);
                require(heat<=h[i]+1e-6 && cool<=c[i]+1e-6,"fixed sensible capacity");
                if(heat>1e-6) require(roomT[i]<=th[i]+1e-8,"no reverse heating");
                if(heat<h[i]-1e-6) require(roomT[i]>=th[i]-1e-8,"heating with spare capacity");
                if(cool>1e-6) require(roomT[i]>=tc[i]-1e-8,"no reverse cooling");
                if(cool<c[i]-1e-6) require(roomT[i]<=tc[i]+1e-8,"cooling with spare capacity");
                // Map all five MCP states into the actual existing thermal
                // boundary representation. Even at the ideal capacity limit
                // the unit stays ON; the accepted room T is the effective
                // setpoint and the original request is retained. The
                // production row replacement must recover the same load.
                const bool active=heat>1e-6||cool>1e-6;
                const bool partial=(heat>1e-6&&heat<h[i]-1e-6)||(cool>1e-6&&cool<c[i]-1e-6);
                auto& ac=net.getNode("AC"+std::to_string(i));
                ac.on=active;
                ac.current_mode=heat>1e-6?AirconRequestedMode::Heating:
                                cool>1e-6?AirconRequestedMode::Cooling:AirconRequestedMode::Off;
                ac.current_requested_pre_temp=cool>1e-6?tc[i]:th[i];
                ac.current_pre_temp=active&&!partial?roomT[i]:ac.current_requested_pre_temp;
                ac.aircon_control_state=!active?AirconControlState::Off:
                    (partial?AirconControlState::SetpointControlled:AirconControlState::CapacityLimited);
                ac.heat_source=0.;
                ++states[heat>1e-6?(partial?1:2):cool>1e-6?(partial?3:4):0];
            }
            for(bool condensed:{false,true}) {
                constants.useCondensedThermal=condensed;
                DirectTSolverContext reference;
                std::ostringstream log;
                const auto begin=std::chrono::steady_clock::now();
                ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net,constants,log,reference);
                directMs+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                require(net.getLastThermalConverged(),"existing direct/condensed thermal solve");
                for(int i=0;i<n;++i) {
                    const double delta=std::abs(graph[ctx.topology.parameterIndexToVertex[i]].current_t-T[i]);
                    maxT=std::max(maxT,delta);
                    require(delta<1e-8,"MCP vs production row replacement");
                }
                for(int i=0;i<2;++i) {
                    const auto& ac=net.getNode("AC"+std::to_string(i));
                    if(ac.on) {
                        maxQ=std::max(maxQ,std::abs(ac.required_heat_w-q[i]));
                        require(std::abs(ac.required_heat_w-q[i])<1e-5,"production required heat matches MCP");
                    }
                }
                ++cases;
            }
            // Compare the real CRIEPI direct-return capacity limiter with
            // the ideal MCP where the two are physically identical:
            // fixed density/circulation, no moisture, heating only.
            // Restore requested setpoints; do NOT pre-impose the MCP's
            // capacity-limited effective temperatures on the reference.
            if (q.minCoeff()>=-1e-6 && q.maxCoeff()>1e-6) {
                auto heatingControls=controls;
                for(int i=0;i<2;++i) {
                    auto& ac=net.getNode("AC"+std::to_string(i));
                    ac.model="CRIEPI";
                    auto& spec=ac.ac_spec["Q"]["heating"];
                    const int ratingKind=(cases/2+i)%3;
                    const char* key=ratingKind==0?"max":ratingKind==1?"rtd":"mid";
                    spec[key]=h[i]/1000.;
                    if(ratingKind==0) spec["rtd"]=h[i]/2000.;
                    if(ratingKind!=2) spec["mid"]=h[i]/4000.;
                    ac.initializeAirconSpec();
                    std::string source;
                    const auto rating=aircon::capacity::resolveMaxHeatCapacity(ac,OperationMode::Heating,source);
                    require(rating && std::abs(*rating-h[i])<1e-8 &&
                            source==std::string("Q.heating.")+key,"catalogue capacity priority");
                    heatingControls[i].heatMax=*rating;
                    heatingControls[i].coolMax=0.;
                }
                DirectTSolverContext mcpFactor;
                std::ostringstream mcpLog;
                const auto heatingMcp=AirconMcpReference::solveThermal(ctx.system,mcpFactor,heatingControls,
                    AirconMcpReference::Method::Coordinate,constants,mcpLog);
                require(heatingMcp.converged,"catalogue heating MCP");
                require(maxAbs(heatingMcp.control.loadW-q)<1e-5,"heating-only capacity matches signed MCP");
                for(bool condensed:{false,true}) {
                    for(int i=0;i<2;++i) {
                        auto& ac=net.getNode("AC"+std::to_string(i));
                        ac.on=heatingMcp.control.loadW[i]>1e-6;
                        ac.current_mode=ac.on?AirconRequestedMode::Heating:AirconRequestedMode::Off;
                        ac.current_requested_pre_temp=ac.current_pre_temp=th[i];
                        ac.aircon_control_state=ac.on?AirconControlState::SetpointControlled:AirconControlState::Off;
                        ac.heat_source=0.;
                        if(ac.on) require(aircon::capacity::heatingConstraintEnabled(ac),
                                          "production heating capacity path enabled");
                    }
                    constants.useCondensedThermal=condensed;
                    DirectTSolverContext reference;
                    std::ostringstream log;
                    ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net,constants,log,reference);
                    require(net.getLastThermalConverged(),"catalogue heating direct heat balance");
                    for(int i=0;i<n;++i) {
                        const double diff=std::abs(graph[ctx.topology.parameterIndexToVertex[i]].current_t-
                                                   heatingMcp.temperatures[i]);
                        catalogueT=std::max(catalogueT,diff);
                        require(diff<1e-8,"catalogue heating MCP vs actual direct solver temperature");
                    }
                    for(int i=0;i<2;++i) {
                        const auto& ac=net.getNode("AC"+std::to_string(i));
                        if(!ac.on) continue;
                        const double load=heatingMcp.control.loadW[i];
                        const double diff=std::abs(ac.required_heat_w-load);
                        catalogueQ=std::max(catalogueQ,diff);
                        require(diff<1e-5,"catalogue heating MCP vs actual direct solver load");
                        if(net.getNode("R"+std::to_string(i)).current_t<th[i]-1e-8) {
                            require(ac.aircon_control_state==AirconControlState::CapacityLimited,
                                    "actual capacity-limited state");
                            ++catalogueLimited;
                        } else {
                            require(ac.aircon_control_state==AirconControlState::SetpointControlled,
                                    "actual partial heating state");
                            ++cataloguePartial;
                        }
                    }
                    ++catalogueCases;
                }
            }
        }
    }
    require(catalogueCases>0 && catalogueLimited>0 && cataloguePartial>0,
            "catalogue heating must exercise real partial and limited states");
    std::cout<<"catalogue_heating_cases="<<catalogueCases<<" limited="<<catalogueLimited
             <<" partial="<<cataloguePartial<<" max_T_diff_K="<<catalogueT
             <<" max_load_diff_W="<<catalogueQ<<"\n";
    require(std::all_of(states.begin(),states.end(),[](int n){return n>0;}),"all five MCP states exercised");
    std::cout<<"assembled_cases="<<cases<<" max_balance_W="<<maxBalance
             <<" max_T_diff_K="<<maxT<<" max_load_diff_W="<<maxQ<<" states=";
    for(int count:states) std::cout<<count<<",";
    std::cout<<" thermal_rhs="<<thermalRhs<<" newton_total_ms="<<newtonMs
             <<" coordinate_total_ms="<<coordinateMs<<" existing_row_solve_total_ms="<<directMs<<"\n";
}


// Check the physical distinction at the same sensible load. A fixed
// catalogue watt value cannot serve as the sensible MCP cooling bound.
void wetCapacityCounterexample() {
    VertexProperties unit{};
    unit.type="aircon"; unit.model="CRIEPI";
    unit.ac_spec["Q"]["cooling"]["max"]=1.2;
    unit.ac_spec["latent_method"]="rh95";
    unit.initializeAirconSpec();
    std::string source;
    const auto rating=aircon::capacity::resolveMaxHeatCapacity(unit,OperationMode::Cooling,source);
    require(rating && *rating==1200., "wet cooling catalogue limit");
    const double flow=.12;
    const double mass=archenv::DENSITY_DRY_AIR*flow;
    AirconValidationData data{};
    data.indoorTemp=27.;
    constexpr double sensible=900.;
    data.airconTemp=data.indoorTemp-sensible/(mass*archenv::SPECIFIC_HEAT_AIR);
    auto total=[&](double x) {
        data.indoorX=x;
        const auto coil=aircon::latent::estimateLatentProcess(data,OperationMode::Cooling,
            sensible,flow,unit,true);
        const double watts=aircon::latent::totalHeatCapacity(coil);
        const double independent=mass*(archenv::total_enthalpy_from_x(data.indoorTemp,x)-
                                       archenv::total_enthalpy_from_x(data.airconTemp,coil.supplyX));
        require(std::abs(watts-independent)<1e-6,"wet coil independent energy balance");
        require(std::abs(coil.condensationRateKgPerS-mass*(x-coil.supplyX))<1e-12,
                "wet coil independent water balance");
        return watts;
    };
    const double dry=total(.002), wet=total(.018);
    require(dry<*rating && wet>*rating && sensible<*rating,
            "fixed sensible capacity must not substitute for wet catalogue limit");
    std::cout<<"cooling_capacity_counterexample_sensible_W="<<sensible
             <<" dry_total_W="<<dry<<" wet_total_W="<<wet<<" rating_W="<<*rating<<"\n";
}


 // Single active direct-return cooling coil, with sensible thermal
 // balance but physical total-capacity bound. The room heat balance is
 // analytic; solve its scalar complementarity condition independently
 // of the production setpoint-response/bracket implementation.
// Fixed-flow cooling. q >= 0 is sensible power. An active coil must
// reach either the requested load or the total (wet) capacity first.
// The existing deadband selects zero demand before projection.
template<class Total>
double projectedCooling(double demand, double limit, Total total) {
    if (demand <= aircon::onoff::kLoadDeadbandW) return 0.;
    auto residual = [&](double q) {
        return std::min(q, std::max(q-demand, total(q)-limit));
    };
    double lo=0., hi=demand;
    if (residual(hi)<=0.) return hi;
    for (int i=0; i<40; ++i) {
        const double mid=(lo+hi)*.5;
        if (residual(mid)>0.) hi=mid; else lo=mid;
    }
    return lo;
}

// A constrained return changes the neighbouring room's required supply.
// Verify the coupled room equations independently of the active-set decision.
void pairedPhysicalCoils() {
    for (bool moist : {false, true}) for (bool reverse : {false, true}) for (int scenario : {0, 1, 2, 3, 4}) {
        const bool floor = scenario == 1;
        const double inletX = scenario == 3 ? .020 : .012;
        ThermalNetwork net;
        auto node = [&](std::string key, bool ac, double temperature, bool calc) {
            VertexProperties v{};
            v.key = key; v.type = ac ? "aircon" : "normal"; v.current_t = temperature;
            v.calc_t = calc; v.current_x = inletX;
            net.addNode(v);
        };
        node("out", false, 34., false);
        for (int n : {0, 1}) {
            const auto id = std::to_string(reverse ? 1-n : n);
            node("R"+id, false, 26., true);
            node("AC"+id, true, 26., true);
        }
        auto edge = [&](std::string from, std::string to, double ua, bool inlet = false) {
            EdgeProperties e{};
            e.key = e.unique_id = from+"->"+to; e.source = from; e.target = to;
            e.current_enabled = true;
            if (ua > 0.) {
                e.type = "conductance"; e.subtype = "conduction"; e.conductance = ua;
            } else {
                e.type = "advection"; e.flow_rate = .12; e.advection_density_ratio = 1.;
                e.is_aircon_inflow = inlet;
            }
            net.addEdge(e);
        };
        for (int n : {0, 1}) {
            const auto id = std::to_string(n);
            auto& ac = net.getNode("AC"+id);
            ac.model = "RAC"; ac.in_node = ac.set_node = "R"+id; ac.on = true;
            ac.current_mode = AirconRequestedMode::Cooling;
            ac.control_mode = AirconControlMode::TemperaturePriority;
            ac.current_requested_pre_temp = ac.current_pre_temp = 26.;
            ac.aircon_control_state = AirconControlState::SetpointControlled;
            ac.ac_spec["Q"]["cooling"]["max"] = (n && scenario >= 2) ? .6 : (n || floor ? 5. : 1.2);
            ac.ac_spec["latent_method"] = "bf"; ac.ac_spec["bf"] = .15;
            ac.ac_spec["bf_reference_flow_rate"] = .12;
            ac.min_coil_temperature = !n && floor ? 19. : 4.;
            ac.initializeAirconSpec();
            edge("out","R"+id,scenario == 4 && n ? .05 : 100.); edge("R"+id,"AC"+id,0.,true); edge("AC"+id,"R"+id,0.);
        }
        net.getNode("R0").heat_source = 800.;
        edge("R0","R1",25.);
        SimulationConstants c{};
        c.temperatureCalc = c.humidityCalc = c.moistureCouplingEnabled = true;
        c.moistEnthalpyEnabled = moist;
        c.timestep = 3600; c.thermalTolerance = 1e-6;
        ThermalSolverLinearDirect::detail::DirectTSolverContext ctx;
        std::ostringstream logs;
        ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net,c,logs,ctx);
        require(net.getLastThermalConverged(),"coupled coil convergence");
        const double t = net.getNode("R0").current_t, other = net.getNode("R1").current_t;
        const auto& ac = net.getNode("AC0");
        const auto& peer = net.getNode("AC1");
        if (scenario == 4) {
            require(std::abs(t-26.) < 1e-7 && std::abs(other-26.) < 1e-7 &&
                    ac.aircon_control_state == AirconControlState::SetpointControlled &&
                    ac.current_x == inletX && peer.current_x == inletX,
                    "stop candidate must defer the whole fleet without changing moisture");
            continue;
        }
        require(t > 26. && (scenario >= 2 ? other > 26. : std::abs(other-26.) < 1e-7),
                "active rooms and unmet temperatures");
        require((peer.aircon_control_state == AirconControlState::CapacityLimited) == (scenario >= 2),
                "second coil state");
        require(ac.aircon_control_state == AirconControlState::CapacityLimited,"active coil bound");
        const double mass = .12 * archenv::DENSITY_DRY_AIR;
        const double g = mass * archenv::SPECIFIC_HEAT_AIR;
        auto duty = [&](double room, const VertexProperties& coil) {
            if (!moist) return g * (room-coil.current_t);
            return mass * (archenv::total_enthalpy_from_x(room,inletX)-
                           archenv::total_enthalpy_from_x(coil.current_t,coil.current_x));
        };
        require(std::abs(800.+100.*(34.-t)+25.*(other-t)-duty(t,ac)) < 1e-5 &&
                std::abs(100.*(34.-other)+25.*(t-other)-duty(other,peer)) < 1e-5,
                "both room heat balances");
        const double peerW = mass*(archenv::total_enthalpy_from_x(other,inletX)-
            archenv::total_enthalpy_from_x(peer.current_t,peer.current_x));
        if (scenario >= 2) require(std::abs(peerW-599.99) < 1e-5,"second total duty");
        require(std::abs(peer.aircon_moisture_removal_kg_s-mass*(inletX-peer.current_x)) < 1e-10,
                "second water balance");
        AirconValidationData d{};
        d.indoorTemp=t; d.indoorX=inletX; d.airconTemp=ac.current_t;
        const auto loads=aircon::latent::estimateLatentProcess(d,OperationMode::Cooling,
            g*(t-ac.current_t),.12,ac,true);
        const double watts=mass*(archenv::total_enthalpy_from_x(t,inletX)-
            archenv::total_enthalpy_from_x(ac.current_t,ac.current_x));
        require(std::abs(watts-aircon::latent::totalHeatCapacity(loads)) < 1e-5 &&
                std::abs(ac.aircon_moisture_removal_kg_s-mass*(inletX-ac.current_x)) < 1e-10,
                "paired coil energy and water");
        if (scenario == 3)
            require(ac.aircon_moisture_removal_kg_s > 0., "wet active coil must condense");
        require(floor ? std::abs(loads.coilTemp-19.) < 1e-5 : std::abs(watts-1199.99) < 1e-5,
                "binding coil temperature or total duty");
    }
}

void coolingCatalogueMcp() {
    using State = AirconControlState;
    using aircon::capacity::bisectFeasibleBoundary;
    for (double direction : {-1., 1.}) {
        const auto feasible = [direction](double t) { return direction * (t - 20.) <= 3.1234; };
        const double t = bisectFeasibleBoundary(20., 20. + direction * 10., feasible, 32, 1e-3);
        require(feasible(t) && !feasible(t + direction * 1e-3), "retain feasible temperature endpoint");
        require(bisectFeasibleBoundary(20., 20. + direction * 10., feasible, 1, 1e-3) == 20.,
                "respect boundary iteration budget");
    }
    using aircon::capacity::dutyState;
    require(dutyState(1.,1.,10.,100.)==State::Off,"lower bound equality");
    require(dutyState(80.,1.,100.,100.)==State::SetpointControlled,"upper equality");
    require(dutyState(1.,1.,101.,100.)==State::Off,"latent alone cannot start the fan");
    require(dutyState(1.,1.,100.,100.,.1)==State::Off,"bound trial still needs sensible demand");
    require(dutyState(1.,1.,100.,100.,0.)==State::SetpointControlled,"release before retesting demand");
    require(dutyState(1.01,1.,99.,100.,.1)==State::CapacityLimited,"positive unmet keeps upper row");
    require(dutyState(80.,1.,101.,100.)==State::CapacityLimited,"latent binds first");
    for (double sign : {-1.,1.}) {
        for (double delta : {-.1,0.,.1}) {
            const double unmet=sign*delta;
            require(dutyState(100.,1.,100.,100.,unmet)==
                    (unmet>0.?State::CapacityLimited:State::SetpointControlled),
                    "release capacity on reaching setpoint");
        }
    }
    constexpr double u=100., flow=.12, target=27.;
    for (double w : {-1.,0.,1.,499.,500.,501.,1200.}) {
        const double q=aircon::capacity::projectDuty(w,1000.,[](double x){return x<=500.;});
        require(std::abs(q-std::clamp(w,0.,500.))<1e-7,"projected outlet constraint");
    }
    const double mass=archenv::DENSITY_DRY_AIR*flow,k=mass*archenv::SPECIFIC_HEAT_AIR;
    int cases=0, capped=0, partial=0, wet=0;
    double maxT=0.,maxQ=0.,maxEnergy=0.,maxWater=0.;
    for(const std::string model:{"CRIEPI","RAC"})
        for(double outdoor:{30.,34.}) for(double gain:{0.,500.})
        for(double x:{.002,.010,.018}) {
            ThermalNetwork net;
            auto add=[&](const char* key,const char* type,double t,bool calc) {
                VertexProperties v{};v.key=key;v.type=type;v.current_t=t;v.calc_t=calc;
                v.current_x=x;net.addNode(v);
            };
            add("out","normal",outdoor,false);add("R","normal",target,true);
            add("AC","aircon",target,true);
            net.getNode("R").heat_source=gain;
            auto& ac=net.getNode("AC");
            ac.model=model;ac.in_node=ac.set_node="R";ac.on=true;
            ac.current_mode=AirconRequestedMode::Cooling;
            ac.current_requested_pre_temp=ac.current_pre_temp=target;
            ac.aircon_control_state=AirconControlState::SetpointControlled;
            ac.ac_spec["Q"]["cooling"]["max"]=1.2;
            ac.ac_spec["latent_method"]="rh95";
            ac.initializeAirconSpec();
            auto edge=[&](const char* from,const char* to,bool adv,bool inlet=false) {
                EdgeProperties e{};e.key=e.unique_id=std::string(from)+"->"+to;
                e.source=from;e.target=to;e.type=adv?"advection":"conductance";
                e.current_enabled=true;
                if(adv) {e.flow_rate=flow;e.advection_density_ratio=1.;e.is_aircon_inflow=inlet;}
                else {e.conductance=u;e.subtype="conduction";}
                net.addEdge(e);
            };
            edge("out","R",false);edge("R","AC",true,true);edge("AC","R",true);
            std::string source;
            const auto rating=aircon::capacity::resolveMaxHeatCapacity(ac,OperationMode::Cooling,source);
            require(rating && *rating==1200.,"catalogue cooling bound");
            const double freeT=outdoor+gain/u, demand=u*(freeT-target);
            // Retain the existing direct cooling safety allowance, not a
            // new equipment rating or a relaxed physical threshold.
            const double limit=*rating-.01;
            auto room=[&](double q){return freeT-q/u;};
            auto supply=[&](double q){return room(q)-q/k;};
            auto coil=[&](double q) {
                AirconValidationData data{};
                data.indoorTemp=room(q);data.airconTemp=supply(q);data.indoorX=x;
                return aircon::latent::estimateLatentProcess(data,OperationMode::Cooling,q,flow,ac,true);
            };
            auto feasible=[&](double q) {
                const auto loads=coil(q);
                return supply(q)>=5. && aircon::latent::totalHeatCapacity(loads)<=limit;
            };
            auto totalAt=[&](double q) { return aircon::latent::totalHeatCapacity(coil(q)); };
            for (double w : {-1.,0.,.999999,1.,1.000001,5.}) {
                const auto control=aircon::onoff::decide(AirconRequestedMode::Cooling,
                    true,target,target,1e-6,true,-w);
                const double trial=aircon::capacity::projectDuty(w,limit,feasible,aircon::onoff::kLoadDeadbandW);
                require(trial==projectedCooling(w,limit,totalAt),"stop projection vs MCP");
                require((trial>0.)==control.shouldBeOn && trial==(w>1.?w:0.),
                        "cooling projection vs running-unit stop boundary");
            }
            require(feasible(0.),"feasible zero cooling");
            const double q=aircon::capacity::projectDuty(demand,limit,feasible);
            require(std::abs(projectedCooling(demand,limit,totalAt)-q)<1e-6,
                    "projected cooling vs independent capacity search");
            const auto loads=coil(q);
            const double total=aircon::latent::totalHeatCapacity(loads);
            const double independent=mass*(archenv::total_enthalpy_from_x(room(q),x)-
                archenv::total_enthalpy_from_x(supply(q),loads.supplyX));
            maxEnergy=std::max(maxEnergy,std::abs(independent-total));
            maxWater=std::max(maxWater,std::abs(loads.condensationRateKgPerS-mass*(x-loads.supplyX)));
            require(std::abs(independent-total)<1e-6 &&
                    std::abs(loads.condensationRateKgPerS-mass*(x-loads.supplyX))<1e-12,
                    "independent wet coil energy and water");
            require(std::abs(gain+u*(outdoor-room(q))+k*(supply(q)-room(q)))<1e-6,
                    "independent sensible room heat balance");
            if(q<demand-1e-6) {require(std::abs(total-limit)<1e-6,"MCP bound binding");++capped;}
            else {require(std::abs(room(q)-target)<1e-8,"MCP setpoint holding");++partial;}
            if(loads.condensationRateKgPerS>1e-8) ++wet;
            for(bool condensed:{false,true}) {
                ac.current_requested_pre_temp=ac.current_pre_temp=target;
                ac.aircon_control_state=AirconControlState::SetpointControlled;
                ac.current_x=x;
                SimulationConstants c{};c.temperatureCalc=c.humidityCalc=c.moistureCouplingEnabled=true;
                c.timestep=3600;c.thermalTolerance=1e-6;c.useCondensedThermal=condensed;
                ThermalSolverLinearDirect::detail::DirectTSolverContext ctx;
                std::ostringstream logs;
                ThermalSolverLinearDirect::solveTemperaturesLinearDirect(net,c,logs,ctx);
                require(net.getLastThermalConverged(),"actual direct cooling capacity heat balance");
                const double dT=std::max(std::abs(net.getNode("R").current_t-room(q)),
                                          std::abs(ac.current_t-supply(q)));
                const double dQ=std::abs(ac.required_heat_w+q);
                maxT=std::max(maxT,dT);maxQ=std::max(maxQ,dQ);
                require(dT<1e-8 && dQ<1e-5,"actual direct cooling vs scalar total-capacity MCP");
                require(ac.aircon_control_state==(q<demand-1e-6?
                    AirconControlState::CapacityLimited:AirconControlState::SetpointControlled),
                    "actual cooling control state");
                ++cases;
            }
        }
    require(capped>0 && partial>0 && wet>0,"actual cooling states exercised");
    std::cout<<"catalogue_cooling_cases="<<cases<<" capped="<<capped<<" partial="<<partial
             <<" wet="<<wet<<" max_T_diff_K="<<maxT<<" max_load_diff_W="<<maxQ
             <<" max_coil_balance_W="<<maxEnergy<<" max_water_balance_kg_s="<<maxWater<<"\n";
}

// 13 rooms / 78 wall layers / four non-collocated coils, with balanced
// fixed circulation and directional ventilation. This is synthetic, NOT the
// Tokyo standard-house input. Run independent thermal histories, 408+8760
// steps, with production assembly and cached numerical factors on both paths.
void fixedNetworkAnnual() {
    using namespace ThermalSolverLinearDirect::detail;
    using namespace AirconMcpReference;
    constexpr int rooms=13, layers=6, units=4, warmup=408, hours=8760;
    constexpr double cpv=archenv::DENSITY_DRY_AIR*archenv::SPECIFIC_HEAT_AIR;
    ThermalNetwork net;
    auto node=[&](const std::string& key,bool calc,const std::string& type="normal") {
        VertexProperties v{};v.key=key;v.type=type;v.calc_t=calc;v.current_t=23.;
        net.addNode(v);
    };
    auto room=[](int i){return "room"+std::to_string(i);};
    auto wall=[](int i,int j){return "wall"+std::to_string(i)+"_"+std::to_string(j);};
    auto coil=[](int i){return "coil"+std::to_string(i);};
    auto edge=[&](const std::string& from,const std::string& to,double value,bool flow=false,bool inlet=false) {
        EdgeProperties e{};e.key=e.unique_id=from+"->"+to+(flow?":flow":":heat");
        e.source=from;e.target=to;e.type=flow?"advection":"conductance";e.current_enabled=true;
        e.is_aircon_inflow=inlet;
        if(flow){e.flow_rate=value;e.advection_density_ratio=1.;}
        else{e.conductance=value;e.subtype="conduction";}
        net.addEdge(e);
    };
    node("out",false);
    std::vector<std::string> stored;
    for(int i=0;i<rooms;++i) {
        node(room(i),true);node("old_"+room(i),false);stored.push_back(room(i));
        for(int j=0;j<layers;++j) {
            node(wall(i,j),true,"layer");node("old_"+wall(i,j),false);
            stored.push_back(wall(i,j));
        }
    }
    for(int i=0;i<units;++i) {
        node(coil(i),true,"aircon");
        auto& ac=net.getNode(coil(i));ac.in_node=ac.set_node=room(i*3);ac.on=false;
    }
    for(int i=0;i<rooms;++i) {
        edge("old_"+room(i),room(i),95.+7.*i);
        edge(room(i),wall(i,0),100.+3.*i);
        for(int j=0;j<layers;++j) {
            edge("old_"+wall(i,j),wall(i,j),50.+8.*j);
            if(j+1<layers)edge(wall(i,j),wall(i,j+1),45.+5.*j);
        }
        edge(wall(i,layers-1),"out",80.+2.*i);
        if(i+1<rooms){edge(room(i),room(i+1),22.);edge(room(i),room(i+1),.018,true);}
    }
    edge("out",room(0),.018,true);edge(room(rooms-1),"out",.018,true);
    for(int i=0;i<units;++i) {
        const double flow=.12+.015*i;
        edge(room(i*3),coil(i),flow,true,true);edge(coil(i),room(i*3),flow,true);
    }
    auto& graph=net.getGraph();
    DirectTSolverContext assembly;
    ensureThermalTopology(net,assembly);
    fillFixedRowAirconVertex(graph,assembly.topology);
    assembly.system.initWithPattern(assembly.topology.rowColsPattern);
    const auto sig=computeCoeffSignatureBreakdown(graph,assembly.topology).enableSig;
    auto index=[&](const std::string& key){return assembly.topology.vertexToParameterIndex[net.getKeyToVertex().at(key)];};
    const int n=static_cast<int>(assembly.system.b.size());
    require(n==rooms*(1+layers)+units,"expected 95 sparse heat rows");
    struct History {
        std::vector<double> t;
        VectorXd q=VectorXd::Zero(4), heat=VectorXd::Zero(4), cool=VectorXd::Zero(4);
        double ms=0.;
        int maxIterations=0;
    };
    std::array<History,2> history;
    for(auto& h:history)h.t.assign(n,23.);
    std::array<DirectTSolverContext,2> factor;
    const std::array<Method,2> methods{Method::Newton,Method::Coordinate};
    SimulationConstants constants{};constants.timestep=3600;
    constants.temperatureCalc=true;constants.thermalTolerance=1e-6;
    std::ostringstream log;
    double worstHeat=0.,worstT=0.,worstQ=0.;
    const double pi=std::acos(-1.);
    for(int k=-warmup;k<hours;++k) {
        const double outside=15.+15.*std::sin(2.*pi*(k-2400)/hours)
                               +4.*std::sin(2.*pi*(k-8)/24.);
        const double sun=std::max(0.,std::sin(2.*pi*(k-6)/24.));
        for(int pass=0;pass<2;++pass) {
            const int m=((k+warmup)%2==0)?pass:1-pass;
            auto& h=history[m];
            net.getNode("out").current_t=outside;
            for(const auto& key:stored)net.getNode("old_"+key).current_t=h.t[index(key)];
            for(int i=0;i<rooms;++i)net.getNode(room(i)).heat_source=80.+8.*i+(120.+10.*i)*sun;
            std::vector<Control> controls;
            for(int i=0;i<units;++i) {
                const bool off=i==2&&((k%24+24)%24<6);
                controls.push_back({index(coil(i)),index(room(i*3)),20.,27.,
                                    off?0.:1200.+100.*i,off?0.:1000.+100.*i,h.q[i]});
            }
            log.str("");log.clear();
            const auto begin=std::chrono::steady_clock::now();
            buildLinearSystemAbsoluteFast(graph,assembly.topology,sig,assembly.system);
            const auto result=solveThermal(assembly.system,factor[m],controls,methods[m],constants,log);
            h.ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            require(result.converged,"sparse annual MCP nonconvergence");
            require(result.thermalRhs==units+2,"sparse annual RHS count");
            h.maxIterations=std::max(h.maxIterations,result.control.iterations);
            // Sum physical fluxes independently of the matrix, in W. The
            // advective contribution uses balanced incoming dry-air flows.
            VectorXd balance=VectorXd::Zero(n);
            const auto ti=[&](Vertex v) {
                const int row=assembly.topology.vertexToParameterIndex[v];
                return row<0?graph[v].current_t:result.temperatures[row];
            };
            for(int i=0;i<n;++i)
                balance[i]=graph[assembly.topology.parameterIndexToVertex[i]].heat_source;
            for(auto e:graph.edges()) {
                const Vertex a=graph.source(e),b=graph.target(e);
                const int ia=assembly.topology.vertexToParameterIndex[a],ib=assembly.topology.vertexToParameterIndex[b];
                const auto& ep=graph[e];
                if(ep.type=="advection") {
                    if(ib>=0)balance[ib]+=cpv*ep.flow_rate*(ti(a)-ti(b));
                } else {
                    const double q=ep.conductance*(ti(a)-ti(b));
                    if(ia>=0)balance[ia]-=q;
                    if(ib>=0)balance[ib]+=q;
                }
            }
            for(int i=0;i<units;++i) {
                const auto& u=controls[i];const double q=result.control.loadW[i];
                balance[u.coilRow]+=q;
                const double t=result.temperatures[u.roomRow];
                const double qh=std::max(q,0.),qc=std::max(-q,0.);
                require(qh<=u.heatMax+1e-6&&qc<=u.coolMax+1e-6,"annual ideal sensible capacity");
                if(qh>1e-6)require(t<=u.heatSet+1e-8,"annual wrong heating direction");
                if(qh<u.heatMax-1e-6)require(t>=u.heatSet-1e-8,"annual spare heating");
                if(qc>1e-6)require(t>=u.coolSet-1e-8,"annual wrong cooling direction");
                if(qc<u.coolMax-1e-6)require(t<=u.coolSet+1e-8,"annual spare cooling");
            }
            worstHeat=std::max(worstHeat,maxAbs(balance));
            require(maxAbs(balance)<1e-6,"sparse annual independent heat balance");
            h.t=result.temperatures;h.q=result.control.loadW;
            if(k>=0){h.heat+=h.q.cwiseMax(0.)/1000.;h.cool+=(-h.q).cwiseMax(0.)/1000.;}
        }
        const Eigen::Map<const VectorXd> tn(history[0].t.data(),n),tc(history[1].t.data(),n);
        worstT=std::max(worstT,maxAbs(tn-tc));worstQ=std::max(worstQ,maxAbs(history[0].q-history[1].q));
        require(worstT<1e-8&&worstQ<1e-5,"sparse annual method difference");
    }
    std::cout<<"sparse_synthetic_annual rooms="<<rooms<<" rows="<<n<<" warmup="<<warmup
             <<" hours="<<hours<<" max_heat_balance_W="<<worstHeat<<" max_T_diff_K="<<worstT
             <<" max_load_diff_W="<<worstQ
             <<" max_annual_load_diff_kWh="<<std::max(maxAbs(history[0].heat-history[1].heat),
                                                     maxAbs(history[0].cool-history[1].cool))
             <<" heat_kWh="<<history[0].heat.sum()<<" cool_kWh="<<history[0].cool.sum()
             <<" newton_assembly_and_solve_ms="<<history[0].ms
             <<" coordinate_assembly_and_solve_ms="<<history[1].ms
             <<" newton_max_iterations="<<history[0].maxIterations
             <<" coordinate_max_iterations="<<history[1].maxIterations
             <<" newton_pattern_rebuild="<<factor[0].stats.patternRebuild
             <<" coordinate_pattern_rebuild="<<factor[1].stats.patternRebuild<<"\n";
}

void annual() {
    constexpr int n=4, hours=8760, warmup=408;
    const VectorXd th=VectorXd::Constant(n,20.), tc=VectorXd::Constant(n,27.);
    VectorXd h(n), c(n), ua(n), storage(n);
    h << 900.,1200.,600.,1400.; c << 700.,1000.,600.,900.;
    ua << 100.,140.,70.,160.; storage << 100.,180.,80.,250.; // C/dt [W/K]
    MatrixXd a=MatrixXd((ua+storage).asDiagonal());
    for (int i=0;i<n-1;++i) {
        const double g=60.+20.*i;
        a(i,i)+=g; a(i+1,i+1)+=g; a(i,i+1)-=g; a(i+1,i)-=g;
    }
    const auto lu=a.partialPivLu();
    const MatrixXd m=lu.solve(MatrixXd::Identity(n,n));
    VectorXd t=VectorXd::Constant(n,23.), tr=t, q=VectorXd::Zero(n), qr=q;
    VectorXd heating=VectorXd::Zero(n), cooling=heating, refHeating=heating, refCooling=heating;
    double maxT=0.,maxQ=0.,ms=0.,refMs=0.;
    long steps=0, maxIter=0, off=0, partial=0, capped=0;
    Check stats;
    const double pi=std::acos(-1.);
    for (int k=-warmup;k<hours;++k) {
        // Synthetic weather only, not Tokyo weather/standard-house input.
        const double ambient=15.+15.*std::sin(2.*pi*(k-2400)/hours)
                                  +4.*std::sin(2.*pi*(k-8)/24.);
        const double solar=std::max(0.,std::sin(2.*pi*(k-6)/24.));
        VectorXd gain(n);
        gain << 100.+400.*solar,50.+150.*solar,80.+250.*solar,120.+100.*solar;
        VectorXd hc=h, cc=c;
        if ((k%24+24)%24<6) { hc[2]=0.;cc[2]=0.; } // scheduled OFF
        const VectorXd b=ua*ambient+gain+storage.cwiseProduct(t);
        const VectorXd br=ua*ambient+gain+storage.cwiseProduct(tr);
        const VectorXd freeT=lu.solve(b), freeR=lu.solve(br);
        const auto start=std::chrono::steady_clock::now();
        const Result result=solve(freeT,m,th,tc,hc,cc,q);
        const auto mid=std::chrono::steady_clock::now();
        const Result coordinate=solveCoordinate(freeR,m,th,tc,hc,cc,qr);
        require(coordinate.converged,"annual coordinate nonconvergence");
        qr=coordinate.loadW;
        const auto end=std::chrono::steady_clock::now();
        require(result.converged,"annual nonconvergence");
        q=result.loadW;
        t=lu.solve(b+q); tr=lu.solve(br+qr);
        audit(a,b,t,q,th,tc,hc,cc,stats);
        audit(a,br,tr,qr,th,tc,hc,cc,stats);
        if(k<0) continue;
        maxT=std::max(maxT,maxAbs(t-tr)); maxQ=std::max(maxQ,maxAbs(q-qr));
        require(maxT<1e-8 && maxQ<1e-5,"annual reference difference");
        heating+=q.cwiseMax(0.)/1000.; cooling+=(-q).cwiseMax(0.)/1000.;
        refHeating+=qr.cwiseMax(0.)/1000.; refCooling+=(-qr).cwiseMax(0.)/1000.;
        ms+=std::chrono::duration<double,std::milli>(mid-start).count();
        refMs+=std::chrono::duration<double,std::milli>(end-mid).count();
        steps+=result.iterations;maxIter=std::max(maxIter,long(result.iterations));
        for(int i=0;i<n;++i) {
            if(std::abs(q[i])<1e-6) ++off;
            else if(std::abs(q[i]-hc[i])<1e-6 || std::abs(q[i]+cc[i])<1e-6) ++capped;
            else ++partial;
        }
    }
    std::cout<<"synthetic_annual hours="<<hours<<" warmup="<<warmup
             <<" max_T_diff_K="<<maxT<<" max_load_diff_W="<<maxQ
             <<" max_heat_balance_W="<<stats.heatW
             <<" heating_kWh="<<heating.sum()<<" cooling_kWh="<<cooling.sum()
             <<" max_annual_load_diff_kWh="<<std::max(maxAbs(heating-refHeating),maxAbs(cooling-refCooling))
             <<" iterations_mean="<<double(steps)/hours<<" max="<<maxIter
             <<" off="<<off<<" partial="<<partial<<" capped="<<capped
             <<" mcp_control_ms="<<ms<<" coordinate_reference_ms="<<refMs<<"\n";
}
} // namespace

int main() {
    try {
        std::cout<<std::setprecision(12);
        Check s;
        knownCases(s);
        std::cout<<"known_cases="<<s.cases<<" max_T_diff_K="<<s.temperatureK
                 <<" max_load_diff_W="<<s.loadW<<" max_heat_balance_W="<<s.heatW
                 <<" max_iterations="<<s.iterations
                 <<" coordinate_converged="<<s.coordinateCases
                 <<" coordinate_nonconverged="<<s.coordinateNonconverged
                 <<" coordinate_max_iterations="<<s.coordinateIterations<<"\n";
        assembledNetwork();
        wetCapacityCounterexample();
        coolingCatalogueMcp();
        pairedPhysicalCoils();
        annual();
        fixedNetworkAnnual();
    } catch(const std::exception& e) {
        std::cerr<<"MCP reference failure: "<<e.what()<<"\n";
        return 1;
    }
    return 0;
}
