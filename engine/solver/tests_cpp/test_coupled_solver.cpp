#include "core/coupling_options.h"
#include "core/coupled_solver.h"
#include "core/coupled_newton.h"
#include "core/people.h"
#include "core/humidity/reduced_coil_water.h"
#include "core/humidity/material_phase.h"
#include "reduced_jacobian_check.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_latent.h"
#include "core/coupled_assembly.h"
#include "core/humidity/humidity_coupling.h"
#include "core/ventilation/flow_curve_runtime.h"
#include "core/ventilation/pressure_solver.h"
#include "core/ventilation/pressure_components.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include <algorithm>
#include <array>
#include <Eigen/Dense>
#include <cstdlib>
#include "core/newton_rac_trial.h"
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace coupled_solver;
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void testReducedNewton() {
    // A low-airflow trial alternated on the LD heat row while mass was settled.
    Eigen::Vector3d priorResidual(1e-9, 2.41216, 0.1), nextResidual(9e-10, -2.29579, -1.);
    check(newton::reversesDominantRow(priorResidual.tail(2),nextResidual.tail(2)), "damp oscillating heat balance");
    nextResidual[1] = -0.5 * priorResidual[1];
    check(!newton::reversesDominantRow(priorResidual.tail(2),nextResidual.tail(2)), "allow halved heat residual");
    nextResidual[1] = 2.2;
    check(!newton::reversesDominantRow(priorResidual.tail(2),nextResidual.tail(2)), "ignore reversal on smaller row");
    Eigen::MatrixXd jac(2,2);
    Eigen::VectorXd r(2);
    jac << 0., 2., 1., 3.;
    r << -4., -7.;
    const auto d = newton::direction(jac,r);
    check(d.size()==2 && (jac*d+r).norm()<1e-14, "pivoted Newton direction");
    jac << 1., 0., 0., 1e-14;
    r << -1., -2e-14;
    check(newton::direction(jac,r).isApprox(d), "small pivot with full rank");
    jac << 1., 2., 2., 4.;
    check(newton::direction(jac,r).size()==0, "singular Jacobian");
    Eigen::MatrixXd singular=Eigen::MatrixXd::Zero(2,2);
    singular(0,0)=1.;
    Eigen::VectorXd residual(2); residual<<1.,1.;
    const auto recovery=newton::recoveryDirection(singular,residual);
    check(recovery.size()==2 && recovery[0]==-1. && recovery[1]==0. &&
          (singular*recovery+residual).norm()<residual.norm(),
          "rank deficient candidate direction reduces but does not solve residual");
    const auto damped=newton::recoveryDirection(singular,residual,true);
    check(damped.size()==2 && damped[0]>-1. && damped[0]<0. && damped[1]==0. &&
          (singular*damped+residual).norm()<residual.norm(),
          "damping bounds the trial and leaves the null direction unchanged");
    Eigen::MatrixXd scaled=Eigen::MatrixXd::Zero(2,2);
    scaled(0,0)=1e-18; scaled(1,1)=1e18;
    residual<<1e-18,1e18;
    check(newton::fullRank(scaled) && !newton::fullRank(singular),
          "rank gate is invariant to equation units but rejects missing rows");
    const auto exactScaled=newton::direction(scaled,residual);
    check(exactScaled.size()==2 && exactScaled.isApprox(Eigen::VectorXd::Constant(2,-1.)),
          "scaled Newton solves both physical equations");
    const auto scaledStep=newton::recoveryDirection(scaled,residual);
    check(scaledStep.size()==2 && scaledStep.isApprox(Eigen::VectorXd::Constant(2,-1.)),
          "scaled equivalent system retains both directions");


    Eigen::VectorXd y(3);
    y << 0., 0., 23.;
    check(newton::backtrack(y,d,[](const auto& z,double scale) { return z[0] <= .5 && scale <= .5; }) &&
          y[0]==.5 && y[1]==1. && y[2]==23., "pressure step keeps temperature fixed");
    Eigen::VectorXd relaxed = Eigen::VectorXd::Zero(2);
    check(newton::backtrack(relaxed,d,[](const auto&,double alpha) { return alpha<=.25; },.25) &&
          relaxed.isApprox(.25*d), "configured step bound applies to the whole Newton direction");
    check(!newton::sufficientDecrease(1.,.9999,1.) &&
          newton::sufficientDecrease(1.,.9999,.0625) &&
          newton::sufficientDecrease(1.,.9,1.),
          "Newton backtracking requires proportional decrease");
    const auto before = y;
    int probes = 0;
    check(!newton::backtrack(y,d,[&](auto& z,double) {
        ++probes;
        check(z[2]==23., "reset fixed variables before every projection");
        z[2] = -100.;
        return false;
    }) && probes==17 && y==before, "rejected projections leave state unchanged");
}

EdgeProperties edge(std::string kind, std::string from, std::string to, double height) {
    EdgeProperties e{};
    e.type = kind;
    e.source = from;
    e.target = to;
    e.key = e.unique_id = from + "-" + to + kind + std::to_string(height);
    e.h_from = e.h_to = height;
    e.current_enabled = true;
    e.alpha = 0.65;
    e.area = 0.014;
    e.a = 0.009;
    e.n = 1.5;
    e.p_max = 45;
    e.p1 = 15;
    e.q_max = 0.018;
    e.q1 = 0.012;
    e.k_total = 2.;
    return e;
}

#include "branch_fd_cases.inc"

void volumeDutyDerivatives(SimulationConstants c) {
    // Compare the assembled gradient with the independent scalar control
    // law, including the hydrostatic pressure change at both fan ports.
    auto fan = edge("fan","A","B",1.7);
    fan.h_to=.35;
    fan.p_max_rated=100.; fan.p1_rated=40.; fan.q_max_rated=.3; fan.q1_rated=.18;
    for (bool moist : {false,true}) for (bool fixed : {false,true}) {
        c.ventilationMoistDensity=moist;
        ventilation::flow_curve::applySimulationTuning(c);
        fan.has_prescribed_vol=fixed;
        fan.current_vol=.16;
        for (double outlet : {13.,36.}) {
            const std::array<double,4> point{5.,26.,outlet,.79};
            const auto flow=[&](const auto& y) {
                return branchFlow(fan,y[0],0.,y[1],y[2],.016,.009,y[3]);
            };
            const auto scalar=[&](const auto& y) {
                return thermal_moist_air::signedSensibleHeatW(y[1],.016,y[2],.009,flow(y).volume,false);
            };
            const auto f=flow(point);
            const auto q=volumeSensibleDuty(f,fan,point[1],point[2],.016,.009);
            check(f.volume>0. && std::abs(q.watts-scalar(point))<1e-9,"PT sensible demand");
            const double jac[]={q.dPressure,q.dInletT,q.dOutletT,q.dSpeed};
            for (int j=0;j<4;++j) {
                constexpr double h=1.e-5;
                auto plus=point,minus=point;
                plus[j]+=h; minus[j]-=h;
                const double fd=(scalar(plus)-scalar(minus))/(2.*h);
                check(std::abs(jac[j]-fd)<1e-6+1e-7*std::abs(fd),"PT volume duty derivative");
            }
        }
    }
}

void derivatives() {
    for (std::string kind : {"simple_opening","gap","fan","pressure_loss"}) {
        auto e = edge(kind,"A","B",1.7);
        for (double dp : {-55.,-30.,-9.,1.}) {
            const double ps = dp + 1.7 * archenv::GRAVITY * (calculateDensity(26)-calculateDensity(9));
            const auto f = branchFlow(e,ps,0,26,9);
            auto mass = [&](double p,double s,double t) { return branchFlow(e,p,0,s,t).mass; };
            constexpr double h = 1e-5;
            const auto close = [&](double x,double y) {
                check(std::abs(x-y) < 1e-8 + 1e-5*std::abs(y),kind+" derivative at "+std::to_string(dp));
            };
            close(f.dp,(mass(ps+h,26,9)-mass(ps-h,26,9))/(2*h));
            close(f.ts,(mass(ps,26+h,9)-mass(ps,26-h,9))/(2*h));
            close(f.tt,(mass(ps,26,9+h)-mass(ps,26,9-h))/(2*h));
        }
        e.current_enabled = false;
        check(branchFlow(e,5,0,20,10).mass == 0., "disabled");
        e.current_enabled = true;
        e.current_vol = 0.031;
        e.vol = {e.current_vol};
        const auto fixed = branchFlow(e,-8,0,26,9);
        check(fixed.dp == 0 && fixed.ts == 0 && fixed.tt == 0 &&
              fixed.volume == e.current_vol, "fixed volume override");
    }
    auto fan = edge("fan","A","B",0);
    check(branchFlow(fan,-55,0,20,20).volume < 1e-8, "fan shutoff");
    check(branchFlow(fan,-9,0,20,20).volume > 0, "fan opposite pressure");
    fan.p_max_rated=100.; fan.q_max_rated=.3; fan.q1_rated=.18;
    for (double knee : {0.,40.,100.}) for (double pressure : {-2.,5.,20.,37.}) {
        fan.p1_rated=knee;
        auto sample=[&](double speed) {
            const auto trial=branchFlow(fan,-pressure,0.,20.,20.,0.,0.,speed);
            auto accepted=fan;
            aircon::airflow::applyFanAffinity(accepted,speed);
            const auto applied=branchFlow(accepted,-pressure,0.,20.,20.);
            check(trial.mass==applied.mass && trial.dp==applied.dp &&
                  fan.q_max==.018 && fan.p_max==45., "trial and committed fan curve");
            return trial;
        };
        constexpr double h=1e-6;
        const auto rated=sample(1.);
        check(std::abs(rated.speed-(rated.mass-sample(1.-h).mass)/h)<2e-6,
              "rated speed uses the running one-sided derivative");
        check(sample(1.+h).speed==0. && sample(1.+h).mass==rated.mass,
              "no speed sensitivity above the rated limit");
        const auto high=sample(.6+h), low=sample(.6-h);
        check(std::abs(sample(.6).speed-(high.mass-low.mass)/(2*h))<1e-8,
              "fan affinity speed derivative including degenerate segments");
    }
    for (std::string kind : {"gap","simple_opening"}) {
        auto e = edge(kind,"A","B",0);
        double h = ventilation::flow_curve::pressureLinearLimitPa()*0.1;
        for (double z : {-h,h}) {
            auto f = branchFlow(e,z,0,20,20);
            check(std::abs(f.mass/z-f.dp) < 1e-8*std::abs(f.dp),"linear region");
        }
    }
}

// The humidity derivatives are prerequisites for the future nonlinear
// reduced water block. Production moist-density PTX remains disabled.
void humidityDensityDerivatives(SimulationConstants constants) {
    using namespace ventilation;
    constants.ventilationMassBalance = true;
    constants.ventilationMoistDensity = true;
    for (bool upwind : {false,true}) {
        constants.ventilationOpeningDensityRho0 = !upwind;
        flow_curve::applySimulationTuning(constants);
        for (std::string kind : {"simple_opening","gap","fan","pressure_loss"}) {
            auto e = edge(kind,"A","B",1.7);
            e.h_to = .35;
            constexpr double ts=26.,tt=9.,xs=.016,xt=.004,eps=.622;
            const double rho_s=calculateDensity(ts)/(1.+xs/eps);
            const double rho_t=calculateDensity(tt)/(1.+xt/eps);
            const double head=archenv::GRAVITY*(e.h_from*rho_s*(1.+xs)-e.h_to*rho_t*(1.+xt));
            for (double z : {-55.,-30.,-9.,1.,6.}) {
                const double ps=z+head;
                const auto f=branchFlow(e,ps,0.,ts,tt,xs,xt);
                auto m=[&](double a,double b,double c,double d,double q) {
                    return branchFlow(e,a,0.,b,c,d,q).mass;
                };
                constexpr double ht=1e-5,hx=1e-7;
                const auto close=[&](double a,double b,const char* field) {
                    check(std::abs(a-b)<1e-8+1e-5*std::abs(b),
                          std::string("moist density ")+field+" "+kind+" dp="+std::to_string(z));
                };
                close(f.dp,(m(ps+ht,ts,tt,xs,xt)-m(ps-ht,ts,tt,xs,xt))/(2*ht),"P");
                close(f.ts,(m(ps,ts+ht,tt,xs,xt)-m(ps,ts-ht,tt,xs,xt))/(2*ht),"Ts");
                close(f.tt,(m(ps,ts,tt+ht,xs,xt)-m(ps,ts,tt-ht,xs,xt))/(2*ht),"Tt");
                close(f.xs,(m(ps,ts,tt,xs+hx,xt)-m(ps,ts,tt,xs-hx,xt))/(2*hx),"Xs");
                close(f.xt,(m(ps,ts,tt,xs,xt+hx)-m(ps,ts,tt,xs,xt-hx))/(2*hx),"Xt");
                close(f.mass,f.volume*(f.volume>=0.?rho_s:rho_t),"dry_air_mass");
            }
            e.current_enabled=false;
            auto off=branchFlow(e,5.,0.,ts,tt,xs,xt);
            check(off.mass==0. && off.ts==0. && off.tt==0. && off.xs==0. && off.xt==0.,"disabled moist density branch");
            e.current_enabled=true;
            e.current_vol=.03;
            e.vol={e.current_vol};
            const auto fixed=branchFlow(e,-8.,0.,ts,tt,xs,xt);
            check(fixed.ts==0. && fixed.tt==0. && fixed.xs==0. && fixed.xt==0. &&
                  fixed.mass==archenv::DENSITY_DRY_AIR*e.current_vol,
                  "standard-volume fixed flow has no density derivative");
            // In legacy dry mode, the same X changes have no mass effect.
            flow_curve::runtimeTuning().moistDensity=false;
            const auto dry=branchFlow(e,-8.,0.,ts,tt,xs,xt);
            check(dry.xs==0. && dry.xt==0.,"dry density preserves zero X partials");
            flow_curve::runtimeTuning().moistDensity=true;
        }
    }
    constants.ventilationMoistDensity=false;
    flow_curve::applySimulationTuning(constants);
}

// Independently assemble a complete three-unknown passive P/T/X residual.
// The heat row here is conservative (outgoing minus incoming enthalpy);
// at dry-air balance it agrees with the incoming-only thermal equation.
// This is a test-local prototype, not activation of the production PTX path.
void coupledMoistDensityAnalyticJacobian() {
    using V=Eigen::Vector3d;
    using M=Eigen::Matrix3d;
    constexpr double L=2500800.,cp=1006.,cv=1846.,storage=36.,K=30.,Q=100.;
    for (bool upwind : {false,true}) for (double dt : {60.,3600.})
        for (bool reverseHumidity : {false,true}) {
            SimulationConstants constants{};
            constants.ventilationMassBalance=true;
            constants.ventilationMoistDensity=true;
            constants.ventilationOpeningDensityRho0=!upwind;
            ventilation::flow_curve::applySimulationTuning(constants);
            auto a=edge("gap","A","R",.3),b=edge("simple_opening","R","B",1.7);
            a.h_to=1.1;b.h_to=.2;
            const double ta=25.,tb=15.,xa=reverseHumidity?.004:.012;
            const double xb=reverseHumidity?.012:.004,tn=21.,xn=.008;
            auto h=[&](double t,double x){return cp*t+(L+cv*t)*x;};
            auto evaluate=[&](const V& z,M* jac) {
                const double p=z[0],t=z[1],x=z[2];
                const auto in=branchFlow(a,30.,p,ta,t,xa,x);
                const auto out=branchFlow(b,p,-30.,t,tb,x,xb);
                check(in.mass>0. && out.mass>0.,"test stays in the fixed-flow-sign region");
                const V di(-in.dp,in.tt,in.xt),doo(out.dp,out.ts,out.xs);
                const double ht=h(t,x),ha=h(ta,xa);
                const V dh(0.,cp+cv*x,L+cv*t);
                if(jac) {
                    jac->row(0)=(doo-di).transpose();
                    jac->row(1)=(x*doo-xa*di+V(0.,0.,storage/dt+out.mass)).transpose();
                    jac->row(2)=(ht*doo-ha*di+out.mass*dh+V(0.,storage/dt*(cp+cv*x)+K,
                                                                            storage/dt*(L+cv*t))).transpose();
                }
                return V(out.mass-in.mass,
                         storage/dt*(x-xn)+out.mass*x-in.mass*xa,
                         storage/dt*(ht-h(tn,xn))+K*(t-tb)+out.mass*ht-in.mass*ha-Q);
            };
            V y(0.,tn,xn);
            auto norm=[](const V& r) {return std::max({std::abs(r[0])/1e-9,std::abs(r[1])/1e-10,std::abs(r[2])/1e-5});};
            bool converged=false;
            for(int it=0;it<20;++it) {
                M j;
                const V r=evaluate(y,&j);
                for(int k=0;k<3;++k) {
                    const double step=k==2?1e-7:1e-5;
                    V hi=y,lo=y;hi[k]+=step;lo[k]-=step;
                    const V diff=(evaluate(hi,nullptr)-evaluate(lo,nullptr))/(2.*step);
                    for(int i=0;i<3;++i)
                        check(std::abs(j(i,k)-diff[i])<1e-7+1e-5*std::abs(diff[i]),
                              "full conservative P/T/X finite-difference Jacobian");
                }
                if(norm(r)<=1.) {converged=true;break;}
                const V delta=j.fullPivLu().solve(-r);
                // Physical monotone norm line search. Small test network has
                // positive forward flow throughout the accepted Newton steps.
                bool accepted=false;
                for(double alpha=1.;alpha>=1./1024.;alpha*=.5) {
                    const V next=y+alpha*delta;
                    if(next[0]<=-20. || next[0]>=20. || next[2]<=0. || next[2]>=.02) continue;
                    if(norm(evaluate(next,nullptr))<norm(r)) {y=next;accepted=true;break;}
                }
                check(accepted,"test-local moist density Newton descent");
            }
            check(converged && y[2]>std::min(xa,xn) && y[2]<std::max(xa,xn),
                  "test-local full P/T/X convergence and water maximum principle");
        }
    ventilation::flow_curve::resetRuntimeTuningToDefaults();
}

std::array<double,4> run(SimulationConstants c, Method method, double wind, bool fan,
                         bool alternateInitialState = false) {
    std::vector<VertexProperties> nodes;
    for (std::string key : {"A","B","L","R"}) {
        VertexProperties v{};
        v.key = key;
        v.type = "normal";
        v.calc_p = v.calc_t = key=="A" || key=="B";
        v.current_t = v.calc_t ? (alternateInitialState ? 24 : 21) : 8;
        v.current_p = key=="L" ? wind : key=="R" ? -wind :
            alternateInitialState ? (key=="A" ? .5 : -.5) : 0.;
        nodes.push_back(v);
    }
    std::vector<EdgeProperties> flows = {
        edge("gap","A","L",0.2),edge("simple_opening","A","L",2.6),
        edge("gap","B","R",0.2),edge("simple_opening","B","R",2.6),
        edge("simple_opening","A","B",0.3),edge("simple_opening","A","B",2.4)};
    if (fan) flows.push_back(edge("fan","B","R",0.));
    auto a = edge("conductance","A","L",0);
    auto b = edge("conductance","B","R",0);
    a.conductance = 140;
    b.conductance = 190;
    nodes[0].heat_source = 1850.;
    nodes[1].heat_source = 2100.;
    VentilationNetwork vent;
    ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,{a,b},flows,c,logs);
    auto off = c;
    off.humidityCalc = true;
    check(!predict(vent,thermal,off,Method::DirectNewton).accepted &&
          vent.getNode("A").current_t == nodes[0].current_t &&
          thermal.getNode("A").current_t == nodes[0].current_t,
          "unsupported case must leave state unchanged");
    auto r = predict(vent,thermal,c,method);
    std::cout << "mass=" << c.ventilationMassBalance << " wind=" << wind
              << " fan=" << fan << " method=" << static_cast<int>(method)
              << " it=" << r.iterations << " eval=" << r.evaluations
              << " massErr=" << r.massResidual
              << " heatErr=" << r.heatResidual << std::endl;
    check(r.accepted && r.massResidual <= 1e-9 && r.heatResidual <= 1e-5, "joint balance");
    const auto& graph = vent.getGraph();
    for (auto e : graph.edges()) {
        const auto& a = graph[graph.source(e)];
        const auto& b = graph[graph.target(e)];
        const auto f = branchFlow(graph[e],a.current_p,b.current_p,a.current_t,b.current_t);
        check(graph[e].flow_rate == f.volume && graph[e].advection_density_ratio == f.ratio &&
              std::abs(archenv::DENSITY_DRY_AIR * graph[e].advection_density_ratio *
                       graph[e].flow_rate - f.mass) < 1e-13,
              "accepted flow and density must match final iterate");
    }
    check(thermal.getNode("A").current_t == vent.getNode("A").current_t &&
          thermal.getNode("B").current_t == vent.getNode("B").current_t &&
          r.fullHeatResidual <= 1e-5, "committed thermal state and full heat balance");
    return {vent.getNode("A").current_p,vent.getNode("B").current_p,
            vent.getNode("A").current_t,vent.getNode("B").current_t};
}

std::array<double,4> mixed(SimulationConstants c, Method method, bool condense) {
    std::vector<VertexProperties> nodes;
    for (std::string key : {"U","O","W","P","B","A"}) {
        VertexProperties v{};
        v.key = key;
        v.type = condense && key=="W" ? "layer" : "normal";
        v.calc_p = key=="A" || key=="P";
        v.calc_t = key!="P" && key!="O";
        v.current_t = key=="O" ? 8 : 21;
        v.current_p = key=="O" ? -2 : key=="B" ? 2 : 0;
        v.heat_source = key=="A" ? 950 : key=="B" ? 700 : 0;
        nodes.push_back(v);
    }
    std::vector<EdgeProperties> flows = {edge("gap","A","O",0),edge("gap","P","A",0),
        edge("gap","B","P",0),edge("gap","B","A",0)};
    std::vector<EdgeProperties> heat = {edge("conductance","A","W",0),
        edge("conductance","W","O",0),edge("conductance","W","U",0),
        edge("conductance","B","O",0)};
    for (auto& e : heat) e.conductance = 150;
    VentilationNetwork vent;
    ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,heat,flows,c,logs);
    auto solve = [&](bool reuse, bool hit=false) {
        auto r = predict(vent,thermal,c,method);
        check(r.pressures==2 && r.temperatures==(condense?3:4) && r.walls==int(condense),
              "independent unknown counts");
        check(r.accepted && r.fullHeatResidual<=1e-5 && r.massResidual<=1e-9,
              "mixed balance");
        check(r.reusedAssembly==hit,"assembly invalidation");
        check(r.reusedWallFactor==reuse,"wall factor invalidation");
        check(vent.getNode("P").current_t==21 && vent.getNode("B").current_p==2,
              "fixed values");
        check(vent.getLastPressureConverged() &&
              thermal.getNode("A").current_t==vent.getNode("A").current_t &&
              std::abs(thermal.getNode("W").current_t-thermal.getNode("U").current_t)<1e-6,
              "direct state and wall recovery");
        check(ThermalSolverLinearDirect::validateCurrentState(thermal,c,1e-6,logs),
              "independent final heat check");
        return vent.getNode("A").current_t;
    };
    const double start = solve(false);
    thermal.getNode("W").heat_source += 500;
    const double changed = solve(condense,true);
    check(changed > start,"wall load not refreshed");
    auto& g = thermal.getGraph();
    const auto& edges = g.edges();
    for (auto it=edges.begin(); it!=edges.end(); ++it)
        if (g[*it].type=="conductance") g[*it].conductance *= 1.5;
    const double finalT = solve(false);
    check(finalT < changed,"conductance not refreshed");
    coupled_solver::test::checkReducedJacobian(vent,thermal,c);
    const auto oldFlows = vent.collectFlowRateValues();
    const auto oldT = thermal.getNode("W").current_t;
    thermal.getNode("W").heat_source = 1e10;
    check(!predict(vent,thermal,c,method).accepted &&
          thermal.getNode("W").current_t==oldT && vent.collectFlowRateValues()==oldFlows &&
          vent.getNode("A").current_t==finalT,"rejected candidate leaked");
    return {start, changed, finalT, vent.getNode("P").current_p};
}

void unbalancedMixer(SimulationConstants c, bool coil) {
    // Initially both branches flow out of this storage-free mixer. At
    // pressure balance the outdoor stream anchors its temperature.
    std::vector<VertexProperties> nodes;
    for (std::string key : {"OA","AC","R"}) {
        VertexProperties v{};
        v.key = key;
        v.type = key == "AC" && coil ? "aircon" : "normal";
        v.calc_p = v.calc_t = key == "AC";
        v.current_p = key == "AC" ? 3. : key == "OA" ? 2. : 0.;
        v.current_t = key == "OA" ? 12. : 20.;
        v.on = false;
        nodes.push_back(v);
    }
    std::vector<EdgeProperties> flows{edge("gap","OA","AC",0), edge("gap","AC","R",0)};
    VentilationNetwork vent;
    ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,{},flows,c,logs);
    const auto r = predict(vent,thermal,c,Method::CoupledNewton);
    check(r.accepted && r.massResidual <= 1e-9 && r.fullHeatResidual <= 1e-5 &&
          std::abs(thermal.getNode("AC").current_t - 12.) < 1e-5,
          "restore inflow before solving the unanchored mixer temperature");
}

// A pressure datum is arbitrary in a closed balanced component. Its
// replacement equation must never hide a nonzero physical mass residual.
void floatingPressure(SimulationConstants c, bool balanced) {
    std::vector<VertexProperties> nodes;
    for (std::string key : {"OA","A","B"}) {
        VertexProperties v{};
        v.key=key; v.type="normal"; v.calc_p=v.calc_t=key!="OA";
        v.current_p=key=="A" ? 4. : key=="B" ? 1. : 0.;
        v.current_t=20.;
        nodes.push_back(v);
    }
    auto inlet=edge("fixed_flow","OA","A",0.);
    auto outlet=edge("fixed_flow","B","OA",0.);
    inlet.has_prescribed_vol=outlet.has_prescribed_vol=true;
    inlet.current_vol=.02; outlet.current_vol=balanced ? .02 : .019;
    auto gap=edge("gap","A","B",0.);
    auto wallA=edge("conductance","OA","A",0.);
    auto wallB=edge("conductance","OA","B",0.);
    wallA.conductance=wallB.conductance=20.;
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    const std::vector<EdgeProperties> flows{inlet,gap,outlet};
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,{wallA,wallB},flows,c,logs);
    const auto r=predict(vent,thermal,c,Method::CoupledNewton);
    check(r.accepted==balanced,"floating pressure must retain all mass rows");
    check(vent.getNode("A").current_p==4.,"floating pressure datum");
    if (balanced) {
        check(r.massResidual<=1e-9 && r.fullHeatResidual<=1e-5,"floating pressure physical balances");
        for (auto e : vent.getGraph().edges())
            check(std::abs(vent.getGraph()[e].flow_rate-.02)<1e-9,"floating component flow");
    } else check(vent.getNode("B").current_p==1.,"rejected floating trial is atomic");
}

void hvac(SimulationConstants c) {
    std::vector<VertexProperties> nodes;
    for (std::string key : {"OA","R","AC","SA","EA"}) {
        VertexProperties v{};
        v.key = key;
        v.type = key=="SA" ? "hrv" : key=="AC" ? "aircon" : "normal";
        v.current_t = key=="OA" ? 10 : 19;
        v.current_x = key=="OA" ? .002 : .008;
        v.calc_t = key=="R" || key=="AC";
        v.calc_p = key=="R";
        v.current_p = 0;
        if (key=="SA" || key=="AC") {
            v.outside_node="OA";
            v.in_node=v.set_node="R";
        }
        if (key=="SA")
            v.ac_spec={{"eta_t",.6},{"eta_x",.5},{"recovery","total"},{"exhaust_node","EA"}};
        if (key=="AC") {
            v.on=true;
            v.current_pre_temp=20.;
        }
        nodes.push_back(v);
    }
    std::vector<EdgeProperties> flows;
    for (auto pair : {"OA-SA","SA-R","R-EA","EA-OA","R-AC","AC-R"}) {
        std::string key(pair);
        auto e=edge("fixed_flow",key.substr(0,key.find('-')),key.substr(key.find('-')+1),0);
        e.current_vol = key.find("AC")==std::string::npos ? .02 : .2;
        e.has_prescribed_vol=true;
        flows.push_back(e);
    }
    flows.push_back(edge("gap","R","OA",0));
    auto wall=edge("conductance","R","OA",0);
    wall.conductance=100;
    VentilationNetwork vent;
    ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,{wall},flows,c,logs);
    auto& ac=thermal.getNode("AC");
    ac.on=true;
    ac.model="RAC";
    ac.current_mode=AirconRequestedMode::Heating;
    ac.ac_spec = nlohmann::json::parse(R"({"Q":{"heating":{"max":2.0},"cooling":{"max":2.0}}})");
    ac.initializeAirconSpec();
    ac.current_pre_temp=20.;
    c.humidityCalc=true;
    // 自動選択は解法だけを変更する。明示モードは対象判定より先に読む。
    auto policy = c;
    for (int dt : {0, 30, 59, 60, 3600, 3601, 7200}) {
        policy.timestep = dt;
        const char* selected = selectedMode(vent, thermal, policy);
        if (dt > 0)
            check(TrialMode(selected).automatic(), "positive time step uses automatic HVAC");
        else
            check(!selected, "invalid time step rejected");
    }
    policy = c;
    policy.moistEnthalpyEnabled = true;
    const char* moistDefault = selectedMode(vent, thermal, policy);
    check(moistDefault && std::string(moistDefault) == "newton_moist_coupled", "explicit enthalpy selects PTX");
    setenv("VTSIMNX_BETA_COUPLING", "auto_hvac", 1);
    check(TrialMode(selectedMode(vent, thermal, policy)).moist(),
          "automatic selection retains the required water rows");
    check(TrialMode(selectedMode(vent, thermal, c)).automatic(),
          "automatic sensible HVAC keeps PT selection");
    unsetenv("VTSIMNX_BETA_COUPLING");
    const auto savedMode=ac.current_mode;
    const auto savedState=ac.aircon_control_state;
    ac.current_mode=AirconRequestedMode::Cooling;
    ac.aircon_control_state=AirconControlState::CapacityLimited;
    for (auto control : {AirconControlMode::TemperaturePriority,
                         AirconControlMode::HumidityPriority,
                         AirconControlMode::TemperatureHumidity}) {
        ac.control_mode=control;
        check(TrialMode(selectedMode(vent,thermal,c)).automatic() && eligibleMoistState(thermal),
              "direct fixed circulation remains eligible with unknown pressure and cooling limit");
    }
    ac.control_mode=AirconControlMode::TemperaturePriority;
    const bool savedOn=ac.on;
    ac.on=false;
    ac.current_mode=AirconRequestedMode::Auto;
    ac.aircon_control_state=AirconControlState::Off;
    check(eligibleMoistState(thermal),"inactive AUTO has the same passive water rows");
    ac.on=savedOn;
    ac.current_mode=savedMode;
    ac.aircon_control_state=savedState;
    for (const char* name : {"", "0", "sequential_hvac", "unknown"}) {
        setenv("VTSIMNX_BETA_COUPLING", name, 1);
        const char* selected = selectedMode(vent, thermal, policy);
        check(selected && std::string(selected) == name, "explicit mode takes precedence");
        bool refresh = true;
        const char* reason = "unchanged";
        check(!tryPrediction(vent, thermal, c, logs, TrialMode(selected), &reason, false, &refresh) && refresh &&
              std::string(reason) == "unchanged", "no trial or bookkeeping changes for sequential path");
    }
    unsetenv("VTSIMNX_BETA_COUPLING");
    setenv("VTSIMNX_BETA_COUPLING","newton_hvac",1);
    bool ok=tryPrediction(vent,thermal,c,logs,TrialMode(selectedMode(vent,thermal,c)));
    unsetenv("VTSIMNX_BETA_COUPLING");
    check(ok && std::abs(thermal.getNode("R").current_t-20)<1e-7 &&
          ac.current_t>20 && ac.required_heat_w>1000,"controlled room load");
    check(std::abs(thermal.getNode("SA").current_t-16)<1e-7 &&
          std::abs(thermal.getNode("EA").current_t-14)<1e-7 &&
          std::abs(thermal.getNode("SA").current_x-.005)<1e-10,"recovery boundaries");
    check(vent.getNode("SA").current_t == thermal.getNode("SA").current_t,
          "ventilation received updated HRV temperature");
    // Exercise both auxiliary HRV rows and the RAC setpoint away from gap reversal.
    const double originalPressure=vent.getNode("R").current_p;
    vent.getNode("R").current_p=.5;
    coupled_solver::test::checkReducedJacobian(vent,thermal,c);
    vent.getNode("R").current_p=originalPressure;
    const double load = ac.required_heat_w;
    const double balance = thermal.getLastThermalMaxBalance();
    // No sequential solve has run. The neutral endpoint must use the
    // accepted flows, with the HRV supply fixed at its current boundary.
    const double outlet = ac.current_t, roomBefore = thermal.getNode("R").current_t;
    const auto neutral = ThermalSolverLinearDirect::racNeutralTemperature(thermal, "AC", c, logs);
    check(neutral && *neutral > 10. && *neutral < 16., "Newton zero-load endpoint");
    check(ac.current_t == outlet && thermal.getNode("R").current_t == roomBefore &&
          ac.required_heat_w == load && thermal.getLastThermalMaxBalance() == balance,
          "neutral trial preserves the accepted Newton state");
    check(ThermalSolverLinearDirect::validateCurrentState(thermal,c,1e-6,logs) &&
          ac.required_heat_w == load && thermal.getLastThermalMaxBalance() == balance,
          "Newton handoff agrees with independent thermal postprocessing");
    auto& g = thermal.getGraph();
    auto e = *g.edges().begin();
    for (auto branch : g.edges())
        if (g[branch].type=="conductance") e=branch;
    const double active = ac.current_t;
    g[e].current_enabled = false;
    auto disabled = predict(vent,thermal,c,Method::CoupledNewton);
    check(disabled.accepted && !disabled.reusedAssembly && ac.current_t < active,
          "disable conductance");
    g[e].current_enabled = true;
    check(!predict(vent,thermal,c,Method::CoupledNewton).reusedAssembly,"reenable conductance");
    thermal.getNode("OA").current_t = vent.getNode("OA").current_t = 12.;
    auto warmer = predict(vent,thermal,c,Method::CoupledNewton);
    check(warmer.accepted && warmer.reusedAssembly && ac.current_t < active &&
          std::abs(thermal.getNode("SA").current_t-16.8)<1e-7,"refresh boundary and HRV");
    const double prev = ac.current_t;
    const char* reason = nullptr;
    check(!feasibleRacTrial(ac,20,.008,19,.1,true,&reason) &&
          reason && std::string(reason)=="rac_opposite_load","reject opposite heating load");
    bool controlOnly=false;
    check(feasibleRacTrial(ac,20,.008,19,.1,true,nullptr,&controlOnly) && controlOnly,
          "opposite heating load is provisional for ON/OFF");
    check(!feasibleRacTrial(ac,20,.008,30,.2,true,&reason) &&
          reason && std::string(reason)=="rac_capacity","reject excessive enthalpy lift");
    controlOnly=false;
    check(!feasibleRacTrial(ac,20,.008,30,.2,true,&reason,&controlOnly) && !controlOnly,
          "temperature-priority trial retains its dedicated coil constraint");
    auto humidityUnit=ac;
    humidityUnit.control_mode=AirconControlMode::HumidityPriority;
    check(feasibleRacTrial(humidityUnit,20,.008,30,.2,true,&reason,&controlOnly) && controlOnly,
          "humidity-priority over-limit candidate may only propose a control change");
    check(!feasibleRacTrial(ac,20,.008,61,.01,true,&reason) &&
          reason && std::string(reason)=="rac_temperature_guard","separate numerical guard");
    check(feasibleRacTrial(ac,20,.008,30,.1,true) &&
          !feasibleRacTrial(ac,20,.008,30,.2,true) &&
          !feasibleRacTrial(ac,20,.008,30,0.,true) &&
          !feasibleRacTrial(ac,20,.008,61,.01,true),"heating flow and safety limits");
    AirconValidationData data{};
    data.indoorTemp=20.; data.indoorX=.008; data.airconTemp=30.;
    ac.aircon_step.rac_enthalpy_load=true;
    const auto q=aircon::latent::estimateLatentProcess(data,OperationMode::Heating,1200.,.1,ac,false);
    check(std::abs(q.sensibleHeatCapacity-thermal_moist_air::processedEnthalpyHeatW(
          20.,.008,30.,.008,.1,true))<1e-8,"RAC reporting basis");
    ac.aircon_step.rac_enthalpy_load=false;
    ac.current_mode=AirconRequestedMode::Cooling;
    humidityUnit.current_mode=AirconRequestedMode::Cooling;
    controlOnly=false;
    check(!feasibleRacTrial(humidityUnit,27.,.008,4.,.01,false,&reason) &&
          std::string(reason)=="rac_temperature_guard","standalone humidistat retains guard");
    check(feasibleRacTrial(humidityUnit,27.,.008,4.,.01,false,&reason,&controlOnly) &&
          controlOnly,"humidistat guard candidate requires changed control");
    controlOnly=false;
    check(feasibleRacTrial(ac,27,.008,28,.1,true,nullptr,&controlOnly) && controlOnly &&
          !feasibleRacTrial(ac,27,.008,28,.1,true), "opposite cooling load requires control");
    check(feasibleRacTrial(ac,27,.018,15,.1,false) &&
          !feasibleRacTrial(ac,27,.018,15,.1,true) &&
          !feasibleRacTrial(ac,27,.008,4,.01,false),"latent cooling and safety limits");
    // A duct setpoint at an insufficient fan command is an outer-control
    // candidate only. Neither a standalone prediction nor a RAC may
    // accept a trial beyond the numerical outlet guard.
    auto duct=ac;
    duct.model="DUCT_CENTRAL";
    duct.in_node="RA";
    duct.set_node="R";
    duct.control_mode=AirconControlMode::TemperaturePriority;
    for (bool heating : {false,true}) {
        duct.current_mode=heating ? AirconRequestedMode::Heating : AirconRequestedMode::Cooling;
        ac.current_mode=duct.current_mode;
        const double outlet=heating ? 61. : 4.;
        controlOnly=false;
        check(!feasibleRacTrial(duct,20.,.003,outlet,.01,true,&reason) &&
              std::string(reason)=="rac_temperature_guard","standalone duct retains guard");
        check(feasibleRacTrial(duct,20.,.003,outlet,.01,true,&reason,&controlOnly,.003) &&
              controlOnly,"balanced duct guard candidate is controller-only");
        controlOnly=false;
        check(!feasibleRacTrial(ac,20.,.003,outlet,.01,true,&reason,&controlOnly,.003) &&
              !controlOnly,"RAC guard is unchanged with outer control");
        controlOnly=false;
        const double ratedOutlet=heating ? 35. : 10.;
        check(!feasibleRacTrial(duct,20.,.003,ratedOutlet,1.,true,&reason,nullptr,.003) &&
              std::string(reason)=="rac_capacity","standalone duct cannot exceed rating");
        check(feasibleRacTrial(duct,20.,.003,ratedOutlet,1.,true,&reason,&controlOnly,.003) &&
              controlOnly,"over-rating duct duty requires a changed fan command");
        controlOnly=false;
        check(!feasibleRacTrial(ac,20.,.003,ratedOutlet,1.,true,&reason,&controlOnly,.003) &&
              std::string(reason)=="rac_capacity" && !controlOnly,"individual rating remains a hard bound");
        controlOnly=false;
        check(feasibleRacTrial(duct,20.,.003,outlet,1.,true,&reason,&controlOnly,.003) &&
              controlOnly,"guard and rating violations are never final duct states");
    }
    ac.current_mode=AirconRequestedMode::Heating;
    // A failed trial must leave the physical state intact for the next joint trial.
    auto snapshot = [&]() {
        std::vector<double> state;
        const auto& vg = vent.getGraph();
        for (auto v : vg.vertices()) {
            state.push_back(vg[v].current_p);
            state.push_back(vg[v].current_t);
        }
        for (auto e : vg.edges()) {
            state.push_back(vg[e].flow_rate);
            state.push_back(vg[e].advection_density_ratio);
        }
        for (auto v : g.vertices())
            state.push_back(g[v].current_t);
        return state;
    };
    for (double target : {35., 59.}) {
        ac.current_pre_temp = target;
        const auto before = snapshot();
        const auto rejected = predict(vent,thermal,c,Method::CoupledNewton);
        check(!rejected.accepted && rejected.rejection && ac.current_t == prev &&
              ac.current_pre_temp == target && snapshot() == before, "rejection preserves thermal and flow state");
        const char* expected = target == 35. ? "rac_capacity" : "rac_temperature_guard";
        check(std::string(rejected.rejection) == expected, "fallback reason identifies the failed guard");
    }

    const double rating=5944.62;
    const double target=aircon::capacity::boundedSearchTargetW(rating);
    check(std::abs(target+aircon::capacity::capacityToleranceW(target)-rating)<1e-8 &&
          aircon::capacity::capacityBand(5946.12,target) == aircon::capacity::CapacityBand::Exceeded,"rated upper bound");
    // Independently invert the 2 kW rating. Test both sides of the
    // limit, including a dehumidifying outlet and dry heating.
    for (const bool heating : {false,true}) {
        ac.current_mode = heating ? AirconRequestedMode::Heating : AirconRequestedMode::Cooling;
        for (const double x : {0., .008, .024}) {
            const double xOut = heating ? x : .8*x;
            const double sign = heating ? 1. : -1.;
            const double targetH = archenv::total_enthalpy_from_x(24.,x)
                + sign*2000./(archenv::DENSITY_DRY_AIR*.12);
            const double limitT = (targetH-archenv::total_enthalpy_from_x(0.,xOut))
                /archenv::air_specific_heat(xOut);
            const auto feasible = [&](double delta) {
                return feasibleRacTrial(ac,24.,x,limitT+sign*delta,.12,true,&reason,nullptr,xOut);
            };
            check(feasible(-1e-7) && !feasible(1e-7) && std::string(reason)=="rac_capacity",
                  "RAC enthalpy capacity on both sides of the rating");
        }
    }
    ac.current_mode=AirconRequestedMode::Cooling;
    check(!feasibleRacTrial(ac,24.,.01,18.,.12,true,&reason,nullptr,-.001) &&
          std::string(reason)=="rac_invalid_humidity","invalid supply humidity");

    ac.on=false;
    ac.current_mode=AirconRequestedMode::Off;
    auto& graph=vent.getGraph();
    const auto& edges = graph.edges();
    for (auto it=edges.begin();it!=edges.end();++it) {
        auto& e=graph[*it];
        if (e.source=="AC" || e.target=="AC") e.current_enabled=false;
    }
    const auto idle=predict(vent,thermal,c,Method::CoupledNewton);
    check(idle.reusedAssembly && idle.accepted && ac.current_t==prev,"disconnected stopped coil");
    ac.heat_source=100.;
    check(!predict(vent,thermal,c,Method::CoupledNewton).accepted,"unbalanced idle source");
}
// Compare a retained wet workspace to a fresh one through changing
// coefficients, enable flags, boundary temperatures and a rejected trial.
void moistWorkspaceReuse(SimulationConstants c) {
    c.humidityCalc = c.moistEnthalpyEnabled = c.moistureCouplingEnabled = true;
    c.temperatureRelaxation = c.humidityRelaxation = 1.;
    c.ventilationMoistDensity = c.ventilationMassBalance = false;
    std::vector<VertexProperties> nodes;
    for (std::string name : {"L","A","R"}) {
        VertexProperties v{};
        v.key = name;
        v.type = "normal";
        v.calc_p = v.calc_t = v.calc_x = name == "A";
        v.current_t = name == "L" ? 24. : 20.;
        v.current_x = name == "L" ? .010 : .008;
        v.current_p = name == "L" ? 8. : 0.;
        nodes.push_back(v);
    }
    nodes[1].current_p = 3.; // Start inside the nonzero throughflow regime.
    auto conduction = edge("conductance","A","R",0.);
    conduction.conductance = 10.;
    const std::vector<EdgeProperties> flows = {
        edge("simple_opening","L","A",0.),edge("simple_opening","A","R",0.)};
    VentilationNetwork vent, freshVent;
    ThermalNetwork thermal, freshThermal;
    std::ostringstream logs;
    const auto setup = [&](VentilationNetwork& v, ThermalNetwork& t) {
        v.buildFromData(nodes,flows,c,logs);
        t.buildFromData(nodes,{conduction},flows,c,logs);
        std::vector<double> history(t.getGraph().vertexCount());
        for (auto i : t.getGraph().vertices())
            history[i]=t.getGraph()[i].current_x;
        t.setMoistEnthalpyHumidityXn(history);
    };
    setup(vent,thermal);
    setup(freshVent,freshThermal);
    const int* rowStorage = nullptr;
    for (int step=0; step<4; ++step) {
        const auto advance = [&](VentilationNetwork& v, ThermalNetwork& t) {
            v.getNode("L").current_t = t.getNode("L").current_t = 24.+step;
            for (auto e : t.getGraph().edges()) {
                auto& ep = t.getGraph()[e];
                if (ep.type != "conductance") continue;
                ep.conductance = 10.+step*5.;
                ep.current_enabled = step!=1;
            }
            return predict(v,t,c,Method::CoupledNewton);
        };
        freshThermal.directTContext().moistAssembly.reset();
        const auto reference = advance(freshVent,freshThermal);
        const auto actual = advance(vent,thermal);
        check(reference.accepted && actual.accepted && !actual.reusedAssembly,
              "wet coefficients always rebuilt, step " + std::to_string(step) +
              ", fresh=" + (reference.rejection ? reference.rejection : "accepted") +
              ", retained=" + (actual.rejection ? actual.rejection : "accepted"));
        check(thermal.getNode("A").current_t == freshThermal.getNode("A").current_t &&
              vent.getNode("A").current_p == freshVent.getNode("A").current_p &&
              actual.fullHeatResidual == reference.fullHeatResidual &&
              actual.massResidual == reference.massResidual,"retained and fresh wet results");
        const auto& workspace = *thermal.directTContext().moistAssembly;
        check(workspace.links.size() == thermal.getGraph().edgeCount(),
              "one shared thermal link per edge");
        check(!thermal.directTContext().dryAssembly && workspace.controlRows.empty() &&
              workspace.full.constantRows.balanceEdges.empty(),
              "wet trial has no dry coefficient/postprocess cache");
        if (!rowStorage) rowStorage = workspace.row.data();
        check(workspace.row.data()==rowStorage,"wet row indices retained");
        // An unsupported trial cannot publish or poison the next trial.
        auto phase = c;
        phase.latentCouplingMode = 2;
        check(!predict(vent,thermal,phase,Method::CoupledNewton).accepted,
              "rejected phase trial leaves workspace safe");
    }
}

// Wall rows hold conduction only. Reuse them while every heat link is
// unchanged, and match a fresh assembly bit for bit after each change.
void moistWallReuse(SimulationConstants c) {
    c.humidityCalc = c.moistEnthalpyEnabled = c.moistureCouplingEnabled = true;
    c.temperatureRelaxation = c.humidityRelaxation = 1.;
    c.ventilationMoistDensity = c.ventilationMassBalance = false;
    std::vector<VertexProperties> nodes;
    for (std::string name : {"L","A","W","R"}) {
        VertexProperties v{};
        v.key = name;
        v.type = name == "W" ? "layer" : "normal";
        v.calc_p = v.calc_x = name == "A";
        v.calc_t = name == "A" || name == "W";
        v.current_t = name == "L" ? 24. : 20.;
        v.current_x = name == "L" ? .010 : .008;
        v.current_p = name == "L" ? 8. : name == "A" ? 3. : 0.;
        nodes.push_back(v);
    }
    std::vector<EdgeProperties> heat = {edge("conductance","A","W",0.),
        edge("conductance","W","R",0.),edge("conductance","A","R",0.)};
    for (auto& e : heat) e.conductance = 10.;
    const std::vector<EdgeProperties> flows = {
        edge("simple_opening","L","A",0.),edge("simple_opening","A","R",0.)};
    VentilationNetwork vent, freshVent;
    ThermalNetwork thermal, freshThermal;
    std::ostringstream logs;
    const auto setup = [&](VentilationNetwork& v, ThermalNetwork& t) {
        v.buildFromData(nodes,flows,c,logs);
        t.buildFromData(nodes,heat,flows,c,logs);
        std::vector<double> history;
        for (auto i : t.getGraph().vertices()) history.push_back(t.getGraph()[i].current_x);
        t.setMoistEnthalpyHumidityXn(history);
    };
    setup(vent,thermal);
    setup(freshVent,freshThermal);
    struct Step { double wall, room; bool enabled, hit; };
    const std::vector<Step> steps = {
        {10.,10.,true,false},{10.,10.,true,true},   // boundary temperatures only
        {15.,10.,true,false},{15.,10.,true,true},   // wall coefficient
        {15.,12.,true,false},{15.,12.,true,true},   // room coefficient
        {15.,12.,false,false},{15.,12.,false,true}, // disabled link
        {15.,12.,true,false}};
    for (std::size_t k=0; k<steps.size(); ++k) {
        const auto& s = steps[k];
        const auto advance = [&](VentilationNetwork& v, ThermalNetwork& t) {
            v.getNode("L").current_t = t.getNode("L").current_t = 24.+k;
            v.getNode("R").current_t = t.getNode("R").current_t = 20.-.5*k;
            t.getNode("W").heat_source = 5.*k;
            for (auto e : t.getGraph().edges()) {
                auto& ep = t.getGraph()[e];
                if (ep.type != "conductance") continue;
                const bool wall = ep.key == heat[1].key;
                ep.conductance = wall ? s.wall : 10.;
                if (ep.key == heat[2].key) {
                    ep.conductance = s.room;
                    ep.current_enabled = s.enabled;
                }
            }
            return predict(v,t,c,Method::CoupledNewton);
        };
        auto& fresh = freshThermal.directTContext();
        fresh.moistAssembly.reset();
        fresh.dryWallCache.reset();
        const auto reference = advance(freshVent,freshThermal);
        const auto actual = advance(vent,thermal);
        const auto at = ", step " + std::to_string(k);
        check(reference.accepted && actual.accepted && actual.walls==1,"wet wall trial accepted"+at);
        const auto& plan = *thermal.directTContext().moistAssembly;
        check(plan.nt == actual.temperatures && plan.wallCount() == 1 &&
              thermal.getGraph()[plan.vertexAtRow.back()].key == "W", "wall follows reduced rows"+at);
        for (std::size_t i = 0; i < plan.vertexAtRow.size(); ++i)
            check(plan.row[plan.vertexAtRow[i]] == static_cast<int>(i), "inverse thermal row map"+at);
        check(!reference.reusedAssembly && actual.reusedAssembly==s.hit,"wet wall row invalidation"+at);
        check(thermal.getNode("A").current_t == freshThermal.getNode("A").current_t &&
              thermal.getNode("W").current_t == freshThermal.getNode("W").current_t &&
              vent.getNode("A").current_p == freshVent.getNode("A").current_p &&
              actual.fullHeatResidual == reference.fullHeatResidual,"retained and fresh wet wall results"+at);
    }
    coupled_solver::test::checkReducedJacobian(vent,thermal,c);
}

// Real pressure, heat and reduced-water solver with the fan speed as
// another unknown. Compare its accepted load/speed to the common outer
// controller law and audit the room and coil balances independently.
void moistDuctFan(SimulationConstants c, bool direct=false,
                  AirconControlMode control=AirconControlMode::TemperaturePriority) {
    const TrialMode pt("auto_hvac"), ptx("newton_moist_coupled");
    check(pt.coupled() && ptx.coupled() && pt.method()==ptx.method(),
          "automatic PT and explicit PTX always use the same coupled Newton solver");
    c.humidityCalc=c.moistEnthalpyEnabled=c.moistureCouplingEnabled=true;
    c.temperatureRelaxation=c.humidityRelaxation=1.;
    c.latentCouplingMode=0;
    for (const std::string latent : {"rh95","bf","coil_aoaf","rh100","none","ideal_coil"})
        for (bool asymmetric : {false,true}) for (bool density : {false,true})
        for (bool heating : {true,false}) for (double x : {.004,heating?.010:.020,.015,.019}) {
        if (direct && latent!="rh95") continue;
        if (control!=AirconControlMode::TemperaturePriority && !heating) continue;
        // Probe intermediate humidity near the dry-to-wet transition.
        if ((x==.015 || x==.019) && (heating || !asymmetric || latent=="none")) continue;
        // Keep the exactly balanced fixture (with zero pressure at the
        // gap). Use an asymmetric outdoor exchange for the full-column
        // audit, away from the extremely narrow gap linearization region.
        if (latent!="rh95" && (!asymmetric || heating)) continue;
        // No-dehumidification cannot physically supply supersaturated air.
        if (latent=="none" && x>.015) continue;
        c.ventilationMoistDensity=c.ventilationMassBalance=density;
        const double set=heating?20.:27., outside=heating?10.:32.;
        std::vector<VertexProperties> nodes;
        const char* inlet=direct ? "R" : "RET";
        for(const std::string key : {"OA","R","RET","AC","S"}) {
            if (direct && (key=="RET" || key=="S")) continue;
            VertexProperties v{};
            v.key=key;v.type=key=="AC"?"aircon":"normal";
            v.calc_p=v.calc_t=v.calc_x=key!="OA";
            v.current_t=key=="OA"?outside:set;
            v.current_x=x;
            v.current_p=key=="RET"?-1.:key=="AC"?1.:0.;
            if(key=="R") v.v=50.;
            if(key=="AC") {
                v.model="DUCT_CENTRAL";v.on=true;v.control_mode=control;
                v.in_node=inlet;v.set_node="R";v.outside_node="OA";
                v.current_mode=heating?AirconRequestedMode::Heating:AirconRequestedMode::Cooling;
                v.current_pre_temp=v.current_requested_pre_temp=set;
                v.aircon_control_state=AirconControlState::SetpointControlled;
                v.ac_spec=nlohmann::json::parse(R"({"Q":{"heating":{"rtd":1.5,"max":8.0},"cooling":{"rtd":1.5,"max":8.0}},"min_process":{"heating":0.2,"cooling":0.2},"V_inner":{"heating":{"dsgn":0.30},"cooling":{"dsgn":0.30}},"latent_method":"rh95"})");
                v.ac_spec["latent_method"]=latent;
                v.ac_spec["bf"]=.2; v.ac_spec["Af"]=.133; v.ac_spec["Ao"]=4.84;
                v.initializeAirconSpec();
            }
            nodes.push_back(std::move(v));
        }
        std::vector<EdgeProperties> flows;
        auto add=[&](const char* kind,const char* a,const char* b) -> EdgeProperties& {
            auto item=edge(kind,a,b,0.);
            item.area=.10;
            flows.push_back(std::move(item));
            return flows.back();
        };
        for (const auto& p : {std::pair<const char*,const char*>{"OA","R"},{"R","OA"}}) {
            auto& f=add("fixed_flow",p.first,p.second);
            f.has_prescribed_vol=true;
            f.current_vol=asymmetric && std::string_view(p.first)=="R" ? .019 : .02;
        }
        add("gap","R","OA");
        if (!direct) add("pressure_loss","R","RET");
        auto& fan=add("fan",inlet,"AC");
        fan.subtype="aircon";fan.fan_curve_rated=true;
        fan.q_max_rated=.30;fan.q1_rated=.15;fan.p_max_rated=100.;fan.p1_rated=50.;
        aircon::airflow::applyFanAffinity(fan,.6);
        add("pressure_loss","AC",direct ? "R" : "S");
        if (!direct) add("pressure_loss","S","R");
        auto wall=edge("conductance","R","OA",0.);
        wall.conductance=100.;
        VentilationNetwork vent;ThermalNetwork thermal;HumidityNetwork humidity;
        std::ostringstream logs;
        logs<<"duct fixture direct="<<direct<<" control="<<control<<" latent="<<latent
            <<" asymmetric="<<asymmetric<<" density="<<density<<" heating="<<heating<<" x="<<x<<"\n";
        vent.buildFromData(nodes,flows,c,logs);
        thermal.buildFromData(nodes,{wall},flows,c,logs);
        // The builder may leave equipment input state to updateForTimestep.
        auto& ac=thermal.getNode("AC");
        ac.model="DUCT_CENTRAL";ac.on=true;ac.control_mode=control;
        ac.current_mode=heating?AirconRequestedMode::Heating:AirconRequestedMode::Cooling;
        ac.aircon_control_state=AirconControlState::SetpointControlled;
        ac.current_pre_temp=ac.current_requested_pre_temp=set;
        ac.initializeAirconSpec();
        ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(thermal);
        std::vector<double> history(thermal.getGraph().vertexCount());
        for(auto v:thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
        thermal.setMoistEnthalpyHumidityXn(history);
        // Start from a physically realizable previous fan operating
        // point, not arbitrary pressures that leave a plenum stagnant.
        PressureSolver pressure(vent,logs);
        const auto seed=pressure.solveDetailed(c,true);
        check(seed.accepted,"moist duct fixture pressure balance");
        for(const auto& [key,p]:seed.pressures) vent.getNode(key).current_p=p;
        thermal.syncFlowRatesFromVentilationNetwork(vent);
        const char* reason=nullptr;
        // Start the supply plenum without a discharge pressure. With
        // variable density the coupled direction can fail its line search.
        // Fixed-T,X pressure recovery must then restore a valid PTX trial.
        if (!direct && heating && (!density || !asymmetric)) {
            const double p=vent.getNode("S").current_p;
            vent.getNode("S").current_p=density ? 0. : vent.getNode("R").current_p;
            const bool ok=tryPrediction(vent,thermal,c,logs,TrialMode("newton_moist_coupled"),
                                        &reason,false,nullptr,&humidity);
            if (density) check(ok, "recover a non-descent direction at a stagnant plenum");
            if (!ok) {
                check(reason && std::string_view(reason)=="newton_step",
                      "inlet-only plenum must reach the Newton step");
                vent.getNode("S").current_p=p;
            }
            reason=nullptr;
        }
        const bool fixed=tryPrediction(vent,thermal,c,logs,TrialMode("newton_moist_coupled"),
                                       &reason,false,nullptr,&humidity);
        check(fixed,std::string("fixture fixed-fan PTX: ")+(reason?reason:"unknown")+" "+logs.str());
        reason=nullptr;
        const bool accepted=tryPrediction(vent,thermal,c,logs,TrialMode("newton_moist_coupled"),
                                          &reason,true,nullptr,&humidity);
        check(accepted,std::string("moist duct fan: ")+(reason?reason:"unknown")+" "+logs.str());
        const auto& room=thermal.getNode("R");
        check(std::abs(room.current_t-set)<1e-8,"moist duct controlled room");
        // A wet-coil trial returns the physical supply boundary, not the
        // all-dry reference vector stored in the factorization workspace.
        // Apply the ordinary moisture update, exactly as the caller does.
        auto& water=humidity.humiditySolverContext();
        auto& terms=humidity.termsBuffer();
        for(auto v:thermal.getGraph().vertices()) {
            water.xIterate[v]=thermal.getGraph()[v].current_x;
            water.xSolved[v]=thermal.getGraph()[v].current_x;
        }
        humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(),vent,terms);
        const auto waterStats=core::humidity::solveHumidityImplicitStep(
            thermal.getGraph(),terms,c.timestep,c.humiditySolverTolerance,water);
        check(waterStats.converged,"moist duct ordinary water acceptance");
        const auto coilv=thermal.getKeyToVertex().at("AC"), inv=thermal.getKeyToVertex().at(inlet);
        const double xo=water.xSolved[coilv], xi=water.xSolved[inv];
        double mass=0.,outMass=0.,speed=0.;
        for(auto e:vent.getGraph().edges()) {
            const auto& g=vent.getGraph();
            if(g[e].type=="fan") {
                mass=g[e].flow_rate*g[e].advection_density_ratio*archenv::DENSITY_DRY_AIR;
                speed=g[e].q_max/g[e].q_max_rated;
            }
            if(g[g.source(e)].key=="AC")
                outMass+=g[e].flow_rate*g[e].advection_density_ratio*archenv::DENSITY_DRY_AIR;
        }
        check(mass>0. && std::abs(mass-outMass)<1e-9,"moist fan independent mass balance");
        const double ti=thermal.getNode(inlet).current_t, to=ac.current_t;
        const double sensible=(heating?1.:-1.)*mass*archenv::air_specific_heat(.5*(xi+xo))*(to-ti);
        check(sensible>0. && std::abs(ac.required_heat_w-(heating?sensible:-sensible))<1e-6,
              "moist fan independent signed sensible load");
        const auto mode=heating?OperationMode::Heating:OperationMode::Cooling;
        const auto flow=aircon::airflow::computeTargetFlowFromProcessedHeat(ac,mode,sensible,0.,200.);
        check(flow && std::abs(speed-*flow/.30)<1e-8,"moist fan projection matches ordinary controller");
        const double total=(heating?1.:-1.)*mass*(archenv::total_enthalpy_from_x(to,xo)-
                                                   archenv::total_enthalpy_from_x(ti,xi));
        check(total>0. && total<=8000.,"moist duct independent equipment capacity");
        if(heating) check(std::abs(xi-xo)<1e-10,"heating coil conserves water");
        else {
            check(xo<=xi+1e-10,"cooling coil does not add moisture");
            if(x>.015) check(xi-xo>1e-6,"high-humidity cooling must condense");
        }
        if (asymmetric) {
            coupled_solver::test::checkReducedJacobian(vent,thermal,c,true,false,&humidity);
            coupled_solver::test::checkReducedJacobian(vent,thermal,c,true,true,&humidity);
        }
        if (asymmetric && latent == "rh95" && x == .004) {
            auto dry=c;
            dry.moistEnthalpyEnabled=dry.ventilationMoistDensity=dry.humidityCalc=false;
            coupled_solver::test::checkReducedJacobian(vent,thermal,dry,true,false);
            if (heating) coupled_solver::test::checkReducedJacobian(vent,thermal,dry,true,true);
            ventilation::flow_curve::applySimulationTuning(c);
            // A previously binding constraint must be able to release when
            // capacity is sufficient again, with joint or prescribed fan.
            ac.aircon_control_state = AirconControlState::CapacityLimited;
            ac.current_pre_temp = set + (heating ? -1. : 1.);
            check(!eligibleMoistState(thermal,FanCommand::Joint) &&
                  eligibleMoistState(thermal,FanCommand::RefreshLimit) &&
                  eligibleMoistState(thermal,FanCommand::Prescribed),
                  "joint fan must refresh its limit; prescribed fan retains the capacity equation");
            bool refresh = true;
            reason = nullptr;
            const bool released = tryPrediction(vent,thermal,c,logs,ptx,&reason,true,&refresh,&humidity);
            check(released && !refresh && ac.aircon_control_state == AirconControlState::SetpointControlled &&
                  ac.current_pre_temp == set && std::abs(room.current_t-set)<1e-8,
                  std::string("release wet duct limit: ")+(reason?reason:"wrong state"));
            // Choose a rating below the verified demand so the same fixed
            // fan must leave room demand unmet while conserving energy.
            const double rating=.6*total;
            ac.ac_spec["Q"][modeKey(mode)]["rtd"]=rating/1000.;
            ac.ac_spec["Q"][modeKey(mode)]["max"]=rating/1000.;
            ac.initializeAirconSpec();
            ac.aircon_control_state=AirconControlState::CapacityLimited;
            ac.current_pre_temp=set+(heating ? -1. : 1.);
            const auto fanCommand=[&] {
                for (auto e:vent.getGraph().edges()) {
                    const auto& edge=vent.getGraph()[e];
                    if (edge.type=="fan") return edge.q_max/edge.q_max_rated;
                }
                return 0.;
            };
            const double prescribedSpeed=fanCommand();
            bool controlOnly=false;
            const bool bounded=tryPrediction(vent,thermal,c,logs,ptx,&reason,false,&refresh,&humidity,nullptr,&controlOnly);
            check(bounded && !controlOnly && refresh &&
                  ac.aircon_control_state==AirconControlState::CapacityLimited &&
                  (heating ? set-room.current_t : room.current_t-set)>1e-6,
                  std::string("prescribed fan capacity equation: ")+(reason?reason:"wrong state"));
            const auto finalX=[&](Vertex v) {
                for (const auto& [row,value] : humidity.humiditySolverContext().coupledTrialX)
                    if (row==v) return value;
                return thermal.getGraph()[v].current_x;
            };
            double fixedMass=0.;
            for (auto e:vent.getGraph().edges()) {
                const auto& edge=vent.getGraph()[e];
                if (edge.type=="fan")
                    fixedMass=edge.flow_rate*edge.advection_density_ratio*archenv::DENSITY_DRY_AIR;
            }
            const double fixedDuty=(heating?1.:-1.)*fixedMass*(
                archenv::total_enthalpy_from_x(ac.current_t,finalX(coilv))-
                archenv::total_enthalpy_from_x(thermal.getNode(inlet).current_t,finalX(inv)));
            check(std::abs(fanCommand()-prescribedSpeed)<1e-8 && fixedDuty<=rating && fixedDuty>=rating-.05,
                  "prescribed fan preserves command and closes the rated duty");
        }
        std::cout<<"moist_duct_fan direct="<<direct<<" latent="<<latent<<" moist_density="<<density<<" heating="<<heating<<" x="<<x
                 <<" sensible_W="<<sensible<<" total_W="<<total<<" speed="<<speed
                 <<" condensate_kg_s="<<mass*(xi-xo)<<"\n";
    }
}

// At zero flow the water residual is continuous, but its derivative is
// the forward or reverse upwind derivative, not zero. Keep the mass
// imbalance below the water-row switch for the one-sided check.
void zeroFlowWater(SimulationConstants c, const std::string& kind, bool isolated, bool exhaust) {
    c.humidityCalc=c.moistEnthalpyEnabled=c.moistureCouplingEnabled=true;
    c.temperatureRelaxation=c.humidityRelaxation=1.;
    c.latentCouplingMode=0;
    c.ventilationMassBalance=c.ventilationMoistDensity=false;
    VertexProperties oa{}, room{};
    oa.key="OA"; oa.type="normal"; oa.current_t=20.; oa.current_x=.012;
    room.key="R"; room.type="normal"; room.current_t=20.; room.current_x=.008;
    room.calc_p=room.calc_t=room.calc_x=true; room.v=50.;
    auto inlet=edge("fixed_flow","OA","R",0.);
    auto outlet=edge("fixed_flow","R","OA",0.);
    inlet.has_prescribed_vol=outlet.has_prescribed_vol=true;
    inlet.current_vol=outlet.current_vol=.02;
    std::vector<VertexProperties> nodes{oa,room};
    if (isolated) {
        auto source=oa;
        source.key="source";
        source.calc_x=true;
        source.v=0.;
        source.current_t=25.;
        nodes.push_back(source);
    }
    auto gap=edge(kind, exhaust ? "R" : (isolated ? "source" : "OA"), exhaust ? "OA" : "R", 0.);
    gap.n=1.; gap.a=.01;
    auto wall=edge("conductance","OA","R",0.); wall.conductance=100.;
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,{inlet,outlet,gap},c,logs);
    thermal.buildFromData(nodes,{wall},{inlet,outlet,gap},c,logs);
    ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(thermal);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v : thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    coupled_solver::test::checkZeroFlowWaterJacobian(vent,thermal,c,kind,inlet.current_vol);
}

void traceFlowMixing(SimulationConstants c) {
    c.humidityCalc=c.moistEnthalpyEnabled=c.moistureCouplingEnabled=true;
    c.temperatureRelaxation=c.humidityRelaxation=1.;
    c.ventilationMassBalance=c.ventilationMoistDensity=false;
    VertexProperties oa{}, mixer{}, sink{};
    oa.key="OA"; oa.type="normal"; oa.current_t=20.; oa.current_x=.012;
    mixer.key="M"; mixer.type="normal"; mixer.current_t=40.; mixer.current_x=.004;
    mixer.calc_p=mixer.calc_t=mixer.calc_x=true;
    sink=oa; sink.key="OUT";
    auto in=edge("fixed_flow","OA","M",0.);
    auto out=edge("fixed_flow","M","OUT",0.);
    in.has_prescribed_vol=out.has_prescribed_vol=true;
    in.current_vol=2e-10; out.current_vol=4e-10;
    std::vector<VertexProperties> nodes{oa,mixer,sink};
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,{in,out},c,logs);
    thermal.buildFromData(nodes,{},{in,out},c,logs);
    ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(thermal);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v:thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    coupled_solver::test::checkTraceFlowMixing(vent,thermal,c);
}

// The global temperature switch, not the node flag, determines P/X unknowns.
void prescribedTemperaturePX(SimulationConstants c, bool moistDensity) {
    c.temperatureCalc = false;
    c.pressureCalc = c.humidityCalc = c.moistureCouplingEnabled = true;
    c.moistEnthalpyEnabled = false;
    c.ventilationMassBalance = true;
    c.ventilationMoistDensity = moistDensity;
    c.humidityRelaxation = 1.;
    VertexProperties source{}, room{}, sink{};
    source.key="OA"; source.type="normal"; source.current_t=25.;
    source.current_x=.012; source.current_p=10.;
    sink=source; sink.key="OUT"; sink.current_t=10.; sink.current_p=0.;
    room.key="R"; room.type="normal"; room.current_t=20.; room.current_x=.008;
    room.current_p=5.; room.v=30.;
    room.calc_p=room.calc_t=room.calc_x=true;
    const auto inlet=edge("gap","OA","R",0.), outlet=edge("gap","R","OUT",0.);
    VentilationNetwork vent; ThermalNetwork thermal; HumidityNetwork humidity;
    std::ostringstream logs;
    vent.buildFromData({source,room,sink},{inlet,outlet},c,logs);
    thermal.buildFromData({source,room,sink},{},{inlet,outlet},c,logs);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v:thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    const auto r=predict(vent,thermal,c,Method::CoupledNewton);
    check(r.accepted && r.pressures==1 && r.temperatures==0 && r.humidities==1,
          "pressure/water reduction without a thermal row");
    check(tryPrediction(vent,thermal,c,logs,TrialMode(selectedMode(vent,thermal,c)),
                        nullptr,false,nullptr,&humidity),"P/X automatically selected");
    const auto& trial=humidity.humiditySolverContext().coupledTrialX;
    check(trial.size()==1 && trial.front().first==thermal.getKeyToVertex().at("R"),
          "P/X water trial retains the single unknown");
    const double x=trial.front().second, p=vent.getNode("R").current_p;
    const auto mi=branchFlow(inlet,10.,p,25.,20.,.012,x).mass;
    const auto mo=branchFlow(outlet,p,0.,20.,10.,x,.012).mass;
    check(mi>0. && std::abs(mi-mo)<1e-9,"P/X independent air balance");
    const double stored=thermal.getNode("R").effectiveMoistureCapacity()/c.timestep;
    check(std::abs(stored*(x-.008)+mo*x-mi*.012)<1e-10,
          "P/X independent water balance");
    check(thermal.getNode("R").current_t==20. && vent.getNode("R").current_t==20.,
          "global temperature switch preserves the prescribed room temperature");
}

// A purely conductive temperature block also has a valid Schur pivot.
void wallOnlyTX(SimulationConstants c) {
    c.pressureCalc=false;
    c.temperatureCalc=c.humidityCalc=c.moistureCouplingEnabled=true;
    c.moistEnthalpyEnabled=c.ventilationMoistDensity=false;
    c.temperatureRelaxation=c.humidityRelaxation=1.;
    VertexProperties oa{}, room{}, inner{}, outer{};
    oa.key="OA"; oa.type="normal"; oa.current_t=0.; oa.current_x=.004;
    room.key="R"; room.type="normal"; room.current_t=20.; room.current_x=.008;
    room.v=30.; room.calc_x=true;
    inner.key="W1"; inner.type="layer"; inner.current_t=10.; inner.calc_t=true;
    outer=inner; outer.key="W2";
    auto in=edge("fixed_flow","OA","R",0.), out=edge("fixed_flow","R","OA",0.);
    in.has_prescribed_vol=out.has_prescribed_vol=true;
    in.current_vol=out.current_vol=.02;
    auto a=edge("conductance","R","W1",0.), b=edge("conductance","W1","W2",0.),
         d=edge("conductance","W2","OA",0.);
    a.conductance=b.conductance=d.conductance=10.;
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData({oa,room,inner,outer},{in,out},c,logs);
    thermal.buildFromData({oa,room,inner,outer},{a,b,d},{in,out},c,logs);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v:thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    const auto r=predict(vent,thermal,c,Method::CoupledNewton);
    check(r.accepted && r.pressures==0 && r.temperatures==1 && r.walls==1 &&
          r.humidities==1 && r.fullHeatResidual<1e-5,"wall-only TX Schur system");
    check(std::abs(thermal.getNode("W1").current_t-40./3)<1e-6 &&
          std::abs(thermal.getNode("W2").current_t-20./3)<1e-6,"independent series conduction balance");
}

// The global pressure switch, not the node flag, determines TX unknowns.
void fixedFlowMoistTX(SimulationConstants c) {
    c.pressureCalc = false;
    c.humidityCalc = c.moistEnthalpyEnabled = c.moistureCouplingEnabled = true;
    c.temperatureRelaxation = c.humidityRelaxation = 1.;
    c.ventilationMoistDensity = c.ventilationMassBalance = false;
    VertexProperties source{}, room{};
    source.key = "OA"; source.type = "normal"; source.current_t = 24.;
    source.current_x = .010;
    room.key = "R"; room.type = "normal"; room.current_t = 20.;
    room.current_x = .008; room.current_p = 7.;
    room.calc_p = room.calc_t = room.calc_x = true;
    auto supply = edge("fixed_flow","OA","R",0.);
    auto exhaust = edge("fixed_flow","R","OA",0.);
    supply.has_prescribed_vol = exhaust.has_prescribed_vol = true;
    supply.current_vol = exhaust.current_vol = .02;
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData({source,room},{supply,exhaust},c,logs);
    thermal.buildFromData({source,room},{},{supply,exhaust},c,logs);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v : thermal.getGraph().vertices()) history[v] = thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    const auto r = predict(vent,thermal,c,Method::CoupledNewton);
    check(r.accepted && r.pressures == 0 && r.humidities == 1 &&
          r.fullHeatResidual < 1e-5, "fixed-flow reduced T/X solution");
    check(vent.getNode("R").current_p == 7. &&
          std::abs(thermal.getNode("R").current_t-24.)<1e-6,
          "TX preserves prescribed pressure and solves enthalpy");
    for (auto e : vent.getGraph().edges())
        check(std::abs(vent.getGraph()[e].flow_rate-.02)<1e-12,
              "TX does not recompute prescribed flow");
    HumidityNetwork h;
    check(tryPrediction(vent,thermal,c,logs,TrialMode(selectedMode(vent,thermal,c)),
                        nullptr,false,nullptr,&h), "fixed-flow TX reuse");
    auto& ctx = h.humiditySolverContext();
    auto& terms = h.termsBuffer();
    h.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(),vent,terms);
    const auto solved = core::humidity::solveHumidityImplicitStep(
        thermal.getGraph(),terms,c.timestep,c.humiditySolverTolerance,ctx);
    check(solved.converged && std::abs(ctx.xSolved[thermal.getKeyToVertex().at("R")]-.010)<1e-12,
          "independent TX water balance");
    const auto unsupported = edge("gap","OA","R",0.);
    VentilationNetwork v2; ThermalNetwork t2;
    v2.buildFromData({source,room},{supply,exhaust,unsupported},c,logs);
    t2.buildFromData({source,room},{},{supply,exhaust,unsupported},c,logs);
    t2.setMoistEnthalpyHumidityXn(history);
    check(!predict(v2,t2,c,Method::CoupledNewton).accepted &&
          v2.getNode("R").current_p == 7. &&
          t2.getNode("R").current_t == 20.,
          "pressure-off unscheduled pressure law rejects without state changes");
}

// Heating uses the same signed capacity and temperature margins as
// cooling, including a small fixed circulation whose outlet guard binds.
void directCapacityBound(SimulationConstants c, bool wet, bool guard, const std::string& model,
                         bool heating=true, bool remote=false, bool prescribed=false) {
    c.humidityCalc=c.moistureCouplingEnabled=c.moistEnthalpyEnabled=wet;
    c.ventilationMoistDensity=c.ventilationMassBalance=false;
    c.temperatureRelaxation=c.humidityRelaxation=1.;
    c.latentCouplingMode=0;
    VertexProperties oa{},room{},ac{};
    const double target=heating ? 20. : 26., bound=heating ? 60. : 5.;
    const double sign=heating ? 1. : -1.;
    oa.key="OA"; oa.type="normal"; oa.current_t=heating ? 0. : 50.; oa.current_x=.002;
    room.key="R"; room.type="normal"; room.calc_p=room.calc_t=true; room.calc_x=wet;
    room.current_t=target; room.current_x=.004; room.v=40.;
    ac.key="AC"; ac.type="aircon"; ac.calc_t=true; ac.calc_x=wet;
    ac.current_t=target+sign*2.; ac.current_x=.004; ac.on=true; ac.model=model;
    ac.in_node=remote ? "RET" : "R"; ac.set_node="R"; ac.outside_node="OA";
    ac.current_mode=heating ? AirconRequestedMode::Heating : AirconRequestedMode::Cooling;
    ac.current_pre_temp=ac.current_requested_pre_temp=target;
    ac.aircon_control_state=AirconControlState::SetpointControlled;
    const double rating=guard ? 8. : .3, volume=guard ? .005 : .15;
    ac.ac_spec=nlohmann::json::parse(R"({"Q":{"heating":{"max":8.0},"cooling":{"max":8.0}}})");
    ac.ac_spec["Q"][heating ? "heating" : "cooling"]["max"]=rating;
    ac.initializeAirconSpec();
    const auto fixed=[](const char* from,const char* to,double q) {
        auto e=edge("fixed_flow",from,to,0.);
        e.has_prescribed_vol=true; e.current_vol=q;
        return e;
    };
    auto gap=edge("gap","R","OA",0.); gap.a=.01; gap.n=1.;
    auto wall=edge("conductance","OA","R",0.); wall.conductance=80.;
    std::vector<VertexProperties> nodes{oa,room,ac};
    std::vector<EdgeProperties> flows={fixed("OA","R",.02),fixed("R","OA",.019),
        fixed(remote ? "RET" : "R","AC",volume),fixed("AC","R",volume),gap};
    std::vector<EdgeProperties> walls{wall};
    if (remote) {
        auto ret=room; ret.key="RET"; ret.calc_p=false; ret.v=0.;
        if (prescribed) {
            ret.calc_t=ret.calc_x=false;
            ret.current_t=heating ? 10. : 30.;
        }
        nodes.push_back(ret);
        flows.push_back(fixed("R","RET",volume));
        auto loss=edge("conductance","OA","RET",0.); loss.conductance=20.;
        walls.push_back(loss);
    }
    VentilationNetwork vent; ThermalNetwork thermal; HumidityNetwork humidity;
    std::ostringstream logs;
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,walls,flows,c,logs);
    ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(thermal);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v : thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    const char* reason=nullptr;
    check(tryPrediction(vent,thermal,c,logs,TrialMode(wet ? "newton_moist_coupled" : "auto_hvac"),
                        &reason,false,nullptr,&humidity),
          std::string("direct signed capacity MCP ")+model+(reason ? reason : ""));
    const auto& unit=thermal.getNode("AC");
    const double tr=thermal.getNode("R").current_t,to=unit.current_t;
    const double ti=thermal.getNode(unit.in_node).current_t;
    const double mass=volume*archenv::DENSITY_DRY_AIR;
    // xSolved is the linear water workspace, not the accepted reduced
    // state (and does not populate prescribed boundary rows).
    const auto& acceptedX=humidity.humiditySolverContext().coupledTrialX;
    const auto waterAt=[&](const std::string& key) {
        const auto v=thermal.getKeyToVertex().at(key);
        const auto it=std::find_if(acceptedX.begin(),acceptedX.end(),[v](const auto& row){return row.first==v;});
        if (it!=acceptedX.end()) return it->second;
        check(!thermal.getNode(key).calc_x,"missing accepted water unknown: "+key);
        return thermal.getNode(key).current_x;
    };
    const double q=sign*(wet ? mass*thermal_moist_air::enthalpyRise(ti,waterAt(unit.in_node),to,waterAt("AC")) :
                            mass*archenv::SPECIFIC_HEAT_AIR*(to-ti));
    if (remote) check(std::abs(ti-tr)>1e-3,"remote inlet differs from controlled room");
    if (prescribed) check(ti==(heating ? 10. : 30.) && thermal.getNode(unit.in_node).current_x==.004,
                          "prescribed return temperature and humidity remain fixed");
    check(sign*(target-tr)>0. && sign*(bound-to)>=0. && q>0. && q<=rating*1000. &&
          unit.aircon_control_state==AirconControlState::CapacityLimited &&
          thermal.getLastThermalMaxBalance()<1e-5,
          "direct signed physical constraints: "+model+" heating="+std::to_string(heating)+
          " wet="+std::to_string(wet)+" guard="+std::to_string(guard)+" prescribed="+std::to_string(prescribed)+
          " Troom="+std::to_string(tr)+" Tin="+std::to_string(ti)+" Tout="+std::to_string(to)+
          " duty="+std::to_string(q)+" balance="+std::to_string(thermal.getLastThermalMaxBalance()));
    if (guard) check(std::abs(to-bound)<1e-5,"outlet bound binds");
    else check(std::abs(q-(rating*1000.-.0005))<1e-5,"rating row binds");
    coupled_solver::test::checkReducedJacobian(vent,thermal,c,false,false,&humidity);
}

// The number of independent control rows and the timestep are physical
// input, not a reason to select the retired sequential method.
void fixedHeatingFleet(SimulationConstants c, int dt) {
    c.timestep=dt;
    c.humidityCalc=c.moistureCouplingEnabled=c.moistEnthalpyEnabled=false;
    c.temperatureRelaxation=c.humidityRelaxation=1.;
    VertexProperties oa{};
    oa.key="OA"; oa.type="normal"; oa.current_t=0.; oa.current_x=.002;
    std::vector<VertexProperties> nodes{oa};
    std::vector<EdgeProperties> flows, walls;
    const auto fixed=[](const std::string& a,const std::string& b,double q) {
        auto e=edge("fixed_flow",a,b,0.);
        e.has_prescribed_vol=true; e.current_vol=q;
        return e;
    };
    for (int k=0;k<5;++k) {
        const std::string r="R"+std::to_string(k), a="AC"+std::to_string(k);
        VertexProperties room{},ac{};
        room.key=r; room.type="normal"; room.calc_p=room.calc_t=true;
        room.current_t=20.; room.current_x=.004; room.v=40.;
        ac.key=a; ac.type="aircon"; ac.calc_t=true; ac.on=true; ac.model="RAC";
        ac.current_t=22.; ac.current_x=.004;
        ac.in_node=ac.set_node=r; ac.outside_node="OA";
        ac.current_mode=AirconRequestedMode::Heating;
        ac.current_pre_temp=ac.current_requested_pre_temp=20.;
        ac.aircon_control_state=AirconControlState::SetpointControlled;
        ac.ac_spec=nlohmann::json::parse(R"({"Q":{"heating":{"max":0.3},"cooling":{"max":0.3}}})");
        ac.initializeAirconSpec();
        nodes.push_back(room); nodes.push_back(ac);
        flows.push_back(fixed("OA",r,.02)); flows.push_back(fixed(r,"OA",.019));
        flows.push_back(fixed(r,a,.15)); flows.push_back(fixed(a,r,.15));
        auto gap=edge("gap",r,"OA",0.); gap.a=.01; gap.n=1.; flows.push_back(gap);
        auto wall=edge("conductance","OA",r,0.); wall.conductance=80.; walls.push_back(wall);
    }
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,flows,c,logs);
    thermal.buildFromData(nodes,walls,flows,c,logs);
    const TrialMode mode(selectedMode(vent,thermal,c));
    check(mode.automatic(),"five fixed units use joint trial");
    const char* reason=nullptr;
    check(tryPrediction(vent,thermal,c,logs,mode,&reason), "five-unit Newton convergence");
    for (int k=0;k<5;++k) {
        const auto& room=thermal.getNode("R"+std::to_string(k));
        const auto& ac=thermal.getNode("AC"+std::to_string(k));
        const double q=.15*archenv::DENSITY_DRY_AIR*archenv::SPECIFIC_HEAT_AIR*
            (ac.current_t-room.current_t);
        check(room.current_t<20. && ac.current_t<=60. && q>0. && q<=300. &&
              ac.aircon_control_state==AirconControlState::CapacityLimited,
              "five-unit physical capacity limits");
    }
    check(thermal.getLastThermalMaxBalance()<1e-5,"five-unit thermal balance");
}

// Passive heat transport must not be excluded by the raw node count or
// lack of pressure unknowns. Schur reduction operates on the real rows.
void largePrescribedPressureWall(SimulationConstants c) {
    c.pressureCalc=c.temperatureCalc=true;
    c.humidityCalc=c.moistureCouplingEnabled=c.moistEnthalpyEnabled=false;
    c.temperatureRelaxation=1.;
    VertexProperties a{},b{};
    a.key="A"; a.type="normal"; a.current_t=20.;
    b.key="B"; b.type="normal"; b.current_t=0.;
    std::vector<VertexProperties> nodes{a,b};
    std::vector<EdgeProperties> walls;
    std::string previous="A";
    for (int k=0;k<80;++k) {
        VertexProperties layer{};
        layer.key="W"+std::to_string(k); layer.type="layer";
        layer.calc_t=true; layer.current_t=10.;
        nodes.push_back(layer);
        auto e=edge("conductance",previous,layer.key,0.);
        e.conductance=10.; walls.push_back(e); previous=layer.key;
    }
    auto e=edge("conductance",previous,"B",0.);
    e.conductance=10.; walls.push_back(e);
    VentilationNetwork vent; ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,{},c,logs);
    thermal.buildFromData(nodes,walls,{},c,logs);
    const TrialMode mode(selectedMode(vent,thermal,c));
    check(mode.name==TrialMode::directName && mode.coupled() &&
          mode.method()==Method::DirectNewton,"large wall selects coupled direct Newton");
    const auto result=predict(vent,thermal,c,Method::DirectNewton);
    check(result.accepted && result.pressures==0 && result.walls>0 &&
          result.fullHeatResidual<1e-5,"large wall joint row reduction");
    check(tryPrediction(vent,thermal,c,logs,mode) &&
          thermal.getLastThermalConverged() && thermal.getLastThermalMaxBalance()<1e-5,
          "runtime direct path executes the same joint trial and checks heat balance");
    for (int k=0;k<80;++k)
        check(std::abs(thermal.getNode("W"+std::to_string(k)).current_t-
                       20.*(80.-k)/81.)<1e-6,"series conduction across 80 layers");
}

// Water reduction must not turn sensible transport into enthalpy transport.
// Its full thermal postprocess has no dry-row edge cache.
void directCoolingWater(SimulationConstants c, const std::string& latent="rh95",
                        double rating=8., double surfaceFloor=5., const std::string& model="RAC") {
    c.humidityCalc = c.moistureCouplingEnabled = true;
    c.moistEnthalpyEnabled = latent!="rh95";
    c.ventilationMoistDensity = c.ventilationMassBalance = false;
    c.temperatureRelaxation = c.humidityRelaxation = 1.;
    c.latentCouplingMode = 0;
    VertexProperties oa{}, room{}, ac{};
    oa.key="OA"; oa.type="normal"; oa.current_t=32.; oa.current_x=.012;
    room.key="R"; room.type="normal"; room.calc_p=room.calc_t=room.calc_x=true;
    room.current_t=27.; room.current_x=.012; room.v=40.;
    ac.key="AC"; ac.type="aircon"; ac.calc_t=ac.calc_x=true;
    ac.current_t=22.; ac.current_x=.010; ac.on=true; ac.model=model;
    ac.in_node=ac.set_node="R"; ac.outside_node="OA";
    ac.current_mode=AirconRequestedMode::Cooling;
    ac.current_pre_temp=ac.current_requested_pre_temp=27.;
    ac.aircon_control_state=AirconControlState::SetpointControlled;
    ac.ac_spec=nlohmann::json::parse(R"({"Q":{"heating":{"max":8.0},"cooling":{"max":8.0}},"latent_method":"rh95"})");
    ac.ac_spec["latent_method"]=latent;
    if (model=="IDEAL") ac.ac_spec.erase("Q");
    else ac.ac_spec["Q"]["cooling"]["max"]=rating;
    ac.ac_spec["bf"]=.2; ac.ac_spec["Af"]=.133; ac.ac_spec["Ao"]=4.84;
    ac.min_coil_temperature=surfaceFloor;
    ac.initializeAirconSpec();
    auto fixed=[](const char* from,const char* to,double volume) {
        auto e=edge("fixed_flow",from,to,0.);
        e.has_prescribed_vol=true; e.current_vol=volume;
        return e;
    };
    auto gap=edge("gap","R","OA",0.); gap.a=.01; gap.n=1.;
    auto wall=edge("conductance","OA","R",0.); wall.conductance=80.;
    const std::vector<EdgeProperties> flows={fixed("OA","R",.02),fixed("R","OA",.019),
        fixed("R","AC",.15),fixed("AC","R",.15),gap};
    VentilationNetwork vent; ThermalNetwork thermal; HumidityNetwork humidity;
    std::ostringstream logs;
    vent.buildFromData({oa,room,ac},flows,c,logs);
    thermal.buildFromData({oa,room,ac},{wall},flows,c,logs);
    ThermalSolverLinearDirect::captureUnconstrainedTemperatureReference(thermal);
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v : thermal.getGraph().vertices()) history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    const char* reason=nullptr;
    const bool accepted=tryPrediction(vent,thermal,c,logs,TrialMode(
        c.moistEnthalpyEnabled ? "newton_moist_coupled" : "auto_hvac"),&reason,false,nullptr,&humidity);
    check(accepted && thermal.getLastThermalConverged(),
          std::string("sensible cooling water trial ")+model+": "+(reason?reason:"none"));
    const auto& unit=thermal.getNode("AC");
    const double tr=thermal.getNode("R").current_t;
    const bool limited=rating<1. || surfaceFloor>5.;
    check((limited ? tr>27. : std::abs(tr-27.)<1e-6) &&
          thermal.getLastThermalMaxBalance()<1e-5,"direct water trial full heat balance");
    check((unit.aircon_control_state==AirconControlState::CapacityLimited)==limited,
          "direct cooling constraint state");
    if (c.moistEnthalpyEnabled) {
        // Test independently computed full coil duty and all columns of
        // the actual min-complementarity residual, away from row ties.
        const auto& x=humidity.humiditySolverContext().xSolved;
        const double xi=x[thermal.getKeyToVertex().at("R")], xo=x[thermal.getKeyToVertex().at("AC")];
        const double m=.15*archenv::DENSITY_DRY_AIR;
        const double q=m*thermal_moist_air::enthalpyRise(unit.current_t,xo,tr,xi);
        const auto loads=aircon::latent::evaluateCoolingCoil(unit,tr,unit.current_t,xi,m);
        check(q>0. && q<=rating*1000. && loads.coilTemp>=surfaceFloor,"direct cooling physical limits");
        if (rating<1.) check(std::abs(q-(rating*1000.-.0005))<1e-5,"rating row binding");
        if (surfaceFloor>5.) check(loads.coilTemp-surfaceFloor<1e-6,"surface row binding");
        coupled_solver::test::checkReducedJacobian(vent,thermal,c,false,false,&humidity);
    } else {
        check(ThermalSolverLinearDirect::validateCurrentState(thermal,c,1e-6,logs),
              "sensible water trial independent postprocess");
    }
}

void moistDirect(SimulationConstants c) {
    c.humidityCalc = c.moistEnthalpyEnabled = c.moistureCouplingEnabled = true;
    c.temperatureRelaxation = c.humidityRelaxation = 1.;
    c.ventilationMoistDensity = false;
    c.ventilationMassBalance = false;
    std::vector<VertexProperties> nodes;
    for (std::string name : {"L","A","R"}) {
        VertexProperties v{};
        v.key = name;
        v.type = "normal";
        v.calc_p = v.calc_t = v.calc_x = name == "A";
        v.current_t = name == "L" ? 24. : 20.;
        v.current_x = name == "L" ? 0.010 : 0.008;
        v.current_p = name == "L" ? 8. : 0.;
        nodes.push_back(v);
    }
    nodes[1].current_p = 3.;
    const std::vector<EdgeProperties> links = {
        edge("simple_opening","L","A",0.), edge("simple_opening","A","R",0.)};
    VentilationNetwork vent;
    ThermalNetwork thermal;
    std::ostringstream logs;
    vent.buildFromData(nodes,links,c,logs);
    thermal.buildFromData(nodes,{},links,c,logs);
    const auto& room = thermal.getNode("A");
    const auto& a = vent.getNode("A");
    unsetenv("VTSIMNX_BETA_COUPLING");
    const char* automatic = selectedMode(vent,thermal,c);
    check(automatic && std::string(automatic) == "newton_moist_coupled", "default moist PTX");
    setenv("VTSIMNX_BETA_COUPLING","moist_sequential",1);
    const auto retired = selectedMode(vent,thermal,c);
    check(retired && std::string(retired)=="moist_sequential" && !coupled_solver::TrialMode(retired).method(),
          "explicit retired mode cannot silently select a default method");
    auto sensible = c;
    sensible.moistEnthalpyEnabled = false;
    const char* ordinaryMode = selectedMode(vent,thermal,sensible);
    check(!ordinaryMode || std::string(ordinaryMode) != "newton_moist_coupled", "no enthalpy activation");
    check(ordinaryMode && !coupled_solver::TrialMode(ordinaryMode).method() &&
          std::string(coupling_options::requestedMode()) == retired, "retired override is explicit for both energy equations");
    unsetenv("VTSIMNX_BETA_COUPLING");
    const char* sensibleDefault = selectedMode(vent,thermal,sensible);
    check(sensibleDefault && coupled_solver::TrialMode(sensibleDefault).coupled() &&
          !coupled_solver::TrialMode(sensibleDefault).moist(), "default restores sensible coupling");
    setenv("VTSIMNX_BETA_COUPLING","0",1);
    check(std::string(selectedMode(vent,thermal,c)) == "0", "legacy sequential override");
    unsetenv("VTSIMNX_BETA_COUPLING");

    auto unsupported = c;
    unsupported.ventilationMoistDensity = true;
    check(!predict(vent,thermal,unsupported,Method::CoupledNewton).accepted &&
          a.current_p == 3., "unsupported density leaves pressure unchanged");
    // Without timestep history, a reduced water solve cannot be attempted.
    check(!predict(vent,thermal,c,Method::CoupledNewton).accepted,
          "missing water history rejects reduced PT");
    std::vector<double> history(thermal.getGraph().vertexCount());
    for (auto v : thermal.getGraph().vertices())
        history[v]=thermal.getGraph()[v].current_x;
    thermal.setMoistEnthalpyHumidityXn(history);
    const auto coupled=predict(vent,thermal,c,Method::CoupledNewton);
    check(coupled.accepted && coupled.humidities==1 && coupled.fullHeatResidual<1e-5,
          "actual reduced P/T/X solve");
    check(std::abs(a.current_p-4.)<1e-6 && std::abs(room.current_t-24.)<1e-6,
          "balanced transport implies source temperature and humidity");
    // The same production humidity step applies the already-solved X after
    // trial acceptance; a rejected Newton step cannot write it.
    check(room.current_x==.008 && a.current_x==.008,"candidate humidity is not committed");
    HumidityNetwork humidity;
    check(tryPrediction(vent,thermal,c,logs,TrialMode(selectedMode(vent,thermal,c)),nullptr,false,nullptr,&humidity),
          "coupled trial using the ordinary humidity workspace");
    auto& workspace=humidity.humiditySolverContext();
    auto& terms=humidity.termsBuffer();
    humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(),vent,terms);
    const auto solved=core::humidity::solveHumidityImplicitStep(
        thermal.getGraph(),terms,c.timestep,c.humiditySolverTolerance,workspace);
    const auto v=thermal.getKeyToVertex().at("A");
    // The reduced mixing row adds a multiple of the air balance. The
    // accepted-state water solve retains the original mass-flow balance;
    // roundoff in the air equation may make its matrix differ. Test the
    // physical solution first, then exact reuse of the same ordinary row.
    check(solved.converged &&
          std::abs(workspace.xSolved[v]-.010)<1e-12,"ordinary update agrees with accepted water solution");
    const auto repeated=core::humidity::solveHumidityImplicitStep(
        thermal.getGraph(),terms,c.timestep,c.humiditySolverTolerance,workspace);
    check(repeated.converged && repeated.solutionReuse==1 && repeated.factorizes==0 &&
          std::abs(workspace.xSolved[v]-.010)<1e-12,"unchanged ordinary water matrix reuses solution");
    // A scheduled liquid drain is a constant RHS in the linear water
    // block. Its energy source is held fixed during this outer phase trial.
    // The ordinary phase solver, not the Newton trial, updates that rate.
    auto inletMass = [&]() {
        const auto& g = vent.getGraph();
        for (auto e : g.edges()) {
            if (g[g.source(e)].key=="L" && g[g.target(e)].key=="A")
                return archenv::DENSITY_DRY_AIR*g[e].advection_density_ratio*g[e].flow_rate;
        }
        return 0.;
    };
    const double drain=.001*inletMass();
    check(drain>0.,"positive prescribed drain");
    workspace.roomCondensation[v]=drain;
    const double source=-4212.8*room.current_t*drain;
    thermal.getNode("A").heat_source=source;
    check(tryPrediction(vent,thermal,c,logs,TrialMode(selectedMode(vent,thermal,c)),nullptr,false,nullptr,&humidity),
          "fixed condensation RHS can use reduced PTX");
    check(workspace.roomCondensation.at(v)==drain,"Newton must not change drain rate");
    humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(),vent,terms);
    const auto drained=core::humidity::solveHumidityImplicitStep(
        thermal.getGraph(),terms,c.timestep,c.humiditySolverTolerance,workspace);
    const double actualMass=inletMass();
    const double expectedX=.010-drain/actualMass;
    check(drained.converged && drained.solutionReuse==1 &&
          std::abs(workspace.xSolved[v]-expectedX)<1e-12,"drain water balance and reuse");
    const double residual=actualMass*(archenv::total_enthalpy_from_x(24.,.010)-
        archenv::total_enthalpy_from_x(room.current_t,expectedX))+source;
    check(std::abs(residual)<1e-5,"fixed drain independent heat balance");
    check(room.current_x==.008 && a.current_x==.008,"drain trial keeps humidity uncommitted");
    coupled_solver::test::checkReducedJacobian(vent,thermal,c,false,false,&humidity);
    workspace.roomCondensation.clear();
    thermal.getNode("A").heat_source=0.;
    auto phase=c;
    phase.latentCouplingMode=2;
    check(!predict(vent,thermal,phase,Method::CoupledNewton).accepted &&
          room.current_x==.008 && a.current_x==.008,"phase coupling keeps existing path");
}
} // namespace

static void waterStepBounds() {
    using core::humidity::feasibleWaterStep;
    Eigen::VectorXd x(3), decrease(3);
    x << .008, .002, 0.;
    decrease << .004, .008, -.001;
    check(feasibleWaterStep(x,decrease)==.25, "downstream humidity limits joint step");
    decrease << .008, -.001, 0.;
    check(feasibleWaterStep(x,decrease)==1., "zero humidity reachable without clipping");
    decrease[2]=.001;
    check(feasibleWaterStep(x,decrease)==0., "dry node forbids further drying");
}

int main() {
    {
        EdgeProperties fan{};
        fan.type = "fan";
        fan.current_enabled = true;
        check(!ventilation::couplesPressure(fan), "stopped fan separates pressure components");
        fan.q_max = .3;
        check(ventilation::couplesPressure(fan), "active fan connects pressure components");
        fan.has_prescribed_vol = true;
        fan.current_vol = .1;
        check(!ventilation::couplesPressure(fan) && !FlowCalculation::identicallyZeroFlow(fan),
              "prescribed transport has no pressure slope");
    }
    waterStepBounds();
    testReducedNewton();
    branchSweep();
    materialSweep();
    humidityDensityDerivatives(SimulationConstants{});
    coupledMoistDensityAnalyticJacobian();
    for (int mode : {0,1,2}) {
        SimulationConstants c{};
        c.temperatureCalc = c.pressureCalc = true;
        c.humidityCalc = c.concentrationCalc = false;
        c.ventilationMassBalance = mode != 0;
        c.ventilationOpeningDensityRho0 = mode == 2;
        c.ventilationTolerance = 1e-9;
        c.thermalTolerance = c.convergenceTolerance = 1e-6;
        c.timestep = 3600;
        c.logVerbosity = 0;
        ventilation::flow_curve::applySimulationTuning(c);
        if (mode == 0) {
            roomSweep(c);
            floatingPressure(c,true);
            floatingPressure(c,false);
            traceFlowMixing(c);
            fixedFlowMoistTX(c);
            wallOnlyTX(c);
            prescribedTemperaturePX(c,false);
            prescribedTemperaturePX(c,true);
            fixedHeatingFleet(c,30);
            fixedHeatingFleet(c,7200);
            largePrescribedPressureWall(c);
            directCoolingWater(c);
            directCoolingWater(c,"rh95",8.,5.,"DUCT_CENTRAL");
            directCoolingWater(c,"rh95",8.,5.,"IDEAL");
            for (bool wet : {false,true})
                for (bool guard : {false,true})
                    for (const std::string model : {"RAC","CRIEPI"})
                        directCapacityBound(c,wet,guard,model);
            for (bool guard : {false,true})
                for (const std::string model : {"RAC","CRIEPI"})
                    directCapacityBound(c,false,guard,model,false);
            for (bool wet : {false,true})
                for (bool prescribed : {false,true})
                    for (bool heating : {false,true})
                        directCapacityBound(c,wet,false,"DUCT_CENTRAL",heating,true,prescribed);
            // A retired experiment switch must not remove coupled limits.
            setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS","0",1);
            for (bool guard : {false,true})
                directCapacityBound(c,false,guard,"RAC",false);
            unsetenv("VTSIMNX_BETA_HVAC_CONSTRAINTS");
            for (const std::string latent : {"bf","coil_aoaf"}) {
                directCoolingWater(c,latent);
                directCoolingWater(c,latent,.3);
                directCoolingWater(c,latent,8.,25.);
            }
            moistDirect(c); moistWorkspaceReuse(c);
            moistWallReuse(c); moistDuctFan(c); moistDuctFan(c,true);
            for (const auto control : {AirconControlMode::HumidityPriority, AirconControlMode::TemperatureHumidity})
                moistDuctFan(c,true,control);
            for (const std::string kind : {"gap", "pressure_loss", "simple_opening"}) {
                zeroFlowWater(c, kind, false, false);
                zeroFlowWater(c, kind, true, false);
                zeroFlowWater(c, kind, false, true);
            }
        }
        ventilation::flow_curve::applySimulationTuning(c);
        volumeDutyDerivatives(c);
        ventilation::flow_curve::applySimulationTuning(c);
        derivatives();
        hvac(c);
        unbalancedMixer(c,true);
        unbalancedMixer(c,false);
        const auto reference = mixed(c,Method::DirectNewton,false);
        for (auto m : {Method::DirectNewton,Method::CoupledNewton}) {
            const auto reduced = mixed(c,m,true);
            for (size_t i=0;i<reference.size();++i)
                check(std::abs(reduced[i]-reference[i])<1e-5,"Schur comparison");
        }
        for (double wind : {-2.,2.}) {
            for (bool fan : {false,true}) {
                auto ref = run(c,Method::DirectNewton,wind,fan);
                auto y = run(c,Method::CoupledNewton,wind,fan,true);
                for (size_t k=0;k<y.size();++k)
                    check(std::abs(ref[k]-y[k]) < 1e-5, "joint Newton modes disagree from different initial states");
                auto damped=c;
                damped.temperatureRelaxation=.5;
                const auto relaxed=run(damped,Method::CoupledNewton,wind,fan,true);
                for (size_t k=0;k<relaxed.size();++k)
                    check(std::abs(ref[k]-relaxed[k])<1e-5, "damped coupled solution preserves the physical root");
            }
        }
    }
    ventilation::flow_curve::resetRuntimeTuningToDefaults();
}
