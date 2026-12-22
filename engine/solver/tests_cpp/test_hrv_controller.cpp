#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>

#include "hrv/hrv_controller.h"
#include "aircon/aircon_saturation.h"
#include <unordered_map>
#include "core/humidity/humidity_coupling.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "types/graph_types.h"
#include "archenv/include/archenv.h"

#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range.hpp>

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!(std::abs(actual - expected) <= tol)) {
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) + ")");
    }
}

VertexProperties makeNode(const std::string& key, const std::string& type, double t, double x) {
    VertexProperties v{};
    v.key = key;
    v.type = type;
    v.current_t = t;
    v.current_x = x;
    return v;
}

// Exercise both streams, all smooth flow regimes, and scalar T/X
// derivatives with the same law used by the production boundary update.
void checkBlend() {
    for (double inlet : {0.,.002,32.,.014}) {
        const double other = inlet < 1. ? .008 : 20.;
        for (double own : {.05,.15,-.05}) {
            for (double opposite : {.04,.2,-.03}) {
                const auto f = hrv::recoveryFraction(own,opposite,.65);
                const auto b = hrv::recoveryBlend(inlet,other,f);
                auto at = [](double i, double o, double m, double e) {
                    return hrv::recoveryBlend(i,o,hrv::recoveryFraction(m,e,.65)).value;
                };
                constexpr double eps=1e-6;
                expectNear(b.dInlet,(at(inlet+eps,other,own,opposite)-
                    at(inlet-eps,other,own,opposite))/(2*eps),1e-7,"blend inlet");
                expectNear(b.dOther,(at(inlet,other+eps,own,opposite)-
                    at(inlet,other-eps,own,opposite))/(2*eps),1e-7,"blend other");
                expectNear(b.dOwnMass,(at(inlet,other,own+eps,opposite)-
                    at(inlet,other,own-eps,opposite))/(2*eps),1e-6,"blend own mass");
                expectNear(b.dOtherMass,(at(inlet,other,own,opposite+eps)-
                    at(inlet,other,own,opposite-eps))/(2*eps),1e-6,"blend other mass");
            }
        }
    }
    for (double own : {0.,.1,-.1})
        expectNear(hrv::recoveryBlend(.002,.008,hrv::recoveryFraction(own,0.,.65)).value,
                   .002,1e-12,"stopped stream bypass");
    expectNear(hrv::recoveryBlend(.002,.008,hrv::recoveryFraction(.1,.1,.65)).value,
               .0059,1e-12,"equal mass blend");
}

// Eight derivatives at independent temperature, humidity and mass
// arguments. The actual two-stream energy recovery is checked separately.
void checkMoistExhaust() {
    for (auto oa : {hrv::AirState{0.,.002}, hrv::AirState{32.,.014}}) {
        const hrv::AirState ra{20.,.008};
        for (double ms : {.05,.15}) {
            for (double me : {.035,.1,.2}) {
                for (double etaX : {0.,.6}) {
                    const auto ts=hrv::recoveryFraction(ms,me,.8);
                    const auto xs=hrv::recoveryFraction(ms,me,etaX);
                    const auto te=hrv::recoveryFraction(me,ms,.8);
                    const auto xe=hrv::recoveryFraction(me,ms,etaX);
                    const double supplyT=hrv::recoveryBlend(oa.t,ra.t,ts).value;
                    const double supplyX=hrv::recoveryBlend(oa.x,ra.x,xs).value;
                    const double exhaustX=hrv::recoveryBlend(ra.x,oa.x,xe).value;
                    const auto e=hrv::moistExhaustTemperature(oa,ra,supplyT,exhaustX,te,xe);
                    auto h = [](double t, double x) { return 1006.*t+x*(2500800.+1846.*t); };
                    expectNear(ms*(h(supplyT,supplyX)-h(oa.t,oa.x)),
                               me*(h(ra.t,ra.x)-h(e.temperature,exhaustX)),1e-8,
                               "independent total enthalpy recovery");
                    using Args=std::array<double,8>;
                    const Args values{oa.t,oa.x,ra.t,ra.x,supplyT,exhaustX,me,ms};
                    const Args analytic{e.dOutdoor.t,e.dOutdoor.x,e.dReturn.t,e.dReturn.x,
                                        e.dSupplyT,e.dExhaustX,e.dOwnMass,e.dOtherMass};
                    auto at = [&](const Args& q) {
                        return hrv::moistExhaustTemperature({q[0],q[1]},{q[2],q[3]},q[4],q[5],
                            hrv::recoveryFraction(q[6],q[7],.8),
                            hrv::recoveryFraction(q[6],q[7],etaX)).temperature;
                    };
                    for (size_t k=0; k<values.size(); ++k) {
                        Args plus=values, minus=values;
                        constexpr double step=1e-7;
                        plus[k]+=step; minus[k]-=step;
                        expectNear(analytic[k],(at(plus)-at(minus))/(2*step),1e-5,"exhaust derivative");
                    }
                }
            }
        }
    }
}

// Same production water matrix, but the two massless recovery outlets
// have linear boundary rows instead of fixed X. Use independently
// balanced mass flows (including the makeup-air or exfiltration branch).
void checkWaterBlock() {
    ThermalNetwork thermal;
    const auto oa=thermal.addNode(makeNode("OA","normal",10.,.004));
    auto room=makeNode("R","normal",20.,.009);
    room.v=30.;
    room.calc_x=true;
    const auto r=thermal.addNode(room);
    const auto sa=thermal.addNode(makeNode("SA","hrv",15.,.006));
    const auto ea=thermal.addNode(makeNode("EA","normal",15.,.007));
    VentilationNetwork vent;
    for (const auto* key : {"OA","R","SA","EA"}) vent.addNode(thermal.getNode(key));
    auto branch = [&](const char* a, const char* b) {
        EdgeProperties e{};
        e.source=a; e.target=b; e.current_enabled=true;
        vent.addEdge(e);
    };
    branch("OA","SA"); branch("SA","R");
    branch("R","EA"); branch("EA","OA"); branch("R","OA");
    HumidityNetwork water;
    auto& terms=water.termsBuffer();
    auto& ctx=water.humiditySolverContext();
    const auto& graph=thermal.getGraph();
    const auto view=static_cast<const ThermalNetwork&>(thermal).nodeStateView();
    constexpr double dt=600., xo=.004, xn=.009, gen=2e-5;
    const double cap=archenv::DENSITY_DRY_AIR*room.v;
    for (double ms : {0.,.04,.12,-.03}) {
        for (double me : {0.,.035,.10,-.025}) {
            for (double eta : {0.,.6}) {
                for (auto e : boost::make_iterator_range(boost::edges(vent.getGraph()))) {
                    auto& ep=vent.getGraph()[e];
                    const double m=ep.source=="SA" || ep.target=="SA" ? ms :
                                   ep.source=="EA" || ep.target=="EA" ? me : ms-me;
                    ep.flow_rate=m/archenv::DENSITY_DRY_AIR;
                    ep.advection_density_ratio=1.;
                }
                water.buildTerms(view,vent,terms);
                expectTrue(terms.boundaryMix.empty(),"ordinary assembly clears boundary rows");
                expectTrue(terms.updateVertices.size()==1 && terms.updateVertices.front()==r,"room only");
                terms.genByVertex[r]=gen;
                const double fs=hrv::recoveryFraction(ms,me,eta).value;
                const double fe=hrv::recoveryFraction(me,ms,eta).value;
                terms.boundaryMix[sa]={{ms<0. ? r : oa,1.-fs},{r,fs}};
                terms.boundaryMix[ea]={{me<0. ? oa : r,1.-fe},{oa,fe}};
                terms.updateVertices.push_back(sa);
                terms.updateVertices.push_back(ea);
                ctx.xN={xo,xn,.006,.007};
                ctx.xIterate=ctx.xN;
                const auto result=core::humidity::solveHumidityImplicitStep(graph,terms,dt,1e-9,ctx);
                expectTrue(result.converged,"coupled recovery water solve");
                if (!result.converged) continue;
                // Independent scalar elimination of the recovery rows.
                const double out=std::max(-ms,0.)+std::max(me,0.)+std::max(ms-me,0.);
                const double feed=std::max(ms,0.)*(1.-fs)+std::max(-me,0.)+std::max(me-ms,0.);
                const double expected=(cap/dt*xn+gen+feed*xo)/(cap/dt+out-std::max(ms,0.)*fs);
                const double xr=ctx.xSolved[r], xs=ctx.xSolved[sa], xe=ctx.xSolved[ea];
                expectNear(xr,expected,1e-12,"room exact eliminated water balance");
                expectNear(xs,ms<0. ? xr : xo+fs*(xr-xo),1e-12,"supply boundary");
                expectNear(xe,me<0. ? xo : xr+fe*(xo-xr),1e-12,"exhaust boundary");
                if (ms>0. && me>0.) expectNear(ms*(xs-xo),me*(xr-xe),1e-12,"balanced water recovery");
                const auto reused=core::humidity::solveHumidityImplicitStep(graph,terms,dt,1e-9,ctx);
                expectTrue(reused.converged && reused.solutionReuse==1,"recovery block exact cache reuse");
                expectNear(graph[r].current_x,xn,0.,"trial leaves accepted X unchanged");
                water.buildTerms(view,vent,terms);
                terms.genByVertex[r]=gen;
                ctx.xIterate[sa]=xs;
                ctx.xIterate[ea]=xe;
                const auto ordinary=core::humidity::solveHumidityImplicitStep(graph,terms,dt,1e-9,ctx);
                expectTrue(ordinary.converged,"ordinary fixed boundary water solve");
                if (ordinary.converged) expectNear(ctx.xSolved[r],xr,1e-12,"ordinary water update same room X");
            }
        }
    }
}

} // namespace

void checkLiquidEquilibrium() {
    using archenv::total_enthalpy_from_x;
    const auto dry=hrv::equilibrateLiquid({20.,.005});
    expectNear(dry.air.t,20.,0.,"dry outlet unchanged");
    expectNear(dry.air.x,.005,0.,"dry humidity unchanged");
    expectNear(dry.liquid,0.,0.,"dry outlet has no drain");
    for (const auto inlet : {hrv::AirState{8.,.010},hrv::AirState{24.,.024}}) {
        const auto wet=hrv::equilibrateLiquid(inlet);
        expectTrue(!wet.unsupportedFrozen && wet.liquid > 0.,"liquid drain active");
        expectTrue(wet.air.t > inlet.t,"latent heat warms the outlet");
        expectNear(wet.air.x + wet.liquid,inlet.x,1e-14,"water conservation");
        const double hl=archenv::LATENT_HEAT_VAPORIZATION +
            archenv::SPECIFIC_HEAT_WATER_VAPOR*wet.air.t-archenv::vapor_latent_heat(wet.air.t);
        expectNear(total_enthalpy_from_x(wet.air.t,wet.air.x)+wet.liquid*hl,
                   total_enthalpy_from_x(inlet.t,inlet.x),1e-8,"air plus liquid enthalpy conservation");
        expectTrue(wet.air.x <= archenv::absolute_humidity(wet.air.t,100.),"saturated physical outlet");
    }
    const auto frozen=hrv::equilibrateLiquid({-10.,.002});
    expectTrue(frozen.unsupportedFrozen,"separate unsupported frost domain");
    expectNear(frozen.air.t,-10.,0.,"no fictitious frost energy");
    expectNear(frozen.liquid,0.,0.,"no fictitious liquid drain");
}

// Exercise the forward four-port equilibrium using the real recovered wet
// states, with an independent dry-exchange and liquid enthalpy ledger.
// Keeping dry-exchange T/X distinct from final T/X is essential for a
// future reduced PTX moisture row: Xsat(T) and the drain energy must both
// refer to the corrected wet state.
void checkMoistRecoveryEquilibrium() {
    struct Case { hrv::AirState oa, ra; };
    const std::array<Case,3> cases{{
        {{5.,.003},{20.,.012}},       // wet EA in sensible winter recovery
        {{32.,.028},{24.,.009}},      // wet SA in sensible summer recovery
        {{15.,.004},{22.,.006}}       // dry reference
    }};
    auto h = [](hrv::AirState a) { return 1006.*a.t+a.x*(2500800.+1846.*a.t); };
    auto hl = [](double t) { return (1846.+2366.8)*t; };
    int wetSupply=0, wetExhaust=0, dryOutlets=0;
    for (const auto& s : cases) {
        for (double ms : {.05,.1}) for (double me : {.05,.1}) {
            for (double etaX : {0.,.6}) {
                constexpr double etaT=.8;
                const double m=std::min(ms,me);
                const hrv::AirState drySupply{s.oa.t+etaT*m/ms*(s.ra.t-s.oa.t),
                                              s.oa.x+etaX*m/ms*(s.ra.x-s.oa.x)};
                const hrv::AirState dryExhaust{s.ra.t+etaT*m/me*(s.oa.t-s.ra.t),
                                               s.ra.x+etaX*m/me*(s.oa.x-s.ra.x)};
                const auto result=hrv::equilibrateMoistRecovery(s.oa,s.ra,drySupply,dryExhaust,
                    hrv::recoveryFraction(me,ms,etaT),hrv::recoveryFraction(me,ms,etaX));
                const auto& sa=result.supply;
                const auto& ea=result.exhaust;
                expectTrue(!sa.unsupportedFrozen && !ea.unsupportedFrozen,"nonfrozen recovery domain");
                expectTrue(sa.liquid>=0. && ea.liquid>=0.,"nonnegative separate drains");
                expectNear(ms*s.oa.x+me*s.ra.x,
                           ms*(sa.air.x+sa.liquid)+me*(ea.air.x+ea.liquid),
                           1e-12,"four-port water including both drains");
                expectNear(ms*h(s.oa)+me*h(s.ra),
                           ms*(h(sa.air)+sa.liquid*hl(sa.air.t))+
                           me*(h(ea.air)+ea.liquid*hl(ea.air.t)),
                           1e-7,"four-port moist energy including both drains");
                for (const auto* outlet : {&sa,&ea}) {
                    expectTrue(outlet->air.x<=archenv::absolute_humidity(outlet->air.t,100.),
                               "outlet unsaturated or saturated");
                    if (outlet->liquid==0.) ++dryOutlets;
                }
                wetSupply+=sa.liquid>0.;
                wetExhaust+=ea.liquid>0.;
                // Independent local wet-row water closure for given T:
                // Xdry = Xwet + liquid, with Xwet the corrected boundary.
                expectNear(sa.air.x+sa.liquid,drySupply.x,1e-14,"supply water row");
                expectNear(ea.air.x+ea.liquid,dryExhaust.x,1e-14,"exhaust water row");
                if (sa.liquid>0.) expectTrue(sa.air.t>drySupply.t,"wet supply latent heating");
            }
        }
    }
    expectTrue(wetSupply>0 && wetExhaust>0 && dryOutlets>0,"both wet branches and dry domain covered");
}

// Validate the dry exchange chain required by both wet thermal rows.
// The reference is a four-port conservation ledger, not a call to the
// implementation of moistExhaustTemperature.
void checkDryRecoveryRows() {
    for (const auto oa : {hrv::AirState{5.,.003},hrv::AirState{32.,.025}}) {
        const hrv::AirState ra{23.,.010};
        for (const double ms : {.06,.15}) for (const double etaX : {0.,.1,.6}) {
            constexpr double me=.1, etaT=.8;
            const std::array<double,6> a{{oa.t,oa.x,ra.t,ra.x,ms,me}};
            auto reference=[&](const std::array<double,6>& q) {
                const double m=std::min(q[4],q[5]);
                const hrv::AirState sa{q[0]+etaT*m/q[4]*(q[2]-q[0]),
                    q[1]+etaX*m/q[4]*(q[3]-q[1])};
                const double ex=q[3]-etaX*m/q[5]*(q[3]-q[1]);
                auto h=[](double t,double x){return 1006.*t+x*(2500800.+1846.*t);};
                const double he=h(q[2],q[3])-q[4]/q[5]*(h(sa.t,sa.x)-h(q[0],q[1]));
                return std::array<hrv::AirState,2>{{sa,{(he-2500800.*ex)/(1006.+1846.*ex),ex}}};
            };
            const auto rows=hrv::dryRecoveryRows(oa,ra,ms,me,etaT,etaX);
            const auto expected=reference(a);
            const std::array<hrv::DryOutletRow,2> actual{{rows.supply,rows.exhaust}};
            for (std::size_t k=0;k<2;++k) {
                const auto& row=actual[k];
                expectNear(row.state.t,expected[k].t,1e-10,"forward dry T");
                expectNear(row.state.x,expected[k].x,1e-14,"forward dry X");
                const std::array<hrv::AirState,6> d{{row.dOutdoorT,row.dOutdoorX,
                    row.dReturnT,row.dReturnX,row.dSupplyMass,row.dExhaustMass}};
                for (std::size_t j=0;j<a.size();++j) {
                    auto p=a, m=a;
                    const double eps=j==1 || j==3 ? 1e-8 : (j>=4 ? 1e-7 : 1e-5);
                    p[j]+=eps; m[j]-=eps;
                    const auto hi=reference(p)[k], lo=reference(m)[k];
                    expectNear(d[j].t,(hi.t-lo.t)/(2*eps),1e-3,"dry recovery T chain");
                    expectNear(d[j].x,(hi.x-lo.x)/(2*eps),1e-8,"dry recovery X chain");
                }
            }
        }
    }
}

// The local wet-row energy residual and all four partial derivatives must
// agree with an independent moist air + liquid ledger, at a wet solution
// and away from it. Phase switches and frost are not differentiated here.
void checkLiquidEnergyRow() {
    auto independent = [](hrv::AirState dry, hrv::AirState out) {
        auto h = [](hrv::AirState a) { return 1006.*a.t+a.x*(2500800.+1846.*a.t); };
        return h(out)+(dry.x-out.x)*(1846.+2366.8)*out.t-h(dry);
    };
    for (auto dry : {hrv::AirState{3.,.007},hrv::AirState{8.,.010},
                     hrv::AirState{24.,.024},hrv::AirState{30.,.035}}) {
        const auto wet = hrv::equilibrateLiquid(dry);
        expectTrue(wet.liquid>0. && !wet.unsupportedFrozen,"energy row wet reference");
        for (double offset : {0.,.2,-.2}) {
            auto out=wet.air;
            out.t+=offset;
            const auto row=hrv::liquidEnergyRow(dry,out);
            expectNear(row.residual,independent(dry,out),1e-8,"wet energy residual independent ledger");
            if (offset==0.) expectNear(row.residual,0.,1e-8,"wet equilibrium solves energy row");
            const std::array<double,4> derivatives{row.dDry.t,row.dDry.x,row.dOutlet.t,row.dOutlet.x};
            const std::array<double,4> values{dry.t,dry.x,out.t,out.x};
            for (std::size_t k=0;k<4;++k) {
                auto plus=values,minus=values;
                const double step=k%2 ? 1e-7 : 1e-5;
                plus[k]+=step; minus[k]-=step;
                const double central=(independent({plus[0],plus[1]},{plus[2],plus[3]})-
                    independent({minus[0],minus[1]},{minus[2],minus[3]}))/(2*step);
                expectNear(derivatives[k],central,1e-3,"wet energy row derivative");
            }
        }
    }
}

// Fixed candidate P/T and a known phase set: a wet outlet has an
// identity water row X=Xsat(T), a dry outlet retains its mixing row.
// Check the real water block, including one-sided drains and the response
// of the room and other algebraic boundary to a unit wet-row source.
void checkWetRecoveryWaterBlock() {
    ThermalNetwork thermal;
    const auto oa=thermal.addNode(makeNode("OA","normal",5.,.003));
    auto room=makeNode("R","normal",20.,.012);
    room.v=30.; room.calc_x=true;
    const auto r=thermal.addNode(room);
    const auto sa=thermal.addNode(makeNode("SA","hrv",15.,.006));
    const auto ea=thermal.addNode(makeNode("EA","normal",15.,.007));
    VentilationNetwork vent;
    for (const auto* key : {"OA","R","SA","EA"}) vent.addNode(thermal.getNode(key));
    auto branch = [&](const char* a, const char* b) {
        EdgeProperties e{};
        e.source=a; e.target=b; e.current_enabled=true;
        vent.addEdge(e);
    };
    branch("OA","SA"); branch("SA","R");
    branch("R","EA"); branch("EA","OA"); branch("R","OA");
    HumidityNetwork water;
    auto& terms=water.termsBuffer();
    auto& ctx=water.humiditySolverContext();
    const auto& graph=thermal.getGraph();
    struct Case { hrv::AirState oa, ra; };
    const std::array<Case,3> cases{{{{5.,.003},{20.,.012}},
                                    {{32.,.028},{24.,.009}},
                                    {{15.,.004},{22.,.006}}}};
    constexpr double dt=600.;
    const double cap=archenv::DENSITY_DRY_AIR*room.v;
    int wetRows=0,dryRows=0;
    for (const auto& s : cases) {
        thermal.getNode("OA").current_x=s.oa.x;
        thermal.getNode("R").current_x=s.ra.x;
        for (double ms : {.05,.1}) for (double me : {.05,.1}) for (double etaX : {0.,.6}) {
            constexpr double etaT=.8;
            const auto ts=hrv::recoveryFraction(ms,me,etaT);
            const auto xs=hrv::recoveryFraction(ms,me,etaX);
            const auto te=hrv::recoveryFraction(me,ms,etaT);
            const auto xe=hrv::recoveryFraction(me,ms,etaX);
            const hrv::AirState drySA{hrv::recoveryBlend(s.oa.t,s.ra.t,ts).value,
                                       hrv::recoveryBlend(s.oa.x,s.ra.x,xs).value};
            const hrv::AirState dryEA{hrv::recoveryBlend(s.ra.t,s.oa.t,te).value,
                                       hrv::recoveryBlend(s.ra.x,s.oa.x,xe).value};
            const auto wet=hrv::equilibrateMoistRecovery(s.oa,s.ra,drySA,dryEA,te,xe);
            for (auto e : boost::make_iterator_range(boost::edges(vent.getGraph()))) {
                auto& ep=vent.getGraph()[e];
                const double m=ep.source=="SA" || ep.target=="SA" ? ms :
                               ep.source=="EA" || ep.target=="EA" ? me : ms-me;
                ep.flow_rate=m/archenv::DENSITY_DRY_AIR;
                ep.advection_density_ratio=1.;
            }
            water.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(),vent,terms);
            const double xn=s.ra.x-.0001;
            const double out=me+std::max(ms-me,0.);
            terms.genByVertex[r]=cap/dt*(s.ra.x-xn)+out*s.ra.x-
                ms*wet.supply.air.x-std::max(me-ms,0.)*s.oa.x;
            std::unordered_map<Vertex,double> fixed;
            auto bind = [&](Vertex v, Vertex a, Vertex b, double f, const hrv::LiquidEquilibrium& q) {
                if (q.liquid>0.) {
                    // Identical conservative saturation target as the sequential equilibrium.
                    fixed[v]=aircon::latent::saturationHumidityUpperBound(q.air.t);
                    ++wetRows;
                } else {
                    terms.boundaryMix[v]={{a,1.-f},{b,f}};
                    ++dryRows;
                }
                terms.updateVertices.push_back(v);
            };
            bind(sa,oa,r,xs.value,wet.supply);
            bind(ea,r,oa,xe.value,wet.exhaust);
            ctx.xN={s.oa.x,xn,.006,.007};
            ctx.xIterate=ctx.xN;
            const auto stats=core::humidity::solveHumidityImplicitStep(graph,terms,dt,1e-9,ctx,&fixed);
            expectTrue(stats.converged,"fixed-temperature wet-boundary water solve");
            if (!stats.converged) continue;
            expectNear(ctx.xSolved[r],s.ra.x,1e-12,"independent room water balance");
            expectNear(ctx.xSolved[sa],wet.supply.air.x,1e-12,"supply wet/dry row");
            expectNear(ctx.xSolved[ea],wet.exhaust.air.x,1e-12,"exhaust wet/dry row");
            for (const auto& [v,value] : fixed) {
                Eigen::VectorXd rhs=Eigen::VectorXd::Zero(ctx.matrix.rows());
                rhs[ctx.rowByVertex.at(v)]=1.;
                const Eigen::VectorXd response=ctx.solver->solve(rhs);
                const double denom=cap/dt+out-(fixed.count(sa)?0.:ms*xs.value);
                expectNear(response[ctx.rowByVertex.at(r)],v==sa?ms/denom:0.,1e-10,
                           "independent room sensitivity to wet boundary");
                expectNear(response[ctx.rowByVertex.at(v)],1.,1e-12,"wet identity response");
                expectTrue((ctx.matrix*response-rhs).norm()<1e-10,"wet sensitivity linear residual");
            }
            expectNear(graph[r].current_x,s.ra.x,0.,"candidate does not commit room humidity");
        }
    }
    expectTrue(wetRows>0 && dryRows>0,"wet/dry fixed-temperature water rows exercised");
}

int main() {
    checkLiquidEquilibrium();
    checkLiquidEnergyRow();
    checkDryRecoveryRows();
    checkWetRecoveryWaterBlock();
    checkMoistRecoveryEquilibrium();
    checkBlend();
    checkMoistExhaust();
    checkWaterBlock();
    ThermalNetwork thermal;
    thermal.addNode(makeNode("OA", "normal", 0.0, 0.002));
    thermal.addNode(makeNode("ROOM", "normal", 20.0, 0.008));
    {
        auto sa = makeNode("HRV1", "hrv", 0.0, 0.0);
        sa.outside_node = "OA";
        sa.in_node = "ROOM";
        sa.set_node = "ROOM";
        sa.model = "total";
        sa.ac_spec = nlohmann::json{
            {"eta_t", 0.5},
            {"eta_x", 0.4},
            {"recovery", "total"},
            {"exhaust_node", "HRV1_exhaust"},
        };
        thermal.addNode(sa);
        thermal.addNode(makeNode("HRV1_exhaust", "normal", 0.0, 0.0));
    }

    VentilationNetwork vent;
    for (const auto& key : {"OA","ROOM","HRV1","HRV1_exhaust"})
        vent.addNode(thermal.getNode(key));
    auto branch = [&](const char* a, const char* b, double q, double ratio) {
        EdgeProperties e{};
        e.source = a; e.target = b; e.flow_rate = q; e.advection_density_ratio = ratio;
        vent.addEdge(e);
    };
    // Equal volumetric flow but unequal mass flow (as with fan PQ).
    branch("OA","HRV1",.1,1.2);
    branch("ROOM","HRV1_exhaust",.1,.6);
    const auto e = boost::edge(vent.getKeyToVertex().at("ROOM"),
                               vent.getKeyToVertex().at("HRV1_exhaust"),vent.getGraph()).first;
    auto& exhaustFlow = vent.getGraph()[e];
    std::ostringstream logs;
    const auto& sa = thermal.getNode("HRV1");
    const auto& ea = thermal.getNode("HRV1_exhaust");
    const double ms = .1*1.2*archenv::DENSITY_DRY_AIR;
    const double me = .1*.6*archenv::DENSITY_DRY_AIR;
    hrv::updateSupplyBoundaries(thermal,vent,false,logs,0);
    expectNear(sa.current_t,5.,1e-9,"unequal mass supply temperature");
    expectNear(sa.current_x,.0032,1e-12,"unequal mass supply humidity");
    expectNear(ea.current_t,10.,1e-9,"exhaust temperature after exchange");
    expectNear(ea.current_x,.0056,1e-12,"exhaust humidity after exchange");
    auto sens = hrv::collectSensibleRecoveredW(thermal,vent);
    auto lat = hrv::collectLatentRecoveredW(thermal,vent);
    expectTrue(sens.size()==1 && lat.size()==1,"one HRV key");
    expectNear(sens[0],ms*archenv::SPECIFIC_HEAT_AIR*5.,1e-8,"actual supply gain");
    expectNear(sens[0],me*archenv::SPECIFIC_HEAT_AIR*10.,1e-8,"equal exhaust loss");
    expectNear(lat[0],ms*archenv::LATENT_HEAT_VAPORIZATION*.0012,1e-8,"actual vapour transfer");

    for (double q : {0.,-.1}) {
        exhaustFlow.flow_rate=q;
        hrv::updateSupplyBoundaries(thermal,vent,false,logs,0);
        expectNear(sa.current_t,0.,1e-9,"no recovery with stopped/reversed exhaust");
        expectNear(sa.current_x,.002,1e-12,"no moisture recovery");
        expectNear(ea.current_t,q<0.?0.:20.,1e-9,"exhaust bypass");
        expectNear(hrv::collectSensibleRecoveredW(thermal,vent)[0],0.,1e-9,"zero sensible output");
        expectNear(hrv::collectLatentRecoveredW(thermal,vent)[0],0.,1e-9,"zero latent output");
    }
    exhaustFlow.flow_rate=.1;
    exhaustFlow.current_enabled=false;
    hrv::updateSupplyBoundaries(thermal,vent,false,logs,0);
    expectNear(sa.current_t,0.,1e-9,"disabled branch");
    exhaustFlow.current_enabled=true;
    // Piecewise effectiveness derivative used by the Newton Jacobian.
    const auto f=hrv::recoveryFraction(ms,me,.5);
    const double eps=1e-7;
    expectNear(f.dOwn,(hrv::recoveryFraction(ms+eps,me,.5).value-
                       hrv::recoveryFraction(ms-eps,me,.5).value)/(2*eps),1e-7,"own derivative");
    expectNear(f.dOther,(hrv::recoveryFraction(ms,me+eps,.5).value-
                         hrv::recoveryFraction(ms,me-eps,.5).value)/(2*eps),1e-7,"other derivative");

    auto& node=thermal.getNode("HRV1");
    node.model="sensible";
    node.ac_spec["recovery"]="sensible";
    hrv::updateSupplyBoundaries(thermal,vent,false,logs,0);
    expectNear(sa.current_x,.002,1e-12,"sensible supply humidity");
    expectNear(ea.current_x,.008,1e-12,"sensible exhaust humidity");
    expectNear(hrv::collectLatentRecoveredW(thermal,vent)[0],0.,1e-9,"sensible latent output");

    // Condensate must disappear immediately on stopping/reversing either
    // stream, not be retained as a stale outlet temperature or humidity.
    thermal.getNode("OA").current_t=5.;
    thermal.getNode("OA").current_x=.003;
    thermal.getNode("ROOM").current_t=20.;
    thermal.getNode("ROOM").current_x=.012;
    node.ac_spec["eta_t"]=.8;
    const auto es = boost::edge(vent.getKeyToVertex().at("OA"),
                                vent.getKeyToVertex().at("HRV1"),vent.getGraph()).first;
    auto& supplyFlow = vent.getGraph()[es];
    // In a sensible room calculation the dry exchange is unchanged,
    // but a wet outlet must conserve local air + liquid enthalpy.
    const auto dry=hrv::dryRecoveryRows({5.,.003},{20.,.012},ms,me,.8,0.,false);
    expectNear(dry.supply.state.t,11.,1e-12,"sensible dry supply");
    expectNear(dry.exhaust.state.t,8.,1e-12,"sensible dry exhaust");
    const auto local=hrv::equilibrateLiquid(dry.exhaust.state);
    hrv::updateSupplyBoundaries(thermal,vent,false,logs,2,true,true,true);
    expectNear(ea.current_t,local.air.t,1e-9,"sensible local liquid T");
    expectNear(ea.current_x,local.air.x,1e-12,"sensible local liquid X");
    expectTrue(local.liquid>0. && local.air.t>dry.exhaust.state.t,"positive liquid and latent warming");
    expectNear(hrv::liquidEnergyRow(dry.exhaust.state,{ea.current_t,ea.current_x}).residual,
               0.,1e-7,"local energy including drain");
    const auto localError=hrv::boundaryError(thermal,vent,false,nullptr,true);
    expectNear(localError.temperature,0.,1e-12,"same local boundary T");
    expectNear(localError.humidity,0.,1e-12,"same local boundary X");

    hrv::updateSupplyBoundaries(thermal,vent,true,logs,2);
    const double wetT=ea.current_t, wetX=ea.current_x;
    expectTrue(wetT>0. && wetX>0. && wetX<.012,"nonfrozen wet exhaust");
    expectTrue(wetX<=archenv::absolute_humidity(wetT,100.),"wet exhaust saturation");
    for (auto* flow : {&supplyFlow,&exhaustFlow}) {
        for (double q : {0.,-.1}) {
            flow->flow_rate=q;
            hrv::updateSupplyBoundaries(thermal,vent,true,logs,2);
            const bool reverseSupply=flow==&supplyFlow && q<0.;
            const bool reverseExhaust=flow==&exhaustFlow && q<0.;
            expectNear(sa.current_t,reverseSupply?20.:5.,1e-9,"wet supply bypass T");
            expectNear(sa.current_x,reverseSupply?.012:.003,1e-12,"wet supply bypass X");
            expectNear(ea.current_t,reverseExhaust?5.:20.,1e-9,"wet exhaust bypass T");
            expectNear(ea.current_x,reverseExhaust?.003:.012,1e-12,"wet exhaust bypass X");
            expectNear(hrv::collectSensibleRecoveredW(thermal,vent)[0],0.,1e-9,"wet stopped sensible");
            expectNear(hrv::collectLatentRecoveredW(thermal,vent)[0],0.,1e-9,"wet stopped latent");
            flow->flow_rate=.1;
            hrv::updateSupplyBoundaries(thermal,vent,true,logs,2);
            expectNear(ea.current_t,wetT,1e-9,"condensation restored after restart T");
            expectNear(ea.current_x,wetX,1e-12,"condensation restored after restart X");
        }
    }

    if (g_failures == 0) {
        std::cout << "OK\n";
        return 0;
    }
    std::cerr << g_failures << " failure(s)\n";
    return 1;
}
