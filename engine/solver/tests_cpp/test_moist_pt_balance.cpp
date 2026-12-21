// Small coupled experiment for #418. It never selects a production solver.
// One or two rooms in series between pressure boundaries. Air and hygroscopic
// material use the same backward-Euler history throughout the outer iteration.
#include "core/dry_coupling.h"
#include "core/humidity/humidity_coupling.h"
#include "core/thermal/moist_transport_jacobian.h"
#include "core/ventilation/flow_curve_runtime.h"

#include <Eigen/Dense>
#include <boost/range/iterator_range.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <utility>

namespace {
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
using thermal_moist_air::moistAirEnthalpy;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Case {
    int rooms;
    double dt, direction, volume, generation, sorption;
    bool densityDependent = false;
    double materialInitial = 0.011;
    double oldT(int i) const { return 20. + i; }
    double oldX(int i) const { return 0.007 + 0.001*i; }
    double storage() const { return archenv::DENSITY_DRY_AIR * volume / dt; }
    static constexpr double materialCap = 35.;
    static constexpr double sourceW = 35.;
    static constexpr double outsideX = 0.006;
    static constexpr double lv = archenv::LATENT_HEAT_VAPORIZATION;
    static constexpr double cpv = archenv::SPECIFIC_HEAT_WATER_VAPOR;
};

struct State {
    Vec p, t;
    std::vector<double> x;
};

struct Branch {
    int a, b;
    beta_coupling::Flow f;
};

// Rooms occupy 0..n-1. n and n+1 are fixed boundaries, followed by materials.
std::vector<Branch> flows(const Case& c, const State& s) {
    const int n = c.rooms;
    EdgeProperties edge{};
    edge.current_enabled = true;
    edge.type = "simple_opening";
    edge.alpha = 0.65;
    edge.area = 0.014;
    std::vector<Branch> result;
    for (int k = 0; k <= n; ++k) {
        const int a = k == 0 ? n : k-1, b = k == n ? n+1 : k;
        edge.h_from = edge.h_to = 0.4 + 0.4*k;
        auto f = beta_coupling::branchFlow(edge,s.p[a],s.p[b],s.t[a],s.t[b],s.x[a],s.x[b]);
        require(c.direction*f.mass > 0., "unexpected flow reversal");
        result.push_back({a,b,f});
    }
    return result;
}

void solvePT(const Case& c, State& s, bool simultaneous) {
    const int n = c.rooms;
    for (int pass = 0; pass < 60; ++pass) {
        Vec r = Vec::Zero(2*n);
        Mat j = Mat::Zero(2*n,2*n);
        for (int i = 0; i < n; ++i) {
            r[n+i] = c.storage() * (moistAirEnthalpy(s.t[i],s.x[i]) -
                moistAirEnthalpy(c.oldT(i),c.oldX(i))) - Case::sourceW -
                c.generation*(Case::lv + Case::cpv*s.t[i]);
            j(n+i,n+i) = c.storage()*archenv::air_specific_heat(s.x[i]) - c.generation*Case::cpv;
        }
        for (const auto& [a,b,f] : flows(c,s)) {
            const int to = f.mass > 0. ? b : a;
            if (a<n) r[a] += f.mass;
            if (b<n) r[b] -= f.mass;
            const auto q = thermal_moist_air::linearizeTransport(s.t[a],s.x[a],s.t[b],s.x[b],f.mass);
            if (to<n) r[n+to] += q.residualW;
            auto column = [&](int v, double dp, double dt, double direct) {
                if (v>=n) return;
                if (a<n) { j(a,v) += dp; j(a,n+v) += dt; }
                if (b<n) { j(b,v) -= dp; j(b,n+v) -= dt; }
                if (to<n) {
                    j(n+to,v) += q.dMass*dp;
                    j(n+to,n+v) += q.dMass*dt + direct;
                }
            };
            column(a,f.dp,f.ts,q.dSourceT);
            column(b,-f.dp,f.tt,q.dTargetT);
        }
        if (r.head(n).cwiseAbs().maxCoeff() < 1e-12 &&
            r.tail(n).cwiseAbs().maxCoeff() < 1e-8) return;
        if (!simultaneous) {
            // Block iteration as a separate numerical check, not the production Picard path.
            j.topRightCorner(n,n).setZero();
            j.bottomLeftCorner(n,n).setZero();
        }
        const auto lu = j.fullPivLu();
        require(lu.isInvertible(), "singular PT trial");
        const Vec step = lu.solve(-r);
        require(step.allFinite(), "nonfinite PT step");
        s.p.head(n) += step.head(n);
        s.t.head(n) += step.tail(n);
    }
    throw std::runtime_error("PT iteration limit");
}

void audit(const Case& c, const State& s) {
    const int n = c.rooms;
    const auto f = flows(c,s);
    for (int i = 0; i<n; ++i) {
        const int up = c.direction>0 ? f[i].a : f[i+1].b;
        const double in = std::abs(f[c.direction>0 ? i : i+1].f.mass);
        const double out = std::abs(f[c.direction>0 ? i+1 : i].f.mass);
        const double xm = s.x[n+2+i];
        const double transfer = c.sorption*(xm-s.x[i]);
        const double water = c.storage()*(s.x[i]-c.oldX(i)) + out*s.x[i] -
                             in*s.x[up] - c.generation - transfer;
        auto h = [](double t, double x) {
            return archenv::SPECIFIC_HEAT_AIR*t + x*(Case::lv + Case::cpv*t);
        };
        const double heat = c.storage()*(h(s.t[i],s.x[i])-h(c.oldT(i),c.oldX(i))) +
            out*h(s.t[i],s.x[i]) - in*h(s.t[up],s.x[up]) - Case::sourceW -
            c.generation*(Case::lv + Case::cpv*s.t[i]);
        require(std::abs(in-out)<1e-11, "dry air balance");
        require(std::abs(water)<1e-11, "vapour balance");
        require(std::abs(Case::materialCap*(xm-c.materialInitial)/c.dt + transfer)<1e-11,
                "material balance");
        require(std::abs(heat)<1e-5, "enthalpy balance");
    }
}

// Use exactly the production implicit moisture matrix and its SparseLU
// factors for both the split reference and a fully reduced P,T trial.
struct WaterStep {
    Graph graph;
    VentilationNetwork vent;
    HumidityNetwork humidity;
    HumidityNetworkTerms terms;
    core::humidity::HumiditySolverContext& ctx;
    std::unordered_map<std::string, Vertex> keys;

    WaterStep(const Case& c, const State& initial)
        : graph(2*c.rooms+2), ctx(humidity.humiditySolverContext()) {
        const int n=c.rooms;
        auto& vg=vent.getGraph();
        vg=Graph(n+2);
        for (int i=0;i<2*n+2;++i) {
            graph[i].key=std::to_string(i);
            keys.emplace(graph[i].key,i);
            if (i<n+2) vg[i].key=graph[i].key;
        }
        for (int i=0; i<n; ++i) {
            const int m=n+2+i;
            graph[i].v=c.volume;
            graph[m].moisture_capacity=Case::materialCap;
            graph[i].calc_x=graph[m].calc_x=true;
            EdgeProperties link{};
            link.current_enabled=true;
            link.moisture_conductance=c.sorption;
            boost::add_edge(i,m,link,graph);
        }
        // Match actual branch order by a stable fixture index, not the
        // adjacency-list traversal order. Source generation is registered at
        // the target independently of instantaneous flow direction.
        int k=0;
        for (const auto& link : flows(c,initial)) {
            EdgeProperties edge{};
            edge.current_enabled=true;
            edge.key=std::to_string(k++);
            edge.source=vg[link.a].key;
            edge.target=vg[link.b].key;
            edge.current_humidity_generation=link.b<n ? c.generation : 0.;
            boost::add_edge(link.a,link.b,edge,vg);
        }
        ctx.xN=initial.x;
    }

    void restoreFrozen(const Case& c, State& s) {
        const auto values=flows(c,s);
        const auto& vg=vent.getGraph();
        std::vector<HumidityBranchFlow> trial;
        trial.reserve(values.size());
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto& f=values.at(std::stoi(vg[e].key)).f;
            const double ratio=f.mass/(archenv::DENSITY_DRY_AIR*f.volume);
            trial.push_back({f.volume,ratio});
        }
        humidity.buildTerms(ConstNodeStateView{graph,keys},vent,terms,&trial);
        // Key ordering in this small fixture gives room X, then material X.
        require(terms.updateVertices.size()==static_cast<size_t>(2*c.rooms),"water block size");
        for (int i=0;i<c.rooms;++i)
            require(terms.updateVertices[i]==static_cast<Vertex>(i) &&
                    terms.updateVertices[c.rooms+i]==static_cast<Vertex>(c.rooms+2+i),
                    "water block ordering");
        ctx.xIterate=s.x;
        const auto stats=core::humidity::solveHumidityImplicitStep(graph,terms,c.dt,1e-11,ctx);
        require(stats.converged,"humidity solve");
        for (Vertex v : terms.updateVertices) s.x[v]=ctx.xSolved[v];
    }

    // In the moist-density experiment the production linear water solve
    // is evaluated at the current humidity, then the flows are reevaluated.
    // This independent fixed-point reference is deliberately test-only.
    void restore(const Case& c, State& s) {
        if (!c.densityDependent) { restoreFrozen(c,s); return; }
        for (int iteration=0;iteration<60;++iteration) {
            const auto old=s.x;
            restoreFrozen(c,s);
            double change=0.;
            for (auto v : terms.updateVertices)
                change=std::max(change,std::abs(s.x[v]-old[v]));
            if (change<=1e-14) return;
        }
        throw std::runtime_error("nonlinear fixed-PT water block iteration limit");
    }
};

State initialState(const Case& c) {
    const int n=c.rooms;
    State s{Vec::Zero(n+2),Vec::Constant(n+2,18.),
            std::vector<double>(2*n+2,Case::outsideX)};
    s.p[n]=c.direction*12.;
    if (c.densityDependent) { s.x[n]=0.004; s.x[n+1]=0.016; }
    for (int i=0;i<n;++i) {
        s.p[i]=s.p[n]*(n-i)/(n+1.);
        s.t[i]=c.oldT(i);
        s.x[i]=c.oldX(i);
        s.x[n+2+i]=c.materialInitial;
    }
    return s;
}

State run(const Case& c, bool simultaneous) {
    State s=initialState(c);
    WaterStep water(c,s);
    for (int outer=0;outer<40;++outer) {
        solvePT(c,s,simultaneous);
        const auto old=s.x;
        water.restore(c,s);
        double change=0.;
        for (Vertex v : water.terms.updateVertices)
            change=std::max(change,std::abs(old[v]-s.x[v]));
        if (change<1e-14) {
            audit(c,s);
            return s;
        }
    }
    throw std::runtime_error("humidity iteration limit");
}

// #416: test-only complete P,T,X Newton on the same reduced physical model.
// No new production solver, no condensation, and no allocation of material
// sorption heat (the #416/⑥ extension). Density dependence is explicit.
// Room pressure and temperature, room X and material X are all unknowns.
// Keep the water ledger in its original outflow/inflow form even away from
// the mass-balanced solution. Reversing a branch changes its upstream node.
struct FullEvaluation {
    Vec residual;
    Mat jacobian;
};

FullEvaluation evaluatePTX(const Case& c, const State& s) {
    const int n = c.rooms;
    FullEvaluation e{Vec::Zero(4*n),Mat::Zero(4*n,4*n)};
    auto& r = e.residual;
    auto& j = e.jacobian;
    auto hx = [&](int i) { return Case::lv + Case::cpv*s.t[i]; };
    for (int i=0; i<n; ++i) {
        const int t=n+i, x=2*n+i, m=3*n+i, material=n+2+i;
        r[t] = c.storage()*(moistAirEnthalpy(s.t[i],s.x[i]) -
                 moistAirEnthalpy(c.oldT(i),c.oldX(i))) - Case::sourceW -
                 c.generation*hx(i);
        j(t,t) = c.storage()*archenv::air_specific_heat(s.x[i])-c.generation*Case::cpv;
        j(t,x) = c.storage()*hx(i);

        const double exchange=c.sorption*(s.x[i]-s.x[material]);
        r[x]=c.storage()*(s.x[i]-c.oldX(i))+exchange-c.generation;
        r[m]=Case::materialCap*(s.x[material]-c.materialInitial)/c.dt-exchange;
        j(x,x)=c.storage()+c.sorption;
        j(x,m)=j(m,x)=-c.sorption;
        j(m,m)=Case::materialCap/c.dt+c.sorption;
    }
    for (const auto& [a,b,f] : flows(c,s)) {
        const int src=f.mass>0.?a:b, dst=f.mass>0.?b:a;
        const auto q=thermal_moist_air::linearizeTransport(s.t[a],s.x[a],s.t[b],s.x[b],f.mass);
        if (dst<n) {
            r[n+dst]+=q.residualW;
            if (a<n) j(n+dst,2*n+a)+=q.dSourceX;
            if (b<n) j(n+dst,2*n+b)+=q.dTargetX;
        }
        auto addWaterMassRow=[&](int v,double sign) {
            if (v>=n) return;
            r[v]+=sign*f.mass;
            r[2*n+v]+=sign*f.mass*s.x[src];
            if (src<n) j(2*n+v,2*n+src)+=sign*f.mass;
        };
        addWaterMassRow(a,1.);
        addWaterMassRow(b,-1.);
        auto column=[&](int v,double dp,double dt,double dx,double direct) {
            if (v>=n) return;
            auto row=[&](int node,double sign) {
                if (node>=n) return;
                j(node,v)+=sign*dp;
                j(node,n+v)+=sign*dt;
                j(2*n+node,v)+=sign*s.x[src]*dp;
                j(2*n+node,n+v)+=sign*s.x[src]*dt;
                j(node,2*n+v)+=sign*dx;
                j(2*n+node,2*n+v)+=sign*s.x[src]*dx;
            };
            row(a,1.);
            row(b,-1.);
            if (dst<n) {
                j(n+dst,v)+=q.dMass*dp;
                j(n+dst,n+v)+=q.dMass*dt+direct;
                j(n+dst,2*n+v)+=q.dMass*dx;
            }
        };
        column(a,f.dp,f.ts,f.xs,q.dSourceT);
        column(b,-f.dp,f.tt,f.xt,q.dTargetT);
    }
    return e;
}

Vec unknownScale(int n) {
    Vec s=Vec::Ones(4*n);
    s.segment(n,n).setConstant(10.);
    s.tail(2*n).setConstant(0.001);
    return s;
}

Vec residualScale(int n) {
    Vec s=Vec::Constant(4*n,1e-5);
    s.head(n).setConstant(1e-2);
    s.segment(n,n).setConstant(100.);
    return s;
}

State movedPTX(const Case& c,const State& s,const Vec& delta) {
    State trial=s;
    const int n=c.rooms;
    trial.p.head(n)+=delta.head(n);
    trial.t.head(n)+=delta.segment(n,n);
    for (int i=0; i<n; ++i) {
        trial.x[i]+=delta[2*n+i];
        trial.x[n+2+i]+=delta[3*n+i];
    }
    return trial;
}

void checkPTXJacobian(const Case& c,const State& s) {
    const int n=c.rooms;
    const auto e=evaluatePTX(c,s);
    const Vec u=unknownScale(n), w=residualScale(n);
    const Mat j=w.cwiseInverse().asDiagonal()*e.jacobian*u.asDiagonal();
    for (int col=0; col<4*n; ++col) {
        Vec dx=Vec::Zero(4*n);
        dx[col]=1e-5*u[col];
        const Vec plus=evaluatePTX(c,movedPTX(c,s,dx)).residual;
        const Vec minus=evaluatePTX(c,movedPTX(c,s,-dx)).residual;
        const Vec numerical=(plus-minus).cwiseQuotient(w)/(2e-5);
        for (int row=0; row<4*n; ++row) {
            const double scale=std::max({1.,std::abs(numerical[row]),std::abs(j(row,col))});
            require(std::abs(numerical[row]-j(row,col))<=3e-6*scale,
                    "full P,T,X analytic/finite-difference Jacobian");
        }
    }
}

// A material leaf shares just one moisture conductance with its room.
// Its backward-Euler row is linear and can be eliminated exactly. This
// mirrors the standard-house material topology; sorption heat is not yet
// coupled in this fixture.
void restoreMaterialHumidity(const Case& c, State& s) {
    const double inventory = Case::materialCap/c.dt;
    for (int i=0;i<c.rooms;++i)
        s.x[c.rooms+2+i] = (inventory*c.materialInitial+c.sorption*s.x[i])/
                           (inventory+c.sorption);
}

enum class Reduction { None, Material, AllHumidity };

// At fixed P,T the frozen-flow production water matrix is linear. When
// density depends on X, its full derivative additionally contains the
// product-rule terms ±X_up ∂m/∂X. Add those to the same scaled rows,
// and differentiate the converged nonlinear water residual, not one
// intermediate frozen-flow iteration.
Mat reducedPTJacobian(const Case& c, const State& s, const FullEvaluation& e, WaterStep& water,
                      Mat* sensitivityOut=nullptr) {
    const int n=c.rooms, k=2*n;
    Vec scale=Vec::Ones(k);
    if (c.storage()>0.) scale.head(n).setConstant(1./c.storage());
    scale.tail(n).setConstant(c.dt/Case::materialCap);
    const Mat expected=scale.asDiagonal()*e.jacobian.bottomRightCorner(k,k);
    Mat actual(water.ctx.matrix);
    if (c.densityDependent) {
        for (const auto& [a,b,f] : flows(c,s)) {
            const double up=s.x[f.mass>0.?a:b];
            auto row=[&](int v,double sign) {
                if (v>=n) return;
                if (a<n) actual(v,a)+=sign*scale[v]*up*f.xs;
                if (b<n) actual(v,b)+=sign*scale[v]*up*f.xt;
            };
            row(a,1.);
            row(b,-1.);
        }
    }
    require((actual-expected).cwiseAbs().maxCoeff()<1e-12,"production water block vs physical derivative");
    const Mat rhs=-(scale.asDiagonal()*e.jacobian.bottomLeftCorner(k,k));
    Mat sensitivity;
    if (c.densityDependent) {
        const auto lu=actual.fullPivLu();
        require(lu.isInvertible(),"nonlinear humidity tangent invertibility");
        sensitivity=lu.solve(rhs);
    } else {
        sensitivity=water.ctx.solver->solve(rhs);
        require(water.ctx.solver->info()==Eigen::Success,"linear humidity factorization");
    }
    require(sensitivity.allFinite(),"humidity sensitivity");
    require((actual*sensitivity-rhs).cwiseAbs().maxCoeff()<1e-11,"humidity sensitivity residual");
    if (sensitivityOut) *sensitivityOut=sensitivity;
    return e.jacobian.topLeftCorner(k,k)+e.jacobian.topRightCorner(k,k)*sensitivity;
}

void checkReducedJacobian(const Case& c,const State& s,WaterStep& water) {
    const int k=2*c.rooms;
    const Vec u=unknownScale(c.rooms), w=residualScale(c.rooms);
    const Mat j=w.head(k).cwiseInverse().asDiagonal()*
        reducedPTJacobian(c,s,evaluatePTX(c,s),water)*u.head(k).asDiagonal();
    for (int col=0;col<k;++col) {
        Vec dx=Vec::Zero(2*k);
        dx[col]=1e-5*u[col];
        State plus=movedPTX(c,s,dx), minus=movedPTX(c,s,-dx);
        water.restore(c,plus);
        water.restore(c,minus);
        const Vec numerical=(evaluatePTX(c,plus).residual.head(k)-
            evaluatePTX(c,minus).residual.head(k)).cwiseQuotient(w.head(k))/(2e-5);
        for (int row=0;row<k;++row) {
            const double magnitude=std::max({1.,std::abs(numerical[row]),std::abs(j(row,col))});
            require(std::abs(numerical[row]-j(row,col))<=3e-6*magnitude,"reduced PT analytic/finite difference");
        }
    }
}

State runPTX(const Case& c, Reduction reduction=Reduction::None) {
    const int n=c.rooms;
    State s=initialState(c);
    WaterStep water(c,s);
    if (reduction==Reduction::Material) restoreMaterialHumidity(c,s);
    if (reduction==Reduction::AllHumidity) {
        water.restore(c,s);
        checkReducedJacobian(c,s,water);
        water.restore(c,s); // restore factors after the finite-difference samples
    }
    const int rows=reduction==Reduction::AllHumidity ? 2*n :
                   reduction==Reduction::Material ? 3*n : 4*n;
    const Vec u=unknownScale(n), w=residualScale(n);
    checkPTXJacobian(c,s);
    for (int iteration=0; iteration<60; ++iteration) {
        const auto e=evaluatePTX(c,s);
        const Vec scaled=e.residual.cwiseQuotient(w);
        const double norm=scaled.cwiseAbs().maxCoeff();
        if (norm<1e-10) {
            checkPTXJacobian(c,s);
            if (reduction==Reduction::AllHumidity) checkReducedJacobian(c,s,water);
            audit(c,s);
            return s;
        }
        Mat j=w.cwiseInverse().asDiagonal()*e.jacobian*u.asDiagonal();
        Mat reduced=j.topLeftCorner(rows,rows);
        if (reduction==Reduction::AllHumidity) {
            reduced=w.head(rows).cwiseInverse().asDiagonal()*
                reducedPTJacobian(c,s,e,water)*u.head(rows).asDiagonal();
        } else if (reduction==Reduction::Material) {
            // The eliminated diagonal material block has no off-diagonal
            // couplings. Use the same full physical Jacobian, no new solver.
            for (int i=0;i<n;++i)
                reduced.col(2*n+i) -= j.block(0,3*n+i,rows,1) *
                    (j(3*n+i,2*n+i)/j(3*n+i,3*n+i));
        }
        const auto lu=reduced.fullPivLu();
        require(lu.isInvertible(),"P,T,X Jacobian singular");
        Vec delta=Vec::Zero(4*n);
        delta.head(rows)=u.head(rows).cwiseProduct(lu.solve(-scaled.head(rows)));
        require(delta.allFinite(),"full P,T,X step nonfinite");
        bool accepted=false;
        for (double alpha=1.;alpha>=1./1024.;alpha*=0.5) {
            State trial=movedPTX(c,s,alpha*delta);
            if (reduction==Reduction::Material) restoreMaterialHumidity(c,trial);
            try {
                if (reduction==Reduction::AllHumidity) water.restore(c,trial);
                if (*std::min_element(trial.x.begin(),trial.x.end())<0.) continue;
                const auto next=evaluatePTX(c,trial);
                if (next.residual.cwiseQuotient(w).cwiseAbs().maxCoeff()<norm) {
                    s=std::move(trial);
                    accepted=true;
                    break;
                }
            } catch (const std::runtime_error&) {
                // This fixture has a prescribed direction, not the
                // production solver's flow reversal acceptance policy.
            }
        }
        require(accepted,"full P,T,X line search failed");
    }
    throw std::runtime_error("full P,T,X iteration limit");
}

// Test-only candidate for a thermally resolved adsorbing/desorbing
// material. No parser guard or existing latent source allocation changes.
// The gas phase uses the existing moist-air enthalpy reference. Exchange
// carries the vapour enthalpy at its upstream temperature into the other
// energy ledger; the pair is equal and opposite. Material energy here is
// a prescribed thermal capacitance (bound-water-reference model), not a
// validated sorption isotherm or heat-of-sorption material model.
struct PhaseState {
    State air;
    Vec materialT;
};
constexpr double phaseUA=6., phaseHeatCapacity=120000.;
double previousMaterialT(int i) { return 19.+.5*i; }

FullEvaluation evaluatePhase(const Case& c,const PhaseState& s) {
    const int n=c.rooms, k=4*n;
    const auto base=evaluatePTX(c,s.air);
    FullEvaluation e{Vec::Zero(5*n),Mat::Zero(5*n,5*n)};
    e.residual.head(k)=base.residual;
    e.jacobian.topLeftCorner(k,k)=base.jacobian;
    for (int i=0;i<n;++i) {
        const int a=n+i, xa=2*n+i, xm=3*n+i, m=k+i;
        const double t=s.air.t[i], tm=s.materialT[i];
        const double exchange=c.sorption*(s.air.x[i]-s.air.x[n+2+i]);
        const double h=Case::lv+Case::cpv*(exchange>=0. ? t : tm);
        const double Q=exchange*h;
        e.residual[a]+=phaseUA*(t-tm)+Q;
        e.residual[m]=phaseHeatCapacity/c.dt*(tm-previousMaterialT(i))+phaseUA*(tm-t)-Q;
        e.jacobian(a,a)+=phaseUA;
        e.jacobian(a,m)-=phaseUA;
        e.jacobian(m,a)-=phaseUA;
        e.jacobian(m,m)+=phaseUA+phaseHeatCapacity/c.dt;
        auto antisymmetric=[&](int col,double dQ) {
            e.jacobian(a,col)+=dQ;
            e.jacobian(m,col)-=dQ;
        };
        antisymmetric(xa,c.sorption*h);
        antisymmetric(xm,-c.sorption*h);
        antisymmetric(exchange>=0. ? a : m,exchange*Case::cpv);
    }
    return e;
}

PhaseState phaseMove(const Case& c,const PhaseState& s,const Vec& delta) {
    return {movedPTX(c,s.air,delta.head(4*c.rooms)),s.materialT+delta.tail(c.rooms)};
}

// PT + material-temperature rows are retained; all water unknowns are
// eliminated against the same production water matrix / nonlinear tangent.
int phaseRetained(int i,int n) { return i<2*n ? i : i+2*n; }
Mat phaseReduced(const Case& c,const PhaseState& s,const FullEvaluation& e,WaterStep& water) {
    const int n=c.rooms;
    Mat S;
    reducedPTJacobian(c,s.air,evaluatePTX(c,s.air),water,&S);
    Mat sensitivity=Mat::Zero(2*n,3*n);
    sensitivity.leftCols(2*n)=S;
    Mat J(3*n,3*n), cross(3*n,2*n);
    for (int i=0;i<3*n;++i) {
        const int r=phaseRetained(i,n);
        for (int j=0;j<3*n;++j) J(i,j)=e.jacobian(r,phaseRetained(j,n));
        cross.row(i)=e.jacobian.block(r,2*n,1,2*n);
    }
    return J+cross*sensitivity;
}
Vec phaseRetainedVec(const Vec& v,int n) {
    Vec r(3*n);
    r.head(2*n)=v.head(2*n);
    r.tail(n)=v.tail(n);
    return r;
}

void auditPhase(const Case& c,const PhaseState& s) {
    const int n=c.rooms;
    const auto f=flows(c,s.air);
    auto h=[](double t,double x) { return archenv::SPECIFIC_HEAT_AIR*t+
        x*(Case::lv+Case::cpv*t); };
    for (int i=0;i<n;++i) {
        const int up=c.direction>0 ? f[i].a : f[i+1].b;
        const double in=std::abs(f[c.direction>0 ? i : i+1].f.mass);
        const double out=std::abs(f[c.direction>0 ? i+1 : i].f.mass);
        const double t=s.air.t[i], tm=s.materialT[i], xa=s.air.x[i], xm=s.air.x[n+2+i];
        const double exchange=c.sorption*(xa-xm);
        const double phase=exchange*(Case::lv+Case::cpv*(exchange>=0. ? t : tm));
        const double wa=c.storage()*(xa-c.oldX(i))+out*xa-in*s.air.x[up]-c.generation+exchange;
        const double wm=Case::materialCap*(xm-c.materialInitial)/c.dt-exchange;
        const double airHeat=c.storage()*(h(t,xa)-h(c.oldT(i),c.oldX(i)))+
            out*h(t,xa)-in*h(s.air.t[up],s.air.x[up])-Case::sourceW-
            c.generation*(Case::lv+Case::cpv*t);
        const double materialHeat=phaseHeatCapacity/c.dt*(tm-previousMaterialT(i));
        require(std::abs(in-out)<1e-11,"phase dry-air balance");
        require(std::abs(wa)<1e-11 && std::abs(wm)<1e-11,"phase independent water balance");
        require(std::abs(airHeat+phaseUA*(t-tm)+phase)<1e-5,"phase air enthalpy balance");
        require(std::abs(materialHeat+phaseUA*(tm-t)-phase)<1e-5,"phase material energy balance");
        require(std::abs(airHeat+materialHeat)<1e-5,"phase combined enthalpy balance");
    }
}

void checkPhaseJac(const Case& c,const PhaseState& s,WaterStep& water,bool reduced) {
    const int n=c.rooms, k=reduced ? 3*n : 5*n;
    Vec u(5*n),w(5*n);
    u.head(4*n)=unknownScale(n); u.tail(n).setConstant(10.);
    w.head(4*n)=residualScale(n); w.tail(n).setConstant(100.);
    const Vec uc=reduced ? phaseRetainedVec(u,n) : u;
    const Vec wc=reduced ? phaseRetainedVec(w,n) : w;
    const auto e=evaluatePhase(c,s);
    const Mat J=reduced ? phaseReduced(c,s,e,water) : e.jacobian;
    const Mat scaled=wc.cwiseInverse().asDiagonal()*J*uc.asDiagonal();
    for (int col=0;col<k;++col) {
        Vec dx=Vec::Zero(5*n);
        dx[reduced ? phaseRetained(col,n) : col]=1e-5*uc[col];
        auto plus=phaseMove(c,s,dx),minus=phaseMove(c,s,-dx);
        if (reduced) {
            water.restore(c,plus.air);
            water.restore(c,minus.air);
        }
        Vec num=evaluatePhase(c,plus).residual-evaluatePhase(c,minus).residual;
        if (reduced) num=phaseRetainedVec(num,n);
        num=num.cwiseQuotient(wc)/(2e-5);
        for (int row=0;row<k;++row) {
            const double scale=std::max({1.,std::abs(num[row]),std::abs(scaled(row,col))});
            require(std::abs(num[row]-scaled(row,col))<=3e-6*scale,
                    "phase full/reduced finite-difference Jacobian");
        }
    }
}

PhaseState runPhase(const Case& c,bool reduced) {
    const int n=c.rooms,k=reduced ? 3*n : 5*n;
    PhaseState s{initialState(c),Vec::Zero(n)};
    for (int i=0;i<n;++i) s.materialT[i]=previousMaterialT(i);
    WaterStep water(c,s.air);
    Vec u(5*n),w(5*n);
    u.head(4*n)=unknownScale(n); u.tail(n).setConstant(10.);
    w.head(4*n)=residualScale(n); w.tail(n).setConstant(100.);
    const Vec uc=reduced ? phaseRetainedVec(u,n) : u;
    const Vec wc=reduced ? phaseRetainedVec(w,n) : w;
    if (reduced) {
        water.restore(c,s.air);
        for (int i=0;i<n;++i) {
            require(water.terms.phaseChangeLinks[i].size()==1 &&
                    water.terms.phaseChangeLinks[n+2+i].size()==1,
                    "phase designation from production water terms");
        }
    }
    checkPhaseJac(c,s,water,reduced);
    if (reduced) water.restore(c,s.air);
    for (int it=0;it<60;++it) {
        auto e=evaluatePhase(c,s);
        Vec residual=e.residual.cwiseQuotient(w);
        const double norm=residual.cwiseAbs().maxCoeff();
        if (norm<1e-10) {
            auditPhase(c,s);
            checkPhaseJac(c,s,water,reduced);
            return s;
        }
        Mat J=reduced ? phaseReduced(c,s,e,water) : e.jacobian;
        if (reduced) residual=phaseRetainedVec(residual,n);
        const Mat scaled=wc.cwiseInverse().asDiagonal()*J*uc.asDiagonal();
        const auto lu=scaled.fullPivLu();
        require(lu.isInvertible(),"phase coupled Jacobian singular");
        const Vec step=uc.cwiseProduct(lu.solve(-residual));
        Vec dx=Vec::Zero(5*n);
        for (int i=0;i<k;++i) dx[reduced ? phaseRetained(i,n) : i]=step[i];
        bool done=false;
        for (double alpha=1.;alpha>=1./1024.;alpha*=.5) {
            auto trial=phaseMove(c,s,alpha*dx);
            try {
                if (reduced) water.restore(c,trial.air);
                if (*std::min_element(trial.air.x.begin(),trial.air.x.end())<0.) continue;
                const auto r=evaluatePhase(c,trial).residual.cwiseQuotient(w).cwiseAbs().maxCoeff();
                if (r<norm) { s=std::move(trial);done=true;break; }
            } catch (const std::runtime_error&) {}
        }
        require(done,"phase coupled line search");
    }
    throw std::runtime_error("phase coupled iteration limit");
}

} // namespace

int main() {
    for (int rooms : {1,2}) for (double dt : {60.,300.,600.,3600.})
        for (double direction : {-1.,1.}) for (double volume : {0.,42.})
            for (double generation : {0.,2e-5}) for (double sorption : {0.,0.002}) {
                Case c{rooms,dt,direction,volume,generation,sorption};
                const auto a = run(c,true), b = run(c,false);
                const auto full=runPTX(c), reduced=runPTX(c,Reduction::Material);
                const auto eliminated=runPTX(c,Reduction::AllHumidity);
                require((eliminated.p-full.p).cwiseAbs().maxCoeff()<1e-8,"all-X eliminated pressure");
                require((eliminated.t-full.t).cwiseAbs().maxCoeff()<1e-7,"all-X eliminated temperature");
                for (size_t i=0;i<full.x.size();++i)
                    require(std::abs(eliminated.x[i]-full.x[i])<1e-11,"all-X eliminated humidity");
                require((reduced.p-full.p).cwiseAbs().maxCoeff()<1e-8, "Schur PTX pressure");
                require((reduced.t-full.t).cwiseAbs().maxCoeff()<1e-7, "Schur PTX temperature");
                for (size_t i=0; i<full.x.size(); ++i)
                    require(std::abs(reduced.x[i]-full.x[i])<1e-11, "Schur PTX humidity, including material");
                require((full.p-a.p).cwiseAbs().maxCoeff()<1e-8, "full PTX pressure comparison");
                require((full.t-a.t).cwiseAbs().maxCoeff()<1e-7, "full PTX temperature comparison");
                for (size_t i=0; i<a.x.size(); ++i)
                    require(std::abs(full.x[i]-a.x[i])<1e-11, "full PTX humidity comparison");
                require((a.p-b.p).cwiseAbs().maxCoeff()<1e-8, "pressure comparison");
                require((a.t-b.t).cwiseAbs().maxCoeff()<1e-7, "temperature comparison");
                for (size_t i=0; i<a.x.size(); ++i)
                    require(std::abs(a.x[i]-b.x[i])<1e-11, "humidity comparison");
            }
    std::cout << "128 fixed-X, full PTX and all-X eliminated coupling cases passed\n";
    // 32 additional cases with the actual humidity-dependent branch law.
    // Compare a full Newton reference to the nonlinear all-X elimination.
    // Both share the same stored dry-air inventory semantics and frozen
    // production water matrix; no production policy is enabled here.
    const auto saved=ventilation::flow_curve::runtimeTuning();
    auto& tuning=ventilation::flow_curve::runtimeTuning();
    tuning.moistDensity=true;
    tuning.massBalance=true;
    for (int rooms : {1,2}) for (double dt : {60.,3600.})
        for (double direction : {-1.,1.}) for (double sorption : {0.,0.002})
            for (bool upwind : {false,true}) {
                tuning.openingDensityUpwind=upwind;
                Case c{rooms,dt,direction,42.,2e-5,sorption,true};
                auto full=runPTX(c), reduced=runPTX(c,Reduction::AllHumidity);
                require((full.p-reduced.p).cwiseAbs().maxCoeff()<1e-8,"moist-density reduced pressure");
                require((full.t-reduced.t).cwiseAbs().maxCoeff()<1e-7,"moist-density reduced temperature");
                for (std::size_t i=0;i<full.x.size();++i)
                    require(std::abs(full.x[i]-reduced.x[i])<1e-11,"moist-density reduced humidity");
            }
    std::cout << "32 moist-density full PTX and nonlinear all-X reduction cases passed\n";
    for (int rooms : {1,2}) for (double dt : {60.,3600.})
        for (double direction : {-1.,1.}) for (bool density : {false,true})
            for (double materialInitial : {.002,.018}) {
                tuning.moistDensity=density;
                tuning.openingDensityUpwind=true;
                Case c{rooms,dt,direction,42.,2e-5,.002,density,materialInitial};
                const auto full=runPhase(c,false), reduced=runPhase(c,true);
                require((full.air.p-reduced.air.p).cwiseAbs().maxCoeff()<1e-8,"phase reduced P");
                require((full.air.t-reduced.air.t).cwiseAbs().maxCoeff()<1e-7,"phase reduced T");
                require((full.materialT-reduced.materialT).cwiseAbs().maxCoeff()<1e-7,"phase reduced material T");
                for (std::size_t i=0;i<full.air.x.size();++i)
                    require(std::abs(full.air.x[i]-reduced.air.x[i])<1e-11,"phase reduced X");
            }
    tuning=saved;
    std::cout << "32 test-only material phase enthalpy full/reduced PTX cases passed\n";
}
