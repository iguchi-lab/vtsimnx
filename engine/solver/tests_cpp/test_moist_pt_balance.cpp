// Small coupled experiment for #418. It never selects a production solver.
// One or two rooms in series between pressure boundaries. Air and hygroscopic
// material use the same backward-Euler history throughout the outer iteration.
#include "core/dry_coupling.h"
#include "core/humidity/humidity_coupling.h"
#include "core/thermal/moist_transport_jacobian.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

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
    double oldT(int i) const { return 20. + i; }
    double oldX(int i) const { return 0.007 + 0.001*i; }
    double storage() const { return archenv::DENSITY_DRY_AIR * volume / dt; }
    static constexpr double materialCap = 35.;
    static constexpr double sourceW = 35.;
    static constexpr double outsideX = 0.006;
    static constexpr double materialX = 0.011;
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
        auto f = beta_coupling::branchFlow(edge,s.p[a],s.p[b],s.t[a],s.t[b]);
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
        require(std::abs(Case::materialCap*(xm-Case::materialX)/c.dt + transfer)<1e-11,
                "material balance");
        require(std::abs(heat)<1e-5, "enthalpy balance");
    }
}

State run(const Case& c, bool simultaneous) {
    const int n = c.rooms, count = 2*n+2;
    Graph graph(count);
    State s{Vec::Zero(n+2), Vec::Constant(n+2,18.), std::vector<double>(count,Case::outsideX)};
    s.p[n] = c.direction*12.;
    HumidityNetworkTerms terms;
    terms.moistureLinks.resize(count);
    terms.ventNeighbors.resize(count);
    for (int i=0; i<n; ++i) {
        const int m = n+2+i;
        s.p[i] = s.p[n]*(n-i)/(n+1.);
        s.t[i] = c.oldT(i);
        s.x[i] = c.oldX(i);
        s.x[m] = Case::materialX;
        graph[i].v = c.volume;
        graph[m].moisture_capacity = Case::materialCap;
        graph[i].calc_x = graph[m].calc_x = true;
        terms.updateVertices.push_back(i);
        terms.updateVertices.push_back(m);
        terms.genByVertex[i] = c.generation;
        terms.moistureLinks[i].emplace_back(m,c.sorption);
        terms.moistureLinks[m].emplace_back(i,c.sorption);
    }
    for (const auto& link : flows(c,s)) {
        terms.ventNeighbors[link.a].push_back(link.b);
        terms.ventNeighbors[link.b].push_back(link.a);
    }
    core::humidity::HumiditySolverContext ctx;
    ctx.xN = s.x;
    for (int outer = 0; outer<40; ++outer) {
        solvePT(c,s,simultaneous);
        terms.outSum.assign(count,0.);
        terms.inflow.assign(count,{});
        for (const auto& [a,b,f] : flows(c,s)) {
            const int src = f.mass>0 ? a : b, dst = f.mass>0 ? b : a;
            terms.outSum[src] += std::abs(f.mass);
            terms.inflow[dst].emplace_back(src,std::abs(f.mass));
        }
        ctx.xIterate = s.x;
        const auto stats = core::humidity::solveHumidityImplicitStep(graph,terms,c.dt,1e-11,ctx);
        require(stats.converged, "humidity solve");
        double change = 0.;
        for (Vertex v : terms.updateVertices) {
            change = std::max(change,std::abs(ctx.xSolved[v]-s.x[v]));
            s.x[v] = ctx.xSolved[v];
        }
        if (change < 1e-14) {
            audit(c,s);
            return s;
        }
    }
    throw std::runtime_error("humidity iteration limit");
}
} // namespace

int main() {
    for (int rooms : {1,2}) for (double dt : {60.,300.,600.,3600.})
        for (double direction : {-1.,1.}) for (double volume : {0.,42.})
            for (double generation : {0.,2e-5}) for (double sorption : {0.,0.002}) {
                Case c{rooms,dt,direction,volume,generation,sorption};
                const auto a = run(c,true), b = run(c,false);
                require((a.p-b.p).cwiseAbs().maxCoeff()<1e-8, "pressure comparison");
                require((a.t-b.t).cwiseAbs().maxCoeff()<1e-7, "temperature comparison");
                for (size_t i=0; i<a.x.size(); ++i)
                    require(std::abs(a.x[i]-b.x[i])<1e-11, "humidity comparison");
            }
    std::cout << "128 fixed-X coupling cases passed\n";
}
