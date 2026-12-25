// #769 verification only: no changes to production solver or defaults.
#include "aircon/aircon_mcp_reference.h"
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

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
double maxAbs(const VectorXd& v) { return v.cwiseAbs().maxCoeff(); }
struct Check {
    double heatW = 0., loadW = 0., temperatureK = 0.;
    int iterations = 0, cases = 0;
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
}
// Independently solve each controller's one-dimensional bounded heat-balance
// equation to convergence, using cyclic coordinate updates. Fixed, passive,
// collocated thermal response only. This is a reference, not old vtsimNX.
VectorXd coordinateReference(const VectorXd& freeT, const MatrixXd& m,
                             const VectorXd& th, const VectorXd& tc,
                             const VectorXd& hmax, const VectorXd& cmax,
                             VectorXd q) {
    q = q.cwiseMax(-cmax).cwiseMin(hmax);
    for (int k = 0; k < 500; ++k) {
        const VectorXd old = q;
        for (Eigen::Index i = 0; i < q.size(); ++i) {
            const double other = freeT[i] + m.row(i).dot(q) - m(i,i)*q[i];
            q[i] = other < th[i] ? std::min(hmax[i], (th[i]-other)/m(i,i))
                 : other > tc[i] ? std::max(-cmax[i], (tc[i]-other)/m(i,i)) : 0.;
        }
        if (maxAbs(q-old) <= 1e-9) return q;
    }
    throw std::runtime_error("reference nonconvergence");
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
        qr=coordinateReference(freeR,m,th,tc,hc,cc,qr);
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
                 <<" max_iterations="<<s.iterations<<"\n";
        annual();
    } catch(const std::exception& e) {
        std::cerr<<"MCP reference failure: "<<e.what()<<"\n";
        return 1;
    }
    return 0;
}
