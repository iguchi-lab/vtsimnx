#include "core/ventilation/pressure_newton.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <vector>
struct Edge {int u,v; double a,n;};
double q(double dp,const Edge&e){
    const double k=1/e.n, d=std::abs(dp);
    return d>=1e-10 ? std::copysign(e.a*std::pow(d,k),dp) : e.a*std::pow(1e-10,k-1)*dp;
}
double dq(double dp,const Edge&e){
    const double k=1/e.n, d=std::abs(dp);
    return d>=1e-10 ? e.a*k*std::pow(d,k-1):e.a*std::pow(1e-10,k-1);
}
int main(int argc,char**argv){
    std::ifstream in(argv[1]); int n,m,h;in>>n>>m>>h;
    std::vector<Edge> edges(m);
    for(auto&e:edges)in>>e.u>>e.v>>e.a>>e.n;
    std::vector<double> initial(n+1),expected(n+1);
    for(int i=1;i<=n;++i)in>>initial[i];
    std::vector<std::vector<double>> targets(h,std::vector<double>(n+1));
    for(auto&t:targets)for(int i=1;i<=n;++i)in>>t[i];

    using namespace ventilation;
    auto x=initial;
    std::vector<double> z(m);
    PressureNewtonProblem problem;
    for(int i=0;i<=n;++i)problem.parameters.push_back({&x[i],1,i==0});
    for(int e=0;e<m;++e)problem.parameters.push_back({&z[e]});
    std::vector<double> rhs(n+1);
    for(int i=1;i<=n;i++){
        std::vector<std::pair<int,double>> inc;
        PressureNewtonResidual r;
        r.size=1;
        for(int e=0;e<m;e++){
            if(edges[e].u==i)inc.push_back({e,edges[e].a});
            else if(edges[e].v==i)inc.push_back({e,-edges[e].a});
        }
        for(auto e:inc)r.parameters.push_back(&z[e.first]);
        r.evaluate=[inc,i,&rhs](double const*const*p,double*r,double**j){
            r[0]=-rhs[i];
            for(size_t k=0;k<inc.size();++k){
                r[0]+=inc[k].second*p[k][0];
                if(j&&j[k])j[k][0]=inc[k].second;
            }
            return true;
        };
        problem.residuals.push_back(std::move(r));
    }
    for(int e=0;e<m;e++){
        const auto law=edges[e];
        PressureNewtonResidual r;
        r.size=1; r.parameters={&x[law.u],&x[law.v],&z[e]};
        r.evaluate=[law](double const*const*p,double*r,double**j){
            const double v=p[2][0], mag=std::abs(v), limit=std::pow(1e-10,1/law.n);
            const double pinv=mag>=limit ? std::copysign(std::pow(mag,law.n),v) : v*1e-10/limit;
            const double dinv=mag>=limit ? law.n*std::pow(mag,law.n-1) : 1e-10/limit;
            r[0]=law.a*(p[0][0]-p[1][0]-pinv);
            if(j){
                if(j[0])j[0][0]=law.a;
                if(j[1])j[1][0]=-law.a;
                if(j[2])j[2][0]=-law.a*dinv;
            }
            return true;
        };
        problem.residuals.push_back(std::move(r));
    }
    PressureNewtonCache cache(problem);
    int fail=0,physical=0;
    double maxRootError=0.,maxPhysicalResidual=0.,maxFlowDifference=0.;
    for(int k=0;k<h;k++){
        auto&t=targets[k];std::fill(rhs.begin(),rhs.end(),0.);
        for(int e=0;e<m;e++){
            auto law=edges[e];double flow=q(t[law.u]-t[law.v],law);
            rhs[law.u]+=flow;rhs[law.v]-=flow;
            z[e]=q(x[law.u]-x[law.v],law)/law.a;
        }
        PressureNewtonOptions o;o.residualTol=1e-13;o.maxIterations=30;o.retainFailedCandidate=true;
        auto a=cache.solve(o);
        if(!a.finished){
            o.damped=true;o.maxIterations=70;o.retainFailedCandidate=true;
            auto b=cache.solve(o);
            a=b;
        }
        if(!a.finished){++fail;}
        std::vector<double> balance(n+1);
        for(int e=0;e<m;e++){
            auto law=edges[e];double flow=q(x[law.u]-x[law.v],law);
            balance[law.u]+=flow;balance[law.v]-=flow;
            maxFlowDifference=std::max(maxFlowDifference,std::abs(flow-law.a*z[e]));
        }
        double residual=0;
        for(int i=1;i<=n;i++)residual=std::max(residual,std::abs(balance[i]-rhs[i]));
        maxPhysicalResidual=std::max(maxPhysicalResidual,residual);
        for(int i=1;i<=n;i++)maxRootError=std::max(maxRootError,std::abs(x[i]-t[i]));
        if(!std::isfinite(residual)||residual>1e-10){
            ++physical;std::cout<<"FAIL h="<<k<<" mixed="<<a.finished<<" physical="<<residual<<"\n";
            std::copy(t.begin(),t.end(),x.begin());
        }
    }
    std::cout<<"SUMMARY mixed_failures="<<fail<<" physical_strict_failures="<<physical<<" max_physical_residual="<<maxPhysicalResidual<<" max_root_error="<<maxRootError<<" max_flow_difference="<<maxFlowDifference<<"\n";
    return fail || physical ? 1 : 0;
}
