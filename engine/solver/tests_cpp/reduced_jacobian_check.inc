// Included in dry_coupling.cpp only for the C++ test build. Model is private
// to that translation unit; do not duplicate its physics or expose it as API.
#include "tests_cpp/reduced_jacobian_check.h"
#include <iostream>
#include <stdexcept>

namespace beta_coupling::test {
void checkReducedJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                          const SimulationConstants& c, bool duct, bool limited,
                          HumidityNetwork* humidity) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(what);
    };
    ventilation::flow_curve::applySimulationTuning(c);
    const bool wet = c.needsCoupledHumidity();
    Model model(vent, thermal, wet);
    Result result;
    require(!wet || model.prepareMoist(thermal,c), "Jacobian audit: moist model");
    require(!wet || model.prepareReducedHumidity(thermal,c,humidity,nullptr),
            "Jacobian audit: humidity model");
    require(model.build(thermal,result,true,nullptr), "Jacobian audit: model build");
    require(!duct || model.bindDuct(false,c.humidityCalc), "Jacobian audit: duct model");
    Vec y(model.unknownCount());
    model.restoreNetwork(y);
    if (duct) {
        auto& d = *model.duct;
        require(!limited || d.capacityEnabled, "Jacobian audit: capacity inactive");
        d.limited = limited;
        const auto& fan = vent.getGraph()[d.fan];
        y[model.np+model.nt+1] = fan.q_max/fan.q_max_rated;
        y[model.np+model.nt] = limited ? d.maximum :
            std::abs(thermal.getGraph()[model.vertexAtRow[model.outlets.front()]].required_heat_w);
    }
    // Exercise the actual Newton residual at a trial before air balance,
    // not exactly on every mixing-row switch. Full accepted-state balances
    // and the gap linear region are checked separately in the same suite.
    for (int j=0;j<model.np;++j)
        y[j] += (j%2==0 ? 1. : -1.)*(j+1)*1e-3;
    const auto base = model.evaluate(y,result);
    require(std::isfinite(base.norm()), "Jacobian audit: invalid base state");
    const auto mixing = wet ? model.water->mixing : std::vector<unsigned char>{};
    double maxError = 0.;
    int oneSided = 0;
    for (Eigen::Index j=0; j<y.size(); ++j) {
        // Pressure (Pa), temperature (K), load (W), and fan ratio have
        // different scales. Reduce the step if it crosses a water-row switch.
        double h = duct && j==model.np+model.nt ? 1e-3 :
                   duct && j==model.np+model.nt+1 ? 1e-6 : 1e-5;
        double best = INFINITY;
        bool bestOneSided = false;
        const auto deviation = [&](const Vec& diff) {
            return ((base.jac.col(j)-diff).cwiseAbs().array() /
                (1.+base.jac.col(j).cwiseAbs().array()+diff.cwiseAbs().array())).maxCoeff();
        };
        for (int attempt=0; attempt<5; ++attempt,h*=.1) {
            Vec hi=y,lo=y; hi[j]+=h; lo[j]-=h;
            const auto high=model.evaluate(hi,result);
            const bool highOK=std::isfinite(high.norm()) && (!wet || model.water->mixing==mixing);
            const auto low=model.evaluate(lo,result);
            const bool lowOK=std::isfinite(low.norm()) && (!wet || model.water->mixing==mixing);
            // Compare a complete column to one common direction, rather
            // than independently choosing a favourable side for each row.
            const auto test = [&](const Vec& diff, bool sided) {
                const double e=deviation(diff);
                if (e<best) { best=e; bestOneSided=sided; }
            };
            if (highOK && lowOK) test((high.residual-low.residual)/(2.*h),false);
            if (best<=2e-5) break;
            if (highOK) test((high.residual-base.residual)/h,true);
            if (lowOK) test((base.residual-low.residual)/h,true);
            if (best<=2e-5) break;
        }
        if (!(best<=2e-5)) {
            std::cerr<<"base="<<base.residual.transpose()<<"\n"
                     <<"y="<<y.transpose()<<"\n"
                     <<"analytic="<<base.jac.col(j).transpose()<<"\n";
            Vec hi=y,lo=y;hi[j]+=1e-6;lo[j]-=1e-6;
            const auto high=model.evaluate(hi,result);
            const auto low=model.evaluate(lo,result);
            std::cerr<<"high="<<((high.residual-base.residual)/1e-6).transpose()<<"\n"
                     <<"low="<<((base.residual-low.residual)/1e-6).transpose()<<"\n";
            throw std::runtime_error("reduced Jacobian column "+std::to_string(j)+
                " of "+std::to_string(y.size())+", normalized error="+std::to_string(best));
        }
        maxError=std::max(maxError,best);
        oneSided+=bestOneSided;
    }
    // Restore the water workspace to the unperturbed state.
    require(std::isfinite(model.evaluate(y,result).norm()), "Jacobian audit: restore");
    std::cout<<"reduced_jacobian wet="<<wet<<" duct="<<duct<<" limited="<<limited
             <<" columns="<<y.size()<<" walls="<<result.walls
             <<" one_sided="<<oneSided<<" max_normalized_error="<<maxError<<"\n";
}

void checkZeroFlowWaterJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                               const SimulationConstants& c) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(what);
    };
    ventilation::flow_curve::applySimulationTuning(c);
    Model model(vent,thermal,true);
    Result result;
    require(model.prepareMoist(thermal,c) &&
            model.prepareReducedHumidity(thermal,c,nullptr,nullptr) &&
            model.build(thermal,result,true,nullptr), "zero flow: model build");
    Vec y(model.unknownCount());
    model.restoreNetwork(y);
    const auto room = thermal.getKeyToVertex().at("R");
    const int p = model.pi[vent.getKeyToVertex().at("R")];
    require(p>=0 && y[p]==0., "zero flow: room pressure");
    Evaluation base{Vec::Zero(y.size()),Mat::Zero(y.size(),y.size()),model.conductance,{},0.,0.};
    Mat dx;
    require(model.restoreReducedHumidity(y,base,dx,result,INFINITY), "zero flow: water response");
    // The fixture has a gap from the outdoor node into the room.
    require(std::any_of(base.flows.begin(),base.flows.end(),[](const Flow& f) {
        return f.mass==0. && f.dp>0.;
    }), "zero flow: nonzero pressure slope");
    const auto& ctx=model.water->network.humiditySolverContext();
    const int row=ctx.rowAt(room);
    const double analytic=dx(row,p);
    const auto mixing=model.water->mixing;
    constexpr double h=1e-8;
    Vec perturbed=y; perturbed[p]-=h;
    const auto trial=model.evaluate(perturbed,result);
    require(std::isfinite(trial.norm()) && model.water->mixing==mixing,
            "zero flow: forward-side residual");
    const double numerical=(base.humidity[room]-trial.humidity[room])/h;
    if (!(std::abs(numerical)>1e-4 && std::abs(analytic-numerical)<1e-6))
        throw std::runtime_error("zero-flow water sensitivity analytic="+std::to_string(analytic)+
                                 " numerical="+std::to_string(numerical));
    std::cout<<"zero_flow_water_jacobian analytic="<<analytic<<" numerical="<<numerical<<"\n";
}
}
