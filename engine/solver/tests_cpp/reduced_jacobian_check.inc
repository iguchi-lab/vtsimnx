// Included in coupled_solver.cpp only for the C++ test build. CoupledSystem is private
// to that translation unit; do not duplicate its physics or expose it as API.
#include "tests_cpp/reduced_jacobian_check.h"
#include <iostream>
#include <stdexcept>

namespace coupled_solver::test {
std::array<double,6> roomLinearization(VentilationNetwork& vent, ThermalNetwork& thermal,
                                       const SimulationConstants& c, double p, double t) {
    ventilation::flow_curve::applySimulationTuning(c);
    const bool wet = c.needsCoupledHumidity();
    CoupledSystem model(vent, thermal, wet);
    Result result;
    if ((wet && (!model.prepareMoist(thermal,c) ||
                 !model.prepareReducedHumidity(thermal,c,nullptr,nullptr))) ||
        !model.build(thermal,result,true,nullptr) || model.np!=1 || model.nt!=1 || result.walls!=1)
        throw std::runtime_error("one-room reduction");
    Vec y(2);
    y << p,t;
    const auto ev=model.evaluate(y,result);
    if (!std::isfinite(ev.norm())) throw std::runtime_error("one-room residual");
    return {ev.residual[0],ev.residual[1],ev.jac(0,0),ev.jac(0,1),ev.jac(1,0),ev.jac(1,1)};
}

// Near air balance a pressure perturbation of only a few nanopa may
// switch a water row. Fit one slope to symmetric residual samples inside
// the same branch, avoiding amplification of roundoff in a single pair.
// Neither the radius nor the weights depend on the analytical column.
static Vec pressureSlope(CoupledSystem& model, Result& result, const Vec& y, Eigen::Index j,
                         const std::vector<unsigned char>& mixing) {
    const auto sample = [&](double h, Vec& delta, double& span) {
        Vec point = y;
        point[j] += h;
        const auto high = model.evaluate(point, result);
        if (!std::isfinite(high.norm()) || model.water->mixing != mixing) return false;
        const double plus = point[j];
        point[j] = y[j] - h;
        span = plus - point[j];
        const auto low = model.evaluate(point, result);
        if (!(span > 0.) || !std::isfinite(low.norm()) || model.water->mixing != mixing) return false;
        delta = high.residual - low.residual;
        return true;
    };
    double radius = 1.e-5, span = 0.;
    Vec delta;
    while (!sample(radius, delta, span)) {
        radius *= .8;
        if (radius < 1.e-10) throw std::runtime_error("no symmetric pressure interval");
    }
    constexpr int samples = 1024;
    Vec sum = Vec::Zero(y.size());
    double weight = 0.;
    for (int i = 1; i <= samples; ++i) {
        if (!sample(radius * i / samples, delta, span))
            throw std::runtime_error("water row changed inside pressure interval");
        sum += span * delta;
        weight += span * span;
    }
    return sum / weight;
}

static void checkState(VentilationNetwork& vent, ThermalNetwork& thermal,
                       const SimulationConstants& c, bool duct, bool limited,
                       HumidityNetwork* humidity, bool shifted) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(what);
    };
    ventilation::flow_curve::applySimulationTuning(c);
    const bool wet = c.needsCoupledHumidity();
    CoupledSystem model(vent, thermal, wet);
    Result result;
    require(!wet || model.prepareMoist(thermal,c,duct ? FanCommand::Joint : FanCommand::Prescribed),
            "Jacobian audit: moist model");
    const std::vector<double> prior(thermal.getGraph().vertexCount(),0.);
    require(!wet || model.prepareReducedHumidity(thermal,c,humidity,c.latentCouplingActive()?&prior:nullptr),
            "Jacobian audit: humidity model");
    require(model.build(thermal,result,true,nullptr), "Jacobian audit: model build");
    require(!duct || model.bindDuct(thermal,false,c.humidityCalc), "Jacobian audit: duct model");
    if (!duct) model.bindCapacityConstraints(thermal,c.humidityCalc);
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
    if (shifted) {
        for (int j=0;j<model.np;++j)
            y[j] += (j%2==0 ? 1. : -1.)*(j+1)*1e-3;
    }
    const auto base = model.evaluate(y,result);
    require(std::isfinite(base.norm()), "Jacobian audit: invalid base state");
    const auto mixing = wet ? model.water->mixing : std::vector<unsigned char>{};
    double maxError = 0.;
    double fixedError = 0.;
    int oneSided = 0, fitted = 0;
    for (Eigen::Index j=0; j<y.size(); ++j) {
        // Pressure (Pa), temperature (K), load (W), and fan ratio have
        // different scales. Reduce the step if it crosses a water-row switch.
        double h = duct && j==model.np+model.nt ? 1e-3 :
                   duct && j==model.np+model.nt+1 ? 1e-6 : 1e-5;
        // Additional centered check on displaced states. Fix the stencil
        // before reading J. Never choose a direction by its agreement with J.
        if (shifted) {
            Vec hi=y,lo=y;
            hi[j]+=h;
            lo[j]-=h;
            const auto high=model.evaluate(hi,result);
            require(std::isfinite(high.norm()) && (!wet || model.water->mixing==mixing), "upper FD state");
            const auto low=model.evaluate(lo,result);
            require(std::isfinite(low.norm()) && (!wet || model.water->mixing==mixing), "lower FD state");
            const Vec fd=(high.residual-low.residual)/(hi[j]-lo[j]);
            for (Eigen::Index i=0; i<y.size(); ++i) {
                const double a=base.jac(i,j), b=fd[i];
                const double err=std::abs(a-b)/(1.+std::abs(a)+std::abs(b));
                if (!(err<=2e-5))
                    std::cerr<<"FD_OUTLIER i="<<i<<" j="<<j<<" size="<<y.size()<<" analytic="<<a
                             <<" centered="<<b<<" norm="<<err<<" h="<<h<<"\n";
                require(err<=2e-5,"fixed centered Jacobian mismatch");
                fixedError=std::max(fixedError,err);
            }
        }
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
        // The original displaced-state regression is unchanged. Only the
        // additional, unshifted pressure check needs sub-switch sampling.
        if (!shifted && wet && j<model.np && best>2e-5) {
            best = deviation(pressureSlope(model, result, y, j, mixing));
            bestOneSided = false;
            ++fitted;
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
    std::cout<<(shifted ? "reduced_jacobian" : "restored_jacobian")
             <<" fitted="<<fitted<<" wet="<<wet<<" duct="<<duct<<" limited="<<limited
             <<" columns="<<y.size()<<" walls="<<result.walls
             <<" fixed_error="<<fixedError<<" one_sided="<<oneSided<<" max_normalized_error="<<maxError<<"\n";
}

void checkReducedJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                          const SimulationConstants& c, bool duct, bool limited,
                          HumidityNetwork* humidity) {
    checkState(vent, thermal, c, duct, limited, humidity, true);
    checkState(vent, thermal, c, duct, limited, humidity, false);
}

void checkZeroFlowWaterJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                               const SimulationConstants& c, std::string_view kind, double flow) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(what);
    };
    ventilation::flow_curve::applySimulationTuning(c);
    CoupledSystem model(vent,thermal,true);
    Result result;
    require(model.prepareMoist(thermal,c) &&
            model.prepareReducedHumidity(thermal,c,nullptr,nullptr) &&
            model.build(thermal,result,true,nullptr), "zero flow: model build");
    Vec y(model.unknownCount());
    model.restoreNetwork(y);
    const auto room = thermal.getKeyToVertex().at("R");
    const int p = model.pi[vent.getKeyToVertex().at("R")];
    require(p>=0 && y[p]==0., "zero flow: room pressure");
    Evaluation base(y.size(), model.walls.conductance);
    Mat dx;
    require(model.restoreReducedHumidity(y,base,dx,result,INFINITY), "zero flow: water response");
    // Stay on the forward side of the branch regardless of orientation.
    // Scale the pressure step to a common small mass perturbation, above
    // the flow cutoff but below the water-row switch.
    const auto branch = std::find_if(base.flows.begin(),base.flows.end(),[](const Flow& f) {
        return f.mass==0. && f.dp>0.;
    });
    require(branch!=base.flows.end(), "zero flow: nonzero pressure slope");
    const auto k=static_cast<std::size_t>(branch-base.flows.begin());
    const bool exhaust=model.plan.ventilationLinks[k].first==vent.getKeyToVertex().at("R");
    const auto& ctx=model.water->network.humiditySolverContext();
    const int row=ctx.rowAt(room);
    const double analytic=dx(row,p);
    const auto mixing=model.water->mixing;
    const bool isolated=thermal.getKeyToVertex().count("source")!=0;
    if (isolated) {
        const Vertex v=thermal.getKeyToVertex().at("source");
        require(ctx.isolated(v) && base.humidity[v]>0., "isolated source keeps history");
    }
    // Independent one-room balance: an inlet changes only the RHS,
    // an exhaust changes only the diagonal. Check pressure sensitivity
    // directly even when a steep opening amplifies roundoff in delta X.
    const auto& g=thermal.getGraph();
    const double through=archenv::DENSITY_DRY_AIR*flow;
    const double storage=g[room].effectiveMoistureCapacity()/c.timestep;
    const double outdoorX=g[thermal.getKeyToVertex().at("OA")].current_x;
    const double roomX=(storage*g[room].current_x+through*outdoorX)/(storage+through);
    const double upwind=exhaust ? roomX : (isolated ? 0. : outdoorX);
    const double reference=-branch->dp*upwind/(storage+through);
    require(std::abs(analytic-reference)<1e-9, "zero flow: independent room balance");
    const bool gap=kind=="gap";
    const double h=(exhaust ? -1. : 1.) * (gap ? 1e-8 : .5*massTol/branch->dp);
    Vec perturbed=y; perturbed[p]-=h;
    const auto trial=model.evaluate(perturbed,result);
    require(std::isfinite(trial.norm()) && model.water->mixing==mixing && trial.flows[k].volume>=archenv::FLOW_RATE_MIN,
            "zero flow: forward-side residual");
    const double numerical=(base.humidity[room]-trial.humidity[room])/h;
    // Compare both derivatives per unit mass for the added steep curves.
    // Retain the original absolute per-Pa check on the linear gap.
    const bool expected = isolated ? std::abs(numerical)<1e-6 : std::abs(numerical)>1e-4;
    if (!(expected && (!gap || std::abs(analytic-numerical)<1e-6) &&
          std::abs((analytic-numerical)/branch->dp)<1e-6))
        throw std::runtime_error("zero-flow water sensitivity analytic="+std::to_string(analytic)+
                                 " numerical="+std::to_string(numerical));
    const auto center=model.evaluate(y,result);
    const int heatRow=model.np+model.plan.row[room];
    const auto seed=model.pressureRows().pressureSeed(y,base.humidity,result);
    require(std::abs(seed.jac(p,p)-branch->dp)<1e-9 &&
            std::abs(center.jac(p,p)-branch->dp)<1e-9, "zero flow: pressure seed and PTX slope");
    const double heat=center.jac(heatRow,p);
    const double slope=(center.residual[heatRow]-trial.residual[heatRow])/h;
    if (!(std::isfinite(center.norm()) && std::abs(heat-slope)/(1.+std::abs(heat)+std::abs(slope))<2e-5))
        throw std::runtime_error("zero-flow heat sensitivity analytic="+std::to_string(heat)+
                                 " numerical="+std::to_string(slope));
    std::cout<<"zero_flow_water_jacobian branch="<<kind<<" exhaust="<<exhaust<<" isolated="<<isolated<<" analytic="<<analytic<<" numerical="<<numerical<<"\n";
}

void checkTraceFlowMixing(VentilationNetwork& vent, ThermalNetwork& thermal,
                           const SimulationConstants& c) {
    ventilation::flow_curve::applySimulationTuning(c);
    CoupledSystem model(vent,thermal,true);
    Result result;
    if (!model.prepareMoist(thermal,c) ||
        !model.prepareReducedHumidity(thermal,c,nullptr,nullptr) ||
        !model.build(thermal,result,true,nullptr))
        throw std::runtime_error("trace mixing: assembly");
    Vec y(model.unknownCount());
    model.restoreNetwork(y);
    Evaluation ev(y.size(),model.walls.conductance);
    Mat dx;
    if (!model.restoreReducedHumidity(y,ev,dx,result,INFINITY))
        throw std::runtime_error("trace mixing: water solution");
    const Vertex v=thermal.getKeyToVertex().at("M");
    const Vertex inlet=thermal.getKeyToVertex().at("OA");
    if (!model.water->mixing[v] ||
        std::abs(ev.humidity[v]-thermal.getGraph()[inlet].current_x)>1e-12)
        throw std::runtime_error("trace mixing: retain physical inlet humidity");
    if (ev.residual.head(model.np).lpNorm<Eigen::Infinity>()<=0. ||
        ev.residual.head(model.np).lpNorm<Eigen::Infinity>()>massTol)
        throw std::runtime_error("trace mixing: nonzero sub-tolerance pressure defect");
}
}
