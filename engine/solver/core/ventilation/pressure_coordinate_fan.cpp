#include "core/ventilation/pressure_coordinate_fan.h"
#include "core/ventilation/air_density.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <boost/range/iterator_range.hpp>
#include <algorithm>
#include <cmath>
#include <queue>
#include <sstream>
#include <utility>

namespace ventilation {
namespace {
using FlowCalculation::FlowLaw;
struct Incident {
    Edge edge;
    double sign, positiveRatio, negativeRatio;
};

bool positive(double v) { return std::isfinite(v) && v > 0.; }
bool positivePassiveBranch(const EdgeProperties& e, FlowLaw law) {
    if (law == FlowLaw::Gap)
        return positive(e.a) && (e.n==0. || positive(e.n));
    if (law == FlowLaw::SimpleOpening)
        return positive(flow_curve::openingCoefficient(e));
    if (law == FlowLaw::PressureLoss) {
        const auto k=flow_curve::pressureLossCoefficient(e);
        return k && positive(*k);
    }
    return false;
}

struct CoordinateModel {
    VertexPressures pressures;
    std::vector<bool> fixed;
    std::vector<std::vector<Incident>> incident;
};

std::optional<CoordinateModel> makeCoordinateModel(
        const VentilationNetwork& network, PressureFlowEval& flow,
        const PressureSolverSetup& setup) {
    const auto& g=network.getGraph();
    const auto n=boost::num_vertices(g);
    if (setup.vertexToParameterIndexVec.size()!=n) return std::nullopt;
    CoordinateModel model{flow.extractVertexPressures(setup.pressures,setup.vertexToParameterIndexVec),
                          std::vector<bool>(n), std::vector<std::vector<Incident>>(n)};
    std::vector<std::vector<Vertex>> adjacent(n);
    std::vector<int> component(n,-1);
    std::vector<std::pair<Vertex,Vertex>> fanLinks;
    std::queue<Vertex> walk;
    std::vector<double> dry(n);
    const bool mass=flow_curve::massBalance();
    for (Vertex i=0;i<n;++i) {
        if (!std::isfinite(model.pressures[i])) return std::nullopt;
        model.fixed[i]=setup.vertexToParameterIndexVec[i]<0;
        if (model.fixed[i]) { component[i]=0; walk.push(i); }
        dry[i]=mass ? dryDensity(g[i].current_t,g[i].current_x) : 1.;
        if (!positive(dry[i])) return std::nullopt;
    }
    bool fan=false;
    for (auto e:boost::make_iterator_range(boost::edges(g))) {
        const auto a=boost::source(e,g), b=boost::target(e,g);
        if (a==b || (model.fixed[a] && model.fixed[b])) continue;
        const auto law=FlowCalculation::resolveFlowLaw(g[e]);
        if (law==FlowLaw::Disabled) continue;
        if (law==FlowLaw::Fan) { fan=true; fanLinks.emplace_back(a,b); }
        else if (law!=FlowLaw::FixedVolume) {
            if (!positivePassiveBranch(g[e],law)) return std::nullopt;
            adjacent[a].push_back(b);
            adjacent[b].push_back(a);
        }
        const double rp=mass ? massFlowRatio(law,1.,dry[a],dry[b]) : 1.;
        const double rm=mass ? massFlowRatio(law,-1.,dry[a],dry[b]) : 1.;
        if (!positive(rp) || !positive(rm)) return std::nullopt;
        model.incident[a].push_back({e,1.,rp,rm});
        model.incident[b].push_back({e,-1.,rp,rm});
    }
    if (!fan) return std::nullopt;
    // Fixed pressure components first. A floating passive component
    // needs only one temporary gauge during the coordinate sweeps.
    // This is NOT a fixed network node; all physical rows (including
    // the gauge vertex) remain in the existing native solver and audit.
    auto propagate=[&](int label) {
        while (!walk.empty()) {
            const auto i=walk.front();walk.pop();
            for (auto j:adjacent[i]) if (component[j]<0) {
                component[j]=label;walk.push(j);
            }
        }
    };
    propagate(0);
    int label=0;
    for (Vertex i=0;i<n;++i) {
        if (component[i]>=0) continue;
        if (adjacent[i].empty()) return std::nullopt;
        component[i]=++label;
        model.fixed[i]=true;
        walk.push(i);
        propagate(label);
    }
    // A fan crossing separate passive components could determine their
    // relative pressure. Do not suppress that degree of freedom by
    // assigning two gauges. A saturated fan alone is not a reference.
    for (const auto& [a,b]:fanLinks)
        if (component[a]!=component[b]) return std::nullopt;
    return model;
}

template<class Residual>
bool bracketCoordinate(double& pressure, Residual residual, double tolerance) {
    auto r=residual(pressure);
    if (!r) return false;
    if (std::abs(*r)<=tolerance) return true;
    double lo=pressure,hi=pressure,fl=*r,fh=*r,d=1.;
    for (int b=0;b<32 && (fl>0. || fh<0.);++b) {
        if (fl>0.) { lo-=d; auto v=residual(lo); if (!v) return false; fl=*v; }
        if (fh<0.) { hi+=d; auto v=residual(hi); if (!v) return false; fh=*v; }
        d*=2.;
    }
    if (fl>0. || fh<0.) return false;
    for (int k=0;k<60;++k) {
        const double mid=lo+(hi-lo)*.5;
        auto fm=residual(mid);
        if (!fm) return false;
        if (std::abs(*fm)<=tolerance) { lo=hi=mid; break; }
        if (*fm<0.) lo=mid;
        else hi=mid;
    }
    pressure=lo+(hi-lo)*.5;
    return std::isfinite(pressure);
}

bool coordinateSweep(CoordinateModel& model, PressureFlowEval& flow, double tolerance) {
    for (Vertex i=0;i<model.pressures.size();++i) {
        if (model.fixed[i]) continue;
        auto residual=[&](double value)->std::optional<double> {
            model.pressures[i]=value;
            double r=0.;
            for (const auto& branch:model.incident[i]) {
                const auto q=flow.calculateFlowForEdge(model.pressures,branch.edge);
                if (!q) return std::nullopt;
                r+=branch.sign*(*q)*(*q>=0.?branch.positiveRatio:branch.negativeRatio);
            }
            return std::isfinite(r)?std::optional<double>(r):std::nullopt;
        };
        double pressure=model.pressures[i];
        if (!bracketCoordinate(pressure,residual,tolerance)) return false;
        model.pressures[i]=pressure;
    }
    return true;
}

PressureNewtonResult finishCoordinateSeed(PressureNewtonCache& cache, int budget, double tolerance) {
    PressureNewtonOptions options;
    options.residualTol=tolerance;
    options.maxIterations=std::min(30,budget);
    options.retainFailedCandidate=true;
    auto result=cache.solve(options);
    if (result.finished || !result.usable || result.iterations>=budget) return result;
    options.maxIterations=budget-result.iterations;
    options.retainFailedCandidate=false;
    options.damped=true;
    options.polishIterations=3;
    auto lm=cache.solve(options);
    lm.iterations+=result.iterations;
    return lm;
}

struct RestoreSeed {
    std::vector<double>& pressures;
    std::vector<double> saved;
    explicit RestoreSeed(std::vector<double>& p):pressures(p),saved(p) {}
    ~RestoreSeed() { std::copy(saved.begin(),saved.end(),pressures.begin()); }
};
} // namespace

FanCoordinateTrial tryFanCoordinatePressure(
    VentilationNetwork& network, PressureFlowEval& flow,
    PressureSolverSetup& setup, const SimulationConstants& constants,
    double massBalanceMaxAbs, PressureNewtonCache& cache, std::ostream& log) {
    FanCoordinateTrial trial;
    const int budget=static_cast<int>(std::min<std::size_t>(100,constants.maxInnerIterations));
    const int sweeps=std::min(20,budget/5);
    const double strict=.1*massBalanceMaxAbs;
    if (sweeps==0 || !positive(strict)) return trial;
    auto model=makeCoordinateModel(network,flow,setup);
    if (!model) return trial;
    trial.attempted=true;
    for (int i=0;i<sweeps;++i) {
        ++trial.iterations;
        if (!coordinateSweep(*model,flow,std::min(1e-13,strict))) return trial;
    }

    RestoreSeed restore(setup.pressures);
    for (Vertex i=0;i<model->pressures.size();++i) {
        const int index=setup.vertexToParameterIndexVec[i];
        if (index>=0) setup.pressures[static_cast<std::size_t>(index)]=model->pressures[i];
    }
    trial.solve=finishCoordinateSeed(cache,budget-trial.iterations,strict);
    trial.iterations+=trial.solve.iterations;
    std::ostringstream msg;
    msg<<"Native fan coordinate seed: "<<(trial.solve.finished?"strict Newton/LM residual met":trial.solve.reason)
       <<" | sweeps="<<sweeps<<" | total_iter="<<trial.iterations;
    writeDomainLog(log,"圧力",msg.str());
    if (!trial.solve.finished) return trial;

    auto vertexPressures=flow.extractVertexPressures(setup.pressures,setup.vertexToParameterIndexVec);
    auto eval=flow.evaluatePressureSolution(vertexPressures,massBalanceMaxAbs,true,
                                           effectiveVentilationBalanceRelativeTolerance(constants));
    if (eval.flowOk && eval.accepted && std::isfinite(eval.solvedNodeMetrics.maxAbs) &&
        eval.solvedNodeMetrics.maxAbs<=strict) {
        trial.candidate.emplace(NativeMixedPassiveCandidate{
            setup.pressures,{std::move(vertexPressures),std::move(eval)}});
    }
    return trial;
}
} // namespace ventilation
