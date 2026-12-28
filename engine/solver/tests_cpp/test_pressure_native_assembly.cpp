#include "core/ventilation/pressure_native_constraints.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>

// Match the production dry-air ideal gas formula; no core or Ceres linkage.
double calculateDensity(double t) {
    return archenv::STANDARD_ATMOSPHERIC_PRESSURE /
        (archenv::GAS_CONSTANT_DRY_AIR * (t + 273.15));
}

int main() {
    using ventilation::native_pressure::ProblemBuilder;
    using ventilation::flow_curve::runtimeTuning;
    int failures=0, cases=0;
    auto check=[&](bool ok,const char* message) {
        if (!ok) { ++failures; std::cerr << message << '\n'; }
    };
    for (bool mass : {false,true}) for (bool moist : {false,true})
    for (bool floating : {false,true}) for (double direction : {-1.,1.}) {
        ventilation::flow_curve::resetRuntimeTuningToDefaults();
        runtimeTuning().massBalance=mass; runtimeTuning().moistDensity=moist;
        Graph graph;
        const Vertex a=graph.addVertex(), b=graph.addVertex();
        graph[a].key="a"; graph[b].key="b";
        graph[a].calc_p=true; graph[b].calc_p=floating;
        graph[a].current_t=20.; graph[b].current_t=30.;
        graph[a].current_x=.006; graph[b].current_x=.018;
        graph[a].current_p=9.; graph[b].current_p=9.-direction*9.;
        std::vector<int> indices{0,floating?1:-1};
        std::vector<double> pressures{floating?9.:8.};
        if (floating) pressures.push_back(graph[b].current_p+direction);
        std::vector<std::vector<Edge>> incident(2);
        auto add=[&](Vertex source,Vertex target,EdgeProperties ep) {
            ep.current_enabled=true;
            auto e=graph.addEdge(source, target, ep);
            incident[source].push_back(e); incident[target].push_back(e);
        };
        EdgeProperties gap{}; gap.type="gap"; gap.a=.002; gap.n=2.;
        gap.h_from=gap.h_to=0.; add(a,b,gap);
        const double targetQ=direction*.006;
        const Vertex up=direction>0.?a:b;
        const double dry=calculateDensity(graph[up].current_t)/
            (moist?1.+graph[up].current_x/.622:1.);
        // Fixed volume is standard-air equivalent in mass mode.
        const double fixed=mass?targetQ*dry/archenv::DENSITY_DRY_AIR:targetQ;
        EdgeProperties ret{}; ret.type="fixed_flow"; ret.current_vol=fixed;
        add(b,a,ret);
        std::vector<double> density{
            ventilation::pressureDensity(graph[a].current_t,graph[a].current_x),
            ventilation::pressureDensity(graph[b].current_t,graph[b].current_x)};
        std::ostringstream log;
        std::unique_ptr<ventilation::PressureNewtonCache> cache;
        {
            ProblemBuilder builder;
            builder.addFlowBalance({a},true,graph,indices,incident,&density,pressures);
            if (floating) builder.addFlowBalance({b},true,graph,indices,incident,&density,pressures);
            builder.addGaugeAnchors(graph,indices,pressures,&incident,log);
            check(builder.view().parameters.size()==(floating?2u:1u),"native unknown count");
            check(builder.view().residuals.size()==(floating?3u:1u),"native gauge row count");
            cache=std::make_unique<ventilation::PressureNewtonCache>(builder.view());
        }
        ventilation::PressureNewtonOptions options;
        options.residualTol=1e-13; options.maxIterations=100; options.damped=true;
        const auto result=cache->solve(options);
        check(result.finished,"standalone native reaches strict residual");
        const double pa=pressures[0],pb=floating?pressures[1]:graph[b].current_p;
        check(std::abs(pa-9.)<1e-9&&std::abs(pb-(9.-direction*9.))<1e-9,"independent root");
        const double dp=pa-pb;
        const double q=std::copysign(.002*std::sqrt(std::abs(dp)),dp);
        check(std::abs(q-targetQ)<1e-13,"independent gap law");
        const double balance=(mass?q*dry/archenv::DENSITY_DRY_AIR:q)-fixed;
        check(std::abs(balance)<1e-13,"independent volume/dry mass balance");
        ++cases;
    }
    ventilation::flow_curve::resetRuntimeTuningToDefaults();
    // Only the floating chain receives an anchor. A disabled pressure
    // branch and a fixed return must not connect it to the prescribed node.
    {
        Graph graph;
        std::vector<int> indices{0, 1, 2, -1, 3, 4};
        for (int index : indices) {
            const Vertex v = graph.addVertex();
            graph[v].calc_p = index >= 0;
            graph[v].current_p = 7.;
        }
        EdgeProperties e{};
        e.type = "gap";
        e.current_enabled = true;
        graph.addEdge(1, 0, e);
        graph.addEdge(2, 1, e);
        graph.addEdge(3, 4, e);
        e.current_enabled = false;
        graph.addEdge(2, 3, e);
        e.type = "fixed_flow";
        e.current_enabled = true;
        e.current_vol = .002;
        graph.addEdge(0, 3, e);
        const auto fixed = graph.addEdge(5, 3, e);
        std::vector<std::vector<Edge>> incident(6);
        incident[5].push_back(fixed);
        using namespace ventilation::native_pressure;
        check(fixedFlowImbalance(graph, 5, &incident) == .002, "fixed-only flow check");
        std::ostringstream log;
        int anchors = 0;
        forEachGaugeAnchor([&](size_t param, double target, double weight) {
            ++anchors;
            check(param == 0 && target == 7. && weight == .01, "first unknown and fallback target");
        }, graph, indices, {std::numeric_limits<double>::quiet_NaN(), 1., 2., 3., 4.},
           &incident, log, .01);
        check(anchors == 1, "one anchor per floating pressure component");
    }
    std::cout << "Native production residual assembly: " << cases
              << " independent anchored/floating volume/mass cases\n";
    return failures?1:0;
}
