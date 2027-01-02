#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "network/humidity_network.h"
#include "network/contaminant_network.h"
#include "core/humidity/humidity_solver.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/room_condensation.h"
#include "simulation_runner_helpers.h"
#include "transport/concentration_solver.h"

namespace {

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!(std::isfinite(actual) && std::isfinite(expected))) {
        throw std::runtime_error(msg + " (non-finite)");
    }
    const double diff = std::abs(actual - expected);
    if (diff > tol) {
        std::ostringstream oss;
        oss << msg << " actual=" << actual << " expected=" << expected << " diff=" << diff << " tol=" << tol;
        throw std::runtime_error(oss.str());
    }
}

VertexProperties makeNode(const std::string& key) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.current_p = 0.0;
    v.current_t = 20.0;
    v.current_x = 0.0;
    v.current_c = 0.0;
    v.current_beta = 0.0;
    v.v = 100.0;
    return v;
}

EdgeProperties makeFixedFlowEdge(const std::string& key, const std::string& s, const std::string& t, double vol_m3s) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "fixed_flow";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.current_vol = vol_m3s;
    e.vol = {vol_m3s};
    e.eta = 0.0;
    e.current_humidity_generation = 0.0;
    e.current_dust_generation = 0.0;
    return e;
}

SimulationConstants makeConstants() {
    SimulationConstants c{};
    c.logVerbosity = 0;
    c.pressureCalc = false;
    c.temperatureCalc = false;
    c.humidityCalc = true;
    c.concentrationCalc = true;
    c.concentrationMixingRatio = true;
    c.timestep = 3600; // 1h
    return c;
}

void testOutputOrder() {
    ThermalNetwork thermal;
    HumidityNetwork humidity;
    ContaminantNetwork concentration;
    auto z = makeNode("Z"), a = makeNode("A"), m = makeNode("M");
    z.calc_x = z.calc_c = true;
    z.current_x = 0.012;
    z.current_c = 500.;
    a.calc_x = a.calc_c = false;
    a.v = 0.;
    a.current_x = 0.005;
    m.calc_x = false;
    m.calc_c = true;
    m.current_c = 400.;
    for (const auto& node : {z, a, m}) thermal.addNode(node);
    const auto view = static_cast<const ThermalNetwork&>(thermal).nodeStateView();
    if (humidity.getOutputKeys(view) != std::vector<std::string>{"A", "Z"} ||
        humidity.collectOutputValues(view) != std::vector<double>{0.005, 0.012} ||
        concentration.getOutputKeys(view) != std::vector<std::string>{"M", "Z"} ||
        concentration.collectOutputValues(view) != std::vector<double>{400., 500.})
        throw std::runtime_error("wrong key order or node selection for humidity or concentration");
    thermal.getNode("Z").current_x = 0.009;
    if (humidity.collectOutputValues(view).at(1) != 0.009)
        throw std::runtime_error("output order must not cache state values");

    // Same graph address and size, different column selection and keys.
    auto replacement = view;
    ++replacement.topologyRevision;
    thermal.getNode("Z").calc_x = false;
    thermal.getNode("M").calc_c = false;
    if (humidity.getOutputKeys(replacement) != std::vector<std::string>{"A"} ||
        concentration.getOutputKeys(replacement) != std::vector<std::string>{"Z"})
        throw std::runtime_error("stale transport columns after same-size topology change");

    VentilationNetwork vent;
    auto& graph = vent.getGraph();
    const auto from = graph.addVertex(z), to = graph.addVertex(a);
    graph.addEdge(from, to, makeFixedFlowEdge("supply", "Z", "A", .01));
    graph.addEdge(from, to, makeFixedFlowEdge("supply_000", "Z", "A", .02));
    try {
        (void)vent.getFlowRateKeys();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()) == "flow_rate output key collision after normalization: \"supply\"") return;
        throw;
    }
    throw std::runtime_error("normalized duplicate flow key accepted");
}

} // namespace

int main() {
    testOutputOrder();
    std::ostringstream logs;
    TimingList timings;
    const auto constants = makeConstants();
    // Mixing, prescribed humidity and parallel ventilation branches share
    // the same matrix cache. Only a changed coefficient requires a new LU.
    {
        ThermalNetwork thermal;
        auto node = makeNode("known");
        node.v = 0.;
        const auto known = thermal.addNode(node);
        node.key = "mix";
        const auto mix = thermal.addNode(node);
        node.key = "room";
        const auto room = thermal.addNode(node);
        HumidityNetworkTerms terms;
        terms.updateVertices = {room, mix};
        terms.outSum.resize(3);
        terms.inflow.resize(3);
        terms.ventNeighbors.resize(3);
        terms.moistureLinks.resize(3);
        terms.boundaryMix[mix] = {{known, 1.}};
        terms.ventNeighbors[room] = {mix};
        terms.inflow[room] = {{mix, .1}, {mix, .2}};
        terms.outSum[room] = .3;
        core::humidity::HumiditySolverContext ctx;
        ctx.xN.assign(3, .004);
        ctx.xIterate.assign(3, .010);
        std::unordered_map<Vertex, double> prescribed;
        auto solve = [&](double expected) {
            const auto stats = core::humidity::solveHumidityImplicitStep(
                thermal.getGraph(), terms, 60., 1e-9, ctx, &prescribed);
            if (!stats.converged) throw std::runtime_error("humidity row assembly failed");
            expectNear(ctx.xSolved[room], expected, 1e-12, "parallel branch sum");
            return stats;
        };
        solve(.010);
        prescribed[mix] = .008;
        if (!solve(.008).rhsOnlySolves || !solve(.008).solutionReuse)
            throw std::runtime_error("fixed humidity must override mixing without refactorization");
        terms.inflow[room].clear();
        terms.outSum[room] = 0.;
        const auto isolated = solve(.004);
        // Isolated rows put the diagonal first. Retain the explicit zero
        // and permit reuse only after this new ordering has been analyzed.
        if (!ctx.isolated(room) || !isolated.patternAnalyzes || !isolated.factorizes ||
            ctx.entries.size() != 3 || ctx.entries[1].col() != ctx.rowAt(mix) ||
            ctx.entries[1].value() != 0. || !solve(.004).solutionReuse)
            throw std::runtime_error("isolated humidity row must preserve its structural slot");
    }
    {
        ThermalNetwork thermal;
        VentilationNetwork vent;
        HumidityNetwork humidity;
        HumidityNetworkTerms terms;
        auto room = makeNode("Z");
        room.calc_x = true;
        const auto z = thermal.addNode(room);
        auto coil = makeNode("A");
        coil.type = "aircon";
        coil.v = 0.;
        const auto a = thermal.addNode(coil);
        const auto view = static_cast<const ThermalNetwork&>(thermal).nodeStateView();
        auto& unit = thermal.getGraph()[a];
        unit.current_mode = AirconRequestedMode::Cooling;
        unit.aircon_moisture_removal_kg_s = 0.001;
        for (bool wet : {false, true, false}) {
            unit.on = wet;
            humidity.buildTerms(view, vent, terms);
            const auto expected = wet ? std::vector<Vertex>{z} : std::vector<Vertex>{a, z};
            if (terms.updateVertices != expected)
                throw std::runtime_error("humidity order must track changing supply boundaries");
        }
    }
    {
        ThermalNetwork thermal;
        VentilationNetwork vent;
        HumidityNetwork humidity;
        HumidityNetworkTerms terms;
        const auto a = thermal.addNode(makeNode("A"));
        const auto b = thermal.addNode(makeNode("B"));
        const auto c = thermal.addNode(makeNode("C"));
        const auto view = static_cast<const ThermalNetwork&>(thermal).nodeStateView();
        std::vector<VertexProperties> nodes{makeNode("C"), makeNode("B"), makeNode("A")};
        auto rebuild = [&](const std::string& dst) {
            vent.buildFromData(nodes, {makeFixedFlowEdge("one", "A", dst, .1),
                                       makeFixedFlowEdge("two", "A", dst, .2)}, constants, logs);
            vent.updatePropertiesForTimestep(0);
            humidity.buildTerms(view, vent, terms);
        };
        const double rho = PhysicalConstants::DENSITY_DRY_AIR;
        rebuild("B");
        expectNear(terms.outSum[a], .3 * rho, 1e-14, "parallel edges");
        expectNear(terms.inflow[b].at(0).second, .3 * rho, 1e-14, "merged inflow");
        auto& graph = vent.getGraph();
        for (auto edge : graph.edges()) {
            graph[edge].current_enabled = graph[edge].key == "two";
            graph[edge].flow_rate = -.2;
        }
        humidity.buildTerms(view, vent, terms);
        expectNear(terms.outSum[b], .2 * rho, 1e-14, "reverse after stop");
        expectNear(terms.inflow[a].at(0).second, .2 * rho, 1e-14, "reverse mass balance");
        for (auto edge : graph.edges()) graph[edge].current_enabled = true;
        humidity.buildTerms(view, vent, terms);
        expectNear(terms.outSum[b], .4 * rho, 1e-14, "restart");
        rebuild("C");
        expectNear(terms.inflow[c].at(0).second, .3 * rho, 1e-14, "same edge count, new endpoint");
        if (!terms.inflow[b].empty()) throw std::runtime_error("stale inflow after rebuild");
        // Candidate flows are assembled by the same code, without writing
        // them into the accepted ventilation state. Vary density, reverse
        // flow, and keep an enabled zero-flow slot.
        for (bool enabled : {false, true}) {
            for (double first : {-.15, 0., .15}) {
                std::vector<HumidityBranchFlow> trial;
                for (auto edge : graph.edges()) {
                    const bool one = graph[edge].key == "one";
                    graph[edge].current_enabled = one || enabled;
                    graph[edge].flow_rate = one ? .1 : .2;
                    graph[edge].advection_density_ratio = 1.;
                    trial.push_back({one ? first : -.2, one ? .9 : 1.1});
                }
                HumidityNetworkTerms candidate;
                humidity.buildTerms(view, vent, candidate, &trial);
                // Do not change the graph before assembling the trial.
                for (auto edge : graph.edges()) {
                    const bool one = graph[edge].key == "one";
                    expectNear(graph[edge].flow_rate, one ? .1 : .2, 1e-14, "trial leaves graph flow");
                    expectNear(graph[edge].advection_density_ratio, 1., 1e-14, "trial leaves graph density");
                }
                size_t slot = 0;
                for (auto edge : graph.edges()) {
                    graph[edge].flow_rate = trial[slot].volume;
                    graph[edge].advection_density_ratio = trial[slot++].densityRatio;
                }
                humidity.buildTerms(view, vent, terms);
                if (candidate.outSum != terms.outSum || candidate.inflow != terms.inflow ||
                    candidate.ventNeighbors != terms.ventNeighbors ||
                    candidate.updateVertices != terms.updateVertices)
                    throw std::runtime_error("candidate and committed humidity terms differ");
                // Restore original flows for the next trial.
                for (auto edge : graph.edges()) {
                    graph[edge].flow_rate = graph[edge].key == "one" ? .1 : .2;
                    graph[edge].advection_density_ratio = 1.;
                }
            }
        }
        try {
            const std::vector<HumidityBranchFlow> invalid;
            humidity.buildTerms(view, vent, terms, &invalid);
            throw std::runtime_error("wrong candidate flow count accepted");
        } catch (const std::invalid_argument&) {
        }
    }
    // Direct slot indexing must preserve the exact first-enabled adjacency,
    // first-nonzero inflow and floating-point addition order, including an
    // oppositely registered parallel branch and a self-loop.
    {
        ThermalNetwork thermal;
        VentilationNetwork vent;
        HumidityNetwork humidity;
        const std::vector<VertexProperties> nodes{makeNode("A"), makeNode("B"), makeNode("C")};
        for (const auto& n : nodes) thermal.addNode(n);
        for (auto i = nodes.rbegin(); i != nodes.rend(); ++i) vent.addNode(*i);
        const std::vector<std::pair<std::string,std::string>> links{
            {"A","B"},{"A","C"},{"A","B"},{"B","A"},{"B","C"},{"C","A"},{"C","C"},{"C","B"}};
        for (std::size_t k=0;k<links.size();++k) {
            const auto& [a,b]=links[k];
            vent.addEdge(makeFixedFlowEdge(std::to_string(k),a,b,0.));
        }
        auto& vg=vent.getGraph();
        auto view=static_cast<const ThermalNetwork&>(thermal).nodeStateView();
        HumidityNetworkTerms actual;
        for (unsigned mask=0;mask<(1u<<links.size());++mask) for (unsigned phase=0;phase<3;++phase) {
            std::vector<HumidityBranchFlow> trial;
            std::vector<double> out(3,0.);
            WeightedVertexLinks inflow(3);
            std::vector<std::vector<Vertex>> neighbors(3);
            auto addNeighbor=[&](Vertex a,Vertex b) {
                if (a!=b && std::find(neighbors[a].begin(),neighbors[a].end(),b)==neighbors[a].end())
                    neighbors[a].push_back(b);
            };
            std::size_t slot=0;
            for (auto e : vg.edges()) {
                auto& branch=vg[e];
                branch.current_enabled=(mask & (1u<<slot))!=0;
                const double f=(static_cast<int>((slot+phase)%3)-1)*(.03+.007*slot);
                const double ratio=.9+.02*slot;
                trial.push_back({f,ratio});
                ++slot;
                if (!branch.current_enabled) continue;
                Vertex a=thermal.getKeyToVertex().at(vg[vg.source(e)].key);
                Vertex b=thermal.getKeyToVertex().at(vg[vg.target(e)].key);
                addNeighbor(a,b);addNeighbor(b,a);
                if (f==0.) continue;
                double m=f*PhysicalConstants::DENSITY_DRY_AIR*ratio;
                if (m<0.) {m=-m;std::swap(a,b);}
                out[a]+=m;
                auto& ins=inflow[b];
                auto it=std::find_if(ins.begin(),ins.end(),[&](const auto& in){return in.first==a;});
                if (it==ins.end()) ins.push_back({a,m});else it->second+=m;
            }
            humidity.buildTerms(view,vent,actual,&trial);
            if (actual.outSum!=out || actual.inflow!=inflow || actual.ventNeighbors!=neighbors)
                throw std::runtime_error("vent pair slots changed ordered water transport");
        }
    }
    // A passive, zero-volume mixing node must not acquire a zero diagonal
    // from an inlet pressure roundoff. Keep real through-flow and reject a
    // finite unbalanced inlet. Flow units below are m3/s.
    for (double flow : {3.5e-15, 1e-7}) {
        for (bool balanced : {false, true}) {
            auto source = makeNode("source");
            source.current_x = .010;
            auto ac = makeNode("ac");
            ac.v = 0;
            ac.current_x = .005;
            auto sink = makeNode("sink");
            std::vector<VertexProperties> nodes{source, ac, sink};
            std::vector<EdgeProperties> branches{
                makeFixedFlowEdge("source->ac", "source", "ac", flow),
                makeFixedFlowEdge("ac->sink", "ac", "sink", balanced ? flow : 0.)};
            VentilationNetwork vent;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            vent.buildFromData(nodes, branches, constants, logs);
            thermal.buildFromData(nodes, {}, branches, constants, logs);
            vent.updatePropertiesForTimestep(nodes, branches, 0);
            auto& graph = thermal.getGraph();
            const auto v = thermal.getKeyToVertex().at("ac");
            graph[v].type = "aircon";
            graph[v].on = false;
            HumidityNetworkTerms terms;
            humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(), vent, terms);
            auto& ctx = humidity.humiditySolverContext();
            ctx.xN.assign(3, .005);
            ctx.xIterate.assign(3, .010);
            const bool isolated = !balanced && flow < 1e-14;
            const auto src = thermal.getKeyToVertex().at("source");
            expectNear(terms.outSum[src], isolated ? 0. : flow * 1.2, 1e-20, "paired inlet");
            const auto result = core::humidity::solveHumidityImplicitStep(
                graph, terms, constants.timestep, 1e-9, ctx);
            if (result.converged != (balanced || isolated))
                throw std::runtime_error("Unexpected passive AC humidity solve status");
            if (result.converged)
                expectNear(ctx.xSolved[v], isolated ? .005 : .010, 1e-12, "passive AC mixing");
        }
    }


    // #460: outlet-only pressure noise must not dry an idle massless duct.
    for (bool reverse : {false, true}) {
        auto ac = makeNode("ac");
        ac.v = 0.;
        ac.current_x = .0104;
        auto room = makeNode("room");
        std::vector<VertexProperties> nodes{ac, room};
        auto edge = makeFixedFlowEdge("duct", reverse ? "room" : "ac", reverse ? "ac" : "room", 0.);
        edge.type = "gap";
        edge.vol.clear();
        edge.a = 1e-6;
        edge.n = 1.8;
        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, {edge}, constants, logs);
        thermal.buildFromData(nodes, {}, {edge}, constants, logs);
        auto& graph = thermal.getGraph();
        const auto v = thermal.getKeyToVertex().at("ac");
        const auto dst = thermal.getKeyToVertex().at("room");
        graph[v].type = "aircon";
        auto& branch = vent.getGraph()[*vent.getGraph().edges().begin()];
        HumidityNetworkTerms terms;
        auto& ctx = humidity.humiditySolverContext();
        ctx.xN.assign(2, .0104);
        ctx.xIterate.assign(2, .005);
        auto check = [&](double q, bool isolated) {
            branch.flow_rate = reverse ? -q : q;
            humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(), vent, terms);
            HumidityNetworkTerms candidate;
            const std::vector<HumidityBranchFlow> trial{{branch.flow_rate, branch.advection_density_ratio}};
            const double accepted = branch.flow_rate;
            branch.flow_rate = 0.; // deliberately different from the trial
            humidity.buildTerms(static_cast<const ThermalNetwork&>(thermal).nodeStateView(), vent, candidate, &trial);
            expectNear(branch.flow_rate, 0., 0., "trial leaves stopped duct graph");
            branch.flow_rate = accepted;
            if (candidate.outSum != terms.outSum || candidate.inflow != terms.inflow)
                throw std::runtime_error("pressure outlet trial noise handling");
            expectNear(terms.outSum[v], isolated ? 0. : q * 1.2, 1e-22, "outlet balance");
            if (terms.inflow[dst].empty() != isolated) throw std::runtime_error("paired outlet");
            if (isolated) {
                auto result = core::humidity::solveHumidityImplicitStep(graph, terms, constants.timestep, 1e-9, ctx);
                if (!result.converged) throw std::runtime_error("isolated duct humidity");
                expectNear(ctx.xSolved[v], .0104, 1e-15, "retain start humidity");
            }
        };
        graph[v].on = false;
        check(2e-16, true);
        check(1e-7, false);
        branch.has_prescribed_vol = true;
        check(2e-16, false);
        branch.has_prescribed_vol = false;
        graph[v].on = true;
        check(2e-16, false);
        graph[v].on = false;
        check(2e-16, true);
    }

    // Cached condensation candidates preserve branch ordering and parallel
    // explicit transfer suppression, including reversed convection endpoints.
    // No attempt may retain another attempt's enable, coefficient, or eligibility.
    {
        auto room = makeNode("room");
        room.calc_t = room.calc_x = true;
        room.current_x = .012;
        auto wall = makeNode("wall");
        wall.type = "layer";
        wall.v = 0.;
        wall.current_t = -2.;
        auto other = wall;
        other.key = "other";
        std::vector<VertexProperties> nodes{room, wall, other};
        const auto branch = [](const std::string& key, const std::string& from,
                               const std::string& to, const std::string& subtype) {
            EdgeProperties e{};
            e.key = e.unique_id = key;
            e.source = from;
            e.target = to;
            e.type = "conductance";
            e.subtype = subtype;
            e.conductance = 5.;
            return e;
        };
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        const auto rebuild = [&](const std::string& site) {
            thermal.buildFromData(nodes,
                {branch("forward", "room", site, "convection"),
                 branch("reverse", site, "room", "convection"),
                 branch("explicit", "room", site, "radiation"),
                 branch("wall-only", "wall", "other", "conduction")},
                {}, constants, logs);
        };
        const auto check = [&](const std::string& site, const std::vector<std::string>& expected) {
            simulation::TimestepSolveMetrics metrics;
            {
                core::humidity::RoomCondensation condensation(humidity, thermal);
                condensation.finish(thermal.getGraph(), &metrics);
                if (!humidity.humiditySolverContext().roomCondensationActive)
                    throw std::runtime_error("condensation attempt inactive");
            }
            if (humidity.humiditySolverContext().roomCondensationActive ||
                !humidity.humiditySolverContext().roomCondensation.empty())
                throw std::runtime_error("condensation attempt state leaked");
            std::vector<std::string> actual;
            for (const auto& event : metrics.surfaceFrostUnmodeled) {
                if (event.at("surface") != site || event.at("room") != "room")
                    throw std::runtime_error("stale condensation endpoints");
                actual.push_back(event.at("branch").get<std::string>());
            }
            if (actual != expected) throw std::runtime_error("condensation candidate order or filter differs");
        };
        rebuild("wall");
        check("wall", {"forward", "reverse"});
        auto& graph = thermal.getGraph();
        const auto setBranch = [&](const std::string& key, bool enabled, double g, double k) {
            for (auto e : graph.edges()) {
                if (graph[e].key != key) continue;
                graph[e].current_enabled = enabled;
                graph[e].conductance = g;
                graph[e].moisture_conductance = k;
            }
        };
        setBranch("explicit", true, 5., .01);
        check("wall", {});
        setBranch("explicit", false, 5., .01);
        setBranch("forward", false, 5., 0.);
        check("wall", {"reverse"});
        setBranch("reverse", true, 0., 0.);
        check("wall", {});
        setBranch("forward", true, 5., 0.);
        setBranch("reverse", true, 5., 0.);
        thermal.getNode("room").calc_x = false;
        check("wall", {});
        thermal.getNode("room").calc_x = true;
        thermal.getNode("wall").calc_x = true;
        check("wall", {});
        thermal.getNode("wall").calc_x = false;
        check("wall", {"forward", "reverse"});
        // Same graph address and counts, different endpoints/descriptors.
        rebuild("other");
        check("other", {"forward", "reverse"});
        humidity.invalidateTrialValues();
        check("other", {"forward", "reverse"});
        humidity.invalidateCaches();
        check("other", {"forward", "reverse"});
    }

    // 湿気に関わらない節点を省いても、全節点を対象にした収支と一致する。
    // 項と収支の置き場を使い回しても、前回の流量・発湿が残らない。
    {
        auto room = makeNode("room");
        room.calc_x = true;
        room.current_x = .008;
        auto outside = makeNode("outside");
        outside.v = 0;
        outside.current_x = .004;
        auto wall = makeNode("wall");  // 壁の内部：換気・湿気の枝なし、容積なし
        wall.v = 0;
        wall.type = "layer";
        auto material = makeNode("material");  // 湿気の枝だけでつながる材料
        material.v = 0;
        material.calc_x = true;
        material.moisture_capacity = 50.;
        material.current_x = .006;
        auto store = makeNode("store");  // 熱の枝だけだが容積がある
        std::vector<VertexProperties> nodes{wall, room, outside, material, store};
        auto in = makeFixedFlowEdge("outside->room", "outside", "room", .02);
        in.current_humidity_generation = 1e-5;
        std::vector<EdgeProperties> branches{in, makeFixedFlowEdge("room->outside", "room", "outside", .02)};
        EdgeProperties link{};
        link.key = link.unique_id = "room->material";
        link.type = "conductance";
        link.source = "room";
        link.target = "material";
        link.current_enabled = true;
        link.moisture_conductance = .003;
        EdgeProperties conduction = link;
        conduction.key = conduction.unique_id = "room->wall";
        conduction.target = "wall";
        conduction.moisture_conductance = 0.;
        auto toStore = conduction;
        toStore.key = toStore.unique_id = "wall->store";
        toStore.source = "wall";
        toStore.target = "store";
        std::vector<EdgeProperties> thermalBranches{link, conduction, toStore};
        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, branches, constants, logs);
        thermal.buildFromData(nodes, thermalBranches, branches, constants, logs);
        vent.updatePropertiesForTimestep(nodes, branches, 0);
        auto& graph = thermal.getGraph();
        const auto& index = thermal.getKeyToVertex();
        const auto view = static_cast<const ThermalNetwork&>(thermal).nodeStateView();
        const std::vector<double> xN(nodes.size(), .005);
        auto& workspace = humidity.evaluationWorkspace();
        auto& terms = workspace.terms;
        auto& reused = workspace.balance;
        for (double scale : {1., 0., 2.}) {
            auto& ventGraph = vent.getGraph();
            for (auto e : ventGraph.edges()) {
                ventGraph[e].flow_rate = .02 * scale;
                if (ventGraph[e].key == "outside->room") ventGraph[e].current_humidity_generation = 1e-5 * scale;
            }
            for (auto e : graph.edges()) {
                if (graph[e].key == "room->material") {
                    graph[e].current_enabled = scale != 0.;
                    graph[e].moisture_conductance = .003 * scale;
                }
            }
            humidity.buildTerms(view, vent, terms);
            HumidityNetworkTerms fresh;
            humidity.buildTerms(view, vent, fresh);
            if (terms.nodes != fresh.nodes || terms.genByVertex != fresh.genByVertex ||
                terms.outSum != fresh.outSum || terms.inflow != fresh.inflow ||
                terms.moistureLinks != fresh.moistureLinks || terms.phaseChangeLinks != fresh.phaseChangeLinks ||
                terms.ventNeighbors != fresh.ventNeighbors || terms.updateVertices != fresh.updateVertices ||
                terms.boundaryMix != fresh.boundaryMix)
                throw std::runtime_error("evaluation workspace differs from fresh terms");
            if (terms.nodes.size() != 4) throw std::runtime_error("moisture nodes must omit only the wall");
            for (Vertex v : terms.nodes)
                if (v == index.at("wall")) throw std::runtime_error("wall has no moisture role");
            core::humidity::evaluateMoistureBalanceTerms(graph, terms, xN, constants.timestep, reused);
            auto full = terms;
            full.nodes.clear();
            MoistureBalanceTerms expected;
            core::humidity::evaluateMoistureBalanceTerms(graph, full, xN, constants.timestep, expected);
            if (reused.ventilationTransport != expected.ventilationTransport ||
                reused.vaporGeneration != expected.vaporGeneration ||
                reused.materialTransport != expected.materialTransport ||
                reused.materialPhaseChange != expected.materialPhaseChange ||
                reused.airconCondensation != expected.airconCondensation ||
                reused.storage != expected.storage || reused.residual != expected.residual ||
                reused.maxAbsResidual != expected.maxAbsResidual)
                throw std::runtime_error("selected-node moisture balance differs from all nodes");
            const auto roomV = index.at("room");
            expectNear(terms.outSum[roomV], .02 * scale * 1.2, 1e-15, "room outflow is rebuilt");
            expectNear(reused.vaporGeneration[roomV], 1e-5 * scale, 1e-18, "room generation is rebuilt");
            if (reused.storage[index.at("store")] == 0.) throw std::runtime_error("stored moisture was omitted");
            // A large storage defect must count only for a solved inventory row.
            const auto store = index.at("store");
            full.updateVertices = {store};
            core::humidity::evaluateMoistureBalanceTerms(graph, full, xN, constants.timestep, expected);
            expectNear(expected.maxAbsResidual, std::abs(reused.storage[store]), 0., "only solved row counts");
            full.boundaryMix[store] = {{roomV, 1.}};
            core::humidity::evaluateMoistureBalanceTerms(graph, full, xN, constants.timestep, expected);
            expectNear(expected.maxAbsResidual, 0., 0., "mixing equation is not a mass residual");
            const auto* evaluatedData = reused.residual.data();
            const auto expectedResidual = reused.residual;
            humidity.commitEvaluatedBalance();
            if (humidity.lastMoistureBalance().residual.data() != evaluatedData ||
                humidity.lastMoistureBalance().residual != expectedResidual)
                throw std::runtime_error("accepted balance was not transferred intact");
            const auto lastResidual = humidity.lastMoistureBalance().residual;
            core::humidity::evaluateMoistureBalanceTerms(graph, terms, xN, 0., reused);
            if (reused.residual != std::vector<double>(nodes.size(), 0.) ||
                humidity.lastMoistureBalance().residual != lastResidual)
                throw std::runtime_error("evaluation workspace leaked into last balance");
        }
    }

    // A same-size rebuild can replace an AC vertex with an ordinary vertex.
    // Reused diagnostic arrays must not retain the previous AC removal.
    {
        Graph graph;
        auto ac = makeNode("ac");
        ac.type = "aircon";
        ac.aircon_moisture_removal_kg_s = .001;
        const Vertex v = graph.addVertex(ac);
        HumidityNetworkTerms terms;
        terms.nodes = {v};
        MoistureBalanceTerms balance;
        core::humidity::evaluateMoistureBalanceTerms(graph, terms, {.005}, 3600., balance);
        expectNear(balance.airconCondensation[v], -.001, 0., "initial AC removal");
        graph = Graph{};
        graph.addVertex(makeNode("room"));
        core::humidity::evaluateMoistureBalanceTerms(graph, terms, {.005}, 3600., balance);
        expectNear(balance.airconCondensation[v], 0., 0., "rebuilt room has no AC removal");
    }

    // ------------------------------------------------------------------
    // 1) humidity: 1-step implicit update (m3/s -> kg/s conversion included)
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto A = makeNode("A");
        auto B = makeNode("B");
        A.calc_x = false;  // 境界（固定値想定）
        B.calc_x = true;   // 更新対象
        A.current_x = 0.010; // kg/kg(DA)
        B.current_x = 0.005;
        B.v = 100.0;

        std::vector<VertexProperties> nodes = {V0, A, B};
        std::vector<EdgeProperties> ventEdges = {
            makeFixedFlowEdge("A->B", "A", "B", 0.1), // 0.1 m3/s
            makeFixedFlowEdge("B->void", "B", "void", 0.1), // mass balance
        };
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);

        // fixed_flow の flow_rate を換気グラフへ反映
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        (void)core::humidity::updateHumidityIfEnabled(constants,
                                                      vent,
                                                      thermal.getGraph(),
                                                      static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                      humidity,
                                                      timings,
                                                      "test");

        // humidity_x keys: calc_x=true の B に加え、v<=0 の void も出力対象になるはず
        const auto& humidityKeys = humidity.getOutputKeys(static_cast<const ThermalNetwork&>(thermal).nodeStateView());
        bool hasVoid = false;
        bool hasB = false;
        for (const auto& k : humidityKeys) {
            if (k == "void") hasVoid = true;
            if (k == "B") hasB = true;
        }
        if (!hasVoid || !hasB) {
            std::ostringstream oss;
            oss << "humidity_x keys missing expected entries. hasVoid=" << (hasVoid ? "true" : "false")
                << " hasB=" << (hasB ? "true" : "false") << " keys={";
            bool firstKey = true;
            for (const auto& k : humidityKeys) {
                if (!firstKey) oss << ",";
                firstKey = false;
                oss << k;
            }
            oss << "}";
            throw std::runtime_error(oss.str());
        }

        // balanced flow (A->B and B->void):
        // dx/dt = (q/V)*(x_src - x), implicit Euler -> x_{n+1} = (x_n + a*x_src)/(1+a)
        const double dt = static_cast<double>(constants.timestep);
        const double q = 0.1;      // m3/s
        const double V = 100.0;    // m3
        const double a = dt * (q / V);
        const double expected = (0.005 + a * 0.010) / (1.0 + a);

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itB = tMap.find("B");
        if (itB == tMap.end()) {
            std::ostringstream oss;
            oss << "missing node B in thermal. keys={";
            bool first = true;
            for (const auto& kv : tMap) {
                if (!first) oss << ",";
                first = false;
                oss << kv.first;
            }
            oss << "}";
            throw std::runtime_error(oss.str());
        }
        const double actual = tG[itB->second].current_x;
        expectNear(actual, expected, 1e-12, "humidity implicit update");
    }

    // ------------------------------------------------------------------
    // 2) concentration: beta decay only (no inflow/outflow/generation)
    //    c(t+dt) = c(t) * exp(-beta*dt)
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto A = makeNode("A");
        auto B = makeNode("B");
        A.calc_c = false;
        B.calc_c = true;
        A.current_c = 0.0;
        B.current_c = 100.0;
        B.v = 100.0;
        B.current_beta = 1e-5; // 1/s

        std::vector<VertexProperties> nodes = {V0, A, B};
        // ノードをネットワークに含めるためのダミー（流量0）
        std::vector<EdgeProperties> ventEdges = {
            makeFixedFlowEdge("B->void", "B", "void", 0.0),
        };
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);

        transport::updateConcentrationIfEnabled(constants,
                                                vent,
                                                thermal.getGraph(),
                                                static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                contaminant,
                                                logs,
                                                timings,
                                                "test");

        const double dt = static_cast<double>(constants.timestep);
        const double expected = 100.0 * std::exp(-1e-5 * dt);
        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itB = tMap.find("B");
        if (itB == tMap.end()) {
            std::ostringstream oss;
            oss << "missing node B in thermal. keys={";
            bool first = true;
            for (const auto& kv : tMap) {
                if (!first) oss << ",";
                first = false;
                oss << kv.first;
            }
            oss << "}";
            throw std::runtime_error(oss.str());
        }
        const double actual = tG[itB->second].current_c;
        expectNear(actual, expected, 1e-10, "concentration beta decay");
    }

    // ------------------------------------------------------------------
    // 3) concentration: generation + beta (dust_generation on void->B)
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto A = makeNode("A");
        auto B = makeNode("B");
        A.calc_c = false;
        B.calc_c = true;
        B.current_c = 100.0;
        B.v = 100.0;
        B.current_beta = 1e-5; // 1/s

        std::vector<VertexProperties> nodes = {V0, A, B};
        EdgeProperties gen = makeFixedFlowEdge("void->B", "void", "B", 0.0);
        gen.current_dust_generation = 10.0; // [count/s]
        gen.dust_generation = {10.0};
        std::vector<EdgeProperties> ventEdges = {gen};
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        transport::updateConcentrationIfEnabled(constants,
                                                vent,
                                                thermal.getGraph(),
                                                static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                contaminant,
                                                logs,
                                                timings,
                                                "test");

        // k1 = m/V, k2 = beta
        const double dt = static_cast<double>(constants.timestep);
        const double m = 10.0;
        const double V = 100.0;
        const double beta = 1e-5;
        const double k1 = m / V;
        const double k2 = beta;
        const double k = k1 / k2;
        const double expected = (100.0 - k) * std::exp(-k2 * dt) + k;

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itB = tMap.find("B");
        if (itB == tMap.end()) {
            std::ostringstream oss;
            oss << "missing node B in thermal. keys={";
            bool first = true;
            for (const auto& kv : tMap) {
                if (!first) oss << ",";
                first = false;
                oss << kv.first;
            }
            oss << "}";
            throw std::runtime_error(oss.str());
        }
        const double actual = tG[itB->second].current_c;
        expectNear(actual, expected, 1e-8, "concentration generation+beta");
    }

    // ------------------------------------------------------------------
    // 4) humidity: duplicate edges on same (src,dst) pair must be SUMMED
    //    (not overwritten). Scenario: 24h-ventilation branch always-on
    //    plus a schedule-based branch both create SRC->ROOM edges.
    //    When schedule=0, the 24h flow must still reach ROOM.
    // ------------------------------------------------------------------
    {
        // Nodes: SRC (x=0.01, boundary), ROOM (calc_x, v=50), EXT (boundary)
        auto SRC  = makeNode("SRC");
        SRC.v = 0.0;
        SRC.calc_x = false;
        SRC.current_x = 0.010;

        auto ROOM = makeNode("ROOM");
        ROOM.calc_x = true;
        ROOM.current_x = 0.0;
        ROOM.v = 50.0;

        auto EXT = makeNode("EXT");
        EXT.v = 0.0;
        EXT.calc_x = false;
        EXT.current_x = 0.001;

        // edge1: SRC->ROOM (24h ventilation, always-on, q=0.05 m3/s)
        // edge2: SRC->ROOM (schedule-based, q=0.0 at this timestep)
        // edge3: ROOM->EXT (always-on exhaust, q=0.05)
        EdgeProperties e1 = makeFixedFlowEdge("24h_SRC->ROOM", "SRC", "ROOM", 0.05);
        EdgeProperties e2 = makeFixedFlowEdge("sch_SRC->ROOM", "SRC", "ROOM", 0.0); // schedule=0
        EdgeProperties e3 = makeFixedFlowEdge("ROOM->EXT",     "ROOM", "EXT",  0.05);

        std::vector<VertexProperties> nodes = {SRC, ROOM, EXT};
        std::vector<EdgeProperties> ventEdges = {e1, e2, e3};
        std::vector<EdgeProperties> thEdges   = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        FlowRateMap flowRates = vent.collectFlowRateMap();

        // SRC->ROOM flow must equal 24h flow (0.05), not be zeroed by schedule edge (0.0)
        const double q_src_room = [&]() -> double {
            auto it = flowRates.find({"SRC", "ROOM"});
            return (it != flowRates.end()) ? it->second : 0.0;
        }();
        if (std::abs(q_src_room - 0.05) > 1e-12) {
            std::ostringstream oss;
            oss << "duplicate edge overwrite bug: SRC->ROOM flow=" << q_src_room
                << " expected=0.05 (24h flow must not be overwritten by schedule=0 edge)";
            throw std::runtime_error(oss.str());
        }

        (void)core::humidity::updateHumidityIfEnabled(constants,
                                                      vent,
                                                      thermal.getGraph(),
                                                      static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                      humidity,
                                                      timings,
                                                      "test");

        // ROOM should approach SRC humidity (0.010), not decay toward 0
        const double dt = static_cast<double>(constants.timestep);
        const double q = 0.05;
        const double V = 50.0;
        const double a = dt * (q / V);
        const double expected = (0.0 + a * 0.010) / (1.0 + a);

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itR = tMap.find("ROOM");
        if (itR == tMap.end()) throw std::runtime_error("missing ROOM");
        const double actual = tG[itR->second].current_x;
        expectNear(actual, expected, 1e-12, "duplicate edge flow must be summed (not overwritten)");
    }

    // ------------------------------------------------------------------
    // 5) humidity network (Phase1): moisture_conductance + moisture_capacity
    //    空気ノードと材料ノードの間で湿気交換する（換気流なし）
    // ------------------------------------------------------------------
    {
        auto ROOM = makeNode("ROOM");
        ROOM.calc_x = true;
        ROOM.current_x = 0.010;
        ROOM.v = 100.0; // 空気側容量は rho*V

        auto MAT = makeNode("MAT");
        MAT.calc_x = true;
        MAT.current_x = 0.002;
        MAT.v = 0.0;
        MAT.moisture_capacity = 50.0; // 材料側容量

        std::vector<VertexProperties> nodes = {ROOM, MAT};
        std::vector<EdgeProperties> ventEdges = {};
        std::vector<EdgeProperties> thEdges = {};
        EdgeProperties m{};
        m.key = "MAT->ROOM";
        m.unique_id = "MAT->ROOM";
        m.type = "conductance";
        m.source = "MAT";
        m.target = "ROOM";
        m.moisture_conductance = 0.002; // [kg/s]
        thEdges.push_back(m);

        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);

        (void)core::humidity::updateHumidityIfEnabled(constants,
                                                      vent,
                                                      thermal.getGraph(),
                                                      static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                      humidity,
                                                      timings,
                                                      "test");

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itRoom = tMap.find("ROOM");
        const auto itMat = tMap.find("MAT");
        if (itRoom == tMap.end() || itMat == tMap.end()) {
            throw std::runtime_error("missing ROOM or MAT");
        }
        const double xRoom1 = tG[itRoom->second].current_x;
        const double xMat1 = tG[itMat->second].current_x;
        // 交換のみなので ROOM は減少、MAT は増加する
        if (!(xRoom1 < ROOM.current_x)) {
            throw std::runtime_error("moisture network: ROOM humidity must decrease");
        }
        if (!(xMat1 > MAT.current_x)) {
            throw std::runtime_error("moisture network: MAT humidity must increase");
        }
        // 質量保存（容量重み平均がほぼ保存）
        const double cRoom = PhysicalConstants::DENSITY_DRY_AIR * ROOM.v;
        const double cMat = MAT.moisture_capacity;
        const double m0 = cRoom * ROOM.current_x + cMat * MAT.current_x;
        const double m1 = cRoom * xRoom1 + cMat * xMat1;
        expectNear(m1, m0, 1e-7, "moisture network mass conservation");

        // 水分収支診断: residual が方程式と一致
        if (!(humidity.lastMoistureBalance().maxAbsResidual < 1e-8)) {
            throw std::runtime_error("moisture balance residual too large after material exchange");
        }
        const auto& bal = humidity.lastMoistureBalance();
        const size_t iRoom = static_cast<size_t>(itRoom->second);
        const size_t iMat = static_cast<size_t>(itMat->second);
        expectNear(bal.ventilationTransport[iRoom], 0.0, 1e-15, "no vent transport in closed RC");
        expectNear(bal.vaporGeneration[iRoom], 0.0, 0.0, "no generation");
        // ROOM(湿)→MAT(乾): 空気から材料へ水蒸気流入（材料側は凝縮相当）
        if (!(bal.materialPhaseChange[iRoom] < 0.0)) {
            throw std::runtime_error("ROOM should lose vapor via material link");
        }
        if (!(bal.materialPhaseChange[iMat] > 0.0)) {
            throw std::runtime_error("MAT should gain vapor via material link");
        }

        // from_phase_change: 材料ノードのみ潜熱（凝縮で発熱）
        std::vector<double> latent(static_cast<size_t>(tG.vertexCount()), 0.0);
        auto& raw = humidity.evaluationWorkspace().latentHeat;
        simulation::detail::evaluatePhaseChangeHeat(tG, bal, raw);
        const auto update = simulation::detail::relaxLatentHeat(raw, 1.0, latent);
        expectNear(update.change, std::abs(raw[iMat]), 0., "raw change at material");
        expectNear(update.defect, 0., 0., "unrelaxed latent defect");
        if (raw != latent) throw std::runtime_error("raw phase-change heat differs");
        expectNear(latent[iRoom], 0.0, 0.0, "air node gets no phase-change latent");
        const double mPhaseMat = -bal.materialPhaseChange[iMat];
        const double qExpected =
            -PhysicalConstants::LATENT_HEAT_VAPORIZATION * mPhaseMat;
        expectNear(latent[iMat], qExpected, 1e-6, "MAT latent Q=-L*m_phase");
        if (!(latent[iMat] > 0.0)) {
            throw std::runtime_error("condensation at MAT must heat (Q>0)");
        }
    }

    // ------------------------------------------------------------------
    // 5b) material evaporation: MAT wetter than ROOM → cooling on MAT
    // ------------------------------------------------------------------
    {
        auto ROOM = makeNode("ROOM");
        ROOM.calc_x = true;
        ROOM.current_x = 0.002;
        ROOM.v = 100.0;
        auto MAT = makeNode("MAT");
        MAT.calc_x = true;
        MAT.current_x = 0.010;
        MAT.v = 0.0;
        MAT.moisture_capacity = 50.0;
        EdgeProperties m{};
        m.key = "MAT->ROOM";
        m.unique_id = "MAT->ROOM";
        m.type = "conductance";
        m.source = "MAT";
        m.target = "ROOM";
        m.moisture_conductance = 0.002;
        std::vector<VertexProperties> nodes = {ROOM, MAT};
        std::vector<EdgeProperties> thEdges = {m};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, {}, constants, logs);
        thermal.buildFromData(nodes, thEdges, {}, constants, logs);
        (void)core::humidity::updateHumidityIfEnabled(
            constants, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            humidity, timings, "mat-evap");

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const size_t iMat = static_cast<size_t>(tMap.at("MAT"));
        const size_t iRoom = static_cast<size_t>(tMap.at("ROOM"));
        const auto& bal = humidity.lastMoistureBalance();
        if (!(tG[tMap.at("ROOM")].current_x > ROOM.current_x)) {
            throw std::runtime_error("ROOM humidity should rise from MAT evaporation");
        }
        if (!(bal.materialPhaseChange[iMat] < 0.0)) {
            throw std::runtime_error("MAT should lose vapor (evaporation)");
        }
        std::vector<double> latent(static_cast<size_t>(tG.vertexCount()), 0.0);
        auto& raw = humidity.evaluationWorkspace().latentHeat;
        simulation::detail::evaluatePhaseChangeHeat(tG, bal, raw);
        simulation::detail::relaxLatentHeat(raw, 1.0, latent);
        expectNear(latent[iRoom], 0.0, 0.0, "air node no phase latent");
        const double mPhaseMat = -bal.materialPhaseChange[iMat];
        expectNear(latent[iMat],
                   -PhysicalConstants::LATENT_HEAT_VAPORIZATION * mPhaseMat,
                   1e-6,
                   "MAT evaporative cooling");
        if (!(latent[iMat] < 0.0)) {
            throw std::runtime_error("evaporation at MAT must cool (Q<0)");
        }
    }

    // ------------------------------------------------------------------
    // 5b) wet outdoor inflow: humidity rises, material phase change ~ 0
    // ------------------------------------------------------------------
    {
        auto OUT = makeNode("OUT");
        OUT.calc_x = false;
        OUT.current_x = 0.015;
        OUT.v = 0.0;
        auto ROOM = makeNode("ROOM");
        ROOM.calc_x = true;
        ROOM.current_x = 0.005;
        ROOM.v = 50.0;
        auto VOID = makeNode("void");
        VOID.v = 0.0;

        std::vector<VertexProperties> nodes = {OUT, ROOM, VOID};
        std::vector<EdgeProperties> ventEdges = {
            makeFixedFlowEdge("OUT->ROOM", "OUT", "ROOM", 0.05),
            makeFixedFlowEdge("ROOM->void", "ROOM", "void", 0.05),
        };
        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, {}, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        (void)core::humidity::updateHumidityIfEnabled(
            constants, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            humidity, timings, "wet-inflow");

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const double xRoom = tG[tMap.at("ROOM")].current_x;
        if (!(xRoom > 0.005)) {
            throw std::runtime_error("wet inflow should raise ROOM humidity");
        }
        const auto& bal = humidity.lastMoistureBalance();
        const size_t iRoom = static_cast<size_t>(tMap.at("ROOM"));
        expectNear(bal.materialPhaseChange[iRoom], 0.0, 1e-15, "no material phase change");
        if (!(std::abs(bal.ventilationTransport[iRoom]) > 0.0)) {
            throw std::runtime_error("ventilation transport should explain humidity change");
        }
        if (!(bal.maxAbsResidual < 1e-8)) {
            throw std::runtime_error("wet inflow moisture residual too large");
        }

        std::vector<double> latent(static_cast<size_t>(tG.vertexCount()), 123.0);
        auto& raw = humidity.evaluationWorkspace().latentHeat;
        simulation::detail::evaluatePhaseChangeHeat(tG, bal, raw);
        simulation::detail::relaxLatentHeat(raw, 1.0, latent);
        for (double q : latent) {
            expectNear(q, 0.0, 0.0, "phase-change latent must be zero without materials");
        }
    }

    // ------------------------------------------------------------------
    // A late sign reversal also limits the earlier endpoint.
    {
        std::vector<double> applied{4., -6.};
        const std::vector<double> raw{8., 2.};
        const auto u = simulation::detail::relaxLatentHeat(raw, 1., applied);
        expectNear(applied[0], 6., 0., "network-wide damping");
        expectNear(applied[1], -2., 0., "damped reversal");
        expectNear(u.change, 8., 0., "raw delta retained");
        expectNear(u.scale, 8., 0., "latent tolerance scale");
        expectNear(u.defect, 4., 0., "first-pass defect");
        expectNear(u.appliedAbsW, 8., 0., "sum of absolute applied heat");
        if (u.unchanged) throw std::runtime_error("changed heat forbids reuse");
        const auto held = simulation::detail::relaxLatentHeat(raw, 0., applied);
        if (!held.unchanged || held.change != 4. || held.defect != 4.)
            throw std::runtime_error("held heat still requires raw convergence");
    }

    // 6) concentration: deposition OFF (beta=0) + generation only
    //    k2==0 分岐: c(t+dt) = c(t) + (m/V) * dt
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto B = makeNode("B");
        B.calc_c = true;
        B.current_c = 100.0;
        B.v = 100.0;
        B.current_beta = 0.0; // deposition OFF

        std::vector<VertexProperties> nodes = {V0, B};
        EdgeProperties gen = makeFixedFlowEdge("void->B", "void", "B", 0.0);
        gen.current_dust_generation = 10.0; // [count/s]
        gen.dust_generation = {10.0};
        std::vector<EdgeProperties> ventEdges = {gen};
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        transport::updateConcentrationIfEnabled(constants,
                                                vent,
                                                thermal.getGraph(),
                                                static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                contaminant,
                                                logs,
                                                timings,
                                                "test");

        const double dt = static_cast<double>(constants.timestep);
        const double expected = 100.0 + (10.0 / 100.0) * dt;
        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itB = tMap.find("B");
        if (itB == tMap.end()) throw std::runtime_error("missing node B");
        const double actual = tG[itB->second].current_c;
        expectNear(actual, expected, 1e-10, "concentration deposition OFF (beta=0)");
    }

    // ------------------------------------------------------------------
    // 7) concentration: deposition ON (beta>0) + generation only
    //    c(t+dt) = (c0-k)exp(-beta*dt)+k, k=(m/V)/beta
    //    deposition OFF ケースより最終濃度が低くなることも確認
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto B = makeNode("B");
        B.calc_c = true;
        B.current_c = 100.0;
        B.v = 100.0;
        B.current_beta = 1e-5; // deposition ON

        std::vector<VertexProperties> nodes = {V0, B};
        EdgeProperties gen = makeFixedFlowEdge("void->B", "void", "B", 0.0);
        gen.current_dust_generation = 10.0; // [count/s]
        gen.dust_generation = {10.0};
        std::vector<EdgeProperties> ventEdges = {gen};
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        transport::updateConcentrationIfEnabled(constants,
                                                vent,
                                                thermal.getGraph(),
                                                static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                contaminant,
                                                logs,
                                                timings,
                                                "test");

        const double dt = static_cast<double>(constants.timestep);
        const double k1 = 10.0 / 100.0;
        const double beta = 1e-5;
        const double k = k1 / beta;
        const double expected = (100.0 - k) * std::exp(-beta * dt) + k;
        const double expectedNoDeposition = 100.0 + k1 * dt;
        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itB = tMap.find("B");
        if (itB == tMap.end()) throw std::runtime_error("missing node B");
        const double actual = tG[itB->second].current_c;
        expectNear(actual, expected, 1e-8, "concentration deposition ON (beta>0)");
        if (!(actual < expectedNoDeposition)) {
            throw std::runtime_error("concentration deposition ON must reduce concentration vs beta=0 case");
        }
    }

    // ------------------------------------------------------------------
    // 8) concentration: advection + eta (removal efficiency)
    //    k1 = (q*(1-eta)/V) * c_src, k2 = q_out/V
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto SRC = makeNode("SRC");
        SRC.v = 0.0;
        SRC.calc_c = false;
        SRC.current_c = 200.0;
        auto ROOM = makeNode("ROOM");
        ROOM.calc_c = true;
        ROOM.current_c = 50.0;
        ROOM.current_beta = 0.0;
        ROOM.v = 100.0;

        EdgeProperties in = makeFixedFlowEdge("SRC->ROOM", "SRC", "ROOM", 0.1);
        in.eta = 0.25; // 25% 除去
        EdgeProperties out = makeFixedFlowEdge("ROOM->void", "ROOM", "void", 0.1);
        std::vector<VertexProperties> nodes = {V0, SRC, ROOM};
        std::vector<EdgeProperties> ventEdges = {in, out};
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        transport::updateConcentrationIfEnabled(constants,
                                                vent,
                                                thermal.getGraph(),
                                                static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                contaminant,
                                                logs,
                                                timings,
                                                "test");

        const double dt = static_cast<double>(constants.timestep);
        const double V = 100.0;
        const double q = 0.1;
        const double eta = 0.25;
        const double cSrc = 200.0;
        const double c0 = 50.0;
        const double k1 = (q * (1.0 - eta) / V) * cSrc;
        const double k2 = q / V;
        const double k = k1 / k2;
        const double expected = (c0 - k) * std::exp(-k2 * dt) + k;

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itR = tMap.find("ROOM");
        if (itR == tMap.end()) throw std::runtime_error("missing ROOM");
        const double actual = tG[itR->second].current_c;
        expectNear(actual, expected, 1e-10, "concentration advection with eta");
    }

    // ------------------------------------------------------------------
    // 9) concentration: reverse flow (q<0) should swap src/dst internally
    //    ROOM->SRC with q=-0.1 is equivalent to SRC->ROOM with q=+0.1
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto SRC = makeNode("SRC");
        SRC.v = 0.0;
        SRC.calc_c = false;
        SRC.current_c = 200.0;
        auto ROOM = makeNode("ROOM");
        ROOM.calc_c = true;
        ROOM.current_c = 50.0;
        ROOM.current_beta = 0.0;
        ROOM.v = 100.0;

        EdgeProperties rev = makeFixedFlowEdge("ROOM->SRC(-)", "ROOM", "SRC", -0.1);
        EdgeProperties out = makeFixedFlowEdge("ROOM->void", "ROOM", "void", 0.1);
        std::vector<VertexProperties> nodes = {V0, SRC, ROOM};
        std::vector<EdgeProperties> ventEdges = {rev, out};
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        transport::updateConcentrationIfEnabled(constants,
                                                vent,
                                                thermal.getGraph(),
                                                static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
                                                contaminant,
                                                logs,
                                                timings,
                                                "test");

        const double dt = static_cast<double>(constants.timestep);
        const double V = 100.0;
        const double q = 0.1;
        const double cSrc = 200.0;
        const double c0 = 50.0;
        const double k1 = (q / V) * cSrc;
        const double k2 = q / V;
        const double k = k1 / k2;
        const double expected = (c0 - k) * std::exp(-k2 * dt) + k;

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const auto itR = tMap.find("ROOM");
        if (itR == tMap.end()) throw std::runtime_error("missing ROOM");
        const double actual = tG[itR->second].current_c;
        expectNear(actual, expected, 1e-10, "concentration reverse signed flow");
    }

    // ------------------------------------------------------------------
    // 10) concentration: disabled dust_generation edge must not emit
    // ------------------------------------------------------------------
    {
        auto VOID = makeNode("void");
        VOID.v = 0.0;
        auto ROOM = makeNode("ROOM");
        ROOM.calc_c = true;
        ROOM.current_c = 10.0;
        ROOM.current_beta = 0.0;
        ROOM.v = 100.0;

        EdgeProperties gen = makeFixedFlowEdge("GEN", "void", "ROOM", 0.0);
        gen.current_dust_generation = 1000.0; // 個/s
        gen.current_enabled = false;

        std::vector<VertexProperties> nodes = {VOID, ROOM};
        std::vector<EdgeProperties> ventEdges = {gen};
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        // 無効化後も flow_rate / dust が残っていても加算されないこと
        for (auto e : vent.getGraph().edges()) {
            vent.getGraph()[e].current_enabled = false;
            vent.getGraph()[e].current_dust_generation = 1000.0;
            vent.getGraph()[e].flow_rate = 0.5;
        }

        const auto stats = transport::updateConcentrationIfEnabled(
            constants,
            vent,
            thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            contaminant,
            logs,
            timings,
            "test");
        if (!stats.converged) {
            throw std::runtime_error("disabled dust: expected converged");
        }

        const auto& tG = thermal.getGraph();
        const auto& tMap = thermal.getKeyToVertex();
        const double actual = tG[tMap.at("ROOM")].current_c;
        expectNear(actual, 10.0, 1e-12, "disabled dust_generation must not change concentration");
    }

    // ------------------------------------------------------------------
    // 11) humidity: second solve with same topology should reuse LU (rhs-only)
    // ------------------------------------------------------------------
    {
        auto V0 = makeNode("void");
        V0.v = 0.0;
        auto A = makeNode("A");
        auto B = makeNode("B");
        A.calc_x = false;
        B.calc_x = true;
        A.current_x = 0.010;
        B.current_x = 0.005;
        B.v = 100.0;

        std::vector<VertexProperties> nodes = {V0, A, B};
        std::vector<EdgeProperties> ventEdges = {
            makeFixedFlowEdge("A->B", "A", "B", 0.1),
            makeFixedFlowEdge("B->void", "B", "void", 0.1),
        };
        std::vector<EdgeProperties> thEdges = {};

        VentilationNetwork vent;
        ThermalNetwork thermal;
        HumidityNetwork humidity;
        vent.buildFromData(nodes, ventEdges, constants, logs);
        thermal.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);

        const auto s1 = core::humidity::updateHumidityIfEnabled(
            constants, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            humidity, timings, "hum-cache-1");
        const auto analyzes1 = humidity.humiditySolverContext().patternAnalyzes;
        const auto factors1 = humidity.humiditySolverContext().factorizes;
        const auto rhs1 = humidity.humiditySolverContext().rhsOnlySolves;

        // 同条件で再実行（xN=グラフ = 直前解）→ 係数同一なら rhs-only が増える
        const auto s2 = core::humidity::updateHumidityIfEnabled(
            constants, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            humidity, timings, "hum-cache-2");
        if (!(s1.converged && s2.converged)) {
            throw std::runtime_error("humidity cache: both solves converge");
        }
        if (!(humidity.humiditySolverContext().rhsOnlySolves > rhs1 ||
              humidity.humiditySolverContext().solutionReuse > 0 ||
              humidity.humiditySolverContext().factorizes >= factors1)) {
            throw std::runtime_error("humidity cache: expected reuse or factorize progress");
        }
        (void)analyzes1;

        // 流量だけ変えても固定上位パターンなら analyze せず factorize のみ
        ventEdges[0].current_vol = 0.2;
        ventEdges[0].vol = {0.2};
        vent.updatePropertiesForTimestep(nodes, ventEdges, 0);
        // fixed_flow の flow_rate を明示更新
        for (auto e : vent.getGraph().edges()) {
            auto& ep = vent.getGraph()[e];
            if (ep.key == "A->B") ep.flow_rate = 0.2;
        }
        const auto analyzesBeforeFlow = humidity.humiditySolverContext().patternAnalyzes;
        const auto factorsBeforeFlow = humidity.humiditySolverContext().factorizes;
        const auto s3 = core::humidity::updateHumidityIfEnabled(
            constants, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            humidity, timings, "hum-cache-3");
        if (!s3.converged) {
            throw std::runtime_error("humidity cache: flow-change solve should converge");
        }
        if (humidity.humiditySolverContext().patternAnalyzes != analyzesBeforeFlow) {
            throw std::runtime_error(
                "humidity cache: flow magnitude change must not re-analyze pattern");
        }
        if (!(humidity.humiditySolverContext().factorizes > factorsBeforeFlow ||
              humidity.humiditySolverContext().rhsOnlySolves > rhs1)) {
            throw std::runtime_error(
                "humidity cache: flow change should factorize or rhs-solve");
        }
    }

    // A rejected concentration candidate must leave ALL nodes unchanged.
    {
        auto A = makeNode("A");
        auto B = makeNode("B");
        A.calc_c = B.calc_c = true;
        A.current_c = B.current_c = 10.0;
        auto genA = makeFixedFlowEdge("void->A", "void", "A", 0.0);
        auto genB = makeFixedFlowEdge("void->B", "void", "B", 0.0);
        genA.current_dust_generation = 1.0;
        genB.current_dust_generation = -100.0;
        genA.dust_generation = {1.0};
        genB.dust_generation = {-100.0};
        auto V0 = makeNode("void");
        V0.v = 0.0;
        std::vector<VertexProperties> nodes{V0, A, B};
        std::vector<EdgeProperties> vents{genA, genB};
        VentilationNetwork vent;
        ThermalNetwork thermal;
        ContaminantNetwork contaminant;
        vent.buildFromData(nodes, vents, constants, logs);
        thermal.buildFromData(nodes, {}, vents, constants, logs);
        vent.updatePropertiesForTimestep(nodes, vents, 0);
        auto stats = transport::updateConcentrationIfEnabled(
            constants, vent, thermal.getGraph(),
            static_cast<const ThermalNetwork&>(thermal).nodeStateView(),
            contaminant, logs, timings, "reject-atomic");
        if (stats.converged || stats.updated) throw std::runtime_error("negative solution must be rejected");
        expectNear(thermal.getNode("A").current_c, 10.0, 0.0, "no partial update A");
        expectNear(thermal.getNode("B").current_c, 10.0, 0.0, "no partial update B");
    }

    std::cout << "[OK] all tests passed\n";
    return 0;
}
