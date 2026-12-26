#include <cmath>
#include <limits>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>

#include "simulation_runner_helpers.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"

namespace {

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

VertexProperties makeNode(const std::string& key) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_p = true;
    v.calc_t = true;
    v.current_p = 0.0;
    v.current_t = 20.0;
    return v;
}

EdgeProperties makeVentEdge(const std::string& key, const std::string& s, const std::string& t) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "fixed_flow";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.current_vol = 1.0;
    e.vol = {1.0};
    return e;
}

EdgeProperties makeVentEdgeWithVol(const std::string& key,
                                   const std::string& uniqueId,
                                   const std::string& s,
                                   const std::string& t,
                                   double vol) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = uniqueId;
    e.type = "fixed_flow";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.current_vol = vol;
    e.vol = {vol};
    return e;
}

EdgeProperties makeThermalEdge(const std::string& key, const std::string& s, const std::string& t) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "conductance";
    e.subtype = "conduction";
    e.source = s;
    e.target = t;
    e.conductance = 1.0;
    e.area = 1.0;
    e.current_enabled = true;
    return e;
}

SimulationConstants makeConstants() {
    SimulationConstants c{};
    c.logVerbosity = 0;
    c.pressureCalc = false;     // ここでは network 構築の安定性だけを見る
    c.temperatureCalc = true;   // ThermalNetwork を作るため
    return c;
}

} // namespace

int main() {
    const auto constants = makeConstants();
    std::ostringstream logs;

    const std::vector<VertexProperties> nodes = {makeNode("A"), makeNode("B")};
    const std::vector<EdgeProperties> ventEdges = {makeVentEdge("A->B", "A", "B")};
    const std::vector<EdgeProperties> thEdges = {makeThermalEdge("T_A->B", "A", "B")};

    {
        // The thermal graph includes a wall and has a different vertex order.
        ThermalNetwork thermal;
        VentilationNetwork vent;
        auto boundary = makeNode("B");
        boundary.calc_t = false;
        thermal.buildFromData({boundary, makeNode("wall"), makeNode("A")},
                              {thEdges.front(), makeThermalEdge("A->wall", "A", "wall")},
                              ventEdges, constants, logs);
        vent.buildFromData(nodes, ventEdges, constants, logs);
        auto& graph = thermal.getGraph();
        std::vector<double> before;
        simulation::detail::capturePrevTempsByVertex(graph, before);
        thermal.getNode("A").current_t = 28.;
        thermal.getNode("B").current_t = 11.;
        thermal.getNode("wall").current_t = 24.;
        auto change = simulation::detail::calculateTemperatureChangeByVertex(graph, before);
        simulation::detail::relaxTemperatureByVertex(graph, before, .5, change);
        expectTrue(change.maxChange == 9. && change.signedChange == -9. &&
                   graph[change.dominant].key == "B", "prescribed boundary remains in convergence");
        expectTrue(!change.unphysicalTemperature, "valid mixed trial");
        vent.syncTemperaturesFromThermalNetwork(thermal, true);
        expectTrue(vent.getNode("A").current_t == 24. && vent.getNode("B").current_t == 20. &&
                   thermal.getNode("wall").current_t == 22., "only calculated temperatures mixed");
        thermal.getNode("A").current_t = std::numeric_limits<double>::quiet_NaN();
        expectTrue(simulation::detail::calculateTemperatureChangeByVertex(graph, before).unphysicalTemperature,
                   "nonfinite solved temperature rejected");
        simulation::detail::restoreTemperaturesByVertex(graph, before);
        vent.syncTemperaturesFromThermalNetwork(thermal, true);
        expectTrue(vent.getNode("A").current_t == 20. && thermal.getNode("wall").current_t == 20. &&
                   thermal.getNode("B").current_t == 11., "rollback preserves boundary");
        vent.syncTemperaturesFromThermalNetwork(thermal);
        expectTrue(vent.getNode("B").current_t == 11., "full synchronization includes boundary");
    }

    {
        ThermalNetwork thermal;
        VentilationNetwork vent;
        auto reversedNodes = nodes;
        std::reverse(reversedNodes.begin(), reversedNodes.end());
        thermal.buildFromData(reversedNodes, thEdges, ventEdges, constants, logs);
        vent.buildFromData(reversedNodes, ventEdges, constants, logs);
        auto& tg = thermal.getGraph();
        auto& vg = vent.getGraph();
        tg[0].current_t = 23.123456789;
        vg[0].current_p = -0.123456789;
        vg[*vg.edges().begin()].flow_rate = -0.123456789;
        TimestepResult out;
        thermal.collectThermalSeries(out);
        vent.collectVentilationSeries(out, true, true);
        auto check = [](const std::vector<float>& actual, const std::vector<double>& old) {
            expectTrue(actual == std::vector<float>(old.begin(), old.end()), "direct float series mismatch");
        };
        check(out.temperature, thermal.collectTemperatureValues());
        check(out.temperatureCapacity, thermal.collectTemperatureValuesCapacity());
        check(out.temperatureLayer, thermal.collectTemperatureValuesLayer());
        check(out.heatRateAdvection, thermal.collectHeatRateValuesAdvection());
        check(out.heatRateHeatGeneration, thermal.collectHeatRateValuesHeatGeneration());
        check(out.heatRateSolarGain, thermal.collectHeatRateValuesSolarGain());
        check(out.heatRateNocturnalLoss, thermal.collectHeatRateValuesNocturnalLoss());
        check(out.heatRateConvection, thermal.collectHeatRateValuesConvection());
        check(out.heatRateConduction, thermal.collectHeatRateValuesConduction());
        check(out.heatRateRadiation, thermal.collectHeatRateValuesRadiation());
        check(out.heatRateCapacity, thermal.collectHeatRateValuesCapacity());
        check(out.pressure, vent.collectPressureValues());
        std::vector<double> snapshot;
        vent.capturePressureValues(snapshot);
        expectTrue(snapshot == vent.collectPressureValues(), "pressure snapshot order");
        vg[0].current_p = 2.;
        expectTrue(simulation::detail::calculatePressureChange(vent, snapshot) == 2. + 0.123456789,
                   "ordered pressure change");
        snapshot.clear();
        expectTrue(std::isinf(simulation::detail::calculatePressureChange(vent, snapshot)),
                   "incomplete snapshot cannot converge");
        check(out.flowRate, vent.collectFlowRateValues());
        check(out.massFlowRate, vent.collectMassFlowRateValues());
        vent.collectVentilationSeries(out, false, false);
        expectTrue(out.pressure.empty() && out.massFlowRate.empty(), "disabled series");
        check(out.flowRate, vent.collectFlowRateValues());
        tg[0].current_t = std::numeric_limits<double>::quiet_NaN();
        bool rejected = false;
        try { thermal.collectThermalSeries(out); }
        catch (const std::runtime_error& e) {
            rejected = std::string(e.what()).find("non-finite value in timestep result") == 0;
        }
        expectTrue(rejected, "finite check on direct output");
    }

    // VentilationNetwork: build twice should not accumulate vertices/edges
    {
        VentilationNetwork net;
        net.buildFromData(nodes, ventEdges, constants, logs);
        const int n1 = net.getNodeCount();
        const int e1 = net.getEdgeCount();
        net.buildFromData(nodes, ventEdges, constants, logs);
        const int n2 = net.getNodeCount();
        const int e2 = net.getEdgeCount();
        expectTrue(n1 == 2 && e1 == 1, "vent: first build expected 2 nodes, 1 edge");
        expectTrue(n2 == 2 && e2 == 1, "vent: rebuild should not accumulate");
    }

    // ThermalNetwork: build twice should not accumulate vertices/edges (includes advection edges from ventEdges)
    {
        ThermalNetwork net;
        net.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        const int n1 = net.getNodeCount();
        const int e1 = net.getEdgeCount();
        net.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        const int n2 = net.getNodeCount();
        const int e2 = net.getEdgeCount();
        expectTrue(n1 == 2, "thermal: first build expected 2 nodes");
        expectTrue(e1 == 2, "thermal: first build expected 2 edges (conduction + advection)");
        expectTrue(n2 == 2 && e2 == 2, "thermal: rebuild should not accumulate");
    }

    // ThermalNetwork: duplicate source/target advection edges should each receive flow_rate
    {
        const std::vector<EdgeProperties> ventEdgesDup = {
            makeVentEdgeWithVol("A->B(1)", "A->B(1)", "A", "B", 1.0),
            makeVentEdgeWithVol("A->B(2)", "A->B(2)", "A", "B", 2.0),
        };
        const std::vector<EdgeProperties> thEdgesEmpty = {};

        VentilationNetwork ventNet;
        ThermalNetwork thermalNet;
        ventNet.buildFromData(nodes, ventEdgesDup, constants, logs);
        thermalNet.buildFromData(nodes, thEdgesEmpty, ventEdgesDup, constants, logs);
        thermalNet.syncFlowRatesFromVentilationNetwork(ventNet);

        std::vector<double> duplicatedPairFlows;
        for (auto e : thermalNet.getGraph().edges()) {
            const auto& ep = thermalNet.getGraph()[e];
            if (ep.getTypeCode() != EdgeProperties::TypeCode::Advection) continue;
            if (ep.source == "A" && ep.target == "B") {
                duplicatedPairFlows.push_back(ep.flow_rate);
            }
        }

        expectTrue(duplicatedPairFlows.size() == 2, "thermal: duplicate A->B advection edges should exist");
        std::sort(duplicatedPairFlows.begin(), duplicatedPairFlows.end());
        expectTrue(std::abs(duplicatedPairFlows[0] - 1.0) < 1e-12,
                   "thermal: first duplicate A->B advection edge should keep its own flow_rate");
        expectTrue(std::abs(duplicatedPairFlows[1] - 2.0) < 1e-12,
                   "thermal: second duplicate A->B advection edge should keep its own flow_rate");

        const auto checkTransfer = [&](double scale) {
            for (auto e : ventNet.getGraph().edges()) {
                auto& ep = ventNet.getGraph()[e];
                const bool first = ep.unique_id == ventEdgesDup[0].unique_id;
                ep.flow_rate = first ? -scale : scale;
                ep.advection_density_ratio = first ? 0.9 : 1.1;
                ep.current_enabled = !first;
                ep.current_humidity_generation = first ? 0.001 : 0.002;
            }
            thermalNet.syncFlowRatesFromVentilationNetwork(ventNet);
            int checked = 0;
            for (auto e : thermalNet.getGraph().edges()) {
                const auto& ep = thermalNet.getGraph()[e];
                if (ep.getTypeCode() != EdgeProperties::TypeCode::Advection) continue;
                const bool first = ep.unique_id == "advection_" + ventEdgesDup[0].unique_id;
                expectTrue(ep.flow_rate == (first ? -scale : scale) &&
                           ep.advection_density_ratio == (first ? 0.9 : 1.1) &&
                           ep.current_enabled == !first &&
                           ep.current_humidity_generation == (first ? 0.001 : 0.002),
                           "each parallel branch must receive its current values");
                ++checked;
            }
            expectTrue(checked == 2, "missing advection edges");
        };
        checkTransfer(3.0);
        auto reversed = ventEdgesDup;
        std::reverse(reversed.begin(), reversed.end());
        ventNet.buildFromData(nodes, reversed, constants, logs);
        checkTransfer(4.0);
        thermalNet.buildFromData(nodes, thEdgesEmpty, reversed, constants, logs);
        checkTransfer(5.0);
    }

    // 潜熱持ち越しは ThermalNetwork 所有: 別インスタンスへ混入しない / buildFromData でクリア
    {
        ThermalNetwork a;
        ThermalNetwork b;
        a.setCarriedHumidityLatent({100.0, 200.0});
        expectTrue(a.carriedHumidityLatent().size() == 2, "latent: A has carried values");
        expectTrue(b.carriedHumidityLatent().empty(), "latent: B starts empty (no cross-sim leak)");

        a.buildFromData(nodes, thEdges, ventEdges, constants, logs);
        expectTrue(a.carriedHumidityLatent().empty(), "latent: buildFromData clears carried latent");
    }

    std::cout << "[OK] all tests passed\n";
    return 0;
}


