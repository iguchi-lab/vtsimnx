#include "network/output_order.h"
#include "output_series.h"
#include "network/thermal_network.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

const std::vector<std::string>& ThermalNetwork::getOutputKeys() const {
    return getTemperatureKeys();
}

std::vector<double> ThermalNetwork::collectOutputValues() const {
    return collectTemperatureValues();
}

const std::vector<std::string>& ThermalNetwork::getTemperatureKeys() const {
    if (!temperatureCacheInitialized) {
        const auto connected = output_order::connectedVertices(graph);

        // TemperatureMap は std::map でキーが昇順になるため、同じ順序（key昇順）で固定する
        std::vector<std::pair<std::string, Vertex>> itemsMain;
        std::vector<std::pair<std::string, Vertex>> itemsCap;
        std::vector<std::pair<std::string, Vertex>> itemsLayer;
        itemsMain.reserve(graph.vertexCount());
        itemsCap.reserve(graph.vertexCount() / 8 + 1);
        itemsLayer.reserve(graph.vertexCount() / 2 + 1);

        for (auto v : graph.vertices()) {
            const auto& nd = graph[v];
            if (static_cast<size_t>(v) >= connected.size() || connected[static_cast<size_t>(v)] == 0) continue;

            const auto tc = nd.getTypeCode();
            if (tc == VertexProperties::TypeCode::Capacity) {
                itemsCap.emplace_back(nd.key, v);
            } else if (tc == VertexProperties::TypeCode::Layer) {
                itemsLayer.emplace_back(nd.key, v);
            } else {
                // main: normal + aircon + unknown
                itemsMain.emplace_back(nd.key, v);
            }
        }
        output_order::orderColumns(itemsMain, temperatureVerticesOrdered, temperatureKeysOrdered);
        output_order::orderColumns(itemsCap, temperatureVerticesOrderedCapacity, temperatureKeysOrderedCapacity);
        output_order::orderColumns(itemsLayer, temperatureVerticesOrderedLayer, temperatureKeysOrderedLayer);
        temperatureCacheInitialized = true;
    }
    return temperatureKeysOrdered;
}

std::vector<double> ThermalNetwork::collectTemperatureValues() const {
    (void)getTemperatureKeys();
    return output_order::values(graph, temperatureVerticesOrdered, &VertexProperties::current_t);
}

const std::vector<std::string>& ThermalNetwork::getTemperatureKeysCapacity() const {
    // main を呼べばキャッシュが構築される
    (void)getTemperatureKeys();
    return temperatureKeysOrderedCapacity;
}

std::vector<double> ThermalNetwork::collectTemperatureValuesCapacity() const {
    (void)getTemperatureKeysCapacity();
    return output_order::values(graph, temperatureVerticesOrderedCapacity, &VertexProperties::current_t);
}

const std::vector<std::string>& ThermalNetwork::getTemperatureKeysLayer() const {
    // main を呼べばキャッシュが構築される
    (void)getTemperatureKeys();
    return temperatureKeysOrderedLayer;
}

std::vector<double> ThermalNetwork::collectTemperatureValuesLayer() const {
    (void)getTemperatureKeysLayer();
    return output_order::values(graph, temperatureVerticesOrderedLayer, &VertexProperties::current_t);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysAdvection() const {
    if (heatRateCacheInitialized) return heatRateKeysOrderedAdvection;

    std::vector<std::pair<std::string, Edge>> itemsAdvection;
    std::vector<std::pair<std::string, Edge>> itemsHeatGen;
    std::vector<std::pair<std::string, Edge>> itemsSolar;
    std::vector<std::pair<std::string, Edge>> itemsNoct;
    std::vector<std::pair<std::string, Edge>> itemsConv;
    std::vector<std::pair<std::string, Edge>> itemsCond;
    std::vector<std::pair<std::string, Edge>> itemsRad;
    std::vector<std::pair<std::string, Edge>> itemsCap;

    const size_t eCount = static_cast<size_t>(graph.edgeCount());
    itemsAdvection.reserve(eCount / 4 + 1);
    itemsHeatGen.reserve(eCount / 16 + 1);
    itemsSolar.reserve(eCount / 16 + 1);
    itemsNoct.reserve(eCount / 16 + 1);
    itemsConv.reserve(eCount / 8 + 1);
    itemsCond.reserve(eCount / 2 + 1);
    itemsRad.reserve(eCount / 8 + 1);
    itemsCap.reserve(eCount / 16 + 1);

    for (auto edge : graph.edges()) {
        const auto& ep = graph[edge];
        const auto typeCode = ep.getTypeCode();
        const std::string key = output_order::branchKey(ep.unique_id);

        if (typeCode == EdgeProperties::TypeCode::Advection) {
            itemsAdvection.emplace_back(key, edge);
            continue;
        }

        if (typeCode == EdgeProperties::TypeCode::HeatGeneration) {
            if (ep.subtype == "solar_gain") {
                itemsSolar.emplace_back(key, edge);
            } else if (ep.subtype == "nocturnal_loss") {
                itemsNoct.emplace_back(key, edge);
            } else {
                itemsHeatGen.emplace_back(key, edge);
            }
            continue;
        }

        if (ep.subtype == "convection") {
            itemsConv.emplace_back(key, edge);
        } else if (ep.subtype == "radiation") {
            itemsRad.emplace_back(key, edge);
        } else if (ep.subtype == "capacity") {
            itemsCap.emplace_back(key, edge);
        } else {
            itemsCond.emplace_back(key, edge);
        }
    }

    const auto store = [](auto& items, auto& edges, auto& keys, const char* series) {
        output_order::orderColumns(items, edges, keys,
            std::string("heat_rate output key collision after normalization in ") + series);
    };
    store(itemsAdvection, heatRateEdgesOrderedAdvection, heatRateKeysOrderedAdvection, "advection");
    store(itemsHeatGen, heatRateEdgesOrderedHeatGeneration, heatRateKeysOrderedHeatGeneration, "heat_generation");
    store(itemsSolar, heatRateEdgesOrderedSolarGain, heatRateKeysOrderedSolarGain, "solar_gain");
    store(itemsNoct, heatRateEdgesOrderedNocturnalLoss, heatRateKeysOrderedNocturnalLoss, "nocturnal_loss");
    store(itemsConv, heatRateEdgesOrderedConvection, heatRateKeysOrderedConvection, "convection");
    store(itemsCond, heatRateEdgesOrderedConduction, heatRateKeysOrderedConduction, "conduction");
    store(itemsRad, heatRateEdgesOrderedRadiation, heatRateKeysOrderedRadiation, "radiation");
    store(itemsCap, heatRateEdgesOrderedCapacity, heatRateKeysOrderedCapacity, "capacity");
    heatRateCacheInitialized = true;
    return heatRateKeysOrderedAdvection;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesAdvection() const {
    (void)getHeatRateKeysAdvection();
    return output_order::values(graph, heatRateEdgesOrderedAdvection, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysHeatGeneration() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedHeatGeneration;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesHeatGeneration() const {
    (void)getHeatRateKeysHeatGeneration();
    return output_order::values(graph, heatRateEdgesOrderedHeatGeneration, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysSolarGain() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedSolarGain;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesSolarGain() const {
    (void)getHeatRateKeysSolarGain();
    return output_order::values(graph, heatRateEdgesOrderedSolarGain, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysNocturnalLoss() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedNocturnalLoss;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesNocturnalLoss() const {
    (void)getHeatRateKeysNocturnalLoss();
    return output_order::values(graph, heatRateEdgesOrderedNocturnalLoss, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysConvection() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedConvection;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesConvection() const {
    (void)getHeatRateKeysConvection();
    return output_order::values(graph, heatRateEdgesOrderedConvection, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysConduction() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedConduction;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesConduction() const {
    (void)getHeatRateKeysConduction();
    return output_order::values(graph, heatRateEdgesOrderedConduction, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysRadiation() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedRadiation;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesRadiation() const {
    (void)getHeatRateKeysRadiation();
    return output_order::values(graph, heatRateEdgesOrderedRadiation, &EdgeProperties::heat_rate);
}

const std::vector<std::string>& ThermalNetwork::getHeatRateKeysCapacity() const {
    (void)getHeatRateKeysAdvection();
    return heatRateKeysOrderedCapacity;
}

std::vector<double> ThermalNetwork::collectHeatRateValuesCapacity() const {
    (void)getHeatRateKeysCapacity();
    return output_order::values(graph, heatRateEdgesOrderedCapacity, &EdgeProperties::heat_rate);
}

void ThermalNetwork::collectThermalSeries(TimestepResult& out, const ArtifactIO::OutputSelection* selection) const {
    (void)getTemperatureKeys();
    const auto temperatures = [&](auto field, const auto& vertices) {
        simulation::detail::collectSeries(out, field, selection, vertices.size(), [&](std::size_t i) {
            return graph[vertices[i]].current_t;
        });
    };
    temperatures(&TimestepResult::temperature, temperatureVerticesOrdered);
    temperatures(&TimestepResult::temperatureCapacity, temperatureVerticesOrderedCapacity);
    temperatures(&TimestepResult::temperatureLayer, temperatureVerticesOrderedLayer);

    (void)getHeatRateKeysAdvection(); // initializes all heat-rate groups
    const auto heatRates = [&](auto field, const auto& edges) {
        simulation::detail::collectSeries(out, field, selection, edges.size(), [&](std::size_t i) {
            return graph[edges[i]].heat_rate;
        });
    };
    heatRates(&TimestepResult::heatRateAdvection, heatRateEdgesOrderedAdvection);
    heatRates(&TimestepResult::heatRateHeatGeneration, heatRateEdgesOrderedHeatGeneration);
    heatRates(&TimestepResult::heatRateSolarGain, heatRateEdgesOrderedSolarGain);
    heatRates(&TimestepResult::heatRateNocturnalLoss, heatRateEdgesOrderedNocturnalLoss);
    heatRates(&TimestepResult::heatRateConvection, heatRateEdgesOrderedConvection);
    heatRates(&TimestepResult::heatRateConduction, heatRateEdgesOrderedConduction);
    heatRates(&TimestepResult::heatRateRadiation, heatRateEdgesOrderedRadiation);
    heatRates(&TimestepResult::heatRateCapacity, heatRateEdgesOrderedCapacity);
}
