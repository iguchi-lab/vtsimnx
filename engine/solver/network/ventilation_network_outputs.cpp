#include "output_series.h"
#include "network/ventilation_network.h"
#include "types/common_types.h"
#include "transport/concentration_flow.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <boost/range/iterator_range.hpp>

const std::vector<std::string>& VentilationNetwork::getOutputKeys() const {
    return getPressureKeys();
}

std::vector<double> VentilationNetwork::collectOutputValues() const {
    return collectPressureValues();
}

const std::vector<std::string>& VentilationNetwork::getPressureKeys() const {
    if (!pressureCacheInitialized) {
        // directedS のため in_degree が使えない（in-edge リストを持たない）ので、
        // 全エッジを 1 回走査して「接続のある頂点」をマーキングする。
        std::vector<uint8_t> connected;
        connected.assign(boost::num_vertices(graph), 0);
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            const Vertex sv = boost::source(e, graph);
            const Vertex tv = boost::target(e, graph);
            connected[static_cast<size_t>(sv)] = 1;
            connected[static_cast<size_t>(tv)] = 1;
        }

        // PressureMap は std::map でキーが昇順になるため、同じ順序（key昇順）で固定する。
        // 出力対象は「換気回路網で接続されているノード」のみに限定する（孤立ノードは除外）。
        std::vector<std::pair<std::string, Vertex>> items;
        items.reserve(boost::num_vertices(graph));
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            const auto& nd = graph[v];
            // 出力対象は normal + aircon + unknown のみ（capacity/layer は出力しない）
            const auto tc = nd.getTypeCode();
            if (tc == VertexProperties::TypeCode::Capacity) continue;
            if (tc == VertexProperties::TypeCode::Layer) continue;
            // 換気回路網で孤立しているノード（接続ブランチ無し）は出力しない
            // （圧力は換気回路網の結果として意味があるノードだけを出す）
            if (static_cast<size_t>(v) < connected.size() &&
                connected[static_cast<size_t>(v)] != 0) {
                items.emplace_back(nd.key, v);
            }
        }
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        pressureVerticesOrdered.clear();
        pressureKeysOrdered.clear();
        pressureVerticesOrdered.reserve(items.size());
        pressureKeysOrdered.reserve(items.size());
        for (const auto& kv : items) {
            pressureKeysOrdered.push_back(kv.first);
            pressureVerticesOrdered.push_back(kv.second);
        }
        pressureCacheInitialized = true;
    }
    return pressureKeysOrdered;
}

std::vector<double> VentilationNetwork::collectPressureValues() const {
    const auto& keys = getPressureKeys();
    (void)keys;
    std::vector<double> values;
    values.resize(pressureVerticesOrdered.size());
    for (size_t i = 0; i < pressureVerticesOrdered.size(); ++i) {
        values[i] = graph[pressureVerticesOrdered[i]].current_p;
    }
    return values;
}

const std::vector<std::string>& VentilationNetwork::getFlowRateKeys() const {
    if (!flowRateCacheInitialized) {
        std::vector<std::pair<std::string, Edge>> items;
        items.reserve(boost::num_edges(graph));
        for (auto edge : boost::make_iterator_range(boost::edges(graph))) {
            const auto& edgeData = graph[edge];

            // 出力用キーから末尾の"_000"を除去（存在する場合のみ）
            std::string key = edgeData.unique_id;
            const std::string suffix = "_000";
            if (key.size() > suffix.size() &&
                key.rfind(suffix) == key.size() - suffix.size()) {
                key.erase(key.size() - suffix.size());
            }
            items.emplace_back(std::move(key), edge);
        }
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        flowRateEdgesOrdered.clear();
        flowRateKeysOrdered.clear();
        flowRateEdgesOrdered.reserve(items.size());
        flowRateKeysOrdered.reserve(items.size());
        std::string prevKey;
        for (const auto& kv : items) {
            if (!prevKey.empty() && kv.first == prevKey) {
                throw std::runtime_error(
                    "flow_rate output key collision after normalization: \"" + kv.first + "\"");
            }
            prevKey = kv.first;
            flowRateKeysOrdered.push_back(kv.first);
            flowRateEdgesOrdered.push_back(kv.second);
        }
        flowRateCacheInitialized = true;
    }
    return flowRateKeysOrdered;
}

std::vector<double> VentilationNetwork::collectFlowRateValues() const {
    const auto& keys = getFlowRateKeys();
    (void)keys;
    std::vector<double> values;
    values.resize(flowRateEdgesOrdered.size());
    for (size_t i = 0; i < flowRateEdgesOrdered.size(); ++i) {
        values[i] = graph[flowRateEdgesOrdered[i]].flow_rate;
    }
    return values;
}

void VentilationNetwork::syncTransportState(ConstNodeStateView nodeState) {
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        const auto it = nodeState.keyToVertex.find(graph[v].key);
        if (it == nodeState.keyToVertex.end()) continue;
        const auto& state = nodeState.graph[it->second];
        graph[v].current_x = state.current_x;
        graph[v].current_c = state.current_c;
    }
}

double VentilationNetwork::humidityFluxAt(std::size_t i) const {
    const Edge e = flowRateEdgesOrdered[i];
    const Vertex sv = boost::source(e, graph);
    const Vertex tv = boost::target(e, graph);
    const auto& ep = graph[e];
    const double q = ep.flow_rate; // [m3/s], edge direction signed
    const double mDot = PhysicalConstants::DENSITY_DRY_AIR * q * ep.advection_density_ratio;
    if (q >= 0.0) {
        return mDot * graph[sv].current_x;
    } else {
        return mDot * graph[tv].current_x;
    }
}

std::vector<double> VentilationNetwork::collectHumidityFluxValues() const {
    (void)getFlowRateKeys();
    std::vector<double> values;
    values.resize(flowRateEdgesOrdered.size(), 0.0);
    for (size_t i = 0; i < flowRateEdgesOrdered.size(); ++i) {
        values[i] = humidityFluxAt(i);
    }
    return values;
}

std::vector<double> VentilationNetwork::collectMassFlowRateValues() const {
    (void)getFlowRateKeys();
    std::vector<double> values(flowRateEdgesOrdered.size(), 0.0);
    for (size_t i = 0; i < flowRateEdgesOrdered.size(); ++i) {
        const auto& ep = graph[flowRateEdgesOrdered[i]];
        values[i] = PhysicalConstants::DENSITY_DRY_AIR * ep.flow_rate * ep.advection_density_ratio;
    }
    return values;
}

double VentilationNetwork::concentrationFluxAt(std::size_t i, const SimulationConstants& constants, ConstNodeStateView nodeState) const {
    const Edge e = flowRateEdgesOrdered[i];
    const Vertex sv = boost::source(e, graph);
    const Vertex tv = boost::target(e, graph);
    const auto& ep = graph[e];
    if (!ep.current_enabled || ep.flow_rate == 0.0) return 0.0;
    const auto& up = graph[ep.flow_rate >= 0.0 ? sv : tv];
    const auto it = nodeState.keyToVertex.find(up.key);
    if (it == nodeState.keyToVertex.end()) return 0.0;
    const auto& state = nodeState.graph[it->second];
    const double qEff = transport::concentrationFlow(ep, state.current_t, state.current_x, constants) * (1.0 - ep.eta);
    return qEff * state.current_c;
}

std::vector<double> VentilationNetwork::collectConcentrationFluxValues(
    const SimulationConstants& constants, ConstNodeStateView nodeState) const {
    (void)getFlowRateKeys();
    std::vector<double> values;
    values.resize(flowRateEdgesOrdered.size(), 0.0);
    for (size_t i = 0; i < flowRateEdgesOrdered.size(); ++i) {
        values[i] = concentrationFluxAt(i, constants, nodeState);
    }
    return values;
}

FlowRateMap VentilationNetwork::collectFlowRateMap() const {
    FlowRateMap out;
    // edge direction（source->target）に対して flow_rate を合算する。
    // 同じ (source, target) ペアに複数のエッジが存在する場合（例: 24h換気と局所換気スケジュールが
    // 同一ノード間に重複するケース）は流量を加算する。`=` による上書きだと、後から処理された
    // エッジの値だけが残り、スケジュール=0 の深夜帯に常時換気流量が消えるバグが生じる。
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        const Vertex sv = boost::source(e, graph);
        const Vertex tv = boost::target(e, graph);
        const auto& ep = graph[e];
        out[{graph[sv].key, graph[tv].key}] += ep.flow_rate;
    }
    return out;
}

void VentilationNetwork::collectVentilationSeries(TimestepResult& out, bool pressure, bool mass, const ArtifactIO::OutputSelection* selection) const {
    using simulation::detail::collectSeries;
    if (pressure) {
        (void)getPressureKeys();
        collectSeries(out, &TimestepResult::pressure, selection, pressureVerticesOrdered.size(), [&](std::size_t i) {
            return graph[pressureVerticesOrdered[i]].current_p;
        });
    } else {
        out.pressure.clear();
    }
    (void)getFlowRateKeys();
    collectSeries(out, &TimestepResult::flowRate, selection, flowRateEdgesOrdered.size(), [&](std::size_t i) {
        return graph[flowRateEdgesOrdered[i]].flow_rate;
    });
    if (mass) {
        collectSeries(out, &TimestepResult::massFlowRate, selection, flowRateEdgesOrdered.size(), [&](std::size_t i) {
            const auto& ep = graph[flowRateEdgesOrdered[i]];
            return PhysicalConstants::DENSITY_DRY_AIR * ep.flow_rate * ep.advection_density_ratio;
        });
    } else {
        out.massFlowRate.clear();
    }
}
