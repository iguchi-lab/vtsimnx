#include "aircon/aircon_network_utils.h"

#include "aircon/aircon_saturation.h"
#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>

namespace aircon::network_utils {

OperationMode fanMode(const VertexProperties& node) {
    // OFF has no compressor mode. Prefer cooling fan data when available,
    // otherwise use a heating-only unit's fan specification.
    if (node.current_mode == AirconRequestedMode::Off && node.ac_spec.contains("V_inner") &&
        !node.ac_spec["V_inner"].contains("cooling") && node.ac_spec["V_inner"].contains("heating"))
        return OperationMode::Heating;
    return resolveOperationModeForRuntime(node.current_mode, 0.0, 0.0);
}


std::vector<std::string> supplyOutletKeys(
    const ThermalNetwork& network, const VertexProperties& ac) {
    const auto& graph = network.getGraph();
    const auto found = network.getKeyToVertex().find(ac.key);
    if (found == network.getKeyToVertex().end()) return {};
    const Vertex av = found->second;
    std::vector<std::string> candidates;
    // 接続関係は計算中に変わらないので、空調ノードに出入りする移流エッジだけを見る
    // （向きと風量は毎回の値で判定する）。
    for (const auto e : network.advectionEdgesIncidentTo(av)) {
        const auto& edge = graph[e];
        if (!edge.current_enabled || edge.getTypeCode() != EdgeProperties::TypeCode::Advection ||
            edge.flow_rate == 0.0) continue;
        Vertex source = graph.source(e), target = graph.target(e);
        if (edge.flow_rate < 0.0) std::swap(source, target);
        if (source != av || target == av) continue;
        const auto& node = graph[target];
        if (node.key == ac.in_node || node.key == ac.set_node ||
            node.getTypeCode() != VertexProperties::TypeCode::Normal || !node.calc_x ||
            node.v > 0.0 || node.moisture_capacity > 0.0 || node.heat_source != 0.0) continue;
        if (std::find(candidates.begin(), candidates.end(), node.key) == candidates.end())
            candidates.push_back(node.key);
    }
    return candidates;
}

std::vector<PassiveSupplyOutletConstraint> passiveSupplyOutletConstraints(
    const ThermalNetwork& network, const VertexProperties& ac) {
    const auto& graph = network.getGraph();
    const auto found = network.getKeyToVertex().find(ac.key);
    if (found == network.getKeyToVertex().end()) return {};
    const Vertex av = found->second;
    std::vector<PassiveSupplyOutletConstraint> result;
    for (const auto& key : supplyOutletKeys(network, ac)) {
        const Vertex outlet = network.getKeyToVertex().at(key);
        double inflow = 0.0, outflow = 0.0;
        bool passive = true;
        for (auto e : graph.edges()) {
            // 大半の枝は無関係なので、枝の属性を読む前に両端だけで除く。
            Vertex source = graph.source(e), target = graph.target(e);
            if (source != outlet && target != outlet) continue;
            const auto& edge = graph[e];
            if (!edge.current_enabled) continue;
            if (edge.getTypeCode() != EdgeProperties::TypeCode::Advection ||
                edge.moisture_conductance > 0.0 ||
                (target == outlet && edge.current_humidity_generation != 0.0)) {
                passive = false;
                break;
            }
            if (edge.flow_rate == 0.0) continue;
            // 湿気は質量流量で運ぶ（体積収支では比は 1）。
            const double flow = std::abs(edge.flow_rate) * edge.advection_density_ratio;
            if (edge.flow_rate < 0.0) std::swap(source, target);
            if (target == outlet) {
                if (source != av) { passive = false; break; }
                inflow += flow;
            }
            if (source == outlet) outflow += flow;
        }
        if (!passive || !(inflow > std::numeric_limits<double>::epsilon()) ||
            !(outflow > std::numeric_limits<double>::epsilon())) continue;
        const double outletLimit = aircon::latent::saturationHumidityUpperBound(graph[outlet].current_t);
        // The humidity equation is m_out*x_out = m_in*x_AC. Pressure may be
        // accepted with a small mass residual, so x_out need not equal x_AC.
        // Enforce the outlet constraint upstream, then solve water again.
        const double upstreamLimit = outletLimit * outflow / inflow *
            (1.0 - 16.0 * std::numeric_limits<double>::epsilon());
        result.push_back({graph[outlet].key, upstreamLimit, outletLimit});
    }
    return result;
}

double getFlowRate(const FlowRateMap& flowRates,
                   const std::string& source,
                   const std::string& target) {
    const auto direct = flowRates.find({source, target});
    const auto reverse = flowRates.find({target, source});
    const bool hasDirect = (direct != flowRates.end());
    const bool hasReverse = (reverse != flowRates.end());
    if (!hasDirect && !hasReverse) return 0.0;
    double q = 0.0;
    if (hasDirect) q += direct->second;
    if (hasReverse) q -= reverse->second;
    return q;
}

double getAirconProcessFlowRate(const FlowRateMap& flowRates,
                                const std::string& inNode,
                                const std::string& airconNode) {
    if (inNode.empty() || airconNode.empty()) return 0.0;
    const auto ret = flowRates.find({inNode, airconNode});
    const auto supply = flowRates.find({airconNode, inNode});
    const double reverse = supply == flowRates.end() ? 0. : supply->second;
    if (ret == flowRates.end()) return std::abs(reverse);
    return std::max(0., ret->second) + std::max(0., -reverse);
}

ProcessFlow processFlow(const ThermalNetwork& thermal, const std::string& inlet,
                        const std::string& coil, const FlowRateMap* fallback) {
    const auto& vertices = thermal.getKeyToVertex();
    const auto in = vertices.find(inlet), ac = vertices.find(coil);
    if (in == vertices.end() || ac == vertices.end() || in->second == ac->second) return {};
    const auto& graph = thermal.getGraph();
    ProcessFlow intake, discharge;
    bool hasReturn = false, hasSupply = false;
    for (auto e : graph.outEdges(in->second)) {
        const auto& edge = graph[e];
        if (graph.target(e) != ac->second || edge.getTypeCode() != EdgeProperties::TypeCode::Advection) continue;
        hasReturn = true;
        if (edge.current_enabled) intake.addInlet(edge.flow_rate, edge.advection_density_ratio);
    }
    for (auto e : graph.outEdges(ac->second)) {
        const auto& edge = graph[e];
        if (graph.target(e) != in->second || edge.getTypeCode() != EdgeProperties::TypeCode::Advection) continue;
        hasSupply = true;
        if (!edge.current_enabled) continue;
        intake.addInlet(-edge.flow_rate, edge.advection_density_ratio);
        discharge.addInlet(edge.flow_rate, edge.advection_density_ratio);
    }
    if (hasReturn || intake.volume > 0.) return intake;
    // Legacy supply-only networks have no explicit return branch.
    if (hasSupply) return discharge;
    if (fallback) intake.addInlet(getAirconProcessFlowRate(*fallback, inlet, coil), 1.);
    return intake;
}

double getAirconProcessMassFlowRatio(const ThermalNetwork& thermalNetwork,
                                     const std::string& inNode,
                                     const std::string& airconNode) {
    const auto flow = processFlow(thermalNetwork, inNode, airconNode);
    const double ratio = flow.volume > 0. ? flow.equivalent / flow.volume : 1.;
    return std::isfinite(ratio) && ratio > 0. ? ratio : 1.;
}

bool tryGetTempFromThermalNetwork(const ThermalNetwork& thermalNetwork,
                                  const std::string& nodeKey,
                                  double& outTemp) {
    if (nodeKey.empty()) return false;
    const auto& keyToV = thermalNetwork.getKeyToVertex();
    auto it = keyToV.find(nodeKey);
    if (it == keyToV.end()) return false;
    outTemp = thermalNetwork.getGraph()[it->second].current_t;
    return true;
}

double getControlledRoomTemperature(const ThermalNetwork& thermalNetwork,
                                    const VertexProperties& airconNode) {
    double currentTemp = 0.0;
    if (!airconNode.set_node.empty()) {
        if (!tryGetTempFromThermalNetwork(thermalNetwork, airconNode.set_node, currentTemp)) {
            throw std::runtime_error(
                "aircon set_node temperature lookup failed: aircon=" + airconNode.key +
                ", set_node=" + airconNode.set_node);
        }
        return currentTemp;
    }
    if (!tryGetTempFromThermalNetwork(thermalNetwork, airconNode.key, currentTemp)) {
        return airconNode.current_t;
    }
    return currentTemp;
}

double getAbsoluteHumidityFromNode(const ThermalNetwork& thermalNetwork,
                                   const std::string& nodeKey) {
    if (nodeKey.empty()) return 0.0;
    const auto& keyToV = thermalNetwork.getKeyToVertex();
    auto it = keyToV.find(nodeKey);
    if (it == keyToV.end()) return 0.0;
    return thermalNetwork.getGraph()[it->second].current_x;
}

} // namespace aircon::network_utils
