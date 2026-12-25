#pragma once

#include "types/graph_types.h"
#include "aircon/aircon_saturation.h"
#include "archenv/include/archenv.h"
#include <cmath>
#include "core/coupling_options.h"
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace aircon::humidity_control {

inline bool coupledEnabled() {
    return coupling_options::constraints().enabled();
}

inline bool humidityControlMode(const VertexProperties& n) {
    return ::humidityControlMode(n.control_mode);
}

inline bool idealRoomLoad(const VertexProperties& n) {
    return ::idealRoomLoadControlMode(n.control_mode);
}

inline bool enabled(const VertexProperties& n) {
    return humidityControlMode(n) && n.current_mode == AirconRequestedMode::Cooling &&
           std::isfinite(n.current_pre_rh);
}

inline bool simultaneous(const VertexProperties& n) {
    return ::simultaneousHumidityControlMode(n.control_mode);
}

// 湿度制御の目標絶対湿度。設定 RH を設定室の現在の室温で換算する（#156）。
// 温湿度同時制御も要求設定温度ではなく実室温を使う。能力不足で室温が設定より
// 高い時刻に実際の RH が設定以下でも除湿を続けたり、過冷却で室温が下がった
// 時刻に実際の RH が設定を超えたりしないようにするため。
inline double targetHumidityRatio(const VertexProperties& ac, double roomTemperature) {
    return archenv::absolute_humidity(roomTemperature, ac.current_pre_rh);
}

// ON cooling with a finite RH setpoint: hold set-node x at the ideal target.
inline bool idealRoomLoadHumidityActive(const VertexProperties& n) {
    return idealRoomLoad(n) && n.on && n.current_mode == AirconRequestedMode::Cooling &&
           std::isfinite(n.current_pre_rh);
}

// The configured mode is fixed, while operation and the requested sink vary per trial.
inline std::unordered_map<std::string, double> idealRemovalByRoom(
    const Graph& graph, const std::vector<Vertex>& candidates) {
    std::unordered_map<std::string, double> removal;
    for (const auto v : candidates) {
        const auto& n = graph[v];
        if (!idealRoomLoadHumidityActive(n)) continue;
        if (n.set_node.empty() || !std::isfinite(n.aircon_step.required_moisture_kg_s)) continue;
        removal[n.set_node] += std::max(0.0, n.aircon_step.required_moisture_kg_s);
    }
    return removal;
}

// Invert the SAME saturation bound used for serialized outlet acceptance.
// Only use the inverse when its temperature is needed.
inline double dewPoint(double x) {
    double lo = -80.0, hi = 80.0;
    for (int i = 0; i < 60; ++i) {
        const double mid = (lo + hi) / 2.0;
        if (latent::saturationHumidityUpperBound(mid) < x) lo = mid;
        else hi = mid;
    }
    return hi;
}

// For a comparison only, invert the inequality rather than the saturation
// curve. Preserve the inverse's [-80,80] C domain and the same conservative
// saturation bound; no new condensation or convergence tolerance.
inline bool dewPointAbove(double x, double temperature) {
    return temperature < -80.0 ||
           (temperature < 80.0 && x > latent::saturationHumidityUpperBound(temperature));
}

} // namespace aircon::humidity_control