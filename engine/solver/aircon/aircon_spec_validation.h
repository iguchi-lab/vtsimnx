#pragma once
#include "aircon/aircon_operation_mode.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace aircon {
inline bool finitePositive(double v) { return std::isfinite(v) && v > 0.; }
inline bool finiteNonnegative(double v) { return std::isfinite(v) && v >= 0.; }

inline void validateCoilSpec(const nlohmann::json& spec, AirconControlMode control) {
    const bool humidityControl = humidityControlMode(control);
    const bool idealRoomLoad = idealRoomLoadControlMode(control);
    const std::string method = toLowerCopy(spec.value("latent_method",
        humidityControl ? std::string("ideal_coil") : std::string("rh95")));
    static const std::set<std::string> methods{"rh95", "rh100", "none", "bf", "coil_aoaf", "aoaf", "literature", "ideal_coil"};
    if (!methods.count(method)) throw std::runtime_error("invalid ac_spec.latent_method: " + method);
    if (control == AirconControlMode::TemperatureHumidity && method != "none" && method != "rh100" &&
        method != "ideal_coil")
        throw std::runtime_error("temperature_humidity latent_method requires ideal_coil (none/rh100 aliases)");
    // ideal_room_load ignores latent_method; do not require a coil humidity model.
    if (!humidityControl && !idealRoomLoad && method == "ideal_coil")
        throw std::runtime_error("latent_method=ideal_coil requires a humidity control mode");
    if (spec.contains("bf_flow_correction") && !spec["bf_flow_correction"].is_boolean())
        throw std::runtime_error("ac_spec.bf_flow_correction must be a boolean");
    auto check = [&](const char* key, bool bypass) {
        const auto it = spec.find(key);
        if (it == spec.end()) return;
        if (it->is_number()) {
            const double v = it->get<double>();
            if (bypass ? finiteNonnegative(v) && v <= 0.99 : finitePositive(v)) return;
        }
        throw std::runtime_error(std::string("invalid ac_spec.") + key);
    };
    for (const char* key : {"bf", "BF", "bypass_factor"}) check(key, true);
    for (const char* key : {"bf_reference_flow_rate", "Af", "Ao", "coil_face_area", "coil_surface_area"})
        check(key, false);
}

inline void validateDuctMode(const nlohmann::json& spec, const std::string& mode) {
    // Q.min and fan power may be zero. All other rated values must be positive.
    auto read = [&](const char* group, const char* key, bool allowZero = false) {
        const std::string path = std::string("ac_spec.") + group + "." + mode + "." + key;
        if (!spec.contains(group) || !spec[group].contains(mode))
            throw std::runtime_error("missing positive " + path);
        const auto& values = spec[group][mode];
        const auto item = values.find(key);
        if (item == values.end() || !item->is_number()) throw std::runtime_error("missing positive " + path);
        const double v = item->get<double>();
        if (!(allowZero ? finiteNonnegative(v) : finitePositive(v))) throw std::runtime_error("invalid " + path);
        return v;
    };
    const double qmin = read("Q", "min", true), qmid = read("Q", "mid"), qrtd = read("Q", "rtd");
    if (!(qmin < qmid && qmid < qrtd)) throw std::runtime_error("DUCT_CENTRAL requires Q.min < mid < rtd");
    if (!(read("P", "rtd") > read("P_fan", "rtd", true)))
        throw std::runtime_error("DUCT_CENTRAL requires P.rtd > P_fan.rtd");
    for (const char* key : {"mid", "rtd", "dsgn"}) read("V_inner", key);
}

inline void validateSpec(const nlohmann::json& spec, const std::string& model,
                         AirconControlMode control, const std::vector<AirconRequestedMode>& modes,
                         double offFlow = 0.0) {
    if (!spec.is_object()) throw std::runtime_error("ac_spec must be an object");
    validateCoilSpec(spec, control);
    if (model != "DUCT_CENTRAL") return;
    auto requested = [&](AirconRequestedMode mode) {
        return std::find(modes.begin(), modes.end(), mode) != modes.end();
    };
    const bool automatic = requested(AirconRequestedMode::Auto);
    if (automatic || requested(AirconRequestedMode::Cooling)) validateDuctMode(spec, "cooling");
    if (automatic || requested(AirconRequestedMode::Heating)) validateDuctMode(spec, "heating");
    if (offFlow > 0.0 && requested(AirconRequestedMode::Off)) {
        const std::string mode = spec.contains("V_inner") && spec["V_inner"].contains("cooling") ? "cooling" : "heating";
        const double power = spec.at("P_fan").at(mode).at("rtd").get<double>();
        const double volume = spec.at("V_inner").at(mode).at("dsgn").get<double>();
        if (!finiteNonnegative(power) || !finitePositive(volume))
            throw std::runtime_error("OFF ventilation requires valid P_fan.rtd and V_inner.dsgn");
    }
}
} // namespace aircon
