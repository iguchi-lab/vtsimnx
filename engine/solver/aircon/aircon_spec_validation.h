#pragma once
#include "aircon/aircon_operation_mode.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <iterator>
#include <cmath>
#include "aircon/aircon_rules.h"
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
    if (!rules::contains(rules::LATENT_METHODS, method)) throw std::runtime_error("invalid ac_spec.latent_method: " + method);
    if (control == AirconControlMode::TemperatureHumidity && !rules::contains(rules::SIMULTANEOUS_METHODS, method))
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
            if (bypass ? finiteNonnegative(v) && v <= rules::MAX_BYPASS : finitePositive(v)) return;
        }
        throw std::runtime_error(std::string("invalid ac_spec.") + key);
    };
    for (const char* key : rules::BYPASS_KEYS) check(key, true);
    for (const char* key : rules::POSITIVE_KEYS)
        check(key, false);
}

inline double readDuctField(const nlohmann::json& spec, const std::string& mode,
                            const rules::DuctField& field) {
    const auto& [group, key, allowZero, fan] = field;
    const std::string path = std::string("ac_spec.") + group + "." + mode + "." + key;
    if (!spec.contains(group) || !spec[group].contains(mode))
        throw std::runtime_error("missing positive " + path);
    const auto& values = spec[group][mode];
    const auto item = values.find(key);
    if (item == values.end() || !item->is_number()) throw std::runtime_error("missing positive " + path);
    const double v = item->get<double>();
    if (!(allowZero ? finiteNonnegative(v) : finitePositive(v))) throw std::runtime_error("invalid " + path);
    return v;
}

inline void validateDuctMode(const nlohmann::json& spec, const std::string& mode, bool fanOnly = false) {
    std::array<double, std::size(rules::ductFields)> values{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& field = rules::ductFields[i];
        if (!fanOnly || field.fan) values[i] = readDuctField(spec, mode, field);
    }
    if (fanOnly) return;
    for (const auto& rule : rules::ductOrder) {
        if (!(values[rule.lower] < values[rule.upper]))
            throw std::runtime_error(std::string("DUCT_CENTRAL requires ") + rule.requirement);
    }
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
        validateDuctMode(spec, mode, true);
    }
}
} // namespace aircon
