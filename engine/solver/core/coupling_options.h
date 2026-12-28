#pragma once

#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace coupling_options {

// Snapshot once per application invocation. Direct unit calls without a run
// scope still see their test environment. Nested calls restore the outer run.
enum Key { COUPLING, HVAC_CONSTRAINTS, DUCT_NEWTON, DUCT_MIN_SPEED, DUCT_CYCLING, COIL_MOISTURE, ROOM_CONDENSATION, Count };
inline constexpr const char* names[] = {
    "VTSIMNX_BETA_COUPLING",
    "VTSIMNX_BETA_HVAC_CONSTRAINTS",
    "VTSIMNX_BETA_DUCT_NEWTON",
    "VTSIMNX_BETA_DUCT_MIN_SPEED",
    "VTSIMNX_BETA_DUCT_CYCLING",
    "VTSIMNX_BETA_COIL_MOISTURE",
    "VTSIMNX_BETA_ROOM_CONDENSATION",
};
static_assert(sizeof(names)/sizeof(*names) == Count);

class RunSettings {
    inline static thread_local const RunSettings* active = nullptr;
    const RunSettings* previous = active;
    std::optional<std::string> values[Count];
public:
    RunSettings() {
        for (int i = 0; i < Count; ++i)
            if (auto value = std::getenv(names[i])) values[i] = value;
        active = this;
    }
    RunSettings(const RunSettings&) = delete;
    RunSettings& operator=(const RunSettings&) = delete;
    ~RunSettings() { active = previous; }

    static const char* get(Key key) {
        if (!active) return std::getenv(names[key]);
        const auto& value = active->values[key];
        return value ? value->c_str() : nullptr;
    }
};

// Only a missing value selects the default. Empty and "0" are explicit.
class Switch {
    const char* value;
public:
    explicit Switch(Key key) : value(RunSettings::get(key)) {}
    bool specified() const { return value != nullptr; }
    bool enabled(bool defaultOn = false) const {
        return specified() ? std::string_view(value) == "1" : defaultOn;
    }
};

inline bool moistSequentialReference() {
    const char* mode = RunSettings::get(COUPLING);
    return mode && std::string_view(mode) == "moist_sequential";
}
// The moist reference changes only the numerical selection, not equipment controls.
inline const char* requestedMode() {
    return moistSequentialReference() ? nullptr : RunSettings::get(COUPLING);
}
inline Switch constraints() { return Switch(HVAC_CONSTRAINTS); }
inline Switch condensation() { return Switch(ROOM_CONDENSATION); }
inline bool minimumSpeed(bool moist) {
    const auto* value = RunSettings::get(DUCT_MIN_SPEED);
    if (!value) return moist;
    const std::string_view mode(value);
    return mode == "1" || mode == "restart" || (moist && mode == "moist_restart");
}

// Single duct cooling only. Ineligible states keep the outer coil check.
inline bool wetCoil() { return Switch(COIL_MOISTURE).enabled(true); }

// Experimental controls are opt-in, independent of automatic solver selection.
inline bool heatingRestart() {
    const auto* value = RunSettings::get(DUCT_MIN_SPEED);
    return value && (std::string_view(value) == "restart" || std::string_view(value) == "moist_restart");
}
inline bool cycling() { return Switch(DUCT_CYCLING).enabled(); }

} // namespace coupling_options
