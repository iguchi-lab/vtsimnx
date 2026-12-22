#pragma once

#include <cstdlib>
#include <string_view>

namespace coupling_options {

// Read on demand: embedded callers can change settings between runs.
// Only a missing value selects the default. Empty and "0" are explicit.
class Switch {
    const char* value;
public:
    explicit Switch(const char* name) : value(std::getenv(name)) {}
    bool specified() const { return value != nullptr; }
    bool enabled(bool defaultOn = false) const {
        return specified() ? std::string_view(value) == "1" : defaultOn;
    }
};

inline const char* requestedMode() { return std::getenv("VTSIMNX_BETA_COUPLING"); }
inline Switch constraints() { return Switch("VTSIMNX_BETA_HVAC_CONSTRAINTS"); }
inline Switch condensation() { return Switch("VTSIMNX_BETA_ROOM_CONDENSATION"); }
// The outer operating-point controller must examine the minimum running
// command before treating a reverse load at high airflow as shutdown.
// This is independent of the room heat equation (sensible or enthalpy).
inline bool minimumSpeed(bool /*moist*/) { return Switch("VTSIMNX_BETA_DUCT_MIN_SPEED").enabled(true); }

// Experimental controls are opt-in, independent of automatic solver selection.
inline bool earlyStop() { return Switch("VTSIMNX_BETA_DUCT_EARLY_STOP").enabled(); }
inline bool heatingRestart() { return Switch("VTSIMNX_BETA_DUCT_HEATING_RESTART").enabled(); }
inline bool cycling() { return Switch("VTSIMNX_BETA_DUCT_CYCLING").enabled(); }
inline bool wetCoil() { return Switch("VTSIMNX_BETA_COIL_MOISTURE").enabled(); }

} // namespace coupling_options
