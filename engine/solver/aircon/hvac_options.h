#pragma once

#include "core/auto_hvac.h"
#include <cstdlib>
#include <string_view>

namespace aircon {

// Missing selects the standard direct capacity model. An explicit value
// selects the comparison path, where only "1" requests coupled constraints.
class ConstraintSetting {
    const char* value = std::getenv("VTSIMNX_BETA_HVAC_CONSTRAINTS");
public:
    bool specified() const { return value != nullptr; }
    bool explicitlyEnabled() const { return specified() && std::string_view(value) == "1"; }
    bool directEnabled() const { return !specified() || explicitlyEnabled(); }
};

// Resolve once per query. Tests and embedded callers can change switches
// between calls. An empty value is explicit, not the standard configuration.
struct DuctOptions {
    const char* mode = std::getenv("VTSIMNX_BETA_COUPLING");
    ConstraintSetting constraints;
    const char* newton = std::getenv("VTSIMNX_BETA_DUCT_NEWTON");
    const char* heating = std::getenv("VTSIMNX_BETA_DUCT_HEATING_LIMIT");
    const char* cooling = std::getenv("VTSIMNX_BETA_DUCT_COOLING_LIMIT");
    bool standard = !mode && !constraints.specified() && !newton && !heating && !cooling;

    static bool on(const char* value) {
        return value && std::string_view(value) == "1";
    }

    bool refine() const {
        return standard || (mode && beta_coupling::usesHvacLoads(mode));
    }

    bool coupled() const {
        return standard || (constraints.explicitlyEnabled() && refine());
    }

    bool useNewton() const {
        return (standard || on(newton)) && coupled();
    }

    bool limit(const char* flag) const {
        if (standard) return true;
        return on(flag) && mode &&
            (std::string_view(mode) == "auto_hvac" || std::string_view(mode) == "newton_hvac") &&
            useNewton();
    }
};

} // namespace aircon
