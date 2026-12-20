#pragma once

#include "core/coupling_options.h"
#include "core/auto_hvac.h"
#include <string_view>

namespace aircon {

// Resolve once per query. Tests and embedded callers can change switches
// between calls. An empty value is explicit, not the standard configuration.
struct DuctOptions {
    const char* mode = coupling_options::requestedMode();
    coupling_options::Switch constraints = coupling_options::constraints();
    coupling_options::Switch newton{"VTSIMNX_BETA_DUCT_NEWTON"};
    coupling_options::Switch heating{"VTSIMNX_BETA_DUCT_HEATING_LIMIT"};
    coupling_options::Switch cooling{"VTSIMNX_BETA_DUCT_COOLING_LIMIT"};
    bool standard = !mode && !constraints.specified() && !newton.specified() &&
                    !heating.specified() && !cooling.specified();

    bool refine() const {
        return standard || (mode && beta_coupling::usesHvacLoads(mode));
    }

    bool coupled() const {
        return standard || (constraints.enabled() && refine());
    }

    bool useNewton() const {
        return (standard || newton.enabled()) && coupled();
    }

    bool limit(coupling_options::Switch flag) const {
        if (standard) return true;
        return flag.enabled() && mode &&
            (std::string_view(mode) == "auto_hvac" || std::string_view(mode) == "newton_hvac") &&
            useNewton();
    }
};

} // namespace aircon
