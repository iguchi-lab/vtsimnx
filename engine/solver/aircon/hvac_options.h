#pragma once

#include "aircon/aircon_operation_mode.h"
#include "core/coupling_options.h"
#include "core/trial_mode.h"

namespace aircon {

// Resolve the duct policy once per query. Only an unspecified group
// selects the standard controls. Never cache settings across simulations.
struct DuctOptions {
    bool refineFan = true;
    bool coupleFan = true;
    bool useNewton = true;
    bool heatingLimit = true;
    bool coolingLimit = true;

    DuctOptions() {
        const char* raw = coupling_options::requestedMode();
        const auto constraints = coupling_options::constraints();
        const char* value = coupling_options::RunSettings::get(coupling_options::DUCT_NEWTON);
        if (!raw && !constraints.specified() && !value) return;

        const coupled_solver::TrialMode mode(raw);
        refineFan = mode.usesHvacLoads();
        coupleFan = refineFan && constraints.enabled();
        const std::string_view duct = value ? value : "";
        const bool heat = duct == "heating" || duct == "both";
        const bool cool = duct == "cooling" || duct == "both";
        useNewton = coupleFan && (duct == "1" || heat || cool);
        const bool limits = useNewton && mode.coupledHvac();
        heatingLimit = limits && heat;
        coolingLimit = limits && cool;
    }

    // Cooling needs the moisture balance to evaluate latent load. Heating
    // can bind its limit even when the water equations are absent.
    bool capacityLimit(OperationMode mode, bool humidityCalc) const {
        return isHeating(mode) ? heatingLimit : coolingLimit && humidityCalc;
    }
};

} // namespace aircon
