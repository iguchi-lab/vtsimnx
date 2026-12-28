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
        const char* value = std::getenv("VTSIMNX_BETA_DUCT_NEWTON");
        // Legacy keys still opt out of standard control even when set to 0.
        const coupling_options::Switch heating{"VTSIMNX_BETA_DUCT_HEATING_LIMIT"};
        const coupling_options::Switch cooling{"VTSIMNX_BETA_DUCT_COOLING_LIMIT"};
        if (!raw && !constraints.specified() && !value &&
            !heating.specified() && !cooling.specified()) return;

        const coupled_solver::TrialMode mode(raw);
        refineFan = mode.usesHvacLoads();
        coupleFan = refineFan && constraints.enabled();
        const std::string_view duct = value ? value : "";
        const bool heat = duct == "heating" || duct == "both";
        const bool cool = duct == "cooling" || duct == "both";
        useNewton = coupleFan && (duct == "1" || heat || cool);
        const bool limits = useNewton && mode.coupledHvac();
        heatingLimit = limits && (duct == "1" ? heating.enabled() : heat);
        coolingLimit = limits && (duct == "1" ? cooling.enabled() : cool);
    }

    // Cooling needs the moisture balance to evaluate latent load. Heating
    // can bind its limit even when the water equations are absent.
    bool capacityLimit(OperationMode mode, bool humidityCalc) const {
        return isHeating(mode) ? heatingLimit : coolingLimit && humidityCalc;
    }
};

} // namespace aircon
