#pragma once

#include "aircon/aircon_operation_mode.h"
#include "core/coupling_options.h"
#include "core/trial_mode.h"

namespace aircon {

// Resolve the five switches together. Only an entirely unspecified group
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
        const coupling_options::Switch newton{"VTSIMNX_BETA_DUCT_NEWTON"};
        const coupling_options::Switch heating{"VTSIMNX_BETA_DUCT_HEATING_LIMIT"};
        const coupling_options::Switch cooling{"VTSIMNX_BETA_DUCT_COOLING_LIMIT"};
        if (!raw && !constraints.specified() && !newton.specified() &&
            !heating.specified() && !cooling.specified()) return;

        const coupled_solver::TrialMode mode(raw);
        refineFan = mode.usesHvacLoads();
        coupleFan = refineFan && constraints.enabled();
        useNewton = coupleFan && newton.enabled();
        const bool limits = useNewton && mode.coupledHvac();
        heatingLimit = limits && heating.enabled();
        coolingLimit = limits && cooling.enabled();
    }

    // Cooling needs the moisture balance to evaluate latent load. Heating
    // can bind its limit even when the water equations are absent.
    bool capacityLimit(OperationMode mode, bool humidityCalc) const {
        return isHeating(mode) ? heatingLimit : coolingLimit && humidityCalc;
    }
};

} // namespace aircon
