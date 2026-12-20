#pragma once

#include "thermal_moist_air.h"

namespace thermal_moist_air {

// Fixed nodal humidity during one P,T linearization. The caller supplies
// signed dry-air mass flow and selects the receiving row from volume flow.
// At flow reversal the row changes, so rebuild it before linearizing again.
struct TransportLinearization {
    double residualW;
    double dMass;       // J/kg dry air
    double dSourceT;    // W/K at constant mass flow
    double dTargetT;    // W/K at constant mass flow
};

inline TransportLinearization linearizeTransport(double sourceT, double sourceX,
                                                 double targetT, double targetX,
                                                 double signedMass) {
    const double dh = moistAirEnthalpy(targetT, targetX) - moistAirEnthalpy(sourceT, sourceX);
    return {signedMass * dh, dh, -signedMass * moistAirCp(sourceX),
            signedMass * moistAirCp(targetX)};
}

} // namespace thermal_moist_air
