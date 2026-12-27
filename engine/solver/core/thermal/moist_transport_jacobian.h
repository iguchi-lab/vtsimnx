#pragma once

#include "thermal_moist_air.h"

namespace thermal_moist_air {

// Shared sensible/enthalpy transport residual and partials. The caller supplies
// signed dry-air mass flow and selects the receiving row from volume flow.
// At flow reversal the row changes, so rebuild it before linearizing again.
struct TransportLinearization {
    double residualW;
    double dMass;       // J/kg dry air
    double dSourceT;    // W/K at constant mass flow
    double dTargetT;    // W/K at constant mass flow
    double dSourceX;    // W/(kg/kg dry air) at constant mass flow
    double dTargetX;
};

// Sensible duty at mean humidity, with independent inlet and outlet X.
inline TransportLinearization linearizeSensible(double sourceT, double sourceX,
                                                double targetT, double targetX, double mass) {
    const double cp=moistAirCp(0.5*(sourceX+targetX));
    const double dh=cp*(targetT-sourceT);
    const double dx=mass*0.5*archenv::SPECIFIC_HEAT_WATER_VAPOR*(targetT-sourceT);
    return {mass*dh,dh,-mass*cp,mass*cp,dx,dx};
}

inline TransportLinearization linearizeTransport(double sourceT, double sourceX,
                                                 double targetT, double targetX,
                                                 double signedMass, bool moist = true) {
    if (!moist) {
        const double cp = archenv::SPECIFIC_HEAT_AIR;
        const double dh = cp * (targetT - sourceT);
        return {signedMass * dh, dh, -cp * signedMass, cp * signedMass, 0., 0.};
    }
    const double dh = moistAirEnthalpy(targetT, targetX) - moistAirEnthalpy(sourceT, sourceX);
    return {signedMass * dh, dh, -signedMass * moistAirCp(sourceX),
            signedMass * moistAirCp(targetX),
            -signedMass * (archenv::LATENT_HEAT_VAPORIZATION + archenv::SPECIFIC_HEAT_WATER_VAPOR * sourceT),
             signedMass * (archenv::LATENT_HEAT_VAPORIZATION + archenv::SPECIFIC_HEAT_WATER_VAPOR * targetT)};
}

} // namespace thermal_moist_air
