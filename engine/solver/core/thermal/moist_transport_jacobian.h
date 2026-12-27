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

// PT with fixed inlet humidity and dry transport both have constant cp.
inline TransportLinearization linearizeFixedCp(double sourceT, double targetT,
                                               double mass, double cp) {
    const double dh = cp * (targetT-sourceT);
    return {mass*dh, dh, -mass*cp, mass*cp, 0., 0.};
}

// PT fan command at fixed X uses actual inlet volume, while the common
// flow columns carry dm. For a running intake m = rho_in * V, hence
// dV = dm/rho_in + V*dTin/Tabs. A prescribed volume uses constant rho0.
inline TransportLinearization linearizeVolumeSensible(double inlet, double outlet, double volume,
                                                      double densityRatio, bool upwindMass) {
    constexpr double rho0 = archenv::DENSITY_DRY_AIR;
    auto heat = linearizeFixedCp(inlet, outlet, volume, rho0 * archenv::SPECIFIC_HEAT_AIR);
    heat.dMass /= rho0 * densityRatio;
    if (upwindMass) heat.dSourceT += heat.residualW / (inlet + 273.15);
    return heat;
}

// Sensible duty at mean humidity, with independent inlet and outlet X.
inline TransportLinearization linearizeSensible(double sourceT, double sourceX,
                                                double targetT, double targetX, double mass) {
    auto heat=linearizeFixedCp(sourceT,targetT,mass,moistAirCp(0.5*(sourceX+targetX)));
    heat.dSourceX=heat.dTargetX=mass*0.5*archenv::SPECIFIC_HEAT_WATER_VAPOR*(targetT-sourceT);
    return heat;
}

inline TransportLinearization linearizeTransport(double sourceT, double sourceX,
                                                 double targetT, double targetX,
                                                 double signedMass, bool moist = true) {
    if (!moist) return linearizeFixedCp(sourceT,targetT,signedMass,archenv::SPECIFIC_HEAT_AIR);
    const double dh = enthalpyRise(sourceT, sourceX, targetT, targetX);
    return {signedMass * dh, dh, -signedMass * moistAirCp(sourceX),
            signedMass * moistAirCp(targetX),
            -signedMass * archenv::vapor_enthalpy(sourceT),
             signedMass * archenv::vapor_enthalpy(targetT)};
}

} // namespace thermal_moist_air
