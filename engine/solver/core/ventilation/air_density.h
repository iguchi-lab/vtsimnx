#pragma once
#include "core/ventilation/flow_curve_runtime.h"
#include "core/ventilation/pressure_solver.h"

namespace ventilation {
// At standard atmospheric pressure, x is kg water / kg dry air.
// Preserve the legacy dry formula bit-for-bit unless explicitly enabled.
inline double dryDensity(double t, double x, bool moist) {
    const double rho = calculateDensity(t);
    return moist ? rho / (1.0 + x / 0.622) : rho;
}
inline double pressureDensity(double t, double x) {
    const bool moist = flow_curve::runtimeTuning().moistDensity;
    const double rho = dryDensity(t, x, moist);
    return moist ? rho * (1.0 + x) : rho;
}
inline double dryFromPressureDensity(double rho, double x) {
    return flow_curve::runtimeTuning().moistDensity ? rho / (1.0 + x) : rho;
}
inline double dryDensity(double t, double x) {
    return dryDensity(t, x, flow_curve::runtimeTuning().moistDensity);
}
}
