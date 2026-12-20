#include "core/thermal/moist_transport_jacobian.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using State = std::array<double, 4>; // Pa, Pa, degC, degC
using Rows = std::array<double, 2>;

void check(double actual, double expected) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > 2e-7 * std::max(1., std::abs(expected))) {
        std::cerr << actual << " != " << expected << '\n';
        throw std::runtime_error("moist transport derivative mismatch");
    }
}

// A boundary and one room, or two unknown rooms. The affine branch represents
// a local flow law with both pressure and buoyancy sensitivities.
void exercise(bool fixedSource, double m, double xa, double xb) {
    const State y{1., -2., 29., 19.};
    const State dm{0.011, -0.011, 0.0007, -0.0004};
    auto residual = [&](const State& z) {
        double mass = m;
        for (int i = 0; i < 4; ++i) mass += dm[i] * (z[i] - y[i]);
        Rows r{};
        const int receiver = mass > 0 ? 1 : 0;
        if (receiver == 1 || !fixedSource) {
            r[receiver] = -thermal_moist_air::advectionEnthalpyFluxW(
                z[2], xa, z[3], xb, mass / archenv::DENSITY_DRY_AIR);
        }
        return r;
    };
    const auto a = thermal_moist_air::linearizeTransport(y[2], xa, y[3], xb, m);
    const Rows r = residual(y);
    for (int row = 0; row < 2; ++row) {
        const bool active = row == (m > 0 ? 1 : 0) && !(fixedSource && row == 0);
        check(active ? a.residualW : 0., r[row]);
        for (int col = 0; col < 4; ++col) {
            if (fixedSource && (col == 0 || col == 2)) continue;
            State plus = y, minus = y;
            constexpr double h = 1e-4;
            plus[col] += h;
            minus[col] -= h;
            const double numeric = (residual(plus)[row] - residual(minus)[row]) / (2 * h);
            double analytic = a.dMass * dm[col];
            if (col == 2) analytic += a.dSourceT;
            if (col == 3) analytic += a.dTargetT;
            check(active ? analytic : 0., numeric);
        }
    }
}
} // namespace

int main() {
    for (bool fixed : {false, true}) {
        for (double m : {-0.13, 0.13}) {
            exercise(fixed, m, 0., 0.);
            exercise(fixed, m, 0.009, 0.009);
            exercise(fixed, m, 0.017, 0.005);
            exercise(fixed, m, 0.005, 0.017);
        }
    }
    const auto iso = thermal_moist_air::linearizeTransport(22., 0.012, 22., 0.006, 0.1);
    check(iso.dMass, -0.006 * (archenv::LATENT_HEAT_VAPORIZATION +
                              22. * archenv::SPECIFIC_HEAT_WATER_VAPOR));
}
