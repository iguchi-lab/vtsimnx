#include "core/thermal/moist_transport_jacobian.h"

#include "core/coupled_solver.h"
#include "core/thermal/thermal_edge_physics.h"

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
// Both thermal formulations share the same transport API. Verify X and T
// partials against independent physical equations, including reverse flow.
void exerciseThermalForm(bool moist, double m) {
    const std::array<double,4> state{29., 0.017, 19., 0.005};
    auto residual = [&](const std::array<double,4>& z) {
        return m * (moist
            ? archenv::total_enthalpy_from_x(z[2], z[3]) - archenv::total_enthalpy_from_x(z[0], z[1])
            : archenv::SPECIFIC_HEAT_AIR * (z[2] - z[0]));
    };
    const auto q = thermal_moist_air::linearizeTransport(
        state[0], state[1], state[2], state[3], m, moist);
    const std::array<double,4> analytic{q.dSourceT,q.dSourceX,q.dTargetT,q.dTargetX};
    check(q.residualW, residual(state));
    for (int col=0; col<4; ++col) {
        auto plus=state, minus=state;
        const double h = col%2 == 0 ? 1e-3 : 1e-6;
        plus[col]+=h;
        minus[col]-=h;
        check(analytic[col], (residual(plus)-residual(minus))/(2*h));
    }
}
// Exercise the solver's actual mass-flow derivatives, including buoyancy.
// Signed mass already includes the density correction, so do not apply it twice.
void exerciseBranch(const char* kind, double dp) {
    EdgeProperties e{};
    e.type = kind;
    e.current_enabled = true;
    e.h_from = e.h_to = 1.7;
    e.alpha = 0.65;
    e.area = 0.014;
    e.a = 0.009;
    e.n = 1.5;
    e.k_total = 2.;
    constexpr double xa = 0.016, xb = 0.007;
    const State y{dp, 0., 26., 9.};
    auto flow = [&](const State& z) {
        return coupled_solver::branchFlow(e, z[0], z[1], z[2], z[3]);
    };
    const auto f = flow(y);
    if (!(dp * f.mass > 0.)) throw std::runtime_error("unexpected flow direction");
    const auto a = thermal_moist_air::linearizeTransport(y[2], xa, y[3], xb, f.mass);
    const State derivative{a.dMass * f.dp, -a.dMass * f.dp,
                           a.dSourceT + a.dMass * f.ts, a.dTargetT + a.dMass * f.tt};
    auto residual = [&](const State& z) {
        return flow(z).mass * (archenv::total_enthalpy_from_x(z[3], xb) -
                               archenv::total_enthalpy_from_x(z[2], xa));
    };
    check(a.residualW, residual(y));
    for (int col = 0; col < 4; ++col) {
        State plus = y, minus = y;
        constexpr double h = 1e-4;
        plus[col] += h;
        minus[col] -= h;
        check(derivative[col], (residual(plus) - residual(minus)) / (2 * h));
    }
}
// Compare the Newton residual sign (outflow positive) with DirectT's b - A*T.
// The moisture history is fixed even when the trial temperatures change.
void exerciseAssembly(double q, double dt, bool injection, int storage) {
    Graph g;
    const Vertex a = g.addVertex(), b = g.addVertex();
    const Vertex previous = g.addVertex();
    g[a].current_t = 28.; g[a].current_x = 0.014;
    g[b].current_t = 21.; g[b].current_x = 0.008;
    g[b].v = 42.;
    g[previous].current_t = 18.;
    const std::vector<double> xn{0.015, 0.011, 0.};
    thermal_moist_air::MoistAssembleContext ctx;
    ctx.enabled = true;
    ctx.dt = dt;
    ctx.humidityXnByVertex = &xn;
    const Edge adv = g.addEdge(a, b);
    auto& e = g[adv];
    e.type = "advection";
    e.current_enabled = true;
    e.flow_rate = q;
    e.advection_density_ratio = 1.07;
    e.current_humidity_generation = 2e-5;
    e.humidity_source_type = injection ? "vapor_injection" : "room_evaporation";
    const double mass = q * archenv::DENSITY_DRY_AIR * e.advection_density_ratio;
    const auto transport = thermal_moist_air::linearizeTransport(
        g[a].current_t, g[a].current_x, g[b].current_t, g[b].current_x, mass);
    const Edge cap = g.addEdge(previous, b);
    g[cap].type = "conductance";
    g[cap].current_enabled = storage != 0;
    g[cap].subtype = storage == 1 ? "air_capacity" : "capacity";
    const double r = archenv::DENSITY_DRY_AIR * g[b].v / dt;
    g[cap].conductance = r * archenv::SPECIFIC_HEAT_AIR;
    const double cpv = archenv::SPECIFIC_HEAT_WATER_VAPOR;
    const double latent = archenv::LATENT_HEAT_VAPORIZATION;
    const double source = injection ? 2e-5 : 0.;
    for (Vertex row : {a,b}) {
        const bool receives = q > 0. ? row == b : q < 0. && row == a;
        double value = receives ? transport.residualW : 0.;
        double da = receives ? transport.dSourceT : 0.;
        double db = receives ? transport.dTargetT : 0.;
        if (row == b) {
            value -= source * (latent + cpv * g[b].current_t);
            db -= source * cpv;
            if (storage) {
                value += r * (archenv::total_enthalpy_from_x(g[b].current_t, g[b].current_x)
                            - archenv::total_enthalpy_from_x(g[previous].current_t, xn[b]));
                db += r * archenv::air_specific_heat(g[b].current_x);
            }
        }
        auto residual = [&]() {
            double result = 0.;
            for (Edge edge : {adv, cap}) {
                thermal_edge_physics::assembleEdgeAtNode(g, edge, row, 1.,
                    [&](Vertex col, double coef) { result -= coef * g[col].current_t; },
                    [&](double rhs) { result += rhs; }, &ctx);
            }
            return result;
        };
        check(value, residual());
        for (Vertex col : {a,b}) {
            const double t = g[col].current_t;
            constexpr double h = 1e-3;
            g[col].current_t = t + h;
            const double plus = residual();
            g[col].current_t = t - h;
            const double minus = residual();
            g[col].current_t = t;
            check(col == a ? da : db, (plus - minus) / (2*h));
        }
    }
}
// Check each physical partial before combining it with reduced sensitivities.
// An error in one column can otherwise cancel another along a single direction.
void exerciseCoilPartials(bool limited, double tin, double xin, double tout, double xout, double mass) {
    const std::array<double,5> state{tin,xin,tout,xout,mass};
    const auto duty = limited
        ? thermal_moist_air::linearizeTransport(tin,xin,tout,xout,mass)
        : thermal_moist_air::linearizeSensible(tin,xin,tout,xout,mass);
    const auto reference = [limited](const std::array<double,5>& z) {
        const auto [ti,xi,to,xo,m] = z;
        const double sensible = archenv::air_specific_heat((xi+xo)/2.) * (to-ti);
        const double latent = (xo-xi) * archenv::vapor_enthalpy((ti+to)/2.);
        return m * (limited ? sensible + latent : sensible);
    };
    check(duty.residualW, reference(state));
    const std::array<double,5> partials{
        duty.dSourceT,duty.dSourceX,duty.dTargetT,duty.dTargetX,duty.dMass};
    constexpr std::array<double,5> steps{1e-3,1e-6,1e-3,1e-6,1e-6};
    for (std::size_t col=0; col<state.size(); ++col) {
        auto plus=state, minus=state;
        plus[col]+=steps[col];
        minus[col]-=steps[col];
        check(partials[col], (reference(plus)-reference(minus))/(2*steps[col]));
    }
}
} // namespace

int main() {
    // A reduced direction affects both humidity boundaries and fan mass.
    for (bool limited : {false,true}) {
        for (double mass : {0.0001, 0.2}) {
            exerciseCoilPartials(limited, 28., .015, 15., .010, mass);
            exerciseCoilPartials(limited, 28., .006, 15., .006, mass);
            exerciseCoilPartials(limited, 18., .006, 34., .006, mass);
            exerciseCoilPartials(limited, 22., .012, 22., .006, mass);
        }
        auto duty = [limited](double z) {
            const double ti=28.+z, to=15.-.3*z, xi=.015+.001*z, xo=.010-.0002*z, m=.2+.01*z;
            return limited ? thermal_moist_air::linearizeTransport(ti,xi,to,xo,m)
                           : thermal_moist_air::linearizeSensible(ti,xi,to,xo,m);
        };
        const auto h=duty(0.);
        check(h.dSourceT-.3*h.dTargetT+.001*h.dSourceX-.0002*h.dTargetX+.01*h.dMass,
              (duty(1e-5).residualW-duty(-1e-5).residualW)/2e-5);
    }
    for (bool moist : {false, true})
        for (double m : {-0.13, 0., 0.13}) exerciseThermalForm(moist, m);
    for (double q : {-0.1, 0., 0.1})
        for (double dt : {60., 300., 600., 3600.})
            for (bool injection : {false, true})
                for (int storage : {0, 1, 2}) exerciseAssembly(q, dt, injection, storage);
    for (const char* kind : {"simple_opening", "gap", "pressure_loss"}) {
        exerciseBranch(kind, -9.);
        exerciseBranch(kind, 9.);
    }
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
