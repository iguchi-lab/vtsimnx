// Python vtsimnx.archenv と同じ代表点（test_archenv_cpp_parity.py と同一表）。
#include "archenv/include/archenv.h"

#include <cmath>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectNear(double got, double expected, double tol, const std::string& msg) {
    const double scale = std::max(1.0, std::abs(expected));
    if (!(std::isfinite(got) && std::abs(got - expected) <= tol * scale)) {
        fail(msg + " got=" + std::to_string(got) + " expected=" + std::to_string(expected));
    }
}

}  // namespace

int main() {
    // 湿り空気・密度は Python と数値完全一致を期待
    expectNear(archenv::saturation_vapor_pressure(-20.0), 103.15081947117785, 1e-9,
               "Psat ice -20C");
    expectNear(archenv::saturation_vapor_pressure(0.), 610.6608394771395, 1e-9, "Psat 0C");
    expectNear(archenv::saturation_vapor_pressure(20.0), 2336.9837880978184, 1e-9,
               "Psat water 20C");
    expectNear(archenv::saturation_vapor_pressure(100.0), 101324.6, 1e-7,
               "Psat water 100C");
    expectNear(archenv::absolute_humidity(27.0, 50.0), 0.011136376042421743, 1e-12,
               "absolute humidity 27C 50%RH");
    expectNear(archenv::air_density(20.0), 1.2040973427229398, 1e-12,
               "air density 20C");
    expectNear(archenv::calc_fungal_index(90.0, 25.0), 124.16232320962811, 1e-9,
               "fungal index 90%RH 25C");

    // Test the analytic derivative on each saturation branch. At 0 C
    // the physical law chooses ice; a centred difference crosses branches.
    constexpr double h = 1e-4;
    for (double t : {-30., -10., -0.01, 0., h, 0.01, 10., 30., 50.}) {
        for (double rh : {50., 95., 100.}) {
            const double hi = t == 0. ? t : t + h;
            const double lo = t - h;
            const double numerical = (archenv::absolute_humidity(hi,rh) -
                                      archenv::absolute_humidity(lo,rh))/(hi-lo);
            const double analytic = archenv::absolute_humidity_slope(t,rh);
            expectNear(analytic, numerical, 1e-8, "analytic humidity slope");
        }
    }

    // PMV/PPD は反復のため 1e-3 以内・小数第2位一致
    expectNear(archenv::calc_PMV(0.7, 0., 0.5, 22., 60., 22., 0.1), -4.028678, 1e-4, "PMV below 1 met");
    expectNear(archenv::calc_PMV(1.2, 20., 0.5, 22., 60., 22., 0.1), -1.733733, 1e-4, "PMV net work below threshold");
    const double pmv = archenv::calc_PMV(1.2, 0.0, 0.5, 22.0, 60.0, 22.0, 0.1);
    const double ppd = archenv::calc_PPD(1.2, 0.0, 0.5, 22.0, 60.0, 22.0, 0.1);
    expectNear(pmv, -0.7502349703665195, 2e-3, "PMV vs Python");
    expectNear(ppd, 16.85309969180379, 5e-3, "PPD vs Python");
    if (std::round(pmv * 100.0) / 100.0 != -0.75) fail("PMV rounded != -0.75");
    if (std::round(ppd) != 17.0) fail("PPD rounded != 17");

    // Formerly oscillating high-clothing/high-air-speed point and nude limit.
    expectNear(archenv::calc_PMV(1., 0., 1.8, 28., 60., 30., 0.6),
               1.8757269384610329, 2e-6, "PMV clothing heat balance");
    expectNear(archenv::calc_PMV(1.2, 0., 0., 26., 50., 26., 0.),
               -0.870846798921681, 2e-6, "PMV zero clothing");
    const double expectedPmv = 1.8757269384610329;
    expectNear(archenv::calc_PPD(1., 0., 1.8, 28., 60., 30., 0.6),
               100. - 95. * std::exp(-0.03353 * std::pow(expectedPmv, 4) -
                                      0.2179 * std::pow(expectedPmv, 2)), 2e-6, "PPD clothing heat balance");

    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "archenv parity OK\n";
    return 0;
}
