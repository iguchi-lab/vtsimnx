#include "aircon/aircon_latent.h"

#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {

int g_failures = 0;

void expectNear(double actual, double expected, const char* msg) {
    if (!(std::abs(actual - expected) <= 0.0)) {
        ++g_failures;
        std::cerr << "[FAIL] " << msg << " actual=" << actual << " expected=" << expected << "\n";
    }
}

} // namespace

int main() {
    const double fallback = 25.5 / 60.0;
    expectNear(aircon::latent::outerFlowRateM3s(nlohmann::json::object(), "cooling"), fallback,
               "fallback without V_outer");

    const nlohmann::json spec = {
        {"V_outer", {{"cooling", {{"rtd", 28.2 / 60.0}}}, {"heating", {{"rtd", 22.5 / 60.0}}}}},
    };
    expectNear(aircon::latent::outerFlowRateM3s(spec, "cooling"), 28.2 / 60.0, "cooling rtd");
    expectNear(aircon::latent::outerFlowRateM3s(spec, "heating"), 22.5 / 60.0, "heating rtd");

    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[OK] outer flow rate resolution\n";
    return 0;
}
