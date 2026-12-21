#pragma once

#include "archenv/include/archenv.h"
#include "network/humidity_network.h"
#include <stdexcept>

namespace core::humidity {

// Positive transfer is from air to material. The donor supplies the
// vapour enthalpy. No additional heat of sorption is assumed.
struct PhaseHeat {
    double watts, dAirX, dDonorT;
    Vertex donor;
};

template<class Temperature, class Humidity, class Apply>
void forEachPhaseHeat(const Graph& graph, const HumidityNetworkTerms& terms,
                      Temperature temperature, Humidity humidity, Apply apply) {
    for (Vertex a = 0; a < terms.phaseChangeLinks.size(); ++a) {
        for (const auto& [b, k] : terms.phaseChangeLinks[a]) {
            if (a > b) continue;  // symmetric adjacency
            const Vertex i = graph[a].v > 0. ? a : b;
            const Vertex j = i == a ? b : a;
            const auto& air = graph[i];
            const auto& mat = graph[j];
            if (!(air.v > 0.) || mat.v != 0. || !(mat.moisture_capacity > 0.) ||
                !mat.calc_x || !mat.calc_t || !air.calc_x || !air.calc_t)
                throw std::runtime_error("phase_change requires coupled air and material nodes");
            const double rate = k * (humidity(i) - humidity(j));
            const Vertex donor = rate >= 0. ? i : j;
            constexpr double cp = archenv::SPECIFIC_HEAT_WATER_VAPOR;
            const double h = archenv::LATENT_HEAT_VAPORIZATION + cp * temperature(donor);
            apply(i, j, PhaseHeat{rate*h, k*h, rate*cp, donor});
        }
    }
}

} // namespace core::humidity
