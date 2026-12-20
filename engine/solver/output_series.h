#pragma once

#include "simulation_data_profile.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace simulation::detail {

// Keep the finite check, index and rounding identical for both collection paths.
template<class Read>
inline void writeOutputSeries(std::vector<float>& dst, std::size_t count, Read read) {
    data_profile::Timer timer(data_profile::Phase::Convert);
    dst.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double x = read(i);
        if (!std::isfinite(x)) {
            throw std::runtime_error(
                "non-finite value in timestep result (index=" + std::to_string(i) + ")");
        }
        dst[i] = static_cast<float>(x);
    }
}

} // namespace simulation::detail
