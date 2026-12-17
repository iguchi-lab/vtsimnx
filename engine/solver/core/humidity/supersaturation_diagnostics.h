#pragma once

#include "archenv/include/archenv.h"
#include "types/graph_types.h"
#include <boost/range/iterator_range.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>

namespace core::humidity {

// Diagnostic only: observe accepted air states, never clip water or add heat.
// Material moisture content is not an air humidity ratio.
inline void recordSupersaturation(nlohmann::json& report, const Graph& graph,
                                  std::size_t step) {
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        const auto& n = graph[v];
        if (n.type != "normal" && n.type != "aircon" && n.type != "hrv") continue;
        if (!(n.current_x > 0) || !std::isfinite(n.current_x) ||
            !std::isfinite(n.current_t)) continue;
        const double sat = archenv::saturation_vapor_pressure(n.current_t);
        if (!(sat > 0) || !std::isfinite(sat)) continue;
        const double rh = 100 * archenv::STANDARD_ATMOSPHERIC_PRESSURE *
                          n.current_x / (0.622 + n.current_x) / sat;
        if (!(rh > 100.0) || !std::isfinite(rh)) continue;
        auto& item = report[n.key];
        if (item.is_null()) {
            item = {{"steps", 0u}, {"first_step", step}, {"max_rh_percent", rh},
                    {"calculated_humidity", n.calc_x}};
        }
        item["steps"] = item["steps"].get<std::size_t>() + 1;
        item["last_step"] = step;
        item["max_rh_percent"] = std::max(item["max_rh_percent"].get<double>(), rh);
    }
}

} // namespace core::humidity
