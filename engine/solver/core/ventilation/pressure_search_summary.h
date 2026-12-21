#pragma once
#include <limits>

namespace ventilation {

enum class PressureTermination { Converged, NoConvergence, Failure };

// Search diagnostics only. Physical flow balance determines acceptance.
// No external solver type or per-iteration history crosses this boundary.
struct PressureSearchSummary {
    PressureTermination termination_type = PressureTermination::Failure;
    double final_cost = std::numeric_limits<double>::infinity();
};

} // namespace ventilation
