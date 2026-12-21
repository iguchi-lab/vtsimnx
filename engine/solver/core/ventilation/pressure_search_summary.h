#pragma once
#include <cstddef>

namespace ventilation {

enum class PressureTermination { Converged, NoConvergence, Failure, UserSuccess, UserFailure, Unknown };

// Search diagnostics only. Physical flow balance determines acceptance.
// No external solver type or per-iteration history crosses this boundary.
struct PressureSearchSummary {
    PressureTermination termination_type = PressureTermination::Failure;
    int termination_code = 2;
    double initial_cost = -1.;
    double final_cost = -1.;
    int num_successful_steps = -1;
    std::size_t iteration_count = 0;
};

} // namespace ventilation
