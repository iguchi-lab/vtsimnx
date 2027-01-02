#pragma once

#include "../../vtsim_solver.h"

namespace FlowCalculation {

// Effective flow law for one pressure problem. Classify after timestep updates
// and fallback mutations; never cache this on the mutable EdgeProperties.
enum class FlowLaw {
    Disabled,
    FixedVolume,
    SimpleOpening,
    Gap,
    Fan,
    PressureLoss,
    Unknown,
};

inline bool isFixedVolumeFlowEdge(const EdgeProperties& edge) {
    return edge.type == "fixed_flow" || edge.has_prescribed_vol || !edge.vol.empty();
}

inline FlowLaw resolveFlowLaw(const EdgeProperties& edge) {
    if (!edge.current_enabled) return FlowLaw::Disabled;
    if (isFixedVolumeFlowEdge(edge)) return FlowLaw::FixedVolume;
    if (edge.type == "simple_opening") return FlowLaw::SimpleOpening;
    if (edge.type == "gap") return FlowLaw::Gap;
    if (edge.type == "fan") return FlowLaw::Fan;
    if (edge.type == "pressure_loss") return FlowLaw::PressureLoss;
    return FlowLaw::Unknown;
}

// Identically zero for every pressure difference at the current command.
// An operating fan at its shutoff point still has a pressure curve.
inline bool identicallyZeroFlow(const EdgeProperties& edge) {
    const auto law = resolveFlowLaw(edge);
    return law == FlowLaw::Disabled ||
           (law == FlowLaw::FixedVolume && edge.current_vol == 0.) ||
           (law == FlowLaw::Fan && edge.q_max == 0. && edge.q1 == 0.);
}

} // namespace FlowCalculation
