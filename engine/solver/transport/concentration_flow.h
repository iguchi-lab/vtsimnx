#pragma once

#include "core/ventilation/air_density.h"
#include "core/ventilation/flow_law.h"
#include "core/ventilation/pressure_solver.h"

namespace transport {

// The same signed transport flow is used for the balance and its output.
// For mixing ratios use m_da/rho0, matching humidity's dry-air basis.
// Actual volume concentrations instead use the upstream actual volume;
// prescribed flows in mass mode are reference-air volumes.
inline double concentrationFlow(const EdgeProperties& edge, double upstreamT, double upstreamX,
                                const SimulationConstants& constants) {
    if (!constants.ventilationMassBalance) return edge.flow_rate;
    if (constants.concentrationMixingRatio)
        return edge.flow_rate * edge.advection_density_ratio;
    if (FlowCalculation::isFixedVolumeFlowEdge(edge))
        return edge.flow_rate * PhysicalConstants::DENSITY_DRY_AIR / ventilation::dryDensity(upstreamT, upstreamX, constants.ventilationMoistDensity);
    return edge.flow_rate;
}

} // namespace transport
