#pragma once

#include "flow_calculation.h"

namespace FlowJacobianCommon {
// dQ/d(dp), where Q is volume flow in m³/s. Use the same curve evaluator
// as the residual, so each piece and density convention have one definition.
inline double calculateJacobian(double dp, const EdgeProperties& edge,
                                FlowCalculation::FlowLaw law,
                                double density = archenv::DENSITY_DRY_AIR) {
    return FlowCalculation::evaluateFlow<true>(dp, edge, law, density).derivative;
}

inline double calculateJacobian(double dp, const EdgeProperties& edge) {
    return calculateJacobian(dp, edge, FlowCalculation::resolveFlowLaw(edge));
}
} // namespace FlowJacobianCommon
