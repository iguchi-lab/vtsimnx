#pragma once

#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_flow_eval.h"

#include "core/ventilation/pressure_search_summary.h"

#include <functional>
#include <iosfwd>
#include <string>

class VentilationNetwork;
#include "core/ventilation/pressure_newton.h"

// Native primary pressure search.
class PressureSearch {
public:
    using SolverSetup = PressureSolverSetup;

    PressureSearch(VentilationNetwork& network, std::ostream& logFile);

    void searchPrimaryPressure(const SimulationConstants& constants,
                               const ventilation::PressureNewtonProblem& problem,
                               ventilation::PressureSearchSummary& summary,
                               SolverSetup& setup,
                               double massBalanceMaxAbs,
                               bool refineForCoupling,
                               ventilation::PressureNewtonCache* cache);

private:
    VentilationNetwork& network_;
    std::ostream& logFile_;
    PressureFlowEval flowEval_;
};
