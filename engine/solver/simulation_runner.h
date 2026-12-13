#pragma once

#include "simulation_metrics.h"
#include "vtsim_solver.h"
#include "vtsimnx_solver_timing.h"

#include <ostream>

class VentilationNetwork;
class ThermalNetwork;
class HumidityNetwork;
class ContaminantNetwork;
class AirconController;

// シミュレーションのタイムステップループを実行
void runSimulation(VentilationNetwork& ventNetwork,
                   ThermalNetwork& thermalNetwork,
                   HumidityNetwork& humidityNetwork,
                   ContaminantNetwork& contaminantNetwork,
                   AirconController& airconController,
                   const SimulationConstants& constants,
                   TimestepResult& timestepResultOut,
                   std::ostream& logs,
                   TimingList& timings,
                   const std::string& meta,
                   simulation::TimestepSolveMetrics* metrics = nullptr,
                   long simulationTimestepIndex = 0);
