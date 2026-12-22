#include "simulation_data_profile.h"
#include "simulation_coupled_step.h"

#include "core/thermal/thermal_solver_linear_direct.h"
#include "core/ventilation/passive_dead_end_reduction.h"
#include "core/ventilation/wind_pressure_continuation.h"
#include "hrv/hrv_controller.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_error.h"
#include "utils/utils.h"

#include <algorithm>
#include <chrono>
#include <memory>

CoupledStepData performCoupledStepCalculation(VentilationNetwork& ventNetwork,
                                              ThermalNetwork& thermalNetwork,
                                              const SimulationConstants& constants,
                                              std::ostream& logs,
                                              TimingList& timings,
                                              const std::string& meta,
                                              simulation::TimestepSolveMetrics* metrics,
                                              bool refinePressure) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::PressureThermal);
    const bool logEnabled = (constants.logVerbosity > 0);
    CoupledStepData step;

    if (constants.pressureCalc && constants.temperatureCalc)
        throw std::runtime_error("PTX_ONLY reason=sequential_entry " + meta);
    // 換気計算
    if (constants.pressureCalc) {
        // 行き止まり除去の前に固定圧境界を識別する（葉の calc_p=false 化を風圧と混同しない）。
        const auto windKeys = ventilation::identifyWindPressureNodes(
            ventNetwork.getGraph(), constants.windPressureNodes, logs);
        ventilation::PassiveDeadEndReduction reduction(ventNetwork.getGraph());
        std::unique_ptr<ScopedLogSection> pressureScope;
        if (logEnabled) pressureScope = std::make_unique<ScopedLogSection>(logs, "圧力計算");
        PressureSolveResult pressureResult;
        {
            ScopedTimer timer(timings, "pressure_solve_iteration", meta);
            const auto t0 = std::chrono::steady_clock::now();
            pressureResult = ventilation::solvePressureWithWindContinuation(
                ventNetwork, constants, logs, refinePressure, windKeys, metrics);
            if (metrics) {
                const auto t1 = std::chrono::steady_clock::now();
                metrics->pressureMs +=
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        }
        reduction.expand(
            pressureResult,
            constants.ventilationTolerance,
            effectiveVentilationBalanceRelativeTolerance(constants));
        if (!pressureResult.accepted && metrics) {
            auto event = ventilation::describePressureCandidate(
                ventNetwork.getGraph(), ventNetwork.getKeyToVertex(), pressureResult,
                "final_rejection");
            event["tolerance_m3_s"] = constants.ventilationTolerance;
            metrics->pressureDiagnostics.record(std::move(event));
        }
        // 不採用解はグラフへ反映せず、熱計算にも進まない（ThermalNotConverged で隠さない）
        if (!pressureResult.accepted) {
            ventNetwork.setLastPressureConverged(false);
            throw simulation::Error(
                simulation::ErrorCode::PressureNotConverged,
                std::string("Pressure solver did not accept solution during coupled step (method=") +
                    (pressureResult.method.empty() ? "none" : pressureResult.method) + ")");
        }
        ventNetwork.applySolveResults(pressureResult);
        step.pressureMap = std::move(pressureResult.pressures);
        step.flowRates = std::move(pressureResult.flows);
        step.flowBalance = std::move(pressureResult.balances);
    }

    // 熱交換は受理された圧力・質量流量から更新する。熱・湿気の
    // 回路はこの同じ境界を使う。次の圧力反復が更新温度を受け取る。
    if (constants.temperatureCalc || constants.humidityCalc) {
        hrv::updateSupplyBoundaries(thermalNetwork, ventNetwork, constants.moistEnthalpyEnabled,
                                    logs, constants.logVerbosity);
        if (constants.pressureCalc && !constants.temperatureCalc)
            ventNetwork.syncTemperaturesFromThermalNetwork(thermalNetwork);
    }

    // 熱計算
    if (constants.temperatureCalc) {
        // pressureCalc=false の場合でも fixed_flow 等で flow_rate が入るため、移流用に同期する
        // pressureCalc=true の場合も換気計算結果を熱回路網に同期する
        thermalNetwork.syncFlowRatesFromVentilationNetwork(ventNetwork);
        // 熱流の内訳は採用状態の validateCurrentState で一度だけ確定する（反復中は収支のみ）
        thermalNetwork.setDeferHeatBreakdown(true);
        std::unique_ptr<ScopedLogSection> thermalScope;
        if (logEnabled) thermalScope = std::make_unique<ScopedLogSection>(logs, "熱計算");
        {
            ScopedTimer timer(timings, "thermal_solve_iteration", meta);
            const auto statsBefore =
                ThermalSolverLinearDirect::getDirectTCacheStats(thermalNetwork.directTContext());
            const auto t0 = std::chrono::steady_clock::now();
            thermalNetwork.solveTemperature(constants, logs);
            if (metrics) {
                const auto t1 = std::chrono::steady_clock::now();
                metrics->thermalMs +=
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                const auto statsAfter =
                    ThermalSolverLinearDirect::getDirectTCacheStats(thermalNetwork.directTContext());
                metrics->thermalRhsOnlyBuilds +=
                    static_cast<std::size_t>(statsAfter.rhsOnlyBuild - statsBefore.rhsOnlyBuild);
                metrics->thermalFullBuilds +=
                    static_cast<std::size_t>(statsAfter.fullBuild - statsBefore.fullBuild);
            }
        }
        // 内側連成を古い温度で続けないよう、熱ソルバ失敗/未収束はここで打ち切る。
        if (!thermalNetwork.getLastThermalConverged()) {
            throw simulation::Error(
                simulation::ErrorCode::ThermalNotConverged,
                std::string("Thermal solver did not converge during coupled step (method=") +
                    thermalNetwork.getLastThermalMethod() + ")");
        }

        // pressureCalc=false の場合、換気側で温度（密度）を参照する計算が走らないため更新不要
        if (constants.pressureCalc) {
            ventNetwork.syncTemperaturesFromThermalNetwork(thermalNetwork);
        }
    }

    return step;
}
