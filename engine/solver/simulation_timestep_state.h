#pragma once

#include "simulation_data_profile.h"

#include "simulation_metrics.h"
#include "types/results_types.h"
#include "core/auto_hvac.h"
#include "simulation_runner_helpers.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "vtsimnx_solver_timing.h"

#include <ostream>
#include <string>
#include <vector>

class ContaminantNetwork;
class AirconController;

namespace simulation {

// 時系列は構築済みの各グラフが所有する。更新側は入力パーサーへの参照を保持しない。
// ステップをまたぐ状態の更新: 時変プロパティの反映と、熱容量ノードへの前ステップ温度の受け渡し。
class TimestepStateUpdater {
public:
    // ネットワーク構築後に作る。熱容量ノードと参照ノードの対応をここで固定する。
    TimestepStateUpdater(const ThermalNetwork& thermalNetwork,
                         const SimulationConstants& constants);

    coupled_solver::AutoHvac selector;
    TimestepResult resultScratch;  // 計算ごとに所有し、確定後にだけ出力と交換する。

    // ステップ先頭: 当該インデックスの時変プロパティを反映し、熱容量ノードへ前ステップ温度を渡す。
    void applyTimestepInputs(VentilationNetwork& ventNetwork,
                             ThermalNetwork& thermalNetwork,
                             long timestepIndex,
                             std::ostream& logs,
                             bool verbose);

    // ステップ末: 確定した温度を次ステップの熱容量ノード用に保持する。
    void retainTemperatures(const ThermalNetwork& thermalNetwork);

private:
    bool temperatureCalc_ = false;
    std::vector<Vertex> capacityVertices_;
    std::vector<Vertex> capacityRefVertices_;
    std::vector<double> prevTempByVertex_;
    bool havePrevTemps_ = false;
};

// 1 タイムステップを進める: 時変入力の反映、空調の初期状態、連成計算、確定温度の保持。
// ステップの診断と集計は runMetrics に加える（例外時も診断は残す）。
void advanceTimestep(TimestepStateUpdater& state,
                     VentilationNetwork& ventNetwork,
                     ThermalNetwork& thermalNetwork,
                     HumidityNetwork& humidityNetwork,
                     ContaminantNetwork& contaminantNetwork,
                     AirconController& airconController,
                     const SimulationConstants& constants,
                     long timestepIndex,
                     TimestepResult& timestepResult,
                     std::ostream& logs,
                     TimingList& timings,
                     const std::string& stepMeta,
                     TimestepSolveMetrics& runMetrics);

namespace detail {

struct TimestepInitialState {
    std::vector<double> humidityX; // xPrev
    std::vector<double> moistureW; // wPrev

    // W is always the previous timestep's history. Coupled solves retain the
    // current X iterate and read the storage reference from humidityX directly.
    void restoreMoisture(Graph& graph, VentilationNetwork& vent, bool coupled) const {
        data_profile::Timer timer(data_profile::Phase::StateRestore);
        for (auto v : graph.vertices()) {
            if (!coupled && v < humidityX.size() && humiditySolveNode(graph[v]))
                vent.syncHumidity(graph[v], humidityX[v]);
            if (v < moistureW.size()) graph[v].current_w = moistureW[v];
        }
    }
};

struct CouplingSnapshot {
    std::vector<double> pressure;
    std::vector<double> temperature;
    HumiditySnapshot humidity;
};

struct SharedNodeStateArgs {
    Graph& nodeGraph;
    ConstNodeStateView nodeState;
};

inline SharedNodeStateArgs makeSharedNodeStateArgs(ThermalNetwork& thermalNetwork) {
    return SharedNodeStateArgs{
        thermalNetwork.getGraph(),
        static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView(),
    };
}

inline TimestepInitialState captureTimestepInitialState(ThermalNetwork& thermalNetwork,
                                                        bool humidityCalc) {
    data_profile::Timer dataTimer(data_profile::Phase::StateCapture);
    TimestepInitialState initial;
    if (humidityCalc) {
        captureInitialMoisture(thermalNetwork.getGraph(), initial.humidityX, initial.moistureW);
    }
    return initial;
}

inline void captureCouplingPrevState(CouplingSnapshot& snap,
                                     VentilationNetwork& ventNetwork,
                                     ThermalNetwork& thermalNetwork,
                                     const SimulationConstants& constants,
                                     bool humidityActive) {
    data_profile::Timer dataTimer(data_profile::Phase::StateCapture);
    if (constants.pressureCalc) {
        ventNetwork.capturePressureValues(snap.pressure);
    }
    if (humidityActive) {
        captureHumidity(thermalNetwork.getGraph(), snap.humidity,
                        constants.ventilationMoistDensity && constants.pressureCalc,
                        constants.temperatureCalc ? &snap.temperature : nullptr);
    } else if (constants.temperatureCalc) {
        capturePrevTempsByVertex(thermalNetwork.getGraph(), snap.temperature);
    }
}

} // namespace detail
} // namespace simulation
