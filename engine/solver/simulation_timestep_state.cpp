#include "core/humidity/humidity_coupling.h"
#include "network/humidity_network.h"
#include <ctime>
#include "core/people.h"
#include "core/coupling_options.h"
#include "simulation_data_profile.h"
#include "simulation_timestep_state.h"
#include "core/coupled_solver.h"

#include "aircon/aircon_controller.h"
#include "aircon/aircon_airflow.h"
#include "aircon/hvac_options.h"
#include "simulation_runner.h"
#include "simulation_context.h"
#include <utility>
#include "utils/utils.h"

#include <chrono>
#include <iomanip>
#include <optional>
#include <sstream>

namespace simulation {
namespace {

enum class Bucket { Idle, Single, Multiple, Duct };
const char* bucketName(Bucket bucket) {
    switch (bucket) {
        case Bucket::Idle: return "idle";
        case Bucket::Single: return "single";
        case Bucket::Multiple: return "multiple";
        case Bucket::Duct: return "duct";
    }
    return "unknown";
}

// The preset determines the diagnostic bucket, not future solver eligibility.
struct AutomaticSelection {
    std::optional<Bucket> bucket;
    const char* skipped;

    void finish(const AutomaticTrial& trial, bool coupled,
                TimestepSolveMetrics& run) const {
        run.autoFinal.record(coupled);
        run.autoSelected += skipped == nullptr;
        run.autoTrials += trial.attempted();
        run.autoAccepted += trial.accepted();
        run.recordAutoStep(bucket ? bucketName(*bucket) : "excluded", skipped ? skipped : trial.outcome());
    }
};

std::optional<AutomaticSelection> selectAutomaticTrial(Context& ctx) {
    const auto& keys = ctx.aircon.getAirconKeys();
    const auto& constants = ctx.constants;
    const coupled_solver::TrialMode mode(keys.empty() ? coupling_options::requestedMode()
        : coupled_solver::selectedMode(ctx.ventilation, ctx.thermal, constants));
    if (!mode.automatic()) return std::nullopt;
    if (!constants.pressureCalc || !constants.temperatureCalc || constants.moistEnthalpyEnabled)
        return AutomaticSelection{std::nullopt, "ineligible"};

    Bucket bucket = Bucket::Idle;
    for (const auto& key : keys) {
        const auto& unit = ctx.thermal.getNode(key);
        if (!unit.on) continue;
        if (aircon::airflow::isDuctCentralModel(unit)) { bucket = Bucket::Duct; break; }
        bucket = bucket == Bucket::Idle ? Bucket::Single : Bucket::Multiple;
    }
    // A failure on a previous timestep is not evidence against the current
    // physical problem. Always offer the same trial for an eligible state.
    if (bucket == Bucket::Duct && !aircon::DuctOptions{}.useNewton)
        return AutomaticSelection{bucket, "duct_sequential"};
    ctx.automatic.state = AutomaticTrial::State::Ready;
    return AutomaticSelection{bucket, nullptr};
}

void appendTimestepDiagnostics(TimestepSolveMetrics& runMetrics,
                               const TimestepSolveMetrics& stepMetrics,
                               long timestepIndex) {
    const auto timestep = static_cast<std::size_t>(timestepIndex + 1);
    runMetrics.pressureDiagnostics.appendTimestep(stepMetrics.pressureDiagnostics, timestep);
    runMetrics.timestepRetryDiagnostics.appendTimestep(stepMetrics.timestepRetryDiagnostics, timestep);
}

void accumulateTimestepMetrics(TimestepSolveMetrics& runMetrics, const TimestepSolveMetrics& stepMetrics,
                               std::size_t timestep) {
    const auto append = [timestep](nlohmann::json& run, const nlohmann::json& step) {
        if (run.is_null()) run = nlohmann::json::array();
        for (auto event : step) {
            event["step"] = timestep;
            run.push_back(std::move(event));
        }
    };
    if (!stepMetrics.ratedCopEstimates.is_null())
        append(runMetrics.ratedCopEstimates, stepMetrics.ratedCopEstimates);
    if (!stepMetrics.roomCondensation.is_null()) {
        runMetrics.roomCondensationCorrections += stepMetrics.roomCondensationCorrections;
        append(runMetrics.roomCondensation, stepMetrics.roomCondensation);
        append(runMetrics.surfaceCondensation, stepMetrics.surfaceCondensation);
        append(runMetrics.surfaceFrostUnmodeled, stepMetrics.surfaceFrostUnmodeled);
    }
    if (stepMetrics.airconProfile) {
        if (!runMetrics.airconProfile) runMetrics.airconProfile.emplace();
        runMetrics.airconProfile->merge(*stepMetrics.airconProfile, timestep);
    }
    if (stepMetrics.couplingProfile) {
        if (!runMetrics.couplingProfile) runMetrics.couplingProfile.emplace();
        runMetrics.couplingProfile->merge(*stepMetrics.couplingProfile, timestep);
    }
    runMetrics.outerIterations += stepMetrics.outerIterations;
    if (stepMetrics.outerIterationsMax > runMetrics.outerIterationsMax) {
        runMetrics.outerIterationsMax = stepMetrics.outerIterationsMax;
    }
    runMetrics.solveTimesteps += stepMetrics.solveTimesteps;
    runMetrics.outerIterationsGe3 += stepMetrics.outerIterationsGe3;
    runMetrics.coupledIterations += stepMetrics.coupledIterations;
    runMetrics.autoBand.merge(stepMetrics.autoBand);
    runMetrics.pressureSolveCalls += stepMetrics.pressureSolveCalls;
    runMetrics.pressureFallbackCount += stepMetrics.pressureFallbackCount;
    runMetrics.pressureNewtonAccepted += stepMetrics.pressureNewtonAccepted;
    runMetrics.pressureNewtonIterations += stepMetrics.pressureNewtonIterations;
    runMetrics.pressureWindContinuationAttempts += stepMetrics.pressureWindContinuationAttempts;
    runMetrics.pressureWindContinuationAccepted += stepMetrics.pressureWindContinuationAccepted;
    runMetrics.offOutletRetryAccepted += stepMetrics.offOutletRetryAccepted;
    runMetrics.offOutletRetryRejected += stepMetrics.offOutletRetryRejected;
    runMetrics.thermalRhsOnlyBuilds += stepMetrics.thermalRhsOnlyBuilds;
    runMetrics.thermalFullBuilds += stepMetrics.thermalFullBuilds;
    runMetrics.humidityPatternAnalyzes += stepMetrics.humidityPatternAnalyzes;
    runMetrics.humidityFactorizes += stepMetrics.humidityFactorizes;
    runMetrics.humidityRhsOnlySolves += stepMetrics.humidityRhsOnlySolves;
    runMetrics.humiditySolutionReuse += stepMetrics.humiditySolutionReuse;
    runMetrics.airconFlowAdjustRecalc += stepMetrics.airconFlowAdjustRecalc;
    runMetrics.airconOnOffRecalc += stepMetrics.airconOnOffRecalc;
    runMetrics.airconCapacityRecalc += stepMetrics.airconCapacityRecalc;
    runMetrics.airconSupplyHumidityRecalc += stepMetrics.airconSupplyHumidityRecalc;
    runMetrics.airconRecomputeReasonsMask |= stepMetrics.airconRecomputeReasonsMask;
    runMetrics.pressureMs += stepMetrics.pressureMs;
    runMetrics.thermalMs += stepMetrics.thermalMs;
    runMetrics.humidityMs += stepMetrics.humidityMs;
    runMetrics.airconMs += stepMetrics.airconMs;
}

} // namespace

TimestepStateUpdater::TimestepStateUpdater(const ThermalNetwork& thermalNetwork,
                                           const SimulationConstants& constants)
    : temperatureCalc_(constants.temperatureCalc) {
    if (!temperatureCalc_) return;
    // string map を避け、vertex index ベースで保持する
    const auto& thermalGraph = thermalNetwork.getGraph();
    const size_t vCount = static_cast<size_t>(thermalGraph.vertexCount());
    prevTempByVertex_.assign(vCount, 0.0);
    capacityVertices_.reserve(vCount / 8 + 1);
    capacityRefVertices_.reserve(vCount / 8 + 1);
    const auto& keyToVertex = thermalNetwork.getKeyToVertex();
    for (auto v : thermalGraph.vertices()) {
        const auto& nd = thermalGraph[v];
        if (nd.getTypeCode() == VertexProperties::TypeCode::Capacity && !nd.ref_node.empty()) {
            auto it = keyToVertex.find(nd.ref_node);
            if (it != keyToVertex.end()) {
                capacityVertices_.push_back(v);
                capacityRefVertices_.push_back(it->second);
            }
        }
    }
}

void TimestepStateUpdater::applyTimestepInputs(VentilationNetwork& ventNetwork,
                                               ThermalNetwork& thermalNetwork,
                                               long timestepIndex,
                                               std::ostream& logs,
                                               bool verbose) {
    ventNetwork.updatePropertiesForTimestep(timestepIndex);
    thermalNetwork.updatePropertiesForTimestep(timestepIndex);

    if (temperatureCalc_ && havePrevTemps_ && !capacityVertices_.empty()) {
        auto& thermalGraph = thermalNetwork.getGraph();
        for (size_t i = 0; i < capacityVertices_.size(); ++i) {
            thermalGraph[capacityVertices_[i]].current_t =
                prevTempByVertex_[static_cast<size_t>(capacityRefVertices_[i])];
        }
        // 容量ノードは固定ノードなので、温度更新は右辺だけを変える。
        thermalNetwork.notifyChanged(ThermalChange::RhsOnly);
        if (verbose) {
            writeLog(logs, "熱容量ノード温度を更新しました: " + std::to_string(capacityVertices_.size()) + "個");
        }
    }
}

void TimestepStateUpdater::retainTemperatures(const ThermalNetwork& thermalNetwork) {
    if (!temperatureCalc_) return;
    detail::capturePrevTempsByVertex(thermalNetwork.getGraph(), prevTempByVertex_);
    havePrevTemps_ = true;
}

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
                     TimestepSolveMetrics& runMetrics) {
    const bool verboseStepLog = (constants.logVerbosity >= 2);
    {
        // 各ステップの先頭で、当該インデックスの時変プロパティを反映する
        if (verboseStepLog) writeLog(logs, " 時変プロパティ更新中...");
        simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::SeriesUpdate);
        ScopedTimer timer(timings, "parse_timestep_data", stepMeta);
        const auto topoStart =
            verboseStepLog ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        state.applyTimestepInputs(ventNetwork, thermalNetwork, timestepIndex, logs, verboseStepLog);

        if (verboseStepLog) {
            auto topoEnd = std::chrono::steady_clock::now();
            double topoSec = std::chrono::duration_cast<std::chrono::duration<double>>(topoEnd - topoStart).count();
            std::ostringstream oss;
            oss << " トポロジ更新完了 (所要時間: " << std::fixed << std::setprecision(3) << topoSec << "秒)";
            writeLog(logs, oss.str());
        }
    }

    // 時変プロパティ反映後の mode を見て、エアコン初期状態を設定する。
    // （更新前に呼ぶと前ステップの mode を参照してしまう）
    // 最短運転・停止時間や制御間引きがあると OFF からの起動が抑えられるため、予測しない。
    const bool predictStart = constants.temperatureCalc && constants.airconMinOnTimesteps == 0 &&
                              constants.airconMinOffTimesteps == 0 &&
                              constants.airconControlIntervalTimesteps < 2;
    // Capture the previous accepted state before the schedule seeds this trial.
    airconController.beginOnOffDurationTimestep(thermalNetwork);
    airconController.applyPreset(thermalNetwork, logs, predictStart, constants.airconMinOffTimesteps);

    if (constants.pressureCalc || constants.temperatureCalc || constants.humidityCalc ||
        constants.concentrationCalc) {
        ScopedTimer timer(timings, "runSimulation", stepMeta);
        TimestepSolveMetrics stepMetrics;
        Context ctx{ventNetwork, thermalNetwork, humidityNetwork, contaminantNetwork,
                    airconController, constants, logs, timings, stepMeta, &stepMetrics, timestepIndex};
        const people::StepScope sources(thermalNetwork.getGraph(), timestepIndex);
        const auto selection = selectAutomaticTrial(ctx);
        try {
            detail::solveIntoScratch(ctx, state.resultScratch);
        } catch (...) {
            appendTimestepDiagnostics(runMetrics, stepMetrics, timestepIndex);
            throw;
        }
        appendTimestepDiagnostics(runMetrics, stepMetrics, timestepIndex);
        if (constants.temperatureCalc && !airconController.getAirconKeys().empty())
            runMetrics.hvacFinal.record(stepMetrics.lastCoupled);
        if (selection) selection->finish(ctx.automatic, stepMetrics.lastCoupled, runMetrics);
        accumulateTimestepMetrics(runMetrics, stepMetrics, static_cast<std::size_t>(timestepIndex + 1));
    }
    airconController.endOnOffDurationTimestep(thermalNetwork);

    state.retainTemperatures(thermalNetwork);
    std::swap(timestepResult, state.resultScratch);
}

} // namespace simulation
