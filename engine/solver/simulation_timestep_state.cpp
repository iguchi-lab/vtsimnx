#include "core/coupling_options.h"
#include "simulation_data_profile.h"
#include "simulation_timestep_state.h"
#include "core/dry_coupling.h"

#include "aircon/aircon_controller.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_network_utils.h"
#include "simulation_runner.h"
#include "simulation_context.h"
#include <utility>
#include "utils/utils.h"

#include <boost/range/iterator_range.hpp>

#include <chrono>
#include <iomanip>
#include <sstream>

namespace simulation {
namespace {

void appendTimestepDiagnostics(TimestepSolveMetrics& runMetrics,
                               const TimestepSolveMetrics& stepMetrics,
                               long timestepIndex) {
    const auto timestep = static_cast<std::size_t>(timestepIndex + 1);
    runMetrics.pressureDiagnostics.appendTimestep(stepMetrics.pressureDiagnostics, timestep);
    runMetrics.timestepRetryDiagnostics.appendTimestep(stepMetrics.timestepRetryDiagnostics, timestep);
}

void accumulateTimestepMetrics(TimestepSolveMetrics& runMetrics, const TimestepSolveMetrics& stepMetrics,
                               std::size_t timestep) {
    if (!stepMetrics.roomCondensation.is_null()) {
        auto append = [timestep](nlohmann::json& run, const nlohmann::json& step) {
            if (run.is_null()) run = nlohmann::json::array();
            for (auto event : step) {
                event["step"] = timestep;
                run.push_back(std::move(event));
            }
        };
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
    runMetrics.stopTrialSteps += stepMetrics.stopTrialSteps;
    runMetrics.stopTrialIterations += stepMetrics.stopTrialIterations;
    runMetrics.stopTrialMainIterations += stepMetrics.stopTrialMainIterations;
    runMetrics.stopTrialMs += stepMetrics.stopTrialMs;
    runMetrics.stopTrialMainMs += stepMetrics.stopTrialMainMs;
    runMetrics.pressureSolveCalls += stepMetrics.pressureSolveCalls;
    runMetrics.pressureCeresIterations += stepMetrics.pressureCeresIterations;
    runMetrics.pressureFallbackCount += stepMetrics.pressureFallbackCount;
    runMetrics.pressureCeresCalls += stepMetrics.pressureCeresCalls;
    runMetrics.pressureCeresRefinement += stepMetrics.pressureCeresRefinement;
    runMetrics.pressureCeresAfterNewton += stepMetrics.pressureCeresAfterNewton;
    runMetrics.pressureCeresOther += stepMetrics.pressureCeresOther;
    runMetrics.pressureNewtonAccepted += stepMetrics.pressureNewtonAccepted;
    runMetrics.pressureNewtonToCeres += stepMetrics.pressureNewtonToCeres;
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
    const size_t vCount = static_cast<size_t>(boost::num_vertices(thermalGraph));
    prevTempByVertex_.assign(vCount, 0.0);
    capacityVertices_.reserve(vCount / 8 + 1);
    capacityRefVertices_.reserve(vCount / 8 + 1);
    const auto& keyToVertex = thermalNetwork.getKeyToVertex();
    for (auto v : boost::make_iterator_range(boost::vertices(thermalGraph))) {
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
        using State = beta_coupling::AutoHvac::State;
        const beta_coupling::TrialMode mode(airconController.getAirconKeys().empty()
            ? coupling_options::requestedMode()
            : beta_coupling::selectedMode(ventNetwork, thermalNetwork, constants));
        const bool automatic = mode.automatic();
        const bool eligible = automatic && constants.pressureCalc && constants.temperatureCalc &&
                              !constants.moistEnthalpyEnabled;
        State bucket = State::Idle;
        bool oppositeStart = false;
        if (eligible) {
            for (const auto& key : airconController.getAirconKeys()) {
                const auto& unit = thermalNetwork.getNode(key);
                if (!unit.on) continue;
                if (aircon::airflow::isDuctCentralModel(unit)) { bucket = State::Duct; break; }
                bucket = bucket == State::Idle ? State::Single : State::Multiple;
                // A scheduled start presets ON even when the room is already
                // on the opposite side of the setpoint. Route the whole step
                // to ordinary control, without changing the ON/OFF decision.
                double room = 0.;
                if (unit.model == "RAC" && unit.in_node == unit.set_node &&
                    unit.control_mode == AirconControlMode::TemperaturePriority &&
                    aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, unit.set_node, room)) {
                    const double delta = room - unit.current_pre_temp;
                    const double tol = effectiveAirconTemperatureToleranceK(constants);
                    if ((unit.current_mode == AirconRequestedMode::Heating && delta > tol) ||
                        (unit.current_mode == AirconRequestedMode::Cooling && delta < -tol))
                        oppositeStart = true;
                }
            }
        }
        const bool ductNewton = bucket == State::Duct && aircon::airflow::ductNewtonEnabled();
        const bool selected = eligible && !oppositeStart && state.selector.choose(bucket, ductNewton);
        stepMetrics.autoNewton = selected;
        try {
            Context ctx{ventNetwork, thermalNetwork, humidityNetwork, contaminantNetwork,
                        airconController, constants, logs, timings, stepMeta, &stepMetrics, timestepIndex};
            detail::solveIntoScratch(ctx, state.resultScratch);
        } catch (...) {
            appendTimestepDiagnostics(runMetrics, stepMetrics, timestepIndex);
            throw;
        }
        appendTimestepDiagnostics(runMetrics, stepMetrics, timestepIndex);
        if (automatic) {
            if (eligible) state.selector.observe(bucket, stepMetrics.autoAttempted, stepMetrics.autoSolved);
            // Exactly one outcome per completed timestep. No unbounded per-step log.
            const char* outcome = "ineligible";
            if (eligible) {
                if (bucket == State::Duct && !ductNewton) outcome = "duct_sequential";
                else if (oppositeStart) outcome = "rac_opposite_start";
                else if (!selected) outcome = "cooldown";
                else if (!stepMetrics.autoAttempted) outcome = "not_attempted";
                else if (stepMetrics.autoSolved) outcome = "accepted";
                else outcome = stepMetrics.autoRejection ? stepMetrics.autoRejection : "unknown_rejection";
            }
            runMetrics.recordAutoStep(eligible ? beta_coupling::AutoHvac::name(bucket) : "excluded", outcome);
            ++runMetrics.autoSteps;
            runMetrics.autoSelected += selected;
            runMetrics.autoTrials += stepMetrics.autoAttempted;
            runMetrics.autoAccepted += stepMetrics.autoSolved;
        }
        accumulateTimestepMetrics(runMetrics, stepMetrics, static_cast<std::size_t>(timestepIndex + 1));
    }
    airconController.endOnOffDurationTimestep(thermalNetwork);

    state.retainTemperatures(thermalNetwork);
    std::swap(timestepResult, state.resultScratch);
}

} // namespace simulation
