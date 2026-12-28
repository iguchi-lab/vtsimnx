#include "simulation_data_profile.h"
#include "simulation_metrics.h"
#include "simulation_timestep_result.h"

#include "aircon/aircon_controller.h"
#include "hrv/hrv_controller.h"
#include "network/contaminant_network.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "output_series.h"

#include <algorithm>
#include <initializer_list>

void buildTimestepResult(const SimulationConstants& constants,
                         VentilationNetwork& ventNetwork,
                         ThermalNetwork& thermalNetwork,
                         HumidityNetwork& humidityNetwork,
                         ContaminantNetwork& contaminantNetwork,
                         AirconController& airconController,
                         const FlowRateMap& flowRates,
                         std::ostream& logs,
                         TimestepResult& timestepResult,
                         long stepIndex,
                         simulation::TimestepSolveMetrics* metrics) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::Collect);
    using simulation::detail::collectSeries;
    using simulation::detail::OutputField;
    const auto* selection = constants.outputSelection;
    const auto wants = [&](OutputField field) { return !selection || selection->wants(field); };
    // A detailed log needs every group, even if its columns are omitted.
    const auto needsGroup = [&](std::initializer_list<OutputField> fields) {
        return constants.logVerbosity >= 2 || std::any_of(fields.begin(), fields.end(), wants);
    };
    const auto store = [&](OutputField field, const std::vector<double>& values) {
        collectSeries(timestepResult, field, selection, values.size(),
                      [&](std::size_t i) { return values[i]; });
    };

    timestepResult.clearForReuse();
    const bool transport = constants.humidityCalc || constants.concentrationCalc;
    if (transport) {
        ventNetwork.syncTransportState(static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView());
    }

    // 圧力を解かない固定流量の回路でも風量は出力する。
    if (constants.pressureCalc || constants.temperatureCalc || transport) {
        ventNetwork.collectVentilationSeries(timestepResult, constants.pressureCalc, constants.ventilationMassBalance, selection);
    }

    if (constants.temperatureCalc) {
        thermalNetwork.collectThermalSeries(timestepResult, selection);

        if (wants(&TimestepResult::airconOperatingMode)) {
            const auto& keys = airconController.getAirconKeys();
            collectSeries(timestepResult, &TimestepResult::airconOperatingMode, selection, keys.size(),
                [&](std::size_t i) {
                    const auto& unit = thermalNetwork.getNode(keys[i]);
                    if (!unit.on) return 0.;
                    if (unit.current_mode == AirconRequestedMode::Auto)
                        return unit.required_heat_w < 0. ? 2. : 1.;
                    return static_cast<double>(unit.current_mode);
                });
        }
        const AirconController::OutputTrace trace{&logs, stepIndex};
        if (needsGroup({&TimestepResult::airconSensibleHeat, &TimestepResult::airconLatentHeat,
                        &TimestepResult::airconReheat})) {
            const auto heat = airconController.collectHeatOutputs(thermalNetwork, flowRates, trace);
            store(&TimestepResult::airconSensibleHeat, heat.sensible);
            store(&TimestepResult::airconLatentHeat, heat.latent);
            store(&TimestepResult::airconReheat, heat.reheat);
        }
        if (needsGroup({&TimestepResult::airconRoomRH, &TimestepResult::airconHumidityUnmet,
                        &TimestepResult::airconTemperatureUnmet})) {
            const auto room = airconController.collectRoomOutputs(thermalNetwork, trace);
            store(&TimestepResult::airconRoomRH, room.relativeHumidity);
            store(&TimestepResult::airconHumidityUnmet, room.humidityUnmet);
            store(&TimestepResult::airconTemperatureUnmet, room.temperatureUnmet);
        }
        if (needsGroup({&TimestepResult::airconPower, &TimestepResult::airconCOP})) {
            const auto power = airconController.collectPowerOutputs(thermalNetwork, flowRates, logs);
            store(&TimestepResult::airconPower, power.powerW);
            store(&TimestepResult::airconCOP, power.cop);
            if (metrics) metrics->recordRatedCopEstimates(
                airconController.getAirconKeys(), power.ratedCopEstimateW, constants.timestep);
        }
        if (wants(&TimestepResult::hrvSensibleHeat))
            store(&TimestepResult::hrvSensibleHeat, hrv::collectSensibleRecoveredW(thermalNetwork, ventNetwork));
        if (wants(&TimestepResult::hrvLatentHeat))
            store(&TimestepResult::hrvLatentHeat, hrv::collectLatentRecoveredW(thermalNetwork, ventNetwork));
    }

    if (transport) {
        const auto state = static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView();
        const auto edges = ventNetwork.getFlowRateKeys().size();
        if (constants.humidityCalc) {
            const auto& nodes = humidityNetwork.outputVertices(state);
            collectSeries(timestepResult, &TimestepResult::humidityX, selection, nodes.size(),
                          [&](std::size_t i) { return state.graph[nodes[i]].current_x; });
            collectSeries(timestepResult, &TimestepResult::humidityFlux, selection, edges,
                          [&](std::size_t i) { return ventNetwork.humidityFluxAt(i); });
        }
        if (constants.concentrationCalc) {
            const auto& nodes = contaminantNetwork.outputVertices(state);
            collectSeries(timestepResult, &TimestepResult::concentrationC, selection, nodes.size(),
                          [&](std::size_t i) { return state.graph[nodes[i]].current_c; });
            collectSeries(timestepResult, &TimestepResult::concentrationFlux, selection, edges,
                          [&](std::size_t i) { return ventNetwork.concentrationFluxAt(i, constants, state); });
        }
    }
}
