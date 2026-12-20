#include "simulation_data_profile.h"
#include "simulation_timestep_result.h"

#include "aircon/aircon_controller.h"
#include "hrv/hrv_controller.h"
#include "network/contaminant_network.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_runner_helpers.h"

void buildTimestepResult(const SimulationConstants& constants,
                         VentilationNetwork& ventNetwork,
                         ThermalNetwork& thermalNetwork,
                         HumidityNetwork& humidityNetwork,
                         ContaminantNetwork& contaminantNetwork,
                         AirconController& airconController,
                         const FlowRateMap& flowRates,
                         std::ostream& logs,
                         TimestepResult& timestepResult,
                         long stepIndex) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::Collect);
    using simulation::detail::convertDoublesToF32;

    timestepResult.clearForReuse();
    if (constants.humidityCalc || constants.concentrationCalc) {
        ventNetwork.syncTransportState(static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView());
    }

    // 圧力を解かない固定流量の回路でも風量は出力する。
    if (constants.pressureCalc || constants.temperatureCalc || constants.humidityCalc || constants.concentrationCalc) {
        ventNetwork.collectVentilationSeries(timestepResult, constants.pressureCalc, constants.ventilationMassBalance);
    }

    if (constants.temperatureCalc) {
        thermalNetwork.collectThermalSeries(timestepResult);

        const AirconController::OutputTrace trace{&logs, stepIndex};
        const auto heat = airconController.collectHeatOutputs(thermalNetwork, flowRates, trace);
        convertDoublesToF32(timestepResult.airconSensibleHeat, heat.sensible);
        convertDoublesToF32(timestepResult.airconLatentHeat, heat.latent);
        convertDoublesToF32(timestepResult.airconReheat, heat.reheat);
        const auto room = airconController.collectRoomOutputs(thermalNetwork, trace);
        convertDoublesToF32(timestepResult.airconRoomRH, room.relativeHumidity);
        convertDoublesToF32(timestepResult.airconHumidityUnmet, room.humidityUnmet);
        convertDoublesToF32(timestepResult.airconTemperatureUnmet, room.temperatureUnmet);
        const auto power = airconController.collectPowerOutputs(thermalNetwork, flowRates, logs);
        convertDoublesToF32(timestepResult.airconPower, power.powerW);
        convertDoublesToF32(timestepResult.airconCOP, power.cop);
        convertDoublesToF32(timestepResult.hrvSensibleHeat,
                            hrv::collectSensibleRecoveredW(thermalNetwork, ventNetwork));
        convertDoublesToF32(timestepResult.hrvLatentHeat,
                            hrv::collectLatentRecoveredW(thermalNetwork, ventNetwork));
    }

    if (constants.humidityCalc) {
        convertDoublesToF32(
            timestepResult.humidityX,
            humidityNetwork.collectOutputValues(static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView()));
        convertDoublesToF32(
            timestepResult.humidityFlux,
            ventNetwork.collectHumidityFluxValues());
    }
    if (constants.concentrationCalc) {
        convertDoublesToF32(
            timestepResult.concentrationC,
            contaminantNetwork.collectOutputValues(static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView()));
        convertDoublesToF32(
            timestepResult.concentrationFlux,
            ventNetwork.collectConcentrationFluxValues(constants,
                static_cast<const ThermalNetwork&>(thermalNetwork).nodeStateView()));
    }
}
