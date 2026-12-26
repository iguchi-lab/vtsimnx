#include "simulation_error.h"
#include "network/humidity_network.h"
#include "aircon/aircon_controller.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_tolerances.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_saturation.h"

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "archenv/include/archenv.h"
#include "core/thermal/thermal_moist_air.h"
#include "utils/utils.h"
#include "acmodel/acmodel.h"
#include "acmodel/duct_central_model.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace {
bool validCoolingHumidity(ThermalNetwork& thermalNetwork, const VertexProperties& node,
                          const aircon::latent::LatentProcessResult& loads,
                          double humidityAbsTol, std::ostream& logs) {
    const auto& key = node.key;
    if (!aircon::latent::unsaturatedBeforeAndAfterSerialization(node.current_t, node.current_x) ||
        ((loads.condensationRateKgPerS > 0.0) &&
         aircon::latent::supplyHumidityNeedsUpdate(node, loads, humidityAbsTol))) {
        writeDomainLog(logs, "受入検査", "空調吹出湿度未達: aircon=" + key);
        return false;
    }
    for (const auto& outletKey : aircon::network_utils::supplyOutletKeys(thermalNetwork, node)) {
        const auto& discharge = thermalNetwork.getNode(outletKey);
        if (!aircon::latent::unsaturatedBeforeAndAfterSerialization(
                discharge.current_t, discharge.current_x)) {
            std::ostringstream detail;
            detail << std::setprecision(17) << "空調出口湿度未達: outlet=" << outletKey
                   << ", x=" << discharge.current_x << ", T=" << discharge.current_t
                   << ", supply_x=" << node.current_x;
            writeDomainLog(logs, "受入検査", detail.str());
            return false;
        }
    }
    return true;
}
} // namespace

bool AirconController::checkAcceptedState(ThermalNetwork& thermalNetwork,
                                          const FlowRateMap& flowRates,
                                          std::optional<double> humidityAbsTol,
                                          std::ostream& logs) const {
    // A humidity retry on any unit takes precedence over capacity errors.
    // Keep the first error until all units have passed their humidity check.
    std::string capacityError;
    for (const auto& key : getAirconKeys()) {
        const auto& node = thermalNetwork.getNode(key);
        if (!node.on) continue;
        if (aircon::humidity_control::idealRoomLoad(node)) continue;
        const auto context = prepareRuntimeContext(key, thermalNetwork, node, flowRates);
        const auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity,
            context.airFlowRate, node, moistEnthalpyEnabled_);
        if (humidityAbsTol && context.operationMode == OperationMode::Cooling &&
            !validCoolingHumidity(thermalNetwork, node, loads, *humidityAbsTol, logs)) return false;
        if (!capacityError.empty()) continue;
        const double total = aircon::latent::totalHeatCapacity(loads);
        std::string source;
        const auto maximum = aircon::capacity::resolveMaxHeatCapacity(node, context.operationMode, source);
        if (!std::isfinite(total) ||
            (maximum && aircon::capacity::physicalCapacityExceedsLimit(total, *maximum))) {
            capacityError = "Accepted-state capacity constraint failed: aircon=" + key +
                ", Q=" + std::to_string(total) + ", Qmax=" +
                (maximum ? std::to_string(*maximum) : "unset");
        } else if ((aircon::humidity_control::enabled(node) || aircon::latent::usesPhysicalCoil(node)) &&
            context.operationMode == OperationMode::Cooling && loads.sensibleHeatCapacity > 1.0 &&
            context.validData.indoorTemp > node.min_coil_temperature &&
            loads.coilTemp < node.min_coil_temperature - aircon::tol::kTempSearchK) {
            capacityError = "Accepted-state coil temperature below limit: aircon=" + key;
        }
    }
    if (!capacityError.empty())
        throw simulation::Error(simulation::ErrorCode::CapacityConstraintUnresolved, capacityError);
    return true;
}
