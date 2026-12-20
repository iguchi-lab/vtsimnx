#pragma once

#include "output/artifact_io.h"
#include "types/results_types.h"
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ArtifactIO {

// Compile once from the first completed step. Later steps reuse the source indices.
class OutputSelection {
    using Field = std::vector<float> TimestepResult::*;
    struct Projection {
        Field field;
        std::size_t width;
        std::vector<std::size_t> indices;
    };
    std::vector<Projection> projections;

public:
    bool active() const { return !projections.empty(); }

    const std::vector<std::size_t>* columns(Field field, std::size_t width) const {
        for (const auto& plan : projections) {
            if (plan.field != field) continue;
            if (plan.width != width)
                throw std::runtime_error("output_selection: source width differs from schema");
            return &plan.indices;
        }
        return nullptr; // all columns
    }

    bool wants(Field field) const {
        for (const auto& plan : projections)
            if (plan.field == field) return !plan.indices.empty();
        return true;
    }

    void initialize(const nlohmann::json& simulation, OutputSchema& schema) {
        projections.clear();
        if (!simulation.contains("output_selection")) return;
        const auto& spec = simulation.at("output_selection");
        if (!spec.is_object() || spec.empty())
            throw std::invalid_argument("output_selection must be a non-empty object");
        std::size_t matched = 0;
        auto bind = [&](const std::string& name, std::vector<std::string>& keys, Field field) {
            std::unordered_set<std::string> requested;
            if (spec.contains(name)) {
                ++matched;
                const auto& rule = spec.at(name);
                if (rule == true) return;
                if (!rule.is_array() || rule.empty())
                    throw std::invalid_argument("output_selection: expected true or key list for " + name);
                for (const auto& key : rule) {
                    if (!key.is_string() || !requested.insert(key.get<std::string>()).second)
                        throw std::invalid_argument("output_selection: invalid or duplicate key in " + name);
                }
            }
            Projection plan{field, keys.size(), {}};
            std::vector<std::string> selected;
            if (!requested.empty()) {
                for (std::size_t i = 0; i < keys.size(); ++i) {
                    if (requested.count(keys[i])) {
                        selected.push_back(keys[i]);
                        plan.indices.push_back(i);
                    }
                }
                for (const auto& key : selected) requested.erase(key);
                if (!requested.empty())
                    throw std::invalid_argument("output_selection: unknown key in " + name + ": " + *requested.begin());
            }
            if (selected.size() != keys.size()) {
                keys = std::move(selected);
                projections.push_back(std::move(plan));
            }
        };
        bind("vent_pressure", schema.pressureKeys, &TimestepResult::pressure);
        bind("vent_flow_rate", schema.flowRateKeys, &TimestepResult::flowRate);
        bind("thermal_temperature", schema.temperatureKeys, &TimestepResult::temperature);
        bind("thermal_temperature_capacity", schema.temperatureKeysCapacity, &TimestepResult::temperatureCapacity);
        bind("thermal_temperature_layer", schema.temperatureKeysLayer, &TimestepResult::temperatureLayer);
        bind("humidity_x", schema.humidityKeys, &TimestepResult::humidityX);
        bind("humidity_flux", schema.humidityFluxKeys, &TimestepResult::humidityFlux);
        bind("concentration_c", schema.concentrationKeys, &TimestepResult::concentrationC);
        bind("concentration_flux", schema.concentrationFluxKeys, &TimestepResult::concentrationFlux);
        bind("thermal_heat_rate_advection", schema.heatRateKeysAdvection, &TimestepResult::heatRateAdvection);
        bind("thermal_heat_rate_heat_generation", schema.heatRateKeysHeatGeneration, &TimestepResult::heatRateHeatGeneration);
        bind("thermal_heat_rate_solar_gain", schema.heatRateKeysSolarGain, &TimestepResult::heatRateSolarGain);
        bind("thermal_heat_rate_nocturnal_loss", schema.heatRateKeysNocturnalLoss, &TimestepResult::heatRateNocturnalLoss);
        bind("thermal_heat_rate_convection", schema.heatRateKeysConvection, &TimestepResult::heatRateConvection);
        bind("thermal_heat_rate_conduction", schema.heatRateKeysConduction, &TimestepResult::heatRateConduction);
        bind("thermal_heat_rate_radiation", schema.heatRateKeysRadiation, &TimestepResult::heatRateRadiation);
        bind("thermal_heat_rate_capacity", schema.heatRateKeysCapacity, &TimestepResult::heatRateCapacity);
        bind("aircon_sensible_heat", schema.airconSensibleHeatKeys, &TimestepResult::airconSensibleHeat);
        bind("aircon_latent_heat", schema.airconLatentHeatKeys, &TimestepResult::airconLatentHeat);
        bind("aircon_reheat", schema.airconReheatKeys, &TimestepResult::airconReheat);
        bind("aircon_room_rh", schema.airconRoomRHKeys, &TimestepResult::airconRoomRH);
        bind("aircon_humidity_unmet", schema.airconHumidityUnmetKeys, &TimestepResult::airconHumidityUnmet);
        bind("aircon_operating_mode", schema.airconOperatingModeKeys, &TimestepResult::airconOperatingMode);
        bind("aircon_temperature_unmet", schema.airconTemperatureUnmetKeys, &TimestepResult::airconTemperatureUnmet);
        bind("aircon_power", schema.airconPowerKeys, &TimestepResult::airconPower);
        bind("aircon_cop", schema.airconCOPKeys, &TimestepResult::airconCOP);
        bind("hrv_sensible_heat", schema.hrvSensibleHeatKeys, &TimestepResult::hrvSensibleHeat);
        bind("hrv_latent_heat", schema.hrvLatentHeatKeys, &TimestepResult::hrvLatentHeat);
        bind("vent_mass_flow_rate", schema.massFlowRateKeys, &TimestepResult::massFlowRate);
        if (matched != spec.size())
            throw std::invalid_argument("output_selection: unknown series");
    }

    void apply(TimestepResult& result) const {
        for (const auto& plan : projections) {
            auto& values = result.*plan.field;
            if (values.size() != plan.width)
                throw std::runtime_error("output_selection: source width differs from schema");
            // Increasing indices guarantee that unread columns are never overwritten.
            for (std::size_t i = 0; i < plan.indices.size(); ++i)
                values[i] = values[plan.indices[i]];
            values.resize(plan.indices.size());
        }
    }
};

} // namespace ArtifactIO
