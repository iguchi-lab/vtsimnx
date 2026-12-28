#pragma once

#include "output/artifact_io.h"
#include "types/results_types.h"
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ArtifactIO {

struct BinaryOutput {
    const char* key;
    const char* filename;
    std::vector<float> TimestepResult::*values;
    std::vector<std::string> OutputSchema::*columns;
};

// One table drives the manifest, opening and timestep writes. Mass flow is optional
// and can only be selected once the input has been read.
inline constexpr BinaryOutput kOutputs[] = {
    {"vent_pressure", "vent.pressure.f32.bin", &TimestepResult::pressure, &OutputSchema::pressureKeys},
    {"vent_flow_rate", "vent.flow_rate.f32.bin", &TimestepResult::flowRate, &OutputSchema::flowRateKeys},
    {"thermal_temperature", "thermal.temperature.f32.bin", &TimestepResult::temperature, &OutputSchema::temperatureKeys},
    {"thermal_temperature_capacity", "thermal.temperature.capacity.f32.bin", &TimestepResult::temperatureCapacity, &OutputSchema::temperatureKeysCapacity},
    {"thermal_temperature_layer", "thermal.temperature.layer.f32.bin", &TimestepResult::temperatureLayer, &OutputSchema::temperatureKeysLayer},
    {"humidity_x", "humidity.x.f32.bin", &TimestepResult::humidityX, &OutputSchema::humidityKeys},
    {"humidity_flux", "humidity.flux.f32.bin", &TimestepResult::humidityFlux, &OutputSchema::humidityFluxKeys},
    {"concentration_c", "concentration.c.f32.bin", &TimestepResult::concentrationC, &OutputSchema::concentrationKeys},
    {"concentration_flux", "concentration.flux.f32.bin", &TimestepResult::concentrationFlux, &OutputSchema::concentrationFluxKeys},
    {"thermal_heat_rate_advection", "thermal.heat_rate.advection.f32.bin", &TimestepResult::heatRateAdvection, &OutputSchema::heatRateKeysAdvection},
    {"thermal_heat_rate_heat_generation", "thermal.heat_rate.heat_generation.f32.bin", &TimestepResult::heatRateHeatGeneration, &OutputSchema::heatRateKeysHeatGeneration},
    {"thermal_heat_rate_solar_gain", "thermal.heat_rate.solar_gain.f32.bin", &TimestepResult::heatRateSolarGain, &OutputSchema::heatRateKeysSolarGain},
    {"thermal_heat_rate_nocturnal_loss", "thermal.heat_rate.nocturnal_loss.f32.bin", &TimestepResult::heatRateNocturnalLoss, &OutputSchema::heatRateKeysNocturnalLoss},
    {"thermal_heat_rate_convection", "thermal.heat_rate.convection.f32.bin", &TimestepResult::heatRateConvection, &OutputSchema::heatRateKeysConvection},
    {"thermal_heat_rate_conduction", "thermal.heat_rate.conduction.f32.bin", &TimestepResult::heatRateConduction, &OutputSchema::heatRateKeysConduction},
    {"thermal_heat_rate_radiation", "thermal.heat_rate.radiation.f32.bin", &TimestepResult::heatRateRadiation, &OutputSchema::heatRateKeysRadiation},
    {"thermal_heat_rate_capacity", "thermal.heat_rate.capacity.f32.bin", &TimestepResult::heatRateCapacity, &OutputSchema::heatRateKeysCapacity},
    {"aircon_sensible_heat", "aircon.sensible_heat.f32.bin", &TimestepResult::airconSensibleHeat, &OutputSchema::airconSensibleHeatKeys},
    {"aircon_latent_heat", "aircon.latent_heat.f32.bin", &TimestepResult::airconLatentHeat, &OutputSchema::airconLatentHeatKeys},
    {"aircon_reheat", "aircon.reheat.f32.bin", &TimestepResult::airconReheat, &OutputSchema::airconReheatKeys},
    {"aircon_room_rh", "aircon.room_rh.f32.bin", &TimestepResult::airconRoomRH, &OutputSchema::airconRoomRHKeys},
    {"aircon_humidity_unmet", "aircon.humidity_unmet.f32.bin", &TimestepResult::airconHumidityUnmet, &OutputSchema::airconHumidityUnmetKeys},
    {"aircon_operating_mode", "aircon.operating_mode.f32.bin", &TimestepResult::airconOperatingMode, &OutputSchema::airconOperatingModeKeys},
    {"aircon_temperature_unmet", "aircon.temperature_unmet.f32.bin", &TimestepResult::airconTemperatureUnmet, &OutputSchema::airconTemperatureUnmetKeys},
    {"aircon_power", "aircon.power.f32.bin", &TimestepResult::airconPower, &OutputSchema::airconPowerKeys},
    {"aircon_cop", "aircon.cop.f32.bin", &TimestepResult::airconCOP, &OutputSchema::airconCOPKeys},
    {"hrv_sensible_heat", "hrv.sensible_heat.f32.bin", &TimestepResult::hrvSensibleHeat, &OutputSchema::hrvSensibleHeatKeys},
    {"hrv_latent_heat", "hrv.latent_heat.f32.bin", &TimestepResult::hrvLatentHeat, &OutputSchema::hrvLatentHeatKeys},
};

inline constexpr BinaryOutput kMassFlow{
    "vent_mass_flow_rate", "vent.mass_flow_rate.f32.bin", &TimestepResult::massFlowRate, &OutputSchema::massFlowRateKeys};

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
        for (const auto& output : kOutputs) bind(output.key, schema.*output.columns, output.values);
        bind(kMassFlow.key, schema.*kMassFlow.columns, kMassFlow.values);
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
