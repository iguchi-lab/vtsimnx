#include "core/coupling_options.h"
#include "core/dry_coupling.h"
#include "aircon/aircon_airflow.h"

#include <boost/range/iterator_range.hpp>

namespace beta_coupling {
namespace {

const char* passiveMode(const VentilationNetwork& vent, const ThermalNetwork& thermal, bool moist) {
    const auto& tg = thermal.getGraph();
    // Only passive moisture transport may follow the non-HVAC shortcut.
    constexpr std::size_t maxUnknowns = 64;
    std::size_t temperatures = 0, pressures = 0;
    bool hasHumidity = false;
    for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
        if (tg[v].type == "hrv") return nullptr;
        if (moist && tg[v].calc_x) {
            if (tg[v].moisture_capacity != 0.0) return nullptr;
            hasHumidity = true;
        }
        if (tg[v].calc_t && ++temperatures > maxUnknowns) return nullptr;
    }
    if (!temperatures) return nullptr;
    const auto& vg = vent.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
        if (vg[v].calc_p && temperatures + ++pressures > maxUnknowns) return nullptr;
    }
    if (!pressures) return nullptr;
    if (!moist) return "newton_direct";
    if (!hasHumidity) return nullptr;
    for (auto e : boost::make_iterator_range(boost::edges(tg)))
        if (tg[e].moisture_conductance != 0.0) return nullptr;
    for (auto e : boost::make_iterator_range(boost::edges(vg)))
        if (vg[e].current_humidity_generation != 0.0) return nullptr;
    // This path continues through humidity and the outer convergence checks.
    return "newton_hvac";
}

// The opt-in chooses only a numerical path. It never enables moist
// enthalpy, changes the fan controller, or substitutes a control state.
const char* autoMoistMode(const ThermalNetwork& thermal) {
    const auto& tg = thermal.getGraph();
    unsigned units = 0;
    const VertexProperties* duct = nullptr;
    bool recovery = false;
    for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
        const auto& node = tg[v];
        recovery |= node.type == "hrv";
        if (node.type != "aircon") continue;
        ++units;
        if (aircon::airflow::isDuctCentralModel(node)) duct = &node;
    }
    if (duct) {
        if (units != 1 || !duct->on) return nullptr;
        if (duct->current_mode == AirconRequestedMode::Heating) return "newton_moist_duct_heat";
        if (duct->current_mode == AirconRequestedMode::Cooling) return "newton_moist_duct_cool";
        return nullptr;
    }
    if (units) return "newton_moist_rac_multi";
    return recovery ? "newton_moist_hrv" : "newton_moist_repeat";
}

} // namespace

const char* selectedMode(const VentilationNetwork& vent, const ThermalNetwork& thermal,
                         const SimulationConstants& constants) {
    if (const char* mode = coupling_options::requestedMode()) return mode;
    // Moist PT experiments select only a numerical solver. Do not route this
    // switch through requestedMode(): that legacy switch also changes duct
    // equipment control, making an otherwise matched comparison impossible.
    if (constants.moistEnthalpyEnabled) {
        const char* moist = std::getenv("VTSIMNX_BETA_MOIST_PT");
        if (moist && std::string_view(moist) == "newton_moist_auto")
            return autoMoistMode(thermal);
        if (moist && (std::string_view(moist) == "newton_moist_repeat" ||
                      std::string_view(moist) == "newton_moist_rac_multi" ||
                      std::string_view(moist) == "newton_moist_duct_heat" ||
                      std::string_view(moist) == "newton_moist_duct_cool" ||
                      std::string_view(moist) == "newton_moist_hrv")) return moist;
    }
    if (!constants.pressureCalc || !constants.temperatureCalc ||
        constants.concentrationCalc || constants.moistEnthalpyEnabled ||
        constants.ventilationMoistDensity || constants.temperatureRelaxation != 1.0)
        return nullptr;
    const bool moist = constants.humidityCalc;
    if (moist && (!constants.moistureCouplingEnabled || constants.humidityRelaxation != 1.0 ||
                  constants.latentCouplingMode != 0 || coupling_options::condensation().enabled()))
        return nullptr;
    // This is a numerical choice only. Equipment load and fan models
    // continue to read the explicit environment setting, never this default.
    const auto& tg = thermal.getGraph();
    unsigned units = 0;
    for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
        const auto& ac = tg[v];
        if (ac.type != "aircon") continue;
        if (++units > 4 || ac.control_mode != AirconControlMode::TemperaturePriority)
            return nullptr;
        if (!aircon::airflow::isDuctCentralModel(ac) &&
            ((ac.model != "RAC" && ac.model != "CRIEPI") || ac.in_node != ac.set_node))
            return nullptr;
    }
    if (units) {
        if (constants.timestep < 60 || constants.timestep > 3600 ||
            (!moist && coupling_options::condensation().enabled()))
            return nullptr;
        return "auto_hvac";
    }

    return passiveMode(vent, thermal, moist);
}

} // namespace beta_coupling
