#pragma once

#include "core/coupled_balance.h"
#include "core/humidity/reduced_coil_water.h"
#include "core/thermal/moist_transport_jacobian.h"
#include "aircon/aircon_airflow.h"
#include "aircon/heating_constraint.h"
#include "aircon/hvac_options.h"
#include "aircon/aircon_network_utils.h"

namespace coupled_solver {
namespace {

struct BranchState {
    Vertex a, b;
    double ta, tb;
};

using Duty = thermal_moist_air::TransportLinearization;

// Two additional unknowns, after p and T: load magnitude [W] and speed.
// Neither replaces the controlled room's heat balance or its setpoint row.
struct Duct {
    Edge fan;
    std::size_t branch;
    double sign, rated, minimum, maximum;
    bool capacityEnabled = false;
    bool humidHeating = false;
    bool limited = false;

    bool useLimitStartup() const {
        return capacityEnabled && (sign > 0. || limited);
    }

    AirconControlState duty(double load, double heat, double unmet) const {
        return aircon::capacity::dutyState(load, aircon::onoff::kLoadDeadbandW, heat, maximum,
                                           limited ? std::optional<double>(unmet) : std::nullopt);
    }

    double limitSpeed() const {
        return aircon::airflow::projectRunningFan(maximum, minimum, rated).load / rated;
    }
    // Signed outlet-minus-inlet duty. PT eliminates supply X at frozen
    // return X. With PTX the reduced water response already contains this
    // derivative, so only the independent enthalpy partials are needed.
    std::optional<Duty> coilDuty(const BranchState& state, Evaluation& out, double mass,
                                 const Assembly& plan, const Graph& tg, bool reducedWater) const {
        const auto& [a,b,ta,tb]=state;
        const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
        if (reducedWater) {
            if (!(mass>0.)) return {};
            return thermal_moist_air::linearizeTransport(ta,out.humidityAt(tg,av),tb,out.humidityAt(tg,bv),mass);
        }
        const double x=tg[av].current_x;
        if (!capacityEnabled || sign>0.) {
            const double cp=humidHeating ? thermal_moist_air::moistAirCp(x) : archenv::SPECIFIC_HEAT_AIR;
            return thermal_moist_air::linearizeFixedCp(ta,tb,mass,cp);
        }
        const auto& ac=tg[bv];
        const auto trial=core::humidity::evaluateCoolingCapacityTrial(ac,ta,tb,x,mass,limited);
        if (!trial) return {};
        out.coolingLoads=trial->loads;
        out.coolingFeasible=ta>tb && (!aircon::latent::usesPhysicalCoil(ac) ||
            trial->loads.coilTemp>=ac.min_coil_temperature);
        return Duty{-aircon::latent::totalHeatCapacity(trial->loads),
                    -trial->heat.dMass,-trial->heat.dInT,-trial->heat.dOutT,0.,0.};
    }

    // Projection of the command onto the fan speed range. Both the dry and
    // water-eliminated trials use the same bounded sensible-load law.
    void applyDuctSpeedRow(int q, const Vec& y, Evaluation& out) const {
        const int s=q+1;
        const auto command = aircon::airflow::projectRunningFan(y[q], minimum, rated);
        out.residual[s]=rated*y[s]-command.load;
        out.jac(s,s)=rated;
        out.jac(s,q)=-command.slope;
    }
};

// Select the intake and rating without mutating the network or setpoint.
inline std::optional<Duct> selectDuct(const Graph& vg, const Graph& tg, const Assembly& plan,
                                      int coil, bool refresh, bool humidity) {
    const auto& ac = tg[plan.vertexAtRow[coil]];
    const bool heating = ac.current_mode == AirconRequestedMode::Heating;
    if (!heating && ac.current_mode != AirconRequestedMode::Cooling) return {};
    const auto mode = operationModeFromRequested(ac.current_mode);
    const bool capacityEnabled = aircon::DuctOptions{}.capacityLimit(mode, humidity);
    if (refresh && (!capacityEnabled ||
        ac.aircon_control_state != AirconControlState::CapacityLimited)) return {};
    // applyPreset can start the unit after updateForTimestep has set Off.
    const bool starting = capacityEnabled && ac.on && ac.aircon_control_state == AirconControlState::Off;
    if (!aircon::airflow::remoteDuctTemperatureControl(ac) ||
        (!refresh && !starting && ac.aircon_control_state != AirconControlState::SetpointControlled) ||
        (!refresh && !aircon::airflow::atRequestedSetpoint(ac))) return {};
    const auto* spec = ac.getAirconSpec();
    if (!spec) return {};
    const auto ratings = aircon::capacity::ductRatings(*spec, modeKey(mode));
    const auto& [rated, minimum, maximum] = ratings;
    const double design = aircon::airflow::designFlowM3s(ac, mode).value_or(0.);
    if (!ratings.validRange() || !(maximum > 0 && design > 0) ||
        !std::isfinite(rated + maximum + design)) return {};
    // Remote setpoint only. Direct connections use a different load definition.
    const Vertex unit = plan.vertexAtRow[coil], room = plan.vertexAtRow[plan.full.colIndices[coil].front()];
    if (tg.findEdge(unit, room) || tg.findEdge(room, unit)) return {};
    const auto intake = aircon::airflow::ratedIntakeIndex(vg, ac);
    if (!intake) return {};
    const auto fan = vg.edges()[*intake];
    const auto v = vg.target(fan);
    if (plan.ti[vg.source(fan)] < 0 || plan.ti[v] != coil) return {};
    const auto& supply = vg.outEdges(v);
    if (supply.size() != 1 || vg[supply.front()].type == "fan" ||
        vg[vg.target(supply.front())].key == ac.in_node) return {};
    Duct duct{fan, *intake, heating ? 1. : -1., rated, minimum, maximum};
    duct.humidHeating = heating && humidity && capacityEnabled;
    duct.capacityEnabled = capacityEnabled && maximum > aircon::onoff::kLoadDeadbandW;
    return duct;
}

} // namespace
} // namespace coupled_solver
