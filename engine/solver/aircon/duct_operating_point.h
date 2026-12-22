#pragma once

#include "core/coupling_options.h"
#include "aircon/aircon_airflow.h"
#include "aircon/hvac_options.h"
#include "types/aircon_control_state.h"
#include <boost/range/iterator_range.hpp>

#include <algorithm>
#include <cmath>
#include <ostream>

namespace aircon::airflow {

// One control attempt, one remote-return fan. Never retain a bound across
// timesteps, starts or stops. All observations are from solved networks.
class DuctOperatingPoint {
    struct Point { double speed, error; bool unmet = false; };
    Point low_{}, high_{};
    enum class Stop { Ready, CheckingOff, Restart, Done };
    Stop stop_ = Stop::Ready;
    double restartSpeed_ = 0.;
    Point previous_{};
    bool active_ = false;
    bool exhausted_ = false;
    unsigned trials_ = 0;
    double requested_ = 0.;
    bool floorRecoveryOnly_ = false;

    static EdgeProperties* findFan(VentilationNetwork& ventilation, const VertexProperties& ac) {
        auto& g = ventilation.getGraph();
        EdgeProperties* fan = nullptr;
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            if (g[boost::target(e,g)].key != ac.key) continue;
            if (fan || g[boost::source(e,g)].key != ac.in_node || g[e].type != "fan" ||
                g[e].subtype != "aircon" || !g[e].fan_curve_rated ||
                !(g[e].q_max_rated > 0. && g[e].p_max_rated > 0.)) return nullptr;
            fan = &g[e];
        }
        return fan;
    }

    static bool setpoint(const VertexProperties& ac) {
        return ac.on && ac.control_mode == AirconControlMode::TemperaturePriority &&
            ac.aircon_control_state == AirconControlState::SetpointControlled &&
            ac.current_pre_temp == ac.current_requested_pre_temp &&
            !ac.aircon_step.aircon_flow_unmet_boost && ac.in_node != ac.set_node &&
            std::isfinite(ac.required_heat_w) && isDuctCentralModel(ac);
    }

    bool requestTrial(EdgeProperties& fan, double speed) {
        requested_ = speed;
        ++trials_;
        applyFanAffinity(fan, speed);
        return true;
    }

    // Default sensible control uses the load command, not a search for
    // the smallest flow whose total (sensible + latent) heat is at capacity.
    // After an initial infeasible command, solve the existing upper-flow
    // recovery; test the updated sensible command once. If it fails the
    // physical capacity/temperature constraint, replay the upper point.
    // The replay must pass the same PTX and independent acceptance checks.
    bool recoverSensibleFloor(EdgeProperties& fan, double floor, double tol,
                             std::ostream& logs) {
        const bool feasible = previous_.error <= 0. && previous_.speed >= floor-tol;
        if (trials_ == 1 && feasible) {
            high_ = previous_;
            if (floor < high_.speed-tol) return requestTrial(fan, floor);
        } else if (trials_ == 2 && !feasible) {
            logs << "[duct-capacity-recovery] sensible command infeasible; replay upper="
                 << high_.speed << '\n';
            return requestTrial(fan, high_.speed);
        } else if (!feasible) {
            cancel();
            return false;
        }
        logs << "[duct-capacity-recovery] accepted speed=" << previous_.speed
             << " sensible floor=" << floor << " trials=" << trials_ << '\n';
        return false;
    }

public:
    explicit DuctOperatingPoint(bool floorRecoveryOnly = false)
        : floorRecoveryOnly_(floorRecoveryOnly) {}

    static bool supportsFanOnly(VentilationNetwork& ventilation, const VertexProperties& ac) {
        return !ac.on && ac.current_mode == AirconRequestedMode::Cooling &&
            ac.control_mode == AirconControlMode::TemperaturePriority &&
            ac.in_node != ac.set_node && ac.vol_zero == 0. && isDuctCentralModel(ac) &&
            findFan(ventilation, ac);
    }

    static bool enabled(bool moist) {
        // Default PTX must check the low-speed operating point regardless of
        // the room enthalpy equation. Explicit comparison configurations retain
        // their independent minimum-speed opt-in and explicit 0 still wins.
        return coupling_options::minimumSpeed(moist || DuctOptions{}.standard) &&
            ductCoolingLimitEnabled();
    }

    static bool earlyStopSpeedSearchEnabled(bool moist) {
        // The early-stop predictor remains opt-in for sensible room heat.
        // A physical capacity constraint can still trigger the outer speed search.
        return coupling_options::minimumSpeed(moist) && ductCoolingLimitEnabled();
    }

    // The caller has checked the global minimum-speed switch and the
    // single-unit prerequisites. Keep the wet heating trial opt-in.
    static bool useForControl(bool moist, const VertexProperties& ac) {
        if (!moist) return true;
        if (!isDuctCentralModel(ac)) return false;
        if (ac.current_mode == AirconRequestedMode::Cooling) return true;
        if (ac.current_mode != AirconRequestedMode::Heating) return false;
        return coupling_options::heatingRestart() && ductHeatingLimitEnabled();
    }

    bool ownsSpeed() const { return active_; }
    void cancel() { active_ = false; exhausted_ = true; }

    // An excessive circulation rate can reverse the load at a remote coil.
    // Solve OFF first. If the normal restart band demands ON, try the
    // minimum running speed once. Timing, the deadband and the final
    // on/off decision remain with controlAllAircons.
    bool provisionalSwitch(VentilationNetwork& ventilation, const VertexProperties& ac) {
        if (stop_ == Stop::CheckingOff) return !ac.on;
        if (stop_ != Stop::Ready || active_ || exhausted_ || !setpoint(ac)) return false;
        const bool heating = ac.current_mode == AirconRequestedMode::Heating;
        if (!heating && ac.current_mode != AirconRequestedMode::Cooling) return false;
        const double demand = heating ? ac.required_heat_w : -ac.required_heat_w;
        if (demand > onoff::kLoadDeadbandW) return false;
        const auto* spec = ac.getAirconSpec();
        if (!spec) return false;
        const auto mode = heating ? "heating" : "cooling";
        const double rated = spec->getCapacity(mode).value_or(0.);
        const double minimum = spec->getMinProcess(mode).value_or(0.);
        if (!(rated > minimum && minimum > 0.)) return false;
        auto* fan = findFan(ventilation, ac);
        if (!fan || !(fan->q_max / fan->q_max_rated > minimum/rated + kFanTrialRatioTol)) return false;
        restartSpeed_ = minimum/rated;
        return true;
    }

    void switched(bool on) { stop_ = on ? Stop::Restart : Stop::CheckingOff; }

    void seedRestart(VentilationNetwork& ventilation, const VertexProperties& ac, std::ostream& logs) {
        if (stop_ != Stop::Restart) return;
        stop_ = Stop::Done;
        if (auto* fan = findFan(ventilation,ac)) {
            applyFanAffinity(*fan,restartSpeed_);
            logs << "[duct-min-speed] restart at floor=" << restartSpeed_ << '\n';
        }
    }

    // Find the lower feasible end of the speed interval. The ordinary
    // load command and minimum process both remain lower bounds. A trial
    // that still exceeds capacity at full flow belongs to the capacity solver.
    bool advance(VentilationNetwork& ventilation, const VertexProperties& ac,
                 double watts, std::ostream& logs, bool capacityConstrained = false) {
        if (exhausted_) return false;
        // A simultaneous equipment solve cannot produce an over-rating
        // setpoint trial: the capacity row binds and room temperature floats.
        // Such a solved point is the infeasible side of the same speed search.
        const bool unmet = capacityConstrained && ac.on &&
            ac.aircon_control_state == AirconControlState::CapacityLimited &&
            ac.control_mode == AirconControlMode::TemperaturePriority &&
            ac.current_pre_temp > ac.current_requested_pre_temp &&
            ac.in_node != ac.set_node && isDuctCentralModel(ac) &&
            std::isfinite(ac.required_heat_w);
        if ((!setpoint(ac) && !unmet) || ac.current_mode != AirconRequestedMode::Cooling ||
            !(-ac.required_heat_w > onoff::kLoadDeadbandW) || !std::isfinite(watts)) {
            if (active_) cancel();
            return false;
        }
        const auto* spec = ac.getAirconSpec();
        if (!spec) { cancel(); return false; }
        const double rated = 1000.*spec->getCapacity("cooling").value_or(0.);
        const double minimum = 1000.*spec->getMinProcess("cooling").value_or(0.);
        const double limit = 1000.*spec->getCapacity("cooling","max").value_or(rated/1000.);
        if (!(rated > minimum && minimum > 0. && limit > minimum) ||
            !std::isfinite(rated + minimum + limit)) { cancel(); return false; }
        if (!active_ && !unmet && watts <= limit) return false;
        auto* fan = findFan(ventilation, ac);
        if (!fan) { cancel(); return false; }
        const double speed = fan->q_max / fan->q_max_rated;
        const double floor = std::clamp(-ac.required_heat_w, minimum, rated)/rated;
        const double upper = std::min(1., limit/rated);
        if (!(speed > 0. && speed <= upper+1e-8) ||
            (active_ && std::abs(speed-requested_) > 1e-7)) {
            cancel();
            return false;
        }
        // For a constrained point only the sign is meaningful: its actual
        // watts need not exceed the rating (the coil floor can bind instead).
        // Use bisection rather than fitting a slope to that observation.
        const double error = unmet ? 1.0 : watts - limit;
        const Point last = previous_;
        previous_ = {speed,error,unmet};
        constexpr double tol = 1e-6;

        if (!active_) {
            if (speed >= upper-tol || floor > upper) return false;
            active_ = true;
            low_ = previous_;
            return requestTrial(*fan, upper);
        }
        if (floorRecoveryOnly_) return recoverSensibleFloor(*fan, floor, tol, logs);
        if (error > 0. || speed < floor-tol) {
            if (speed >= upper-tol || trials_ >= 16) { cancel(); return false; }
            low_ = previous_;
        } else {
            high_ = previous_;
            if (high_.speed-low_.speed <= tol || trials_ >= 15 ||
                (error >= -0.01 && low_.error > 0.) || speed <= floor+tol) {
                logs << "[duct-min-speed] speed=" << speed << " floor=" << floor
                     << " totalW=" << watts << " trials=" << trials_ << '\n';
                return false;
            }
        }
        if (!(high_.speed > low_.speed)) { cancel(); return false; }
        const double width = high_.speed-low_.speed;
        if (width <= tol || trials_ >= 15) return requestTrial(*fan, high_.speed);
        double next = low_.speed + 0.5*width;
        if (!low_.unmet && low_.error > 0. && high_.error < 0.) {
            next = low_.speed + width*low_.error/(low_.error-high_.error);
            // Two consecutive samples near the same end can give a
            // better local slope than a distant full-speed observation.
            if (!last.unmet && last.error*error > 0. && last.error != error) {
                const double local = speed - error*(speed-last.speed)/(error-last.error);
                if (local > low_.speed && local < high_.speed) next = local;
            }
            next = std::clamp(next,low_.speed+1e-5*width,high_.speed-1e-5*width);
        }
        return requestTrial(*fan, std::min(std::max(floor,next),high_.speed));
    }
};

} // namespace aircon::airflow
