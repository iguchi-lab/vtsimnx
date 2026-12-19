#pragma once

#include "aircon/aircon_airflow.h"
#include "types/aircon_control_state.h"
#include <boost/range/iterator_range.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ostream>
#include <string_view>

namespace aircon::airflow {

// One control attempt, one remote-return fan. Never retain a bound across
// timesteps, starts or stops. All observations are from solved networks.
class DuctOperatingPoint {
    struct Point { double speed, error; };
    Point low_{}, high_{};
    enum class Stop { Ready, CheckingOff, Restart, Done };
    Stop stop_ = Stop::Ready;
    double restartSpeed_ = 0.;
    Point previous_{};
    bool active_ = false;
    bool exhausted_ = false;
    unsigned trials_ = 0;
    double requested_ = 0.;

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

public:
    static bool supportsFanOnly(VentilationNetwork& ventilation, const VertexProperties& ac) {
        return !ac.on && ac.current_mode == AirconRequestedMode::Cooling &&
            ac.control_mode == AirconControlMode::TemperaturePriority &&
            ac.in_node != ac.set_node && ac.vol_zero == 0. && isDuctCentralModel(ac) &&
            findFan(ventilation, ac);
    }

    static bool enabled(bool moist) {
        const char* flag = std::getenv("VTSIMNX_BETA_DUCT_MIN_SPEED");
        return (flag ? std::string_view(flag) == "1" : moist) && ductCoolingLimitEnabled();
    }

    // The caller has checked the global minimum-speed switch and the
    // single-unit prerequisites. Keep the wet heating trial opt-in.
    static bool useForControl(bool moist, const VertexProperties& ac) {
        if (!moist) return true;
        if (!isDuctCentralModel(ac)) return false;
        if (ac.current_mode == AirconRequestedMode::Cooling) return true;
        if (ac.current_mode != AirconRequestedMode::Heating) return false;
        const char* flag = std::getenv("VTSIMNX_BETA_DUCT_HEATING_RESTART");
        return flag && std::string_view(flag) == "1" && ductHeatingLimitEnabled();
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
                 double watts, std::ostream& logs) {
        if (exhausted_) return false;
        if (!setpoint(ac) || ac.current_mode != AirconRequestedMode::Cooling ||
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
        if (!active_ && watts <= limit) return false;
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
        const double error = watts - limit;
        const Point last = previous_;
        previous_ = {speed,error};
        constexpr double tol = 1e-6;
        auto trial = [&](double next) {
            requested_ = next;
            ++trials_;
            applyFanAffinity(*fan,next);
            return true;
        };
        if (!active_) {
            if (speed >= upper-tol || floor > upper) return false;
            active_ = true;
            low_ = {speed,error};
            return trial(upper);
        }
        if (error > 0. || speed < floor-tol) {
            if (speed >= upper-tol || trials_ >= 16) { cancel(); return false; }
            low_ = {speed,error};
        } else {
            high_ = {speed,error};
            if (high_.speed-low_.speed <= tol || trials_ >= 15 ||
                (error >= -0.01 && low_.error > 0.) || speed <= floor+tol) {
                logs << "[duct-min-speed] speed=" << speed << " floor=" << floor
                     << " totalW=" << watts << " trials=" << trials_ << '\n';
                return false;
            }
        }
        if (!(high_.speed > low_.speed)) { cancel(); return false; }
        const double width = high_.speed-low_.speed;
        if (width <= tol || trials_ >= 15) return trial(high_.speed);
        double next = low_.speed + 0.5*width;
        if (low_.error > 0. && high_.error < 0.) {
            next = low_.speed + width*low_.error/(low_.error-high_.error);
            // Two consecutive samples near the same end can give a
            // better local slope than a distant full-speed observation.
            if (last.error*error > 0. && last.error != error) {
                const double local = speed - error*(speed-last.speed)/(error-last.error);
                if (local > low_.speed && local < high_.speed) next = local;
            }
            next = std::clamp(next,low_.speed+1e-5*width,high_.speed-1e-5*width);
        }
        return trial(std::min(std::max(floor,next),high_.speed));
    }
};

} // namespace aircon::airflow
