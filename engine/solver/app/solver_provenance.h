#pragma once

#include <cstdlib>
#include <utility>
#include <nlohmann/json.hpp>
#include "aircon/aircon_airflow.h"

#if __has_include("solver_build_info.h")
#include "solver_build_info.h"
#else
// Non-CMake builds and source archives must not claim a known revision.
#define VTSIMNX_BUILD_VERSION ""
#define VTSIMNX_BUILD_REVISION ""
#define VTSIMNX_BUILD_TRACKED_DIRTY -1
#endif

namespace solver_provenance {

// Allowlist only: never enumerate the environment (API keys etc.).
// Keep engine/docs/solver_env_vars.md synchronized with this list.
inline nlohmann::json collect() {
    using Json = nlohmann::json;
    Json env = Json::object();
    for (const char* key : {
        "VTSIMNX_BETA_COUPLING",
        "VTSIMNX_BETA_HVAC_CONSTRAINTS",
        "VTSIMNX_BETA_DUCT_NEWTON",
        "VTSIMNX_BETA_DUCT_COOLING_LIMIT",
        "VTSIMNX_BETA_DUCT_HEATING_LIMIT",
        "VTSIMNX_BETA_DUCT_MIN_SPEED",
        "VTSIMNX_BETA_DUCT_HEATING_RESTART",
        "VTSIMNX_BETA_DUCT_CYCLING",
        "VTSIMNX_DUCT_COOLING_EXTRAPOLATION_MAX_C",
        "VTSIMNX_BETA_COIL_MOISTURE",
        "VTSIMNX_BETA_ROOM_CONDENSATION",
        "VTSIMNX_BETA_DUCT_EARLY_STOP",
        "VTSIMNX_CRIEPI_LIFT_GUARD",
        "VTSIMNX_HEAT_SPEED",
        "VTSIMNX_STARTUP_FLOOR",
        "VTSIMNX_HEATING_CAPACITY_RESPONSE",
        "VTSIMNX_RH95_AFTER_FAN",
        "VTSIMNX_RH95_FIRST",
        "VTSIMNX_THERMAL_WOODBURY",
        "VTSIMNX_PRESSURE_PREDICTOR",
        "VTSIMNX_THERMAL_DIRECT_LU",
        "VTSIMNX_AIRCON_PROFILE",
        "VTSIMNX_COUPLING_PROFILE",
        "VTSIMNX_COUPLING_TRACE",
        "VTSIMNX_NEWTON_PROFILE",
        "VTSIMNX_TIMINGS",
    }) {
        const char* value = std::getenv(key);
        env[key] = value ? Json(value) : Json(nullptr);
    }
    return {
        {"version", *VTSIMNX_BUILD_VERSION ? Json(VTSIMNX_BUILD_VERSION) : Json(nullptr)},
        {"git_revision", *VTSIMNX_BUILD_REVISION ? Json(VTSIMNX_BUILD_REVISION) : Json(nullptr)},
        {"git_tracked_dirty", VTSIMNX_BUILD_TRACKED_DIRTY < 0
            ? Json(nullptr) : Json(VTSIMNX_BUILD_TRACKED_DIRTY != 0)},
#if defined(VTSIMNX_USE_KLU) && VTSIMNX_USE_KLU
        {"klu_available", true},
#else
        {"klu_available", false},
#endif
        {"coupling_default_policy", "newton_small_dry_or_passive_moist"},
        {"fan_ratio_tolerance", aircon::airflow::kFanRatioTol},
        {"fan_trial_ratio_tolerance", aircon::airflow::kFanTrialRatioTol},
        {"environment", std::move(env)},
    };
}

} // namespace solver_provenance
