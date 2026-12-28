#pragma once
#include "core/coupling_options.h"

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
    for (int i = 0; i < coupling_options::Count; ++i) {
        auto value = coupling_options::RunSettings::get(static_cast<coupling_options::Key>(i));
        env[coupling_options::names[i]] = value ? Json(value) : Json(nullptr);
    }
    for (const char* key : {
        "VTSIMNX_DUCT_COOLING_EXTRAPOLATION_MAX_C",
        "VTSIMNX_CRIEPI_LIFT_GUARD",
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
        {"klu_available", false},  // legacy output field
        {"coupling_default_policy", "newton_small_dry_or_passive_moist"},
        {"fan_ratio_tolerance", aircon::airflow::kFanRatioTol},
        {"fan_trial_ratio_tolerance", aircon::airflow::kFanTrialRatioTol},
        {"environment", std::move(env)},
    };
}

} // namespace solver_provenance
