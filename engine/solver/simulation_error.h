#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace simulation {

enum class ErrorCode {
    PressureNotConverged,
    CouplingMaxIterations,
    ThermalNotConverged,
    HumidityNotConverged,
    ConcentrationNotConverged,
    AirconMaxIterations,
    CapacityConstraintUnresolved,
    AirconPowerFailed,
    CouplingUnavailable,
};

// API / manifest 向けの安定な snake_case 文字列。
inline std::string_view toErrorCodeString(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::PressureNotConverged:
        return "pressure_not_converged";
    case ErrorCode::CouplingUnavailable:
        return "coupling_unavailable";
    case ErrorCode::CouplingMaxIterations:
        return "coupling_max_iterations";
    case ErrorCode::ThermalNotConverged:
        return "thermal_not_converged";
    case ErrorCode::HumidityNotConverged:
        return "humidity_not_converged";
    case ErrorCode::ConcentrationNotConverged:
        return "concentration_not_converged";
    case ErrorCode::AirconMaxIterations:
        return "aircon_max_iterations";
    case ErrorCode::CapacityConstraintUnresolved:
        return "capacity_constraint_unresolved";
    case ErrorCode::AirconPowerFailed:
        return "aircon_power_failed";
    }
    return "solver_error";
}

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

// A failed ON boundary may request one free-temperature AUTO solve.
// Preserve the original failure if that solve is not admissible.
class ReverseLoadLimit : public Error {
public:
    explicit ReverseLoadLimit(const Error& limit) : Error(limit) {}
};

// Distinguish a finite trial outside the thermal domain from numerical
// nonconvergence, while preserving the public failure code and message.
class ThermalDomainError : public Error {
public:
    explicit ThermalDomainError(const std::string& detail)
        : Error(ErrorCode::ThermalNotConverged,
                "Unphysical thermal candidate rejected; " + detail) {}
};

class OppositeModeOutletTemperatureError : public ThermalDomainError {
public:
    OppositeModeOutletTemperatureError(const std::string& detail, std::string airconKey)
        : ThermalDomainError(detail), airconKey_(std::move(airconKey)) {}

    const std::string& airconKey() const noexcept { return airconKey_; }

private:
    std::string airconKey_;
};

} // namespace simulation
