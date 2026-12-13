#pragma once

#include "types/aircon_mode_enums.h"

#include <algorithm>
#include <cctype>
#include <string>

enum class OperationMode {
    Heating,
    Cooling,
};

inline std::string toLowerCopy(const std::string& value) {
    std::string result = value;
    std::transform(result.begin(), result.end(), result.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return result;
}

inline bool isHeating(OperationMode mode) {
    return mode == OperationMode::Heating;
}

inline const char* modeKey(OperationMode mode) {
    return isHeating(mode) ? "heating" : "cooling";
}

inline OperationMode resolveOperationModeForRuntime(AirconRequestedMode requestedMode,
                                                    double indoorTemp,
                                                    double airconTemp) {
    switch (requestedMode) {
        case AirconRequestedMode::Heating:
            return OperationMode::Heating;
        case AirconRequestedMode::Cooling:
            return OperationMode::Cooling;
        case AirconRequestedMode::Auto:
            return (indoorTemp > airconTemp) ? OperationMode::Cooling : OperationMode::Heating;
        case AirconRequestedMode::Off:
        default:
            // 既存挙動互換: OFF / 不明は cooling 扱い
            return OperationMode::Cooling;
    }
}

inline OperationMode parseOperationModeOrDefaultCooling(const std::string& mode) {
    return toLowerCopy(mode) == "heating" ? OperationMode::Heating : OperationMode::Cooling;
}

inline OperationMode operationModeFromRequested(AirconRequestedMode mode) {
    switch (mode) {
        case AirconRequestedMode::Heating:
            return OperationMode::Heating;
        case AirconRequestedMode::Cooling:
            return OperationMode::Cooling;
        case AirconRequestedMode::Auto:
        case AirconRequestedMode::Off:
        default:
            return OperationMode::Cooling;
    }
}