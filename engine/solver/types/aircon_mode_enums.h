#pragma once

#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

// Schedule / wire-format operating mode (OFF, HEATING, COOLING, AUTO).
enum class AirconRequestedMode : std::uint8_t {
    Off = 0,
    Heating = 1,
    Cooling = 2,
    Auto = 3,
};

// Room control objective (JSON control_mode).
enum class AirconControlMode : std::uint8_t {
    TemperaturePriority,
    HumidityPriority,
    TemperatureHumidity,
    IdealRoomLoad,
};

inline const char* toWireString(AirconRequestedMode mode) {
    switch (mode) {
        case AirconRequestedMode::Off: return "OFF";
        case AirconRequestedMode::Heating: return "HEATING";
        case AirconRequestedMode::Cooling: return "COOLING";
        case AirconRequestedMode::Auto: return "AUTO";
    }
    return "OFF";
}

inline const char* toWireString(AirconControlMode mode) {
    switch (mode) {
        case AirconControlMode::TemperaturePriority: return "temperature_priority";
        case AirconControlMode::HumidityPriority: return "humidity_priority";
        case AirconControlMode::TemperatureHumidity: return "temperature_humidity";
        case AirconControlMode::IdealRoomLoad: return "ideal_room_load";
    }
    return "temperature_priority";
}

inline std::ostream& operator<<(std::ostream& os, AirconRequestedMode mode) {
    return os << toWireString(mode);
}

inline std::ostream& operator<<(std::ostream& os, AirconControlMode mode) {
    return os << toWireString(mode);
}

inline AirconRequestedMode airconRequestedModeFromNumeric(int code, const std::string& fieldContext) {
  // 0: OFF / 1: HEATING / 2: COOLING / 3: AUTO
    switch (code) {
        case 0: return AirconRequestedMode::Off;
        case 1: return AirconRequestedMode::Heating;
        case 2: return AirconRequestedMode::Cooling;
        case 3: return AirconRequestedMode::Auto;
        default:
            throw std::runtime_error(fieldContext + " numeric code must be 0(OFF)/1(HEATING)/2(COOLING)/3(AUTO), got " +
                                     std::to_string(code));
    }
}

inline AirconRequestedMode parseAirconRequestedMode(const std::string& wire, const std::string& fieldContext) {
    if (wire == "OFF") return AirconRequestedMode::Off;
    if (wire == "HEATING") return AirconRequestedMode::Heating;
    if (wire == "COOLING") return AirconRequestedMode::Cooling;
    if (wire == "AUTO") return AirconRequestedMode::Auto;
    throw std::runtime_error(fieldContext + " must be OFF/HEATING/COOLING/AUTO, got \"" + wire + "\"");
}

inline AirconRequestedMode parseAirconRequestedModeJson(const nlohmann::json& v, const std::string& fieldContext) {
    if (v.is_string()) return parseAirconRequestedMode(v.get<std::string>(), fieldContext);
    if (v.is_number_integer()) return airconRequestedModeFromNumeric(v.get<int>(), fieldContext);
    if (v.is_number()) return airconRequestedModeFromNumeric(static_cast<int>(v.get<double>()), fieldContext);
    throw std::runtime_error(fieldContext + " must be string/number or array<string|number>");
}

inline AirconControlMode parseAirconControlMode(const std::string& wire, const std::string& fieldContext) {
    if (wire == "temperature_priority") return AirconControlMode::TemperaturePriority;
    if (wire == "humidity_priority") return AirconControlMode::HumidityPriority;
    if (wire == "temperature_humidity") return AirconControlMode::TemperatureHumidity;
    if (wire == "ideal_room_load") return AirconControlMode::IdealRoomLoad;
    throw std::runtime_error(fieldContext + " is invalid: \"" + wire + "\"");
}

inline AirconControlMode parseAirconControlModeOrDefault(const std::string& wire,
                                                         const std::string& fieldContext) {
    if (wire.empty()) return AirconControlMode::TemperaturePriority;
    return parseAirconControlMode(wire, fieldContext);
}

inline bool humidityControlMode(AirconControlMode mode) {
    return mode == AirconControlMode::HumidityPriority ||
           mode == AirconControlMode::TemperatureHumidity;
}

inline bool idealRoomLoadControlMode(AirconControlMode mode) {
    return mode == AirconControlMode::IdealRoomLoad;
}

inline bool simultaneousHumidityControlMode(AirconControlMode mode) {
    return mode == AirconControlMode::TemperatureHumidity;
}