#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

/** 空調の運転状態（設定温度拘束 vs 能力上限）。 */
enum class AirconControlState : std::uint8_t {
    Off = 0,
    SetpointControlled = 1,
    CapacityLimited = 2,
};

inline const char* airconControlStateName(AirconControlState s) {
    switch (s) {
        case AirconControlState::Off: return "Off";
        case AirconControlState::SetpointControlled: return "SetpointControlled";
        case AirconControlState::CapacityLimited: return "CapacityLimited";
    }
    return "Unknown";
}

/** 外側ループ再計算理由（ビットフラグ）。 */
enum class AirconRecomputeReason : std::uint32_t {
    None = 0,
    OnOffChanged = 1u << 0,
    CapacitySetpointChanged = 1u << 1,
    AirflowChanged = 1u << 2,
    SupplyHumidityChanged = 1u << 3,
};

inline constexpr AirconRecomputeReason operator|(AirconRecomputeReason a, AirconRecomputeReason b) {
    return static_cast<AirconRecomputeReason>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}
inline constexpr AirconRecomputeReason operator&(AirconRecomputeReason a, AirconRecomputeReason b) {
    return static_cast<AirconRecomputeReason>(static_cast<std::uint32_t>(a) & static_cast<std::uint32_t>(b));
}
inline AirconRecomputeReason& operator|=(AirconRecomputeReason& a, AirconRecomputeReason b) {
    a = a | b;
    return a;
}
inline constexpr bool hasReason(AirconRecomputeReason flags, AirconRecomputeReason bit) {
    return (static_cast<std::uint32_t>(flags) & static_cast<std::uint32_t>(bit)) != 0;
}

// 設定温度は変更時点の値を保持する。運転状態と湿度は制御終了時にノードから読む。
struct AirconStateProposal {
    std::string airconKey;
    double requestedSetpoint = 0.0;
    double effectiveSetpoint = 0.0;
    AirconRecomputeReason reasons = AirconRecomputeReason::None;
    double processedHeatW = 0.0;
    std::optional<double> maxCapacityW;
    double currentFlowRate = 0.0;
    double proposedFlowRate = 0.0;

    AirconStateProposal() = default;
    template <typename NodeProps>
    AirconStateProposal(const std::string& key, const NodeProps& node, AirconRecomputeReason reason)
        : airconKey(key), requestedSetpoint(node.current_requested_pre_temp),
          effectiveSetpoint(node.current_pre_temp), reasons(reason) {}
};

inline AirconRecomputeReason aggregateProposalReasons(
    const std::vector<AirconStateProposal>& proposals) {
    AirconRecomputeReason all = AirconRecomputeReason::None;
    for (const auto& p : proposals) {
        all |= p.reasons;
    }
    return all;
}
