#pragma once

#include <optional>
#include <string_view>

namespace coupled_solver {

enum class Method { Newton, DirectNewton, CoupledNewton };

// Shared interpretation of legacy mode names. The solver passes its selected
// trial; equipment comparisons pass only the explicit environment setting.
struct TrialMode {
    static constexpr auto automaticName = "auto_hvac";
    static constexpr auto hvacName = "newton_hvac";
    static constexpr auto moistName = "newton_moist_coupled";
    static constexpr auto directName = "newton_direct";

    std::string_view name;
    explicit TrialMode(const char* raw = nullptr) : name(raw ? raw : "") {}

    bool automatic() const { return name == automaticName; }
    bool moist() const { return name == moistName; }
    bool coupledHvac() const { return automatic() || name == hvacName; }
    // Sequential comparisons keep the load basis without a coupled trial.
    bool usesHvacLoads() const { return coupledHvac() || name == "sequential_hvac"; }
    bool coupled() const { return coupledHvac() || moist(); }
    bool useNewton(bool selected) const { return coupled() && (!automatic() || selected); }
    bool retriesBoundary(std::string_view change, bool selected) const {
        // Updated coil humidity can change total capacity even at fixed T and flow.
        // The PT capacity search owns its bracket until it settles.
        return !change.empty() && (moist() || (automatic() && selected && change != "capacity"));
    }
    std::optional<Method> method() const {
        if (coupled()) return Method::CoupledNewton;
        if (name == directName) return Method::DirectNewton;
        if (name == "newton") return Method::Newton;
        return std::nullopt;
    }
};

} // namespace coupled_solver
