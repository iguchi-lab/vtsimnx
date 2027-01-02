#pragma once

#include <optional>
#include <string_view>

namespace coupled_solver {

enum class Method { DirectNewton, CoupledNewton };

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
    // The retired pressure-seed CLI name now requests a complete PT
    // solution. There is no separate pressure prediction step.
    bool direct() const { return name == directName || name == "newton"; }
    bool coupled() const { return coupledHvac() || moist() || direct(); }
    std::optional<Method> method() const {
        if (direct()) return Method::DirectNewton;
        if (coupledHvac() || moist()) return Method::CoupledNewton;
        return std::nullopt;
    }
};

} // namespace coupled_solver
