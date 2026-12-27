#pragma once

#include <optional>

struct CoupledStepData;
namespace simulation {
struct Context;
namespace detail {
struct TimestepInitialState;
struct SeparatedHeatSources;

// 受理検査で得た欠損量。検査に合格した状態のログを、同じ状態に対して検査を
// 再実行せずに後から出すために保持する。
struct AcceptedStateSummary {
    double thermalMaxW = 0.0;
    double thermalDefectK = 0.0;
    double humidityDefectKgKg = 0.0;
    double latentDefectW = 0.0;
    double humidityRelativeResidual = 0.0;
};

std::optional<AcceptedStateSummary> evaluateAcceptedState(
    Context& ctx, const TimestepInitialState& initial,
    const SeparatedHeatSources& heatSources, const CoupledStepData& step);
void logAcceptedStateSummary(Context& ctx, const AcceptedStateSummary& summary);
} // namespace detail
} // namespace simulation
