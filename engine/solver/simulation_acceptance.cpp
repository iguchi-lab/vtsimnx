#include "simulation_acceptance.h"

#include "aircon/aircon_controller.h"
#include "aircon/aircon_humidity_control.h"
#include "core/humidity/humidity_coupling.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "simulation_context.h"
#include "simulation_coupled_step.h"
#include "simulation_timestep_state.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <sstream>
#include <utility>

namespace simulation::detail {
namespace {

bool acceptedThermalConverged(Context& ctx, AcceptedStateSummary& summary) {
    if (anyUnphysicalCalcTemperature(ctx.thermal.getGraph())) return false;
    // 熱収支は水分と同じく対角係数で正規化した欠損を、連成の温度許容で判定する。
    // The humidity solve changes enthalpy after the thermal solve.
    // Refine only final acceptance, preserving stricter user settings.
    const double requested = couplingTemperatureTol(ctx.constants);
    const double temperatureTol = ctx.constants.moistEnthalpyEnabled
        ? std::min(requested, 1e-5) : requested;
    if (!ThermalSolverLinearDirect::validateCurrentState(
            ctx.thermal, ctx.constants, temperatureTol, ctx.logs, &summary.thermalDefectK)) {
        std::ostringstream message;
        message << "熱の受理検査不合格: defect_K=" << summary.thermalDefectK << ", tolerance_K=" << temperatureTol
                << ", thermal_max_W=" << ctx.thermal.getLastThermalMaxBalance();
        writeDomainLog(ctx.logs, "受入検査", message.str());
        return false;
    }
    return true;
}

// Reassemble transport from the accepted graph, independent of solver scratch.
// Recompute the normalized defect and the scaled residual from the final
// graph. HRV outlets obey a mixing equation, not a room inventory equation.
std::pair<double,double> humidityRowError(const Graph& graph, const HumidityNetworkTerms& terms,
                                          Vertex v, double dt, double explained) {
    const auto mix = terms.boundaryMix.find(v);
    if (mix != terms.boundaryMix.end()) {
        double error = graph[v].current_x;
        for (const auto& [from, weight] : mix->second)
            error -= weight * graph[from].current_x;
        return {std::abs(error), error};
    }
    const double capacity = graph[v].effectiveMoistureCapacity();
    double diagonal = capacity / dt + terms.outSum[v];
    for (const auto& link : terms.moistureLinks[v]) diagonal += link.second;
    return {std::abs(explained) / std::max(diagonal, 1e-30),
            explained * core::humidity::waterRowScale(capacity, dt)};
}

bool acceptedHumidityConverged(Context& ctx, const TimestepInitialState& initial,
                               AcceptedStateSummary& summary) {
    const auto& graph = ctx.thermal.getGraph();
    auto& workspace = ctx.humidity.evaluationWorkspace();
    auto& terms = workspace.terms;
    auto& water = workspace.balance;
    double& waterDefect = summary.humidityDefectKgKg;
    double& waterRelativeResidual = summary.humidityRelativeResidual;
    ctx.humidity.buildStepTerms(static_cast<const ThermalNetwork&>(ctx.thermal).nodeStateView(),
                                ctx.ventilation, terms, core::humidity::useDryRecoveryRows(ctx.constants));
    core::humidity::evaluateMoistureBalanceTerms(
        graph, terms, initial.humidityX, ctx.constants.timestep, water);
    const auto& linear = ctx.humidity.humiditySolverContext();
    if (!terms.updateVertices.empty() &&
        (!linear.factorized || terms.updateVertices != linear.updateVertices)) return false;
    // Ideal-room-load set nodes carry a moisture residual equal to the
    // ideal AC sink S_ac = -required_moisture_kg_s. Explain it before
    // accepting the coupled state. Collect once; a nested vertex scan is N².
    const auto idealRemovalBySetKey = aircon::humidity_control::idealRemovalByRoom(
        graph, ctx.thermal.humidityObservationNodes().idealUnits);
    auto idealRemovalAt = [&](Vertex roomV) -> double {
        if (idealRemovalBySetKey.empty()) return 0.0;
        auto it = idealRemovalBySetKey.find(graph[roomV].key);
        return it == idealRemovalBySetKey.end() ? 0.0 : it->second;
    };

    double residualSquared = 0.0;
    for (auto v : terms.updateVertices) {
        if (couplingHumidityUnphysical(graph[v].current_x)) return false;
        const auto [defect, scaled] = humidityRowError(graph, terms, v, ctx.constants.timestep,
                                                       water.residual[v] + idealRemovalAt(v));
        if (!std::isfinite(defect)) return false;
        waterDefect = std::max(waterDefect, defect);
        residualSquared += scaled * scaled;
    }
    // This is an absolute humidity defect; the linear solver tolerance is
    // a dimensionless relative residual and must not be mixed with it.
    const double tolerance = couplingHumidityTol(ctx.constants);
    if (waterDefect > tolerance) {
        writeDomainLog(ctx.logs, "受入検査", "水分収支未達: normalized=" + std::to_string(waterDefect));
        return false;
    }
    if (!terms.updateVertices.empty()) {
        waterRelativeResidual = core::humidity::relativeResidual(std::sqrt(residualSquared), linear.rhs.norm());
        const double linearTolerance = core::humidity::linearTolerance(ctx.constants.humiditySolverTolerance);
        if (!std::isfinite(waterRelativeResidual) || waterRelativeResidual > linearTolerance) {
            std::ostringstream message;
            message << "最終水分収支未達: relative=" << waterRelativeResidual
                    << ", tolerance=" << linearTolerance;
            writeDomainLog(ctx.logs, "受入検査", message.str());
            return false;
        }
    }
    return true;
}

bool acceptedLatentConverged(Context& ctx, const SeparatedHeatSources& heatSources,
                             AcceptedStateSummary& summary) {
    auto& workspace = ctx.humidity.evaluationWorkspace();
    auto& raw = workspace.latentHeat;
    double& latentDefect = summary.latentDefectW;
    evaluatePhaseChangeHeat(ctx.thermal.getGraph(), workspace.balance, raw,
                            ctx.constants.moistEnthalpyEnabled ? &workspace.terms : nullptr);
    for (size_t i = 0; i < raw.size(); ++i) {
        const double defect = std::abs(raw[i] - heatSources.humidityLatent[i]);
        const double tolerance = couplingLatentTolW(
            ctx.constants, std::max(std::abs(raw[i]), std::abs(heatSources.humidityLatent[i])));
        if (!std::isfinite(defect) || defect > tolerance) return false;
        latentDefect = std::max(latentDefect, defect);
    }
    return true;
}

} // namespace

// One acceptance gate for the state that will be exported. A small update or
// an earlier successful sub-solve is not a substitute for these residuals.
std::optional<AcceptedStateSummary> evaluateAcceptedState(
    Context& ctx, const TimestepInitialState& initial,
    const SeparatedHeatSources& heatSources, const CoupledStepData& step) {
    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::Convergence);
    // Validation only: classify every rejected final candidate without altering
    // the rejection or its subsequent recovery.
    AcceptedStateSummary summary;
    const auto reject = [&](const char* reason) -> std::optional<AcceptedStateSummary> {
        const char* flag = std::getenv("VTSIMNX_PROBE_SEQUENTIAL");
        if (flag && std::string_view(flag) == "trace") {
            std::fprintf(stderr, "ACCEPTANCE_PROBE\t%ld\t%s\t%.17g\t%.17g\t%.17g\t%.17g\n",
                         static_cast<long>(ctx.simulationTimestepIndex + 1), reason,
                         summary.thermalDefectK, summary.humidityDefectKgKg,
                         summary.humidityRelativeResidual, summary.latentDefectW);
        }
        return std::nullopt;
    };
    if (step.controlOnly) return reject("control_only");
    const auto& flows = step.flowRates;
    if (ctx.constants.pressureCalc && !ctx.ventilation.getLastPressureConverged()) return reject("pressure");
    if (ctx.constants.temperatureCalc && !acceptedThermalConverged(ctx, summary)) return reject("thermal");
    if (ctx.constants.humidityCalc && !acceptedHumidityConverged(ctx, initial, summary)) return reject("humidity");
    if (ctx.constants.latentCouplingActive() &&
        !acceptedLatentConverged(ctx, heatSources, summary)) return reject("latent");
    if (ctx.constants.temperatureCalc) {
        const auto tol = ctx.constants.humidityCalc
            ? std::optional<double>{couplingHumidityTol(ctx.constants)} : std::nullopt;
        if (!ctx.aircon.checkAcceptedState(ctx.thermal, flows, tol, ctx.logs)) return reject("aircon");
    }
    summary.thermalMaxW = ctx.thermal.getLastThermalMaxBalance();
    return summary;
}

void logAcceptedStateSummary(Context& ctx, const AcceptedStateSummary& summary) {
    if (ctx.constants.logVerbosity <= 0) return;
    std::ostringstream message;
    message << "最終状態整合: thermal_max_W=" << summary.thermalMaxW
            << ", thermal_defect_K=" << summary.thermalDefectK
            << ", humidity_defect_kgkg=" << summary.humidityDefectKgKg
            << ", latent_defect_W=" << summary.latentDefectW
            << ", humidity_relative_residual=" << summary.humidityRelativeResidual;
    writeDomainLog(ctx.logs, "受入検査", message.str());
}

} // namespace simulation::detail
