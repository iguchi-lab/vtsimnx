#include "simulation_coupling_control.h"
#include "simulation_data_profile.h"

#include "simulation_error.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>

namespace simulation {
namespace detail {

namespace {
// Diagnostic ranking uses current changes only. Its latent reference
// remains the absolute tolerance, independent of the update scale.
std::string dominantChange(const InnerCouplingEval& e, const SimulationConstants& c,
                           bool humidityActive, bool latentActive) {
    const char* name = "none";
    double largest = -1.;
    const auto consider = [&](bool active, const char* label, double change, double tol) {
        if (!active) return;
        const double ratio = change / std::max(1e-30, tol);
        if (ratio > largest) {
            largest = ratio;
            name = label;
        }
    };
    consider(c.pressureCalc, "pressure", e.delta.pressureChange, e.pressureTol);
    consider(c.temperatureCalc, "temperature", e.delta.temperatureChange, e.temperatureTol);
    consider(humidityActive, "humidity", e.delta.humidityChange, e.humidityTol);
    consider(latentActive, "latent", e.delta.latentHeatChange, e.latentTol);
    return name;
}
} // namespace

InnerCouplingEval evaluateInnerCoupling(const SimulationConstants& constants,
                                        bool humidityActive,
                                        bool latentActive,
                                        std::size_t coupledIter,
                                        std::size_t minCouplingIterations,
                                        const CoupledDelta& delta,
                                        bool pressureConvergedAfterFirstSolve) {
    data_profile::Timer dataTimer(data_profile::Phase::Convergence);
    InnerCouplingEval eval;
    eval.delta = delta;
    eval.pressureTol = couplingPressureTol(constants);
    eval.temperatureTol = couplingTemperatureTol(constants);
    eval.humidityTol = couplingHumidityTol(constants);
    eval.latentTol = std::max(0.0, constants.couplingLatentAbsoluteToleranceW); // ログ用の絶対項

    // 1回目で pressure が未収束なら停止（従来と同じ）
    if (constants.pressureCalc && coupledIter == 1 && !pressureConvergedAfterFirstSolve) {
        eval.action = InnerCouplingAction::ThrowPressureNonConvergence;
        return eval;
    }

    // 連成計算が不要な場合、1回の計算後に抜ける
    if (!needsInnerCoupledIteration(constants)) {
        eval.action = InnerCouplingAction::BreakNoNeed;
        return eval;
    }

    const std::size_t minIters = std::max<std::size_t>(1, minCouplingIterations);
    if (coupledIter >= minIters) {
        if (delta.firstPassExact) {
            eval.action = InnerCouplingAction::BreakConverged;
            return eval;
        }
        using Check = InnerCouplingEval;
        // Predicted changes can close a row, but only current T and X
        // may trigger the tighter pressure solve below.
        const auto check = [&](Check::Blocker bit, bool active, double change, double next, double tol) {
            const bool still = !active || change < tol;
            if (!still && !(next < tol)) eval.blockers |= bit;
            return still;
        };
        check(Check::Pressure, constants.pressureCalc, delta.pressureChange,
              delta.nextPressureChange, eval.pressureTol);
        const bool tStill = check(Check::Temperature, constants.temperatureCalc,
                                  delta.temperatureChange, delta.nextTemperatureChange, eval.temperatureTol);
        const bool xStill = check(Check::Humidity, humidityActive,
                                  delta.humidityChange, delta.nextHumidityChange, eval.humidityTol);
        if (latentActive && !delta.latentSettled(constants)) eval.blockers |= Check::Latent;
        if (!eval.blockers) {
            eval.action = InnerCouplingAction::BreakConverged;
            return eval;
        }
        // Near a pressure reversal a coarse pressure solve can keep the
        // temperature just outside tolerance. Refine the next solve only.
        const bool smallJointResidual = coupledIter >= 24 && (eval.blockers & Check::Temperature) &&
            delta.pressureChange <= 16 * eval.pressureTol &&
            delta.temperatureChange <= 16 * eval.temperatureTol;
        eval.refinePressure = (eval.blockers & Check::Pressure) &&
            !(eval.blockers & Check::Latent) && (tStill || smallJointResidual) &&
            xStill && std::isfinite(delta.pressureChange);
    }

    if (coupledIter >= effectiveMaxCouplingIterations(constants)) {
        eval.refinePressure = false;
        eval.dominant = dominantChange(eval, constants, humidityActive, latentActive);
        eval.action = InnerCouplingAction::ThrowMaxIteration;
        return eval;
    }

    eval.action = InnerCouplingAction::Continue;
    return eval;
}

void logHumiditySolverNotConverged(std::ostream& logs,
                                   bool logEnabled,
                                   const core::humidity::HumiditySolveStats& stats) {
    if (!logEnabled || stats.converged) return;
    writeDomainLog(
        logs,
        "湿気",
        "ソルバ未収束(停止): iter=" + std::to_string(stats.iterations) +
            ", relativeResidual=" + std::to_string(stats.finalRelativeResidual) +
            ", active=" + std::to_string(stats.activeVertices));
}

void logPressureFallbackStop(std::ostream& logs, bool logEnabled) {
    if (!logEnabled) return;
    writeDomainLog(logs, "連成", "[ERROR] フォールバック後も未収束のため停止します（最終通常解の再試行は無効化）");
}

void logInnerCouplingNotNeeded(std::ostream& logs, bool logEnabled) {
    if (!logEnabled) return;
    writeDomainLog(logs, "連成", "内側連成反復は不要です（有効状態量が1つ以下）");
}

void logInnerCouplingDelta(std::ostream& logs,
                           bool logEnabled,
                           const CoupledDelta& delta,
                           double latentAppliedW,
                           const core::humidity::HumiditySolveStats& humidityStats) {
    if (!logEnabled) return;
    writeDomainLog(
        logs,
        "連成",
        "圧力変化量: " + std::to_string(delta.pressureChange) +
            " Pa, 温度変化量: " + std::to_string(delta.temperatureChange) +
            " K, 湿気変化量: " + std::to_string(delta.humidityChange) +
            " kg/kg(DA), 潜熱変化量: " + std::to_string(delta.latentHeatChange) +
            " W, 潜熱反映: " + std::to_string(latentAppliedW) +
            " W, 湿気反復: " + std::to_string(humidityStats.iterations) +
            ", 湿気相対残差: " + std::to_string(humidityStats.finalRelativeResidual));
}

void logInnerCouplingConverged(std::ostream& logs, bool logEnabled, std::size_t coupledIter) {
    if (!logEnabled) return;
    writeDomainLog(logs, "連成", "空気-熱-湿気 連成計算が収束しました (" + std::to_string(coupledIter) + "回)");
}

void logInnerCouplingMaxIteration(std::ostream& logs,
                                  bool logEnabled,
                                  std::size_t coupledIter,
                                  const InnerCouplingEval& eval,
                                  double latentAppliedW,
                                  const core::humidity::HumiditySolveStats& humidityStats) {
    if (!logEnabled) return;
    std::ostringstream oss;
    oss << "連成計算が最大反復回数に到達: iter=" << coupledIter
        << ", dominant=" << eval.dominant
        << ", pressure=" << eval.delta.pressureChange << "/" << eval.pressureTol
        << ", temperature=" << eval.delta.temperatureChange << "/" << eval.temperatureTol
        << ", humidity=" << eval.delta.humidityChange << "/" << eval.humidityTol
        << ", latentApplied=" << latentAppliedW << " W"
        << ", humidityIter=" << humidityStats.iterations
        << ", humidityRelativeResidual=" << humidityStats.finalRelativeResidual;
    writeDomainLog(logs, "連成", oss.str());
}

void logAirconRecompute(std::ostream& logs, bool logEnabled) {
    if (!logEnabled) return;
    writeDomainLog(logs, "空調", "制御の修正が行われました。再計算を実行します。");
}

void logOuterLoopConverged(std::ostream& logs, bool logEnabled, int loopIndex1Based) {
    if (!logEnabled) return;
    writeDomainLog(logs, "連成",
             "圧力-温度連成計算-エアコン制御ループ " +
                 std::to_string(loopIndex1Based) + " が収束しました。");
}

void logTimestepFinished(std::ostream& logs, bool logEnabled, std::size_t totalIterations) {
    if (!logEnabled) return;
    writeDomainLog(logs, "連成",
             "タイムステップ終了  総連成反復回数: " + std::to_string(totalIterations),
             true);
}

void ensureOuterAirconLoopConverged(bool outerLoopConverged) {
    if (outerLoopConverged) return;
    throw simulation::Error(
        simulation::ErrorCode::AirconMaxIterations,
        "Aircon control did not converge within the iteration limit");
}

} // namespace detail
} // namespace simulation
