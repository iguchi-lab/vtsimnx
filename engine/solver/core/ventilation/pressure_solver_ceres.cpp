#include "core/ventilation/pressure_newton_ceres.h"
#include "core/ventilation/pressure_ceres_call.h"
#include "core/ventilation/pressure_ceres_trials.h"
#include "core/ventilation/pressure_newton.h"
#include "core/ventilation/pressure_mixed_passive_network.h"
#include "core/ventilation/pressure_coordinate_fan.h"
#include "core/ventilation/pressure_solver_trial_spec.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <iomanip>
#include <sstream>
#include <vector>

namespace {

std::string sanitizeLogLabel(const std::string& logMessage) {
    if (logMessage.empty()) return "ソルバー試行";
    size_t start = logMessage.find_first_not_of("- \t");
    std::string label = (start == std::string::npos) ? logMessage : logMessage.substr(start);
    size_t dots = label.find("...");
    if (dots != std::string::npos) {
        label = label.substr(0, dots);
    }
    while (!label.empty() && std::isspace(static_cast<unsigned char>(label.back()))) {
        label.pop_back();
    }
    if (label.empty()) {
        return "ソルバー試行";
    }
    return label;
}

std::string formatSeconds(double seconds) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << seconds;
    return oss.str();
}

} // namespace

PressureCeresTrials::PressureCeresTrials(VentilationNetwork& network, std::ostream& logFile)
    : network_(network), logFile_(logFile), flowEval_(network, logFile) {}

void PressureCeresTrials::logCeresTiming(const std::string& label,
                                    const ceres::Solver::Summary& summary,
                                    std::function<void(const std::string&)> logger) {
    std::string sanitized = sanitizeLogLabel(label);
    std::ostringstream oss;
    oss << "--------" << sanitized << " 所要時間: " << formatSeconds(summary.total_time_in_seconds) << "秒"
        << " (前処理 " << formatSeconds(summary.preprocessor_time_in_seconds) << "秒"
        << ", 残差評価 " << formatSeconds(summary.residual_evaluation_time_in_seconds) << "秒"
        << ", ヤコビアン評価 " << formatSeconds(summary.jacobian_evaluation_time_in_seconds) << "秒"
        << ", 線形ソルバー " << formatSeconds(summary.linear_solver_time_in_seconds) << "秒"
        << ", 最適化 " << formatSeconds(summary.minimizer_time_in_seconds) << "秒)";
    if (logger) {
        logger(oss.str());
    } else {
        writeLog(logFile_, oss.str());
    }
}

// =============================================================================
// Ceresソルバー実行ユーティリティ
// =============================================================================

PressureCeresTrials::TrialResult PressureCeresTrials::runSolverTrial(
    const std::string& startLog,
    const std::string& successLog,
    ceres::Problem& problem,
    ventilation::PressureSearchSummary& report,
    double successTolerance,
    const std::function<void(ceres::Solver::Options&)>& configureOptions,
    std::function<void(const std::string&)> logger,
    bool normalizeFlowResiduals) {
    ceres::Solver::Summary summary;
    auto log = [&](const std::string& msg) {
        if (msg.empty()) return;
        if (logger) logger(msg);
        else writeLog(logFile_, msg);
    };

    log(startLog);
    ceres::Solver::Options options;
    configureOptions(options);
    ventilation::selectPressureLinearSolver(options, problem.NumParameters());
    // function_tolerance は Ceres の相対停止条件。最終物理合否とは分離する。
    double usedTolerance = (options.function_tolerance > 0.0) ? options.function_tolerance : successTolerance;
    if (normalizeFlowResiduals) {
        // Uniform weighting preserves the pressure solution, including gauge
        // anchors. Only the retry is normalized; ordinary solves are unchanged.
        // Pressure problems use unconstrained Euclidean parameter blocks.
        const double scale = 1.0 / std::clamp(successTolerance, 1e-12, 1.0);
        const double weight = scale * scale;
        ceres::Problem::Options po;
        po.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        ceres::Problem normalized(po);
        std::vector<ceres::ResidualBlockId> blocks;
        problem.GetResidualBlocks(&blocks);
        for (auto block : blocks) {
            std::vector<double*> parameters;
            problem.GetParameterBlocksForResidualBlock(block, &parameters);
            auto* cost = const_cast<ceres::CostFunction*>(problem.GetCostFunctionForResidualBlock(block));
            normalized.AddResidualBlock(cost, new ceres::ScaledLoss(
                problem.GetLossFunctionForResidualBlock(block), weight, ceres::DO_NOT_TAKE_OWNERSHIP), parameters);
        }
        ventilation::solveWithCeres(options, &normalized, &summary);
        // Preserve original diagnostic cost units for subsequent fallback stages.
        summary.initial_cost /= weight;
        summary.final_cost /= weight;
        summary.fixed_cost /= weight;
        for (auto& iteration : summary.iterations) {
            iteration.cost /= weight;
            iteration.cost_change /= weight;
            iteration.gradient_max_norm /= weight;
            iteration.gradient_norm /= weight;
        }
    } else {
        ventilation::solveWithCeres(options, &problem, &summary);
    }
    logCeresTiming(startLog.empty() ? successLog : startLog, summary, logger);
    // trial「成功」= Ceres が CONVERGENCE を返し cost が有限。final_cost と ventTol は比較しない。
    bool converged = (summary.termination_type == ceres::CONVERGENCE) &&
                     std::isfinite(summary.final_cost);
    if (converged) {
        log(successLog);
    } else if (!converged) {
        // 収束しなかった場合の詳細情報を出力
        std::string terminationType;
        switch(summary.termination_type) {
            case ceres::CONVERGENCE:
                terminationType = "CONVERGENCE";
                break;
            case ceres::NO_CONVERGENCE:
                terminationType = "NO_CONVERGENCE (最大反復回数到達)";
                break;
            case ceres::FAILURE:
                terminationType = "FAILURE (計算失敗)";
                break;
            case ceres::USER_FAILURE:
                terminationType = "USER_FAILURE (ユーザー関数エラー)";
                break;
            default:
                terminationType = "UNKNOWN (" + std::to_string(static_cast<int>(summary.termination_type)) + ")";
        }
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "-----未収束: 終了理由=" << terminationType
            << ", Ceres cost=" << summary.final_cost
            << ", function_tol=" << usedTolerance
            << ", 反復回数=" << summary.num_successful_steps;
        log(oss.str());
    }
    TrialResult result;
    result.converged = converged;
    result.usedTolerance = usedTolerance;
    report = ventilation::pressureSearchSummary(summary);
    return result;
}

PressureCeresTrials::TrialResult PressureCeresTrials::runTwoStageRelaxation(
    const SimulationConstants& constants,
    ceres::Problem& problem,
    ventilation::PressureSearchSummary& report,
    const std::string& labelStage1,
    const std::string& labelStage2,
    const std::function<void(const ventilation::PressureSearchSummary&)>& afterStage1,
    std::function<void(const std::string&)> logger) {
    ceres::Solver::Summary summary;
    // 段階的緩和法:
    // - 段階1: 緩い許容誤差で前進
    // - 段階2: 厳しめ設定で収束判定（この許容誤差で成功判定）

    ceres::Solver::Options options1;
    options1.trust_region_strategy_type = ceres::DOGLEG;
    options1.linear_solver_type = ceres::DENSE_QR;
    options1.max_num_iterations = 200;
    ventilation::applyCeresStopTolerances(options1, constants, /*functionScale=*/100.0,
                                          /*parameterScale=*/100.0, /*gradientScale=*/10.0);
    options1.jacobi_scaling = true;
    options1.minimizer_progress_to_stdout = false;

    ventilation::solveWithCeres(options1, &problem, &summary);
    logCeresTiming(labelStage1, summary, logger);
    if (afterStage1) {
        afterStage1(ventilation::pressureSearchSummary(summary));
    }

    ceres::Solver::Options options2;
    options2.trust_region_strategy_type = ceres::DOGLEG;
    options2.linear_solver_type = ceres::DENSE_QR;
    options2.max_num_iterations = 1000;
    ventilation::applyCeresStopTolerances(options2, constants);
    options2.jacobi_scaling = true;
    options2.use_inner_iterations = true;
    options2.minimizer_progress_to_stdout = false;

    ventilation::solveWithCeres(options2, &problem, &summary);
    logCeresTiming(labelStage2, summary, logger);

    TrialResult result;
    result.usedTolerance = options2.function_tolerance;
    // 最終物理合否は solvePressures / fallback 側。ここは Ceres CONVERGENCE のみ。
    result.converged = (summary.termination_type == ceres::CONVERGENCE) &&
                       std::isfinite(summary.final_cost);
    report = ventilation::pressureSearchSummary(summary);
    return result;
}

PressureCeresTrials::TrialResult PressureCeresTrials::runUltraPreciseTrial(
    const SimulationConstants& constants,
    ceres::Problem& problem,
    ventilation::PressureSearchSummary& report,
    const std::string& labelTiming,
    double referenceCost,
    const std::function<void(double)>& onTolerance,
    std::function<void(const std::string&)> logger) {
    ceres::Solver::Summary summary;
    ceres::Solver::Options options;
    options.trust_region_strategy_type = ceres::DOGLEG;
    options.linear_solver_type = ceres::DENSE_QR;
    options.max_num_iterations = 5000;

    // Ceres 相対停止のみを緩和。最終物理合否（ventilationTolerance）とは分離する。
    // referenceCost は目的関数値（≈ ½‖r‖²）なので、残差スケールは √(2·cost)。
    const auto tols = ventilation::makePressureSolverTolerances(constants);
    const double residualScale = std::sqrt(std::max(0.0, 2.0 * referenceCost));
    const double tolFactor = std::clamp(
        residualScale / std::max(tols.massBalanceMaxAbs, 1e-30),
        1.0,
        1e3);
    ventilation::applyCeresStopTolerances(options, constants, tolFactor, tolFactor, tolFactor * 10);
    options.jacobi_scaling = true;
    options.use_inner_iterations = true;
    options.inner_iteration_tolerance = 1e-12;
    options.max_trust_region_radius = 1e2;
    options.initial_trust_region_radius = 1e0;
    options.min_trust_region_radius = 1e-8;
    options.minimizer_progress_to_stdout = false;

    if (onTolerance) {
        onTolerance(options.function_tolerance);
    }

    ventilation::solveWithCeres(options, &problem, &summary);
    logCeresTiming(labelTiming, summary, logger);

    TrialResult result;
    result.usedTolerance = options.function_tolerance;
    result.converged = (summary.termination_type == ceres::CONVERGENCE) &&
                       std::isfinite(summary.final_cost);
    report = ventilation::pressureSearchSummary(summary);
    return result;
}

// =============================================================================
// プライマリソルバー（初回圧力計算）
// =============================================================================

void PressureCeresTrials::searchPrimaryPressure(const SimulationConstants& constants,
                                       const std::function<ceres::Problem&()>& fallbackProblem,
                                       ventilation::PressureSearchSummary& summary,
                                       SolverSetup& setup,
                                       double massBalanceMaxAbs,
                                       bool refineForCoupling,
                                       ventilation::PressureNewtonCache* cache) {
    bool stopSearch = false;
    setup.acceptedEvaluation.reset();
    // A trial can end the search, but this flag never authorizes its output.
    auto checkSearchStop = [&]() -> bool {
        if (!std::isfinite(summary.final_cost)) return false;
        VertexPressures vertexPressures =
            flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParameterIndexVec);
        const double massBalanceRelative =
            effectiveVentilationBalanceRelativeTolerance(constants);
        auto eval = flowEval_.evaluatePressureSolution(
            vertexPressures, massBalanceMaxAbs, /*keepBranchFlows=*/true, massBalanceRelative);
        if (eval.flowOk && eval.accepted) {
            stopSearch = true;
            writeDomainLog(logFile_, "圧力", "物理収支合格のため試行を終了します (mass_maxAbs=" +
                                   std::to_string(eval.solvedNodeMetrics.maxAbs) + ")");
            setup.acceptedEvaluation.emplace(SolverSetup::AcceptedEvaluation{
                std::move(vertexPressures), std::move(eval)});
            return true;
        }
        if (eval.flowOk) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(6);
            oss << "物理収支未達: mass_maxAbs=" << eval.solvedNodeMetrics.maxAbs
                << " > tol=" << massBalanceMaxAbs
                << " → 次の手法へ";
            writeDomainLog(logFile_, "圧力", oss.str());
        } else {
            writeDomainLog(logFile_, "圧力", "物理収支評価失敗: " + eval.detail + " → 次の手法へ");
        }
        return false;
    };

    // まず自前の Gauss–Newton（疎 QR・直線探索）で解く。物理収支に合格すればそれを採り、
    // 合格しなければ（未収束・特異・直線探索失敗を含む）従来の Ceres 試行に進む。
    // Experimental: keep the same strict target, but allow an improved
    // unfinished refinement LM candidate through the same physical gate as Ceres.
    // Ordinary pressure solves still require the original strict residual target.
    setup.newtonAttempted = false;
    setup.newtonAccepted = false;
    setup.newtonIterations = 0;
    {
        ventilation::PressureNewtonOptions newtonOptions;
        newtonOptions.residualTol = refineForCoupling ? std::min(1e-13, 0.1 * massBalanceMaxAbs) : 0.1 * massBalanceMaxAbs;
        // 反復上限は Ceres 試行と同じ maxInnerIterations を超えない
        newtonOptions.maxIterations = static_cast<int>(std::min<std::size_t>(30, constants.maxInnerIterations));
        // Preserve useful ordinary-Newton progress for LM within the same total
        // iteration budget. Coupling refinement keeps its existing trajectory.
        const auto initialPressures = setup.pressures;
        newtonOptions.retainFailedCandidate = !refineForCoupling;
        auto newton=cache ? cache->solve(newtonOptions)
                          : ventilation::solvePressureNewton(fallbackProblem(),newtonOptions);
        // An ordinary retained Newton iterate only seeds LM. Its acceptance
        // still requires the original strict residual target and physical check.
        if (newton.usable && !newton.finished) {
            const auto iterations = newton.iterations;
            newtonOptions.damped = true;
            // Allow two additional local Newton polishing attempts *within*
            // the existing LM budget, only for ordinary pressure solves.
            if (!refineForCoupling) newtonOptions.polishIterations = 3;
            // Retain only a finite, cost-improved LM iterate; the native solver
            // restores on unusable/evaluation failure. This does not change its target.
            newtonOptions.retainFailedCandidate = refineForCoupling;
            newtonOptions.maxIterations = static_cast<int>(std::min<std::size_t>(
                100, constants.maxInnerIterations - std::min<std::size_t>(
                    constants.maxInnerIterations, static_cast<std::size_t>(iterations))));
            if (newtonOptions.maxIterations > 0) {
                auto lm=cache ? cache->solve(newtonOptions)
                              : ventilation::solvePressureNewton(fallbackProblem(),newtonOptions);
                lm.iterations += iterations;
                writeDomainLog(logFile_, "圧力", std::string("LM: ") + (lm.finished ? "accepted residual" : lm.reason));
                newton = lm;
            }
        }
        if (newton.usable) {
            setup.newtonAttempted = true;
            setup.newtonIterations = newton.iterations;
            summary = ventilation::PressureSearchSummary{};
            summary.initial_cost = newton.initialCost;
            summary.final_cost = newton.finalCost;
            summary.termination_type = newton.finished ? ventilation::PressureTermination::Converged : ventilation::PressureTermination::NoConvergence;
            summary.num_successful_steps = newton.iterations;
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(6)
                << "Newton: " << (newton.finished ? "収束" : "未収束") << " | iter=" << newton.iterations
                << " | cost=" << newton.finalCost
                << " | layout_reused=" << newton.reusedLayout
                << " | analyses=" << newton.patternAnalyses
                << " | factorizations=" << newton.factorizations
                << " | value_updates=" << newton.valueUpdates;
            const bool refinementCandidate = refineForCoupling && newton.candidateRetained;
            if (!newton.finished) oss << " | 理由=" << newton.reason
                << (refinementCandidate ? " | refinement LM candidate: strict target not met" : " → Ceres");
            writeDomainLog(logFile_, "圧力", oss.str());
            if ((newton.finished || refinementCandidate) && checkSearchStop()) {
                setup.newtonAccepted = true;
                return;
            }
        }
        // Undo ordinary continuation or a retained rejected refinement LM
        // candidate. Other refinement paths keep the original Ceres seed.
        if (!refineForCoupling || newton.candidateRetained) {
            std::copy(initialPressures.begin(), initialPressures.end(), setup.pressures.begin());
        }
    }

    // Before invoking a backend, try an equivalent mixed P/Q formulation
    // only for supported passive, anchored networks. Rejected candidates
    // leave the original Ceres seed and acceptance rules unchanged.
    if (!refineForCoupling) {
        auto mixed = ventilation::tryNativeMixedPassive(
            network_, flowEval_, setup, constants, massBalanceMaxAbs, logFile_);
        if (mixed.result.eligible) {
            setup.newtonAttempted = true;
            setup.newtonIterations += mixed.result.solve.iterations;
        }
        if (mixed.candidate) {
            std::copy(mixed.candidate->pressures.begin(), mixed.candidate->pressures.end(),
                      setup.pressures.begin());
            setup.newtonAccepted = true;
            summary = ventilation::PressureSearchSummary{};
            summary.initial_cost = mixed.result.solve.initialCost;
            summary.final_cost = mixed.result.solve.finalCost;
            summary.termination_type = ventilation::PressureTermination::Converged;
            summary.num_successful_steps = mixed.result.solve.iterations;
            setup.acceptedEvaluation.emplace(std::move(mixed.candidate->accepted));
            return;
        }
    }
    
    if (!refineForCoupling && cache) {
        auto fan = ventilation::tryFanCoordinatePressure(
            network_, flowEval_, setup, constants, massBalanceMaxAbs, *cache, logFile_);
        if (fan.attempted) {
            setup.newtonAttempted = true;
            setup.newtonIterations += fan.iterations;
        }
        if (fan.candidate) {
            std::copy(fan.candidate->pressures.begin(), fan.candidate->pressures.end(),
                      setup.pressures.begin());
            setup.newtonAccepted = true;
            summary = ventilation::PressureSearchSummary{};
            summary.initial_cost = fan.solve.initialCost;
            summary.final_cost = fan.solve.finalCost;
            summary.termination_type = ventilation::PressureTermination::Converged;
            summary.num_successful_steps = fan.iterations;
            setup.acceptedEvaluation.emplace(std::move(fan.candidate->accepted));
            return;
        }
    }

    auto& problem=fallbackProblem();
    const auto& trials = ventilation::primaryTrustRegionTrials();
    if (refineForCoupling) {
        writeDomainLog(logFile_, "圧力", "連成収束のため勾配精密化から開始します（物理許容値は維持）");
    }
    for (const auto& t : trials) {
        // The first trial can satisfy the flow tolerance with pressure drift.
        // On explicit coupling requests, start at the existing normalized retry.
        if (refineForCoupling && &t == &trials.front()) continue;
        (void)runSolverTrial(
                        t.startLog,
                        t.successLog,
                        problem,
                        summary,
                        constants.ventilationTolerance,
                        [&](ceres::Solver::Options& o) { t.configure(o, constants); }, {}, t.normalizeFlowResiduals);
        // Ceres 終了理由は診断のみ。物理合格で試行終了（NO_CONVERGENCE でも可）。
        if (checkSearchStop()) break;
    }

    if (!stopSearch) {
        writeDomainLog(logFile_, "圧力", "⑤段階的緩和法でソルバーを再実行します...");
        TrialResult r = runTwoStageRelaxation(
            constants,
            problem,
            summary,
            "[圧力] ⑤段階的緩和法(段階1)",
            "[圧力] ⑤段階的緩和法(段階2)",
            [&](const ventilation::PressureSearchSummary& s1) {
                std::ostringstream oss;
                oss << std::scientific << std::setprecision(6);
                oss << "[圧力] 段階1完了: 残差=" << s1.final_cost
                    << ", 終了理由=";
                switch(s1.termination_type) {
                    case ventilation::PressureTermination::Converged: oss << "CONVERGENCE"; break;
                    case ventilation::PressureTermination::NoConvergence: oss << "NO_CONVERGENCE"; break;
                    case ventilation::PressureTermination::Failure: oss << "FAILURE"; break;
                    case ventilation::PressureTermination::UserFailure: oss << "USER_FAILURE"; break;
                    default: oss << "UNKNOWN(" << s1.termination_code << ")"; break;
                }
                oss << ", 反復回数=" << s1.num_successful_steps;
                writeDomainLog(logFile_, "圧力", oss.str());
            });
        (void)r;
        if (checkSearchStop()) {
            writeDomainLog(logFile_, "圧力", "段階的緩和法で物理収支が合格しました");
        } else {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(6);
            oss << "段階2後も物理未達: 終了理由=";
            switch(summary.termination_type) {
                case ventilation::PressureTermination::Converged: oss << "CONVERGENCE"; break;
                case ventilation::PressureTermination::NoConvergence: oss << "NO_CONVERGENCE (最大反復回数到達)"; break;
                case ventilation::PressureTermination::Failure: oss << "FAILURE (計算失敗)"; break;
                case ventilation::PressureTermination::UserFailure: oss << "USER_FAILURE (ユーザー関数エラー)"; break;
                default: oss << "UNKNOWN(" << summary.termination_code << ")"; break;
            }
            oss << ", 最終残差=" << summary.final_cost
                << ", 許容誤差=" << r.usedTolerance
                << ", 反復回数=" << summary.num_successful_steps;
            writeDomainLog(logFile_, "圧力", oss.str());
        }
    }

    if (!stopSearch) {
        (void)runSolverTrial(
            "[圧力] ⑥Line Search方式でソルバーを再実行します...",
            "[圧力] Line Search方式: Ceres相対停止 (CONVERGENCE)。物理収支は別判定",
            problem,
            summary,
            constants.ventilationTolerance,
            [&](ceres::Solver::Options& options) {
                ventilation::configureLineSearchLbfgs(options, constants);
            });
        if (checkSearchStop()) {
            writeDomainLog(logFile_, "圧力", "Line Search方式で物理収支が合格しました");
        }
    }

    if (!stopSearch) {
        writeDomainLog(logFile_, "圧力", "⑦超精密設定で最終試行します...");
        const double refCost = summary.final_cost;
        TrialResult r = runUltraPreciseTrial(
            constants,
            problem,
            summary,
            "[圧力] ⑦超精密設定",
            refCost,
            [&](double usedTol) {
                writeDomainLog(logFile_, "圧力", "調整済み許容誤差: " + std::to_string(usedTol));
            });
        if (checkSearchStop()) {
            writeDomainLog(logFile_, "圧力", "超精密設定で物理収支が合格しました");
        } else {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision(6);
            oss << "超精密設定後も物理未達: 終了理由=";
            switch(summary.termination_type) {
                case ventilation::PressureTermination::Converged: oss << "CONVERGENCE"; break;
                case ventilation::PressureTermination::NoConvergence: oss << "NO_CONVERGENCE (最大反復回数到達)"; break;
                case ventilation::PressureTermination::Failure: oss << "FAILURE (計算失敗)"; break;
                case ventilation::PressureTermination::UserFailure: oss << "USER_FAILURE (ユーザー関数エラー)"; break;
                default: oss << "UNKNOWN(" << summary.termination_code << ")"; break;
            }
            oss << ", 最終残差=" << summary.final_cost
                << ", 許容誤差=" << r.usedTolerance
                << ", 反復回数=" << summary.num_successful_steps;
            writeDomainLog(logFile_, "圧力", oss.str());
        }
    }

    if (!stopSearch) {
        writeDomainLog(logFile_, "圧力", "全てのソルバー手法で物理収支合格に至りませんでした"
                           "（Ceres相対停止と物理合否は別判定）");
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "最終 Ceres cost=" << summary.final_cost
            << " | mass_tol(物理)=" << massBalanceMaxAbs
            << " | 次へ: フォールバック";
            writeDomainLog(logFile_, "圧力", oss.str());
    }
}
