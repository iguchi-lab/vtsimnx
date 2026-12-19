#include "sim_constants_parser.h"
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <sstream>
#include "parser_utils.h"
#include "utils/utils.h"

SimulationConstants parseSimulationConstants(const nlohmann::json& config,
                                             std::ostream& logs)
{
    SimulationConstants outConstants;
    // ログ冗長度（任意, 既定 1）
    outConstants.logVerbosity = parser_utils::readVerbosity(config);
    const bool logEnabled = (outConstants.logVerbosity > 0);
    if (logEnabled) {
        writeLog(logs, "シミュレーション定数を解析中...");
    }
    // ルート検証
    if (!config.contains("simulation") || !config["simulation"].is_object()) {
        throw std::runtime_error("Missing or invalid 'simulation' object");
    }
    const auto& sim = config["simulation"];
    if (sim.contains("thermal_solver")) {
        const auto& mode = sim.at("thermal_solver");
        if (mode != "direct" && mode != "condensed")
            throw std::runtime_error("simulation.thermal_solver must be direct or condensed");
        outConstants.useCondensedThermal = (mode == "condensed");
    } else {
        outConstants.autoCondensedThermal = true;
    }
    // インデックス情報
    if (!sim.contains("index") || !sim["index"].is_object()) {
        throw std::runtime_error("Missing or invalid 'simulation.index' object");
    }
    const auto& idx = sim["index"];
    if (!idx.contains("start") || !idx["start"].is_string()) {
        throw std::runtime_error("Missing or invalid 'simulation.index.start' (string required)");
    }
    outConstants.startTime = idx["start"];
    auto logLine = [&](const auto& formatter) {
        if (!logEnabled) return;
        std::ostringstream oss;
        formatter(oss);
        writeLog(logs, oss.str());
    };

    logLine([&](std::ostringstream& oss) {
        oss << "  ログ冗長度(verbosity): " << outConstants.logVerbosity;
    });

    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション開始時刻: " << outConstants.startTime;
    });
    if (!idx.contains("end") || !idx["end"].is_string()) {
        throw std::runtime_error("Missing or invalid 'simulation.index.end' (string required)");
    }
    outConstants.endTime   = idx["end"];
    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション終了時刻: " << outConstants.endTime;
    });
    if (!idx.contains("timestep") || !idx["timestep"].is_number()) {
        throw std::runtime_error("Missing or invalid 'simulation.index.timestep' (number required)");
    }
    outConstants.timestep  = idx["timestep"];
    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション時間ステップ: " << outConstants.timestep;
    });
    if (!idx.contains("length") || !idx["length"].is_number()) {
        throw std::runtime_error("Missing or invalid 'simulation.index.length' (number required)");
    }
    outConstants.length    = idx["length"];
    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション長さ: " << outConstants.length;
    });

    // 許容誤差
    if (!sim.contains("tolerance") || !sim["tolerance"].is_object()) {
        throw std::runtime_error("Missing or invalid 'simulation.tolerance' object");
    }
    const auto& tol = sim["tolerance"];
    if (!tol.contains("ventilation") || !tol["ventilation"].is_number()) {
        throw std::runtime_error("Missing or invalid 'simulation.tolerance.ventilation' (number required)");
    }
    outConstants.ventilationTolerance = tol["ventilation"];
    logLine([&](std::ostringstream& oss) {
        oss << "  圧力許容誤差: " << outConstants.ventilationTolerance;
    });
    if (tol.contains("ventilation_relative")) {
        if (!tol["ventilation_relative"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.ventilation_relative' (number required)");
        }
        const double rtol = tol["ventilation_relative"].get<double>();
        if (!(rtol >= 0.0) || !std::isfinite(rtol)) {
            throw std::runtime_error(
                "Invalid 'simulation.tolerance.ventilation_relative' (non-negative finite number required)");
        }
        outConstants.ventilationBalanceRelativeTolerance = rtol;
        logLine([&](std::ostringstream& oss) {
            oss << "  換気収支相対許容: " << outConstants.ventilationBalanceRelativeTolerance;
        });
    }
    if (tol.contains("pressure_flow_linear_limit")) {
        if (!tol["pressure_flow_linear_limit"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.pressure_flow_linear_limit' (number required)");
        }
        const double limitPa = tol["pressure_flow_linear_limit"].get<double>();
        if (!(limitPa > 0.0) || !std::isfinite(limitPa)) {
            throw std::runtime_error(
                "Invalid 'simulation.tolerance.pressure_flow_linear_limit' (positive finite number required)");
        }
        outConstants.pressureFlowLinearLimitPa = limitPa;
        logLine([&](std::ostringstream& oss) {
            oss << "  小差圧線形化しきい値[Pa]: " << outConstants.pressureFlowLinearLimitPa;
        });
    }
    if (tol.contains("fan_smoothing_width")) {
        if (!tol["fan_smoothing_width"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.fan_smoothing_width' (number required)");
        }
        const double widthPa = tol["fan_smoothing_width"].get<double>();
        if (!(widthPa > 0.0) || !std::isfinite(widthPa)) {
            throw std::runtime_error(
                "Invalid 'simulation.tolerance.fan_smoothing_width' (positive finite number required)");
        }
        outConstants.fanCurveSmoothingWidthPa = widthPa;
        logLine([&](std::ostringstream& oss) {
            oss << "  ファン平滑化幅[Pa]: " << outConstants.fanCurveSmoothingWidthPa;
        });
    }
    if (!tol.contains("thermal") || !tol["thermal"].is_number()) {
        throw std::runtime_error("Missing or invalid 'simulation.tolerance.thermal' (number required)");
    }
    outConstants.thermalTolerance = tol["thermal"];
    // 用途別の正本。個別キーが無ければ thermal を共通初期値として埋める（後方互換）。
    outConstants.airconTemperatureToleranceK = outConstants.thermalTolerance;
    outConstants.thermalBalanceToleranceW = outConstants.thermalTolerance;
    outConstants.thermalLinearResidualRelativeTolerance = outConstants.thermalTolerance;
    logLine([&](std::ostringstream& oss) {
        oss << "  温度許容誤差(thermal/互換・空調[K]): " << outConstants.thermalTolerance;
    });
    if (tol.contains("aircon_temperature")) {
        if (!tol["aircon_temperature"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.aircon_temperature' (number required)");
        }
        outConstants.airconTemperatureToleranceK = tol["aircon_temperature"];
        logLine([&](std::ostringstream& oss) {
            oss << "  空調温度許容誤差[K]: " << outConstants.airconTemperatureToleranceK;
        });
    }
    // 再起動ヒステリシス床。thermal とは独立。未指定は 0.01 K。
    outConstants.airconRestartBandK = 0.01;
    if (tol.contains("aircon_restart_band")) {
        if (!tol["aircon_restart_band"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.aircon_restart_band' (number required)");
        }
        const double band = tol["aircon_restart_band"].get<double>();
        if (!(band >= 0.0) || !std::isfinite(band)) {
            throw std::runtime_error(
                "Invalid 'simulation.tolerance.aircon_restart_band' (non-negative finite number required)");
        }
        outConstants.airconRestartBandK = band;
        outConstants.airconRestartBandExplicit = true;
        logLine([&](std::ostringstream& oss) {
            oss << "  空調再起動ヒステリシス床[K]: " << outConstants.airconRestartBandK;
        });
    }
    if (tol.contains("thermal_balance")) {
        if (!tol["thermal_balance"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.thermal_balance' (number required)");
        }
        outConstants.thermalBalanceToleranceW = tol["thermal_balance"];
        logLine([&](std::ostringstream& oss) {
            oss << "  熱収支許容誤差[W]: " << outConstants.thermalBalanceToleranceW;
        });
    }
    if (tol.contains("thermal_linear_residual")) {
        if (!tol["thermal_linear_residual"].is_number()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.tolerance.thermal_linear_residual' (number required)");
        }
        outConstants.thermalLinearResidualRelativeTolerance = tol["thermal_linear_residual"];
        logLine([&](std::ostringstream& oss) {
            oss << "  熱線形残差相対許容: " << outConstants.thermalLinearResidualRelativeTolerance;
        });
    }
    if (!tol.contains("convergence") || !tol["convergence"].is_number()) {
        throw std::runtime_error("Missing or invalid 'simulation.tolerance.convergence' (number required)");
    }
    outConstants.convergenceTolerance = tol["convergence"];
    logLine([&](std::ostringstream& oss) {
        oss << "  収束許容誤差: " << outConstants.convergenceTolerance;
    });

    // 連成反復の停止判定（任意）
    if (tol.contains("coupling_pressure")) {
        if (!tol["coupling_pressure"].is_number()) {
            throw std::runtime_error("Missing or invalid 'simulation.tolerance.coupling_pressure' (number required)");
        }
        outConstants.couplingPressureTolerance = tol["coupling_pressure"];
        logLine([&](std::ostringstream& oss) {
            oss << "  連成(圧力)許容誤差: " << outConstants.couplingPressureTolerance;
        });
    }
    if (tol.contains("coupling_temperature")) {
        if (!tol["coupling_temperature"].is_number()) {
            throw std::runtime_error("Missing or invalid 'simulation.tolerance.coupling_temperature' (number required)");
        }
        outConstants.couplingTemperatureTolerance = tol["coupling_temperature"];
        logLine([&](std::ostringstream& oss) {
            oss << "  連成(温度)許容誤差: " << outConstants.couplingTemperatureTolerance;
        });
    }
    if (tol.contains("coupling_humidity")) {
        if (!tol["coupling_humidity"].is_number()) {
            throw std::runtime_error("Missing or invalid 'simulation.tolerance.coupling_humidity' (number required)");
        }
        outConstants.couplingHumidityTolerance = tol["coupling_humidity"];
        logLine([&](std::ostringstream& oss) {
            oss << "  連成(湿気)許容誤差: " << outConstants.couplingHumidityTolerance;
        });
    }
    bool customMaxInner = false;
    outConstants.maxInnerIterations = 100;
    auto readPositiveSizeT = [](const nlohmann::json& value, const char* path) -> std::size_t {
        if (!value.is_number_integer() || value.get<int>() <= 0) {
            throw std::runtime_error(std::string("Missing or invalid '") + path +
                                     "' (positive integer required)");
        }
        return static_cast<std::size_t>(value.get<int>());
    };
    if (sim.contains("iteration")) {
        if (!sim["iteration"].is_object()) {
            throw std::runtime_error("Missing or invalid 'simulation.iteration' object");
        }
        const auto& iteration = sim["iteration"];
        if (iteration.contains("max_inner")) {
            outConstants.maxInnerIterations =
                readPositiveSizeT(iteration["max_inner"], "simulation.iteration.max_inner");
            customMaxInner = true;
        }
    } else if (sim.contains("max_inner_iteration")) {
        outConstants.maxInnerIterations =
            readPositiveSizeT(sim["max_inner_iteration"], "simulation.max_inner_iteration");
        customMaxInner = true;
    }
    logLine([&](std::ostringstream& oss) {
        oss << "  最大内部反復回数"
            << (customMaxInner ? "（設定値）: " : "（デフォルト値）: ")
            << outConstants.maxInnerIterations;
    });

    // 意味分離: 既定は maxInnerIterations と同じ。任意キーで上書き可。
    outConstants.maxCouplingIterations = outConstants.maxInnerIterations;
    outConstants.maxAirconControlIterations = outConstants.maxInnerIterations;
    if (sim.contains("iteration") && sim["iteration"].is_object()) {
        const auto& iteration = sim["iteration"];
        if (iteration.contains("max_coupling")) {
            outConstants.maxCouplingIterations =
                readPositiveSizeT(iteration["max_coupling"], "simulation.iteration.max_coupling");
        }
        if (iteration.contains("max_aircon_control")) {
            outConstants.maxAirconControlIterations = readPositiveSizeT(
                iteration["max_aircon_control"], "simulation.iteration.max_aircon_control");
        }
    }
    if (sim.contains("max_coupling_iteration")) {
        outConstants.maxCouplingIterations =
            readPositiveSizeT(sim["max_coupling_iteration"], "simulation.max_coupling_iteration");
    }
    if (sim.contains("max_aircon_control_iteration")) {
        outConstants.maxAirconControlIterations = readPositiveSizeT(
            sim["max_aircon_control_iteration"], "simulation.max_aircon_control_iteration");
    }
    logLine([&](std::ostringstream& oss) {
        oss << "  最大連成反復回数: " << outConstants.maxCouplingIterations
            << ", 最大空調制御反復回数: " << outConstants.maxAirconControlIterations;
    });

    // 3ネットワーク連成制御（任意）
    if (sim.contains("coupling")) {
        if (!sim["coupling"].is_object()) {
            throw std::runtime_error("Missing or invalid 'simulation.coupling' object");
        }
        const auto& cp = sim["coupling"];
        if (cp.contains("moisture_enabled")) {
            if (!cp["moisture_enabled"].is_boolean()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.moisture_enabled' (boolean required)");
            }
            outConstants.moistureCouplingEnabled = cp["moisture_enabled"];
        }
        if (cp.contains("humidity_relaxation")) {
            if (!cp["humidity_relaxation"].is_number()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.humidity_relaxation' (number required)");
            }
            outConstants.humidityRelaxation = cp["humidity_relaxation"];
        }
        if (cp.contains("temperature_relaxation")) {
            if (!cp["temperature_relaxation"].is_number()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.temperature_relaxation' (number required)");
            }
            outConstants.temperatureRelaxation = cp["temperature_relaxation"];
        }
        if (cp.contains("latent_relaxation")) {
            if (!cp["latent_relaxation"].is_number()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.latent_relaxation' (number required)");
            }
            outConstants.latentRelaxation = cp["latent_relaxation"];
        }
        if (cp.contains("latent_coupling_mode")) {
            if (cp["latent_coupling_mode"].is_string()) {
                const std::string mode = cp["latent_coupling_mode"].get<std::string>();
                if (mode == "disabled" || mode == "Disabled" || mode == "DISABLED") {
                    outConstants.latentCouplingMode = 0;
                } else if (mode == "from_humidity_change" || mode == "FromHumidityChange" ||
                           mode == "feedback_to_thermal" || mode == "FeedbackToThermal") {
                    // 実験用・非推奨（換気由来の Δx を相変化と誤認し得る）。将来削除予定。
                    outConstants.latentCouplingMode = 1;
                    logLine([&](std::ostringstream& oss) {
                        oss << "  [WARN] simulation.coupling.latent_coupling_mode="
                               "from_humidity_change は非推奨です。"
                               "材料相変化には from_phase_change、"
                               "換気潜熱には moist_enthalpy_enabled を使ってください。";
                    });
                } else if (mode == "from_phase_change" || mode == "FromPhaseChange") {
                    outConstants.latentCouplingMode = 2;
                } else {
                    throw std::runtime_error(
                        "Invalid 'simulation.coupling.latent_coupling_mode' "
                        "(disabled|from_phase_change|from_humidity_change)");
                }
            } else if (cp["latent_coupling_mode"].is_number_integer()) {
                outConstants.latentCouplingMode = cp["latent_coupling_mode"].get<int>();
                if (outConstants.latentCouplingMode < 0 || outConstants.latentCouplingMode > 2) {
                    throw std::runtime_error(
                        "Invalid 'simulation.coupling.latent_coupling_mode' (0|1|2)");
                }
                if (outConstants.latentCouplingMode == 1) {
                    logLine([&](std::ostringstream& oss) {
                        oss << "  [WARN] simulation.coupling.latent_coupling_mode=1 "
                               "(from_humidity_change) は非推奨です。"
                               "材料相変化には from_phase_change、"
                               "換気潜熱には moist_enthalpy_enabled を使ってください。";
                    });
                }
            } else {
                throw std::runtime_error(
                    "Invalid 'simulation.coupling.latent_coupling_mode' (string|int)");
            }
        }
        if (cp.contains("latent_absolute_tolerance_w")) {
            if (!cp["latent_absolute_tolerance_w"].is_number()) {
                throw std::runtime_error(
                    "Invalid 'simulation.coupling.latent_absolute_tolerance_w' (number required)");
            }
            outConstants.couplingLatentAbsoluteToleranceW = cp["latent_absolute_tolerance_w"];
        }
        if (cp.contains("latent_relative_tolerance")) {
            if (!cp["latent_relative_tolerance"].is_number()) {
                throw std::runtime_error(
                    "Invalid 'simulation.coupling.latent_relative_tolerance' (number required)");
            }
            outConstants.couplingLatentRelativeTolerance = cp["latent_relative_tolerance"];
        }
        if (cp.contains("moist_enthalpy_enabled")) {
            if (!cp["moist_enthalpy_enabled"].is_boolean()) {
                throw std::runtime_error(
                    "Missing or invalid 'simulation.coupling.moist_enthalpy_enabled' (boolean required)");
            }
            outConstants.moistEnthalpyEnabled = cp["moist_enthalpy_enabled"];
        }
        if (cp.contains("humidity_solver_max_iter")) {
            if (!cp["humidity_solver_max_iter"].is_number_integer()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.humidity_solver_max_iter' (integer required)");
            }
            logLine([&](std::ostringstream& oss) {
                oss << "  [WARN] simulation.coupling.humidity_solver_max_iter は廃止予定です（直接法のため無視されます）";
            });
        }
        if (cp.contains("humidity_solver_tolerance")) {
            if (!cp["humidity_solver_tolerance"].is_number()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.humidity_solver_tolerance' (number required)");
            }
            outConstants.humiditySolverTolerance = cp["humidity_solver_tolerance"];
        }
    }
    if (!(outConstants.humidityRelaxation > 0.0 && outConstants.humidityRelaxation <= 1.0)) {
        throw std::runtime_error("'simulation.coupling.humidity_relaxation' must be in (0, 1]");
    }
    if (!(outConstants.temperatureRelaxation > 0.0 && outConstants.temperatureRelaxation <= 1.0)) {
        throw std::runtime_error("'simulation.coupling.temperature_relaxation' must be in (0, 1]");
    }
    if (!(outConstants.latentRelaxation > 0.0 && outConstants.latentRelaxation <= 1.0)) {
        throw std::runtime_error("'simulation.coupling.latent_relaxation' must be in (0, 1]");
    }
    if (!(outConstants.humiditySolverTolerance > 0.0)) {
        throw std::runtime_error("'simulation.coupling.humidity_solver_tolerance' must be > 0");
    }
    logLine([&](std::ostringstream& oss) {
        oss << "  3ネットワーク連成: " << parser_utils::boolToString(outConstants.moistureCouplingEnabled)
            << ", humidity_relaxation=" << outConstants.humidityRelaxation
            << ", temperature_relaxation=" << outConstants.temperatureRelaxation
            << ", latent_relaxation=" << outConstants.latentRelaxation
            << ", humidity_solver_tolerance=" << outConstants.humiditySolverTolerance;
    });

    // 計算フラグ
    if (!sim.contains("calc_flag") || !sim["calc_flag"].is_object()) {
        throw std::runtime_error("Missing or invalid 'simulation.calc_flag' object");
    }
    const auto& cf = sim["calc_flag"];
    if (!cf.contains("p") || !cf["p"].is_boolean()) {
        throw std::runtime_error("Missing or invalid 'simulation.calc_flag.p' (boolean required)");
    }
    outConstants.pressureCalc = cf["p"];
    logLine([&](std::ostringstream& oss) {
        oss << "  圧力計算フラグ: " << parser_utils::boolToString(outConstants.pressureCalc);
    });
    if (!cf.contains("t") || !cf["t"].is_boolean()) {
        throw std::runtime_error("Missing or invalid 'simulation.calc_flag.t' (boolean required)");
    }
    outConstants.temperatureCalc = cf["t"];
    logLine([&](std::ostringstream& oss) {
        oss << "  温度計算フラグ: " << parser_utils::boolToString(outConstants.temperatureCalc);
    });
    if (!cf.contains("x") || !cf["x"].is_boolean()) {
        throw std::runtime_error("Missing or invalid 'simulation.calc_flag.x' (boolean required)");
    }
    outConstants.humidityCalc = cf["x"];
    logLine([&](std::ostringstream& oss) {
        oss << "  湿度計算フラグ: " << parser_utils::boolToString(outConstants.humidityCalc);
    });
    if (!cf.contains("c") || !cf["c"].is_boolean()) {
        throw std::runtime_error("Missing or invalid 'simulation.calc_flag.c' (boolean required)");
    }
    outConstants.concentrationCalc = cf["c"];
    logLine([&](std::ostringstream& oss) {
        oss << "  濃度計算フラグ: " << parser_utils::boolToString(outConstants.concentrationCalc);
    });

    auto readNonNegativeU32 = [](const nlohmann::json& value, const char* path) -> std::uint32_t {
        if (!value.is_number_integer()) {
            throw std::runtime_error(std::string("Missing or invalid '") + path +
                                     "' (non-negative integer required)");
        }
        const int raw = value.get<int>();
        if (raw < 0) {
            throw std::runtime_error(std::string("Invalid '") + path +
                                     "' (non-negative integer required)");
        }
        return static_cast<std::uint32_t>(raw);
    };
    if (sim.contains("control") && !sim["control"].is_null()) {
        if (!sim["control"].is_object()) {
            throw std::runtime_error("Missing or invalid 'simulation.control' object");
        }
        const auto& control = sim["control"];
        const double dtSeconds = static_cast<double>(outConstants.timestep);
        auto readDurationSteps = [&](const char* stepsKey,
                                     const char* secondsKey,
                                     std::uint32_t& outSteps) {
            if (control.contains(stepsKey)) {
                outSteps = readNonNegativeU32(control[stepsKey],
                                                ("simulation.control." + std::string(stepsKey)).c_str());
            } else if (control.contains(secondsKey)) {
                if (!control[secondsKey].is_number()) {
                    throw std::runtime_error(std::string("Missing or invalid 'simulation.control.") +
                                             secondsKey + "' (number required)");
                }
                const double seconds = control[secondsKey].get<double>();
                if (!(seconds >= 0.0) || !std::isfinite(seconds)) {
                    throw std::runtime_error(std::string("Invalid 'simulation.control.") + secondsKey +
                                             "' (non-negative finite number required)");
                }
                if (seconds == 0.0) {
                    outSteps = 0;
                } else {
                    if (!(dtSeconds > 0.0)) {
                        throw std::runtime_error(
                            "simulation.control duration in seconds requires positive simulation.index.timestep");
                    }
                    outSteps = static_cast<std::uint32_t>(std::ceil(seconds / dtSeconds));
                }
            }
        };
        readDurationSteps("min_on_timesteps", "min_on_seconds", outConstants.airconMinOnTimesteps);
        readDurationSteps("min_off_timesteps", "min_off_seconds", outConstants.airconMinOffTimesteps);
        if (control.contains("control_interval_timesteps")) {
            outConstants.airconControlIntervalTimesteps =
                readNonNegativeU32(control["control_interval_timesteps"],
                                   "simulation.control.control_interval_timesteps");
        } else if (control.contains("control_interval_seconds")) {
            if (!control["control_interval_seconds"].is_number()) {
                throw std::runtime_error(
                    "Missing or invalid 'simulation.control.control_interval_seconds' (number required)");
            }
            const double seconds = control["control_interval_seconds"].get<double>();
            if (!(seconds >= 0.0) || !std::isfinite(seconds)) {
                throw std::runtime_error(
                    "Invalid 'simulation.control.control_interval_seconds' "
                    "(non-negative finite number required)");
            }
            if (seconds == 0.0) {
                outConstants.airconControlIntervalTimesteps = 0;
            } else {
                if (!(dtSeconds > 0.0)) {
                    throw std::runtime_error(
                        "simulation.control control_interval in seconds requires positive "
                        "simulation.index.timestep");
                }
                outConstants.airconControlIntervalTimesteps =
                    static_cast<std::uint32_t>(std::ceil(seconds / dtSeconds));
            }
        }
        if (control.contains("min_on_timesteps") && control.contains("min_on_seconds")) {
            throw std::runtime_error(
                "simulation.control: specify only one of min_on_timesteps and min_on_seconds");
        }
        if (control.contains("min_off_timesteps") && control.contains("min_off_seconds")) {
            throw std::runtime_error(
                "simulation.control: specify only one of min_off_timesteps and min_off_seconds");
        }
        if (control.contains("control_interval_timesteps") &&
            control.contains("control_interval_seconds")) {
            throw std::runtime_error(
                "simulation.control: specify only one of control_interval_timesteps and "
                "control_interval_seconds");
        }
        logLine([&](std::ostringstream& oss) {
            oss << "  空調最小ON継続[step]: " << outConstants.airconMinOnTimesteps
                << ", 最小OFF継続[step]: " << outConstants.airconMinOffTimesteps
                << ", 制御間引き[step]: " << outConstants.airconControlIntervalTimesteps;
        });
    }

    if (sim.contains("wind_pressure_nodes") && !sim["wind_pressure_nodes"].is_null()) {
        if (!sim["wind_pressure_nodes"].is_array()) {
            throw std::runtime_error(
                "Missing or invalid 'simulation.wind_pressure_nodes' (array of strings required)");
        }
        std::vector<std::string> keys;
        keys.reserve(sim["wind_pressure_nodes"].size());
        for (const auto& item : sim["wind_pressure_nodes"]) {
            if (!item.is_string()) {
                throw std::runtime_error(
                    "Missing or invalid 'simulation.wind_pressure_nodes' (array of strings required)");
            }
            keys.push_back(item.get<std::string>());
        }
        outConstants.windPressureNodes = std::move(keys);
        logLine([&](std::ostringstream& oss) {
            oss << "  風圧継続ノード:";
            if (outConstants.windPressureNodes->empty()) {
                oss << " （無効）";
            } else {
                for (const auto& key : *outConstants.windPressureNodes) {
                    oss << " " << key;
                }
            }
        });
    }

    // 換気の収支（#155）。キー省略時は mass。明示 "volume" で体積収支（互換）。開口密度は volume 以外のみ。
    if (sim.contains("ventilation_balance") && !sim["ventilation_balance"].is_null()) {
        const auto& value = sim["ventilation_balance"];
        if (!value.is_string() ||
            (value.get<std::string>() != "volume" && value.get<std::string>() != "mass")) {
            throw std::runtime_error("Invalid 'simulation.ventilation_balance' (\"volume\"|\"mass\")");
        }
        outConstants.ventilationMassBalance = value.get<std::string>() == "mass";
    }
    if (sim.contains("ventilation_opening_density") && !sim["ventilation_opening_density"].is_null()) {
        const auto& value = sim["ventilation_opening_density"];
        if (!value.is_string() ||
            (value.get<std::string>() != "upwind" && value.get<std::string>() != "rho0")) {
            throw std::runtime_error(
                "Invalid 'simulation.ventilation_opening_density' (\"upwind\"|\"rho0\")");
        }
        if (!outConstants.ventilationMassBalance) {
            throw std::runtime_error(
                "Invalid combination: simulation.ventilation_opening_density requires "
                "ventilation_balance=\"mass\"");
        }
        outConstants.ventilationOpeningDensityRho0 = value.get<std::string>() == "rho0";
    }
    if (outConstants.ventilationMassBalance) {
        logLine([&](std::ostringstream& oss) {
            oss << "  換気の収支: mass（開口・圧損の係数密度: "
                << (outConstants.ventilationOpeningDensityRho0 ? "rho0" : "upwind") << "）";
        });
    }

    if (sim.contains("ventilation_density") && !sim["ventilation_density"].is_null()) {
        const auto& value = sim["ventilation_density"];
        if (!value.is_string() ||
            (value.get<std::string>() != "dry" && value.get<std::string>() != "moist"))
            throw std::runtime_error("Invalid simulation.ventilation_density (dry|moist)");
        outConstants.ventilationMoistDensity = value.get<std::string>() == "moist";
        if (outConstants.ventilationMoistDensity &&
            (!outConstants.ventilationMassBalance || outConstants.ventilationOpeningDensityRho0))
            throw std::runtime_error("moist ventilation_density requires mass balance and upwind density");
        if (outConstants.ventilationMoistDensity && outConstants.pressureCalc &&
            outConstants.humidityCalc && !outConstants.moistureCouplingEnabled)
            throw std::runtime_error("moist ventilation_density requires coupled humidity");
    }
    logLine([&](std::ostringstream& oss) {
        oss << "  ventilation_density: " << (outConstants.ventilationMoistDensity ? "moist" : "dry");
    });

    // Concentration units are semantic input, independent of the pressure solver.
    if (sim.contains("concentration_basis") && !sim["concentration_basis"].is_null()) {
        const auto& value = sim["concentration_basis"];
        if (!value.is_string() ||
            (value.get<std::string>() != "per_volume" && value.get<std::string>() != "mixing_ratio")) {
            throw std::runtime_error("Invalid 'simulation.concentration_basis' (\"per_volume\"|\"mixing_ratio\")");
        }
        outConstants.concentrationMixingRatio = value.get<std::string>() == "mixing_ratio";
    }
    if (outConstants.concentrationCalc) {
        logLine([&](std::ostringstream& oss) {
            oss << "  濃度の基準: "
                << (outConstants.concentrationMixingRatio ? "mixing_ratio" : "per_volume");
        });
        if (outConstants.ventilationMassBalance &&
            (!sim.contains("concentration_basis") || sim["concentration_basis"].is_null())) {
            logLine([&](std::ostringstream& oss) {
                oss << "  [WARNING] concentration_basis omitted (per_volume). Specify mixing_ratio for ppm.";
            });
        }
    }

    // 潜熱フィードバックは moisture 連成＋温度計算が必須（非連成だと熱へ未反映になる）
    if (outConstants.latentCouplingMode != 0) {
        if (!outConstants.moistureCouplingEnabled) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.latent_coupling_mode requires "
                "moisture_enabled=true (decoupled humidity cannot apply latent to the same "
                "timestep thermal solve)");
        }
        if (outConstants.humidityCalc && !outConstants.temperatureCalc) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.latent_coupling_mode requires "
                "calc_flag.t=true when humidityCalc is enabled");
        }
    }

    // Preserve explicit choices and the separate latent heat models.
    if ((!sim.contains("coupling") || !sim["coupling"].contains("moist_enthalpy_enabled")) &&
        outConstants.temperatureCalc && outConstants.humidityCalc &&
        outConstants.moistureCouplingEnabled && outConstants.latentCouplingMode == 0) {
        outConstants.moistEnthalpyEnabled = true;
    }
    if (outConstants.moistEnthalpyEnabled) {
        if (!outConstants.humidityCalc) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.moist_enthalpy_enabled requires "
                "calc_flag.x=true");
        }
        if (!outConstants.temperatureCalc) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.moist_enthalpy_enabled requires "
                "calc_flag.t=true");
        }
        if (!outConstants.moistureCouplingEnabled) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.moist_enthalpy_enabled requires "
                "moisture_enabled=true (decoupled humidity cannot feed updated x into the "
                "same-timestep thermal solve)");
        }
        if (outConstants.latentCouplingMode == 1) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.moist_enthalpy_enabled cannot be used "
                "with latent_coupling_mode=from_humidity_change (double-counting risk)");
        }
        if (outConstants.latentCouplingMode == 2) {
            throw std::runtime_error(
                "Invalid combination: simulation.coupling.moist_enthalpy_enabled cannot be used "
                "with latent_coupling_mode=from_phase_change until phase-change energy is "
                "applied as equal-and-opposite terms on material and air nodes");
        }
    }

    if (logEnabled) {
        writeLog(logs, "  設定ファイルを解析しました。");
    }


    return outConstants;
}


