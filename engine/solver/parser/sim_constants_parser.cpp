#include "sim_constants_parser.h"
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <sstream>
#include "parser_utils.h"
#include "utils/utils.h"

namespace {
using Json = nlohmann::json;

struct ParseLog {
    std::ostream& logs;
    bool logEnabled;

    template<class Formatter>
    void operator()(const Formatter& formatter) const {
        if (!logEnabled) return;
        std::ostringstream oss;
        formatter(oss);
        writeLog(logs, oss.str());
    }
};

template<class T>
bool readField(const Json& object, const char* key, const char* group, T& dest, bool required) {
    const auto it = object.find(key);
    if (!required && it == object.end()) return false;
    constexpr bool boolean = std::is_same_v<T, bool>;
    constexpr bool string = std::is_same_v<T, std::string>;
    constexpr auto type = boolean ? "boolean" : string ? "string" : "number";
    if (it == object.end() || !(boolean ? it->is_boolean() : string ? it->is_string() : it->is_number())) {
        throw std::runtime_error(std::string("Missing or invalid 'simulation.") + group + "." + key +
                                 "' (" + type + " required)");
    }
    dest = *it;
    return true;
}

template<class T>
void readRequired(const Json& object, const char* key, const char* group, T& dest) {
    readField(object, key, group, dest, true);
}

template<class T>
bool readOptional(const Json& object, const char* key, const char* group, T& dest) {
    return readField(object, key, group, dest, false);
}

void readIndexAndSolver(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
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
    readRequired(idx, "start", "index", outConstants.startTime);

    logLine([&](std::ostringstream& oss) {
        oss << "  ログ冗長度(verbosity): " << outConstants.logVerbosity;
    });

    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション開始時刻: " << outConstants.startTime;
    });
    readRequired(idx, "end", "index", outConstants.endTime);
    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション終了時刻: " << outConstants.endTime;
    });
    readRequired(idx, "timestep", "index", outConstants.timestep);
    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション時間ステップ: " << outConstants.timestep;
    });
    readRequired(idx, "length", "index", outConstants.length);
    logLine([&](std::ostringstream& oss) {
        oss << "  シミュレーション長さ: " << outConstants.length;
    });
}

void readTolerances(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
    // 許容誤差
    if (!sim.contains("tolerance") || !sim["tolerance"].is_object()) {
        throw std::runtime_error("Missing or invalid 'simulation.tolerance' object");
    }
    const auto& tol = sim["tolerance"];
    readRequired(tol, "ventilation", "tolerance", outConstants.ventilationTolerance);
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
    readRequired(tol, "thermal", "tolerance", outConstants.thermalTolerance);
    // 用途別の正本。個別キーが無ければ thermal を共通初期値として埋める（後方互換）。
    outConstants.airconTemperatureToleranceK = outConstants.thermalTolerance;
    outConstants.thermalBalanceToleranceW = outConstants.thermalTolerance;
    outConstants.thermalLinearResidualRelativeTolerance = outConstants.thermalTolerance;
    logLine([&](std::ostringstream& oss) {
        oss << "  温度許容誤差(thermal/互換・空調[K]): " << outConstants.thermalTolerance;
    });
    if (readOptional(tol, "aircon_temperature", "tolerance", outConstants.airconTemperatureToleranceK)) {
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
    if (readOptional(tol, "thermal_balance", "tolerance", outConstants.thermalBalanceToleranceW)) {
        logLine([&](std::ostringstream& oss) {
            oss << "  熱収支許容誤差[W]: " << outConstants.thermalBalanceToleranceW;
        });
    }
    if (readOptional(tol, "thermal_linear_residual", "tolerance", outConstants.thermalLinearResidualRelativeTolerance)) {
        logLine([&](std::ostringstream& oss) {
            oss << "  熱線形残差相対許容: " << outConstants.thermalLinearResidualRelativeTolerance;
        });
    }
    readRequired(tol, "convergence", "tolerance", outConstants.convergenceTolerance);
    logLine([&](std::ostringstream& oss) {
        oss << "  収束許容誤差: " << outConstants.convergenceTolerance;
    });

    // 連成反復の停止判定（任意）
    if (readOptional(tol, "coupling_pressure", "tolerance", outConstants.couplingPressureTolerance)) {
        logLine([&](std::ostringstream& oss) {
            oss << "  連成(圧力)許容誤差: " << outConstants.couplingPressureTolerance;
        });
    }
    if (readOptional(tol, "coupling_temperature", "tolerance", outConstants.couplingTemperatureTolerance)) {
        logLine([&](std::ostringstream& oss) {
            oss << "  連成(温度)許容誤差: " << outConstants.couplingTemperatureTolerance;
        });
    }
    if (readOptional(tol, "coupling_humidity", "tolerance", outConstants.couplingHumidityTolerance)) {
        logLine([&](std::ostringstream& oss) {
            oss << "  連成(湿気)許容誤差: " << outConstants.couplingHumidityTolerance;
        });
    }
}

void readIterations(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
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
}

void readCoupling(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
    // 3ネットワーク連成制御（任意）
    if (sim.contains("coupling")) {
        if (!sim["coupling"].is_object()) {
            throw std::runtime_error("Missing or invalid 'simulation.coupling' object");
        }
        const auto& cp = sim["coupling"];
        readOptional(cp, "moisture_enabled", "coupling", outConstants.moistureCouplingEnabled);
        readOptional(cp, "humidity_relaxation", "coupling", outConstants.humidityRelaxation);
        readOptional(cp, "temperature_relaxation", "coupling", outConstants.temperatureRelaxation);
        readOptional(cp, "latent_relaxation", "coupling", outConstants.latentRelaxation);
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
        readOptional(cp, "moist_enthalpy_enabled", "coupling", outConstants.moistEnthalpyEnabled);
        if (cp.contains("humidity_solver_max_iter")) {
            if (!cp["humidity_solver_max_iter"].is_number_integer()) {
                throw std::runtime_error("Missing or invalid 'simulation.coupling.humidity_solver_max_iter' (integer required)");
            }
            logLine([&](std::ostringstream& oss) {
                oss << "  [WARN] simulation.coupling.humidity_solver_max_iter は廃止予定です（直接法のため無視されます）";
            });
        }
        readOptional(cp, "humidity_solver_tolerance", "coupling", outConstants.humiditySolverTolerance);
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
}

void readCalculationFlags(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
    // 計算フラグ
    if (!sim.contains("calc_flag") || !sim["calc_flag"].is_object()) {
        throw std::runtime_error("Missing or invalid 'simulation.calc_flag' object");
    }
    const auto& cf = sim["calc_flag"];
    readRequired(cf, "p", "calc_flag", outConstants.pressureCalc);
    logLine([&](std::ostringstream& oss) {
        oss << "  圧力計算フラグ: " << parser_utils::boolToString(outConstants.pressureCalc);
    });
    readRequired(cf, "t", "calc_flag", outConstants.temperatureCalc);
    logLine([&](std::ostringstream& oss) {
        oss << "  温度計算フラグ: " << parser_utils::boolToString(outConstants.temperatureCalc);
    });
    readRequired(cf, "x", "calc_flag", outConstants.humidityCalc);
    logLine([&](std::ostringstream& oss) {
        oss << "  湿度計算フラグ: " << parser_utils::boolToString(outConstants.humidityCalc);
    });
    readRequired(cf, "c", "calc_flag", outConstants.concentrationCalc);
    logLine([&](std::ostringstream& oss) {
        oss << "  濃度計算フラグ: " << parser_utils::boolToString(outConstants.concentrationCalc);
    });
}

void readControl(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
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
}

void readWindPressure(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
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
}

void readTransport(const Json& sim, SimulationConstants& outConstants, const ParseLog& logLine) {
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
}

void validateCoupling(const SimulationConstants& outConstants) {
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
}

} // namespace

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
    const ParseLog logLine{logs, logEnabled};
    readIndexAndSolver(sim, outConstants, logLine);
    readTolerances(sim, outConstants, logLine);
    readIterations(sim, outConstants, logLine);
    readCoupling(sim, outConstants, logLine);
    readCalculationFlags(sim, outConstants, logLine);
    readControl(sim, outConstants, logLine);
    readWindPressure(sim, outConstants, logLine);
    readTransport(sim, outConstants, logLine);
    validateCoupling(outConstants);

    if (logEnabled) {
        writeLog(logs, "  設定ファイルを解析しました。");
    }

    return outConstants;
}
