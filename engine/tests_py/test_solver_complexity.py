"""#422・#461 で分割した関数の分岐とブロックの深さを監視する。

C++ は製品コード全体を走査する字句上の近似。初期化子とラムダの波括弧も数える。
関数の移動や正当な増加時は、対象と上限をレビューで更新する。
"""
import ast
from pathlib import Path
import re

import pytest

ENGINE = Path(__file__).resolve().parents[1]
DIRECT = "core/thermal/thermal_solver_linear_direct.cpp"
COUPLED = "core/coupled_solver.cpp"
AC = "aircon/aircon_controller.cpp"
ONOFF = "aircon/aircon_onoff.cpp"
INNER = "simulation_inner_coupling.cpp"
TOPOLOGY = "core/thermal/thermal_direct_topology.cpp"
SPARSE = "core/thermal/thermal_direct_solve.cpp"
FLOW = "aircon/aircon_airflow.cpp"
COIL = "core/humidity/coil_boundary.h"
ACCEPTANCE = "simulation_acceptance.cpp"
RUNNER = "simulation_runner.cpp"
CAPACITY = "aircon/aircon_controller_capacity.cpp"
SEARCH = "aircon/aircon_capacity.cpp"
LATENT = "aircon/aircon_latent.cpp"
# ファイル、定義の先頭、分岐数+1、関数本体を含む最大深さ
LIMITS = [
    ("app/vtsimnx_app.cpp", "bool writeOutputData", 4, 2),
    ("app/vtsimnx_app.cpp", "bool writeErrorOutput", 8, 3),
    ("app/vtsimnx_app.cpp", "void appendIndex", 12, 4),
    ("network/output_order.h", "void orderColumns", 6, 2),
    ("network/thermal_network_outputs.cpp", "ThermalNetwork::getHeatRateKeysAdvection", 10, 4),
    ("parser/input_series.cpp", "SeriesTable load", 8, 3),
    ("parser/input_series.cpp", "std::size_t validateReferences", 12, 5),
    ("parser/branches_parser.cpp", "void validateVentilationBranchTypeParams", 22, 3),
    ("parser/branches_parser.cpp", "std::vector<EdgeProperties> parseBranches", 11, 3),
    ("parser/branches_parser.cpp", "void readVentilationSeries", 12, 4),
    ("parser/nodes_parser.cpp", "void readNodeEquipment", 22, 5),
    ("parser/sim_constants_parser.cpp", "void readControl", 14, 3),
    ("parser/nodes_parser.cpp", "void readNodeModes", 23, 4),
    ("parser/sim_constants_parser.cpp", "void readTransport", 18, 4),
    ("core/ventilation/pressure_mixed_passive.cpp", "MixedPassiveResult solveMixedPassivePressure", 14, 3),
    ("core/ventilation/pressure_mixed_passive.cpp", "bool prepareBranches", 18, 2),
    ("core/ventilation/pressure_mixed_passive.cpp", "bool anchoredComponents", 12, 3),
    ("core/ventilation/pressure_mixed_passive.cpp", "PressureNewtonProblem assemble", 16, 4),
    ("core/coupled_walls.h", "bool eliminateWalls", 15, 3),
    ("transport/concentration_solver.cpp", "updateConcentrationIfEnabled", 18, 4),
    ("transport/concentration_solver.cpp", "bool eliminate", 14, 3),
    ("transport/concentration_solver.cpp", "bool advance", 14, 3),
    ("core/ventilation/pressure_newton.cpp", "PressureNewtonCache::solve", 25, 4),
    ("core/ventilation/pressure_newton.cpp", "Step dampedStep", 15, 3),
    ("core/ventilation/pressure_newton.h", "PressureNewtonResult solvePressureStages", 5, 1),
    ("core/ventilation/pressure_search.cpp", "searchPrimaryPressure", 25, 4),
    ("core/ventilation/pressure_mixed_passive_network.cpp", "bool buildPassiveModel", 21, 4),
    ("core/ventilation/pressure_mixed_passive_network.cpp", "tryNativeMixedPassive", 9, 3),
    ("core/ventilation/pressure_native_constraints.h", "void forEachGaugeAnchor", 12, 3),
    ("core/ventilation/pressure_components.h", "std::unordered_map<int, PressureComponent> pressureComponents", 11, 3),
    ("core/ventilation/pressure_newton.cpp", "const char* dampedDirection", 8, 3),
    ("core/ventilation/pressure_newton.cpp", "const char* armijoStep", 10, 2),
    ("app/vtsimnx_app.cpp", "int runVtsimnxSolverApp", 25, 4),
    ("aircon/aircon_power.cpp", "AirconController::estimatePowerAndCOPForAircon", 28, 3),
    ("aircon/aircon_power.cpp", "checkOperatingRange", 7, 2),
    ("aircon/aircon_spec_validation.h", "inline void validateSpec", 13, 2),
    ("aircon/aircon_spec_validation.h", "inline void validateCoilSpec", 19, 3),
    ("aircon/aircon_spec_validation.h", "inline void validateDuctMode", 11, 2),
    ("app/vtsimnx_app.cpp", "static bool runSimulationLoop", 22, 6),
    (COUPLED, "bool prepareEquipment", 16, 2),
    (COUPLED, "bool bindDuct", 5, 2),
    ("core/coupled_duct.h", "std::optional<Duct> selectDuct", 21, 2),
    (FLOW, "ratedIntakeIndex", 10, 2),
    (FLOW, "designFlowM3s", 6, 1),
    (FLOW, "computeTargetFlowFromProcessedHeat", 8, 2),
    ("aircon/aircon_network_utils.cpp", "passiveSupplyLimit", 14, 3),
    ("aircon/aircon_network_utils.cpp", "supplyOutlets", 17, 3),
    ("simulation_timestep_state.cpp", "void advanceTimestep", 15, 3),
    ("simulation_timestep_state.cpp", "selectAutomaticTrial", 14, 3),
    ("simulation_timestep_state.cpp", "void recordAutomaticTrial", 4, 1),
    (COUPLED, "bool solveCoolingRows", 4, 2),
    (COUPLED, "DensityStep resolveDensity", 17, 2),
    (COUPLED, "bool restoreReducedHumidity", 3, 1),
    (COUPLED, "bool solveWaterBalance", 21, 3),
    ("core/coupled_water_response.h", "bool waterResponse", 19, 3),
    # Assembly and postprocessing phases: keep responsibility boundaries small.
    ("core/coupled_solver.cpp", "bool rebuild", 8, 3),
    ("core/coupled_solver.cpp", "bool indexAssembly", 10, 2),
    ("core/coupled_solver.cpp", "bool initializeAssemblyRows", 11, 2),
    ("core/coupled_solver.cpp", "bool assembleHeatEdges", 18, 5),
    ("core/humidity/room_condensation.h", "bool advance", 4, 1),
    ("core/humidity/room_condensation.h", "std::vector<Drain*> collectActiveDrains", 5, 2),
    ("core/humidity/room_condensation.h", "static double initialRelaxation", 2, 2),
    ("core/humidity/room_condensation.h", "static double responseRelaxation", 6, 2),
    ("core/humidity/room_condensation.h", "double drainResponse", 3, 1),
    ("core/humidity/room_condensation.h", "Eigen::MatrixXd drainJacobian", 9, 2),
    ("core/humidity/room_condensation.cpp", "void moistureHeatRhs", 8, 2),
    ("core/humidity/room_condensation.cpp", "void addTransportRhs", 3, 2),
    ("core/humidity/room_condensation.cpp", "bool RoomCondensation::buildTemperatureResponse", 16, 4),
    ("core/humidity/room_condensation.h", "bool addTemperatureResponse", 4, 3),
    ("core/thermal/thermal_schur.h", "bool reduce", 13, 3),
    ("core/thermal/thermal_schur.h", "bool solveColumn", 8, 2),
    (TOPOLOGY, "void buildRowPattern", 6, 5),
    (TOPOLOGY, "void indexCoefficientChanges", 12, 3),
    (TOPOLOGY, "void rebuildTopologyCache", 13, 3),
    ("aircon/aircon_mcp_thermal.h", "inline ThermalResult solveThermal", 26, 2),
    ("aircon/aircon_airflow.h", "inline bool eligibleDuctTrial", 8, 1),
    (COUPLED, "bool needsPressureSeed", 6, 1),
    (COUPLED, "void restoreInitialState", 2, 1),
    (DIRECT, "bool solveHeatingConstraint", 27, 4),
    (DIRECT, "bool solveCoolingConstraint", 28, 4),
    (DIRECT, "std::optional<CoolingTrial> makeCoolingTrial", 13, 3),
    (DIRECT, "std::optional<SetpointViolation> firstSetpointViolation", 5, 3),
    (DIRECT, "bool limitRacOutlets", 27, 4),
    (DIRECT, "bool applyEquipmentConstraints", 4, 1),
    (DIRECT, "bool solveTemperatureResponse", 18, 3),
    ("core/humidity/room_condensation.h", "void solveDrainResponse", 18, 4),
    ("core/humidity/room_condensation.h", "bool applyDrainSteps", 7, 2),
    ("core/humidity/room_condensation.h", "void publishDrains", 4, 1),
    ("network/humidity_network.cpp", "void HumidityNetwork::buildTerms", 4, 1),
    ("network/humidity_network.cpp", "void HumidityNetwork::collectGenerationAndRefreshNodes", 11, 3),
    ("network/humidity_network.cpp", "void HumidityNetwork::resetTransportTerms", 12, 3),
    ("network/humidity_network.cpp", "void HumidityNetwork::assembleVentilationTerms", 14, 4),
    ("network/humidity_network.cpp", "void HumidityNetwork::assembleMaterialTerms", 5, 4),
    ("network/humidity_network.cpp", "void HumidityNetwork::selectHumidityRows", 3, 2),
    ("network/humidity_network.cpp", "void removeAirconPressureRoundoff", 19, 4),
    ("core/thermal/thermal_direct_postprocess.cpp", "void postprocessAndReport", 11, 2),
    ("core/thermal/thermal_direct_postprocess.cpp", "void accumulateEdgeBalances", 8, 4),
    ("core/thermal/thermal_direct_postprocess.cpp", "void addNodeSources", 3, 3),
    ("core/thermal/thermal_direct_postprocess.cpp", "double balanceDiagonal", 6, 3),
    ("core/thermal/thermal_direct_postprocess.cpp", "std::pair<double, double> summarizeBalances", 5, 2),
    ("core/thermal/thermal_direct_postprocess.cpp", "double requiredSensibleLoad", 7, 2),
    ("core/thermal/thermal_direct_postprocess.cpp", "void updateAirconLoads", 4, 2),
    (COUPLED, "Evaluation evaluate", 6, 3),
    ("core/coupled_balance.h", "bool evaluateFlows", 14, 4),
    ("core/coupled_balance.h", "static bool validWaterFlow", 10, 1),
    (COUPLED, "bool assembleTransport", 7, 2),
    (COUPLED, "static Result solveTrial", 25, 4),
    (COUPLED, "static Result solveWithHumidityPolicy", 14, 2),
    (COUPLED, "bool tryPrediction", 26, 3),
    (COUPLED, "void assembleDuty", 6, 2),
    ("core/coupled_duct.h", "std::optional<Duty> coilDuty", 9, 3),
    (COUPLED, "bool evaluateDuctFan", 4, 2),
    (COUPLED, "bool verifyDirect", 21, 3),
    (COUPLED, "bool commitDirect", 13, 2),
    (COUPLED, "Action check", 18, 4),
    (AC, "AirconController::collectAirconDataValues", 3, 1),
    (AC, "AirconController::tryCollectAirconDataValues", 15, 3),
    (AC, "AirconController::collectHeatOutputs", 4, 3),
    (AC, "AirconController::collectRoomOutputs", 3, 2),
    (AC, "bool AirconController::controlAllAircons", 27, 5),
    (AC, "void compareFanOnlyTrial", 7, 3),
    (AC, "void guardDuration", 6, 1),
    (ONOFF, "DurationGuardResult applyMinOnOffDuration", 4, 2),
    (ONOFF, "Decision decideFromTemperature", 6, 2),
    ("parser/sim_constants_parser.cpp", "SimulationConstants parseSimulationConstants", 5, 2),
    ("parser/nodes_parser.cpp", "std::vector<VertexProperties> parseNodes", 5, 3),
    ("core/humidity/humidity_coupling.cpp", "SolveStats solveHumidityImplicitStep", 26, 3),
    (INNER, "void runInnerCoupling", 28, 4),
    (INNER, "bool solveCoupledTrial", 10, 3),
    (INNER, "LatentUpdate updateTrialLatent", 3, 3),
    (INNER, "CoupledDelta measureTrialChanges", 12, 3),
    (INNER, "bool finishCouplingTrial", 19, 4),
    (INNER, "bool capacityDependsOnHumidity", 13, 2),
    (INNER, "void initializeNewtonTrial", 14, 3),
    (INNER, "void updateConvergencePredictors", 19, 3),
    (SPARSE, "bool solveSparseDirect", 49, 4),
    (SPARSE, "bool mapSparseValues", 12, 3),
    (SPARSE, "bool solveCholesky", 8, 4),
    (AC, "void AirconController::applyPreset", 16, 4),
    (FLOW, "std::optional<OperationMode> predictorMode", 17, 1),
    (FLOW, "std::optional<double> trialFlow", 5, 1),
    (FLOW, "bool HeatSpeedTrial::correct", 28, 2),
    (FLOW, "bool updateDuctCentralFanAffinity", 25, 4),
    (FLOW, "bool increaseAirflowForCoupledSolve", 9, 3),
    (FLOW, "const VertexProperties* singleSpeedTrialUnit", 4, 1),
    (FLOW, "EdgeProperties* singleSpeedTrialFan", 10, 2),
    (FLOW, "double minimumProcessHeatW", 3, 2),
    (COIL, "inline std::optional<CoilBoundary> coolingCoilBoundary", 9, 2),
    (COIL, "inline std::optional<CoilWaterResponse> coilWaterResponse", 13, 3),
    (COIL, "std::optional<CoilBoundary> solveCoilWaterRoot", 10, 4),
    (COIL, "inline bool supportsCoilResponse", 5, 1),
    (COIL, "inline std::vector<CoilBoundary> coolingCoilProposals", 11, 2),
    (COIL, "inline bool coolingCoilCandidate", 10, 1),
    (COIL, "inline bool validWetCoilOutlets", 12, 2),
    (ACCEPTANCE, "std::optional<AcceptedStateSummary> evaluateAcceptedState", 14, 3),
    (ACCEPTANCE, "bool acceptedThermalConverged", 4, 2),
    (ACCEPTANCE, "bool acceptedHumidityConverged", 17, 3),
    (ACCEPTANCE, "bool acceptedLatentConverged", 5, 2),
    ("simulation_aircon_iteration.cpp", "AirconRecomputeReason runAirconIteration", 26, 3),
    ("simulation_timestep_result.cpp", "void buildTimestepResult", 22, 4),
    (RUNNER, "static void resetAttemptMetrics", 4, 1),
    (RUNNER, "static AttemptResult runTimestepAttempt", 26, 4),
    (RUNNER, "static AttemptResult solveSelectedModes", 27, 5),
    (RUNNER, "static void initializeAttemptHeatSources", 3, 2),
    (RUNNER, "static bool eligibleForReverseLoad", 8, 1),
    (RUNNER, "static void watchAutoDemand", 8, 2),
    (RUNNER, "static void commitAttemptResult", 5, 2),
    (RUNNER, "void prepareDuctTrial", 5, 1),
    (RUNNER, "static bool rejectOutletTrial", 9, 2),
    (LATENT, "LatentProcessResult estimateLatentProcess", 3, 1),
    (LATENT, "LatentProcessResult evaluateProcess", 15, 3),
    (LATENT, "void finishMoisture", 8, 3),
    (LATENT, "void evaluateReheat", 14, 4),
    (LATENT, "void linearizeLimitedReheat", 16, 2),
    (LATENT, "void limitReheatDuty", 10, 3),
    (CAPACITY, "bool settle", 9, 2),
    (CAPACITY, "AirconController::advanceFleet", 14, 3),
    (CAPACITY, "bool advanceDuct", 2, 1),
    ("aircon/aircon_operating_point.cpp", "AirconController::advanceHumidityAirflowSearch", 20, 4),
    ("aircon/aircon_operating_point.h", "std::optional<AirflowPoint> nextPoint", 13, 3),
    ("aircon/heating_fan_speed_search.h", "std::optional<double> proposeSpeed", 22, 3),
    ("aircon/heating_fan_speed_search.h", "bool needsBracket", 15, 2),
    (AC, "RequiredHeatPlan requiredHeatPlan", 6, 3),
    (INNER, "FanRetry adjustFan", 18, 2),
    (INNER, "FanRetry retryOutletDrift", 17, 2),
    (INNER, "void updateTransportReuse", 11, 2),
    ("core/humidity/humidity_coupling.cpp", "void balanceRow", 12, 4),
    ("core/humidity/humidity_coupling.cpp", "bool boundaryRow", 5, 3),
    (CAPACITY, "AirconController::collectCapacityCandidates", 10, 3),
    (CAPACITY, "bool boostFlow", 5, 1),
    (CAPACITY, "AirconController::capacitySearchTarget", 12, 1),
    (CAPACITY, "AirconController::advanceCapacityLimitSearch", 28, 4),
    (CAPACITY, "AirconController::checkAndAdjustCapacity", 22, 3),
    (CAPACITY, "bool isDirectRoomCapacityUnit", 7, 1),
    (CAPACITY, "bool needsHumiditySearch", 5, 1),
    (CAPACITY, "bool tryCapacityFlowBoost", 5, 2),
    ("core/humidity/humidity_coupling.cpp", "bool factorizeHumidityMatrix", 3, 2),
    ("core/humidity/humidity_coupling.cpp", "bool applyHumiditySolution", 6, 3),
    ("core/humidity/humidity_coupling.cpp", "bool checkHumidityResidual", 4, 2),
    ("core/humidity/humidity_coupling.cpp", "bool sameStructure", 2, 2),
    (DIRECT, "void prepareMoistStorage", 13, 3),
    (DIRECT, "std::optional<double> fillUnconstrainedRows", 6, 2),
    (DIRECT, "bool reusableFactorization", 7, 1),
    (CAPACITY, "void startNeutralBracket", 10, 3),
    (SEARCH, "bool tryExpandCapacityBracket", 11, 2),
    (SEARCH, "double stepCapacityLimitBracket", 17, 2),
    (SEARCH, "bool CapacityAdjustment::advanceCapacityBracket", 11, 2),
    (SEARCH, "bool CapacityAdjustment::verifyCapacityEndpoint", 4, 2),
    (CAPACITY, "bool usesRoomEnthalpy", 10, 1),
    (CAPACITY, "bool usesDuctEnthalpy", 7, 1),
    (CAPACITY, "bool needsDuctFallback", 9, 1),
    (CAPACITY, "bool canUseHeatingResponse", 14, 1),
    (CAPACITY, "FleetSearch planFleetSearch", 11, 3),
    (CAPACITY, "bool canReopenHumiditySearch", 4, 1),
]

# コメントとリテラル内の分岐記号を除外する。
IGNORE = re.compile(r"""/\*.*?\*/|//[^\n]*|R"([^ ()\\\s]*)\(.*?\)\1"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.S)
TOKEN = re.compile(r"\b(?:if|case|for|while|catch)\b|&&|\|\||[?{}]")


def cpp_metrics(source, signature, *, parameter_type=None):
    code = IGNORE.sub(" ", source)
    pattern = r"\b" + r"\s+".join(map(re.escape, signature.split())) + r"\s*\([^;{}]*\)\s*(?:const\s*)?\{"
    matches = list(re.finditer(pattern, code))
    if parameter_type:
        matches = [m for m in matches if parameter_type in m[0].partition("(")[2]]
    assert len(matches) == 1, f"Expected one definition of {signature}, found {len(matches)}"
    return body_metrics(code, matches[0].end(), signature)[:2]


def body_metrics(code, start, signature):
    score = depth = peak = 1
    for token in TOKEN.finditer(code, start):
        if token[0] == "{":
            depth += 1
            peak = max(peak, depth)
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                return score, peak, token.end()
        else:
            score += 1
    raise AssertionError(f"Unclosed definition of {signature}")


# Scan ordinary definitions, including inline methods and constructor initializers.
# Lambda decisions count in their enclosing function. This is not a C++ parser.
DEFINITION = re.compile(
    r"\b(\w+|operator\s*[^\w\s{};]+)\s*\([^;{}]*?\)\s*"
    r"(?:const\s*)?(?:noexcept\s*)?(?:(?:override|final)\s*)?"
    r"(?:->\s*[^;{}]+|:\s*[^;{}]+)?\{"
)


def definitions(source):
    code = IGNORE.sub(" ", source)
    end = 0
    for match in DEFINITION.finditer(code):
        name = match[1]
        if match.start() < end or name in {"if", "for", "while", "catch", "switch", "return"}:
            continue
        score, _, end = body_metrics(code, match.end(), name)
        yield name, score


def test_definitions():
    source = "T(int n) : size(n) { if (n) {} } bool ok() const noexcept { return a && b; }"
    assert list(definitions(source)) == [("T", 2), ("ok", 2)]


def production_scores():
    root = ENGINE / "solver"
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.suffix not in {".cpp", ".h", ".hpp", ".cc", ".cxx", ".hxx"} or rel.parts[0] in {"tests_cpp", "nlohmann"}:
            continue
        for name, score in definitions(path.read_text(encoding="utf-8")):
            yield (rel.as_posix(), name), score


def test_all_solver_definitions():
    # すべての製品関数に同じ上限を適用する。個別の厳しい上限は LIMITS で併せて検査。
    failures = [(*key, score) for key, score in production_scores() if score > 30]
    assert not failures, sorted(failures, key=lambda row: -row[2])


@pytest.mark.parametrize("path,signature,branches,nesting", LIMITS)
def test_solver_complexity(path, signature, branches, nesting):
    source = (ENGINE / "solver" / path).read_text(encoding="utf-8")
    score, peak = cpp_metrics(source, signature)
    assert score <= branches
    assert peak <= nesting


def test_direct_temperature_solver_complexity():
    # 同名の転送関数を除き、コンテキストを受け取る実装を監視する。
    path = ENGINE / "solver" / DIRECT
    score, peak = cpp_metrics(
        path.read_text(encoding="utf-8"), "void solveTemperaturesLinearDirect",
        parameter_type="DirectTSolverContext",
    )
    assert score <= 25
    assert peak <= 3


def test_scanner():
    source = """void f() { // if {
        auto a = R"(if (") { && })"; /* while ? */
        if (x && y) { z = x ? '}' : '{'; }
    } void g() { if (x) {} }"""
    assert cpp_metrics(source, "void f") == (4, 2)
    with pytest.raises(AssertionError, match="Expected one definition"):
        cpp_metrics(source * 2, "void f")


def python_branches(func):
    decisions = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.comprehension)
    score = 1
    for node in ast.walk(func):
        if isinstance(node, decisions):
            score += 1
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1
    return score


@pytest.mark.parametrize("file,name,limit", [
    ("solver_runner.py", "run_solver", 23),
    ("solver_invocation.py", "invoke_solver", 14),
])
def test_python_solver_branches(file, name, limit):
    tree = ast.parse((ENGINE / "app" / file).read_text(encoding="utf-8"))
    func, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert python_branches(func) <= limit


def test_python_production_complexity():
    # engine 単体の配布環境ではクライアントが含まれない。
    app = ENGINE / "app"
    assert (app / "builder/validate_aircon.py").is_file()
    assert (app / "aircon_validation.py").is_file()
    failures = []
    for root in (app, ENGINE.parent / "vtsimnx"):
        for path in sorted(root.rglob("*.py")):
            if "tests" in path.relative_to(root).parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    score = python_branches(node)
                    if score > 25:
                        failures.append((str(path), node.name, node.lineno, score))
    assert not failures, failures

