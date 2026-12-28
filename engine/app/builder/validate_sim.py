from __future__ import annotations

import json
from datetime import datetime, timedelta
from collections.abc import Mapping
from typing import Any, cast

from .config_types import SimConfigType
from .logger import get_logger
from .utils import convert_numeric_values
from .validate_common import (
    ConfigFileError,
    ValidationResult,
    _allowed_keys,
    strip_unknown_fields,
    validate_required_fields,
)

logger = get_logger(__name__)




# ------------------------------
# 設定ファイルのバリデーション
# ------------------------------
def validate_config_file(config_path: str) -> dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw_config = json.load(f)
        raw_config = convert_numeric_values(raw_config)

        # 最低限の必須セクション
        for section in ["simulation", "nodes", "ventilation_branches", "thermal_branches"]:
            if section not in raw_config:
                raise ConfigFileError(f"設定ファイルに'{section}'セクションがありません")
        return raw_config
    except json.JSONDecodeError as e:
        raise ConfigFileError(f"JSONファイルの解析に失敗しました: {e}") from e
    except Exception as e:
        raise ConfigFileError(f"設定ファイルの読み込みに失敗しました: {e}") from e


# ------------------------------
# 各セクションのバリデーション
# ------------------------------
def validate_sim_config(sim_config: dict[str, Any]) -> tuple[SimConfigType, ValidationResult]:
    logger.info("sim_configのバリデーションを開始します。")
    warnings: list[str] = []

    def _as_sim() -> SimConfigType:
        return cast(SimConfigType, sim_config)

    result = validate_required_fields(sim_config, ["index", "tolerance", "calc_flag"], "sim_config")
    if not result.is_valid:
        return _as_sim(), result

    # 未知キーはログに出しつつ削除
    warnings.extend(strip_unknown_fields(sim_config, _allowed_keys(SimConfigType), "sim_config"))

    result = validate_required_fields(sim_config["index"], ["start", "end", "timestep", "length"], "indexセクション")
    if not result.is_valid:
        return _as_sim(), result

    # サブセクションの未知キー除去
    from .config_types import IndexType, ToleranceType, CalcFlagType  # 局所 import で循環回避の保険
    warnings.extend(strip_unknown_fields(sim_config["index"], _allowed_keys(IndexType), "indexセクション"))
    warnings.extend(strip_unknown_fields(sim_config["tolerance"], _allowed_keys(ToleranceType), "toleranceセクション"))
    warnings.extend(strip_unknown_fields(sim_config["calc_flag"], _allowed_keys(CalcFlagType), "calc_flagセクション"))

    # APIと直接builderで同じ計算設定を検証する（未知の入れ子キーもstrictに従う）。
    from app.schemas.config import (
        SimulationSection, SimulationControl, SimulationCoupling, SimulationIteration, SimulationLog,
        SimulationWarmup,
        dump_config_without_extras,
    )
    from pydantic import ValidationError as ModelValidationError

    for name, nested_model in (("control", SimulationControl), ("coupling", SimulationCoupling),
                               ("iteration", SimulationIteration), ("log", SimulationLog),
                               ("warmup", SimulationWarmup)):
        if name in sim_config and isinstance(sim_config[name], dict):
            warnings.extend(strip_unknown_fields(
                sim_config[name], set(nested_model.model_fields), f"simulation.{name}"
            ))
    try:
        normalized = dump_config_without_extras(SimulationSection.model_validate(sim_config))
    except ModelValidationError as e:
        return _as_sim(), ValidationResult(False, [str(e)], warnings)
    for name in ("control", "coupling", "iteration", "log", "warmup", "max_inner_iteration",
                 "max_coupling_iteration", "max_aircon_control_iteration"):
        if name in normalized:
            sim_config[name] = normalized[name]

    # Use the checked integer values, including whole-second float inputs.
    sim_config["index"] = normalized["index"]
    index = normalized["index"]
    try:
        start = datetime.fromisoformat(index["start"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(index["end"].replace("Z", "+00:00"))
        expected = start + timedelta(seconds=index["timestep"] * (index["length"] - 1))
    except (ValueError, AttributeError, OverflowError):
        return _as_sim(), ValidationResult(False, ["startまたはendの日時形式が不正です"], [])
    if expected != end:
        warnings.append(
            f"simulation.index.end={end} は start + (length - 1) × timestep = {expected} と一致しません。"
            "計算には timestep と length を使用します。"
        )

    result = validate_required_fields(
        sim_config["tolerance"], ["ventilation", "thermal", "convergence"], "toleranceセクション"
    )
    if not result.is_valid:
        return _as_sim(), result

    result = validate_required_fields(sim_config["calc_flag"], ["p", "t", "x", "c"], "calc_flagセクション")
    if not result.is_valid:
        return _as_sim(), result

    tolerance_warning = mass_balance_tolerance_warning(sim_config)
    if tolerance_warning is not None:
        warnings.append(tolerance_warning)

    if (sim_config["calc_flag"]["c"] and sim_config.get("ventilation_balance") != "volume"
            and sim_config.get("concentration_basis") is None):
        warnings.append(
            "simulation.concentration_basis が未指定のため per_volume を使用します。"
            "CO₂ 等の ppm（混合比）には mixing_ratio を指定してください（#332）"
        )

    logger.info("sim_configのバリデーションが完了しました。")
    return _as_sim(), ValidationResult(True, [], warnings)




# 質量流量収支（既定）で換気の許容値をこれより小さくすると、差圧がほぼ 0 の時刻に計算が
# 止まることがある。多くは先に試す Newton 法（#235）で解けるが、Ceres に回った時刻では
# 許容値に届く前に止まりうる（#155、第七章 §2.2）。
MASS_BALANCE_MIN_VENTILATION_TOLERANCE = 1e-11


def mass_balance_tolerance_warning(sim_config: Mapping[str, Any]) -> str | None:
    """質量流量収支で ε_v が小さすぎるときの警告文。該当しなければ None。"""
    if sim_config.get("ventilation_balance") == "volume":
        return None
    if not sim_config.get("calc_flag", {}).get("p"):
        return None
    tol = sim_config.get("tolerance", {}).get("ventilation")
    if not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol >= MASS_BALANCE_MIN_VENTILATION_TOLERANCE:
        return None
    return (
        f"simulation.tolerance.ventilation={tol:g} は質量流量収支（ventilation_balance 省略時の既定）には小さすぎます。"
        f"差圧がほぼ 0 の時刻に、まれに圧力計算が受理されず止まることがあります。"
        f"{MASS_BALANCE_MIN_VENTILATION_TOLERANCE:g} 以上にするか、"
        "体積流量収支が必要なら ventilation_balance: \"volume\" を指定してください（#155）"
    )
