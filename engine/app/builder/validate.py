from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Literal, TypedDict, cast

import numpy as np
from app.aircon_validation import validate_aircon_spec

from .logger import get_logger
from .physical_constants import DRY_AIR_RHO_CP as _DRY_AIR_RHO_CP
from .utils import (
    CHAIN_DELIMITER,
    convert_numeric_values,
    convert_to_json_compatible,
    ensure_timeseries,
    normalize_optional_series,
)
from .config_types import (
    SimConfigType,
    NodeType,
    VentilationBranchType,
    ThermalBranchType,
    NodeTypeEnum,
    VentilationBranchTypeEnum,
    ThermalBranchTypeEnum,
    MOISTURE_TRANSFER_TYPES,
    HUMIDITY_SOURCE_TYPES,
)

logger = get_logger(__name__)

# archenv / thermal.py と揃えた乾き空気の ρ·cp [J/(m³·K)]

UnknownKeysMode = Literal["strip", "error"]
_unknown_keys_mode: ContextVar[UnknownKeysMode] = ContextVar("unknown_keys_mode", default="strip")


@contextmanager
def use_unknown_keys_mode(mode: UnknownKeysMode) -> Iterator[None]:
    """builder validate 中の未知キー扱い（strip/error）を切り替える。"""
    token = _unknown_keys_mode.set(mode)
    try:
        yield
    finally:
        _unknown_keys_mode.reset(token)


# ------------------------------
# 定数定義（再生成を避ける）
# ------------------------------
VENTILATION_BRANCH_TYPES: dict[str, dict[str, list[str]]] = {
    VentilationBranchTypeEnum.SIMPLE_OPENING: {"required": ["alpha", "area"]},
    VentilationBranchTypeEnum.GAP: {"required": ["a", "n"]},
    VentilationBranchTypeEnum.FAN: {"required": ["p_max", "q_max", "p1", "q1"]},
    VentilationBranchTypeEnum.FIXED_FLOW: {"required": ["vol"]},
    # pressure_loss は area + (k_total または friction_factor/length/diameter) を要求する。
    # 条件付き必須のためここでは area のみ固定必須とし、残りは専用ロジックで検証する。
    VentilationBranchTypeEnum.PRESSURE_LOSS: {"required": ["area"]},
}

THERMAL_BRANCH_TYPES: dict[str, dict[str, list[str]]] = {
    ThermalBranchTypeEnum.CONDUCTANCE: {"required": ["conductance"], "optional": ["u_value", "area"]},
    ThermalBranchTypeEnum.HEAT_GENERATION: {"required": ["heat_generation"]},
    ThermalBranchTypeEnum.RESPONSE_CONDUCTION: {
        # NOTE:
        # - 係数は「熱流密度 q'' [W/m2]」に対するもの（面積Aは solver 側で掛けて [W] にする前提）
        # - よって area は必須
        "required": ["area", "resp_a_src", "resp_b_src", "resp_a_tgt", "resp_b_tgt"],
        "optional": ["resp_c_src", "resp_c_tgt"],
    },
}


def _is_nan_like(value: Any) -> bool:
    return value is None or (
        isinstance(value, (float, np.floating)) and np.isnan(value)
    )


def _aircon_mode_is_off(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().upper() == "OFF"
    if isinstance(value, (int, np.integer)):
        return int(value) == 0
    if isinstance(value, (float, np.floating)):
        return not np.isnan(value) and int(value) == 0
    return False


# ------------------------------
# 例外と結果型
# ------------------------------
class ValidationError(Exception):
    pass


class ConfigFileError(ValidationError):
    pass


class NodeError(ValidationError):
    pass


class BranchError(ValidationError):
    pass


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]
    warnings: list[str]


class WarningDetail(TypedDict, total=False):
    """
    warnings を機械可読にするための構造化情報。
    - code: 警告種別
    - message: 人間向けメッセージ（warnings[str] と同じ文字列）
    - context: セクション/対象（例: "ノード A"）
    - field: フィールド名（例: "unknown_field"）
    - section: 対象セクション（例: "ventilation_branches"）
    - original_key/new_key: key のリネーム前後（重複対処など）
    """
    code: str
    message: str
    context: str
    field: str
    section: str
    original_key: str
    new_key: str


# ------------------------------
# 共通バリデーション
# ------------------------------
def _allowed_keys(typed_dict_cls) -> set[str]:
    """TypedDict から許可キー集合を取得する。"""
    return set(getattr(typed_dict_cls, "__annotations__", {}).keys())


def strip_unknown_fields(
    data: dict[str, Any],
    allowed: set[str],
    context: str,
    *,
    warning_details: list[WarningDetail] | None = None,
    mode: UnknownKeysMode | None = None,
) -> list[str]:
    """
    config_types.py に無いキーがあればログに警告を出し、取り除く。
    mode="error"（または ContextVar）のときは ValidationError / UnknownFieldError 相当で中断。
    """
    from app.schemas.config import UnknownFieldError

    effective: UnknownKeysMode = mode if mode is not None else _unknown_keys_mode.get()
    warnings: list[str] = []
    unknown = [k for k in list(data.keys()) if k not in allowed]
    if not unknown:
        return warnings

    if effective == "error":
        details = [
            {
                "type": "unknown_field",
                "loc": ["config", context, str(k)],
                "msg": f"{context} に未定義のフィールド '{k}' があります",
                "input": str(k),
            }
            for k in unknown
        ]
        raise UnknownFieldError(
            f"{context} に未定義のフィールドがあります: {', '.join(str(k) for k in unknown)}",
            details=details,
        )

    for k in unknown:
        msg = f"{context} に未定義のフィールド '{k}' が指定されました。無視しました。"
        warnings.append(msg)
        if warning_details is not None:
            warning_details.append(
                {
                    "code": "unknown_field_stripped",
                    "message": msg,
                    "context": context,
                    "field": str(k),
                }
            )
        logger.warning(msg)
        data.pop(k, None)
    return warnings


def log_and_strip_unknown_fields(data: dict[str, Any], allowed: set[str], context: str) -> None:
    """
    互換用: 旧API（warning文字列は返さない）。
    """
    strip_unknown_fields(data, allowed, context)


def validate_required_fields(data: dict[str, Any], required_fields: list[str], context: str) -> ValidationResult:
    errors: list[str] = []
    for field in required_fields:
        if field not in data:
            errors.append(f"{context}に'{field}'フィールドがありません")
    return ValidationResult(len(errors) == 0, errors, [])


def validate_node_chain(key: str, source: str, target: str, context: str) -> ValidationResult:
    if source == target:
        return ValidationResult(False, [f"{context} {key} の'source'ノードと'target'ノードが同じです"], [])
    return ValidationResult(True, [], [])


def parse_chain(chain: str) -> tuple[str, str]:
    """'A->B' のような CHAIN を (A, B) に分解する。形式不正時は ("", "")."""
    parts = str(chain).split(CHAIN_DELIMITER)
    if len(parts) != 2:
        return "", ""
    return parts[0], parts[1]


def validate_node_exists(node_key: str, node_config: list[NodeType], context: str) -> ValidationResult:
    if not any(n.get("key") == node_key for n in node_config):
        return ValidationResult(False, [f"{context}のノード '{node_key}' が存在しません"], [])
    return ValidationResult(True, [], [])


def validate_branch_type(branch: dict[str, Any], branch_types: dict[str, dict[str, list[str]]], context: str) -> ValidationResult:
    errors: list[str] = []
    if "type" not in branch:
        for type_name, requirements in branch_types.items():
            if all(param in branch for param in requirements.get("required", [])):
                branch["type"] = type_name
                break
        else:
            errors.append(f"{context} {branch.get('key', '?')} の'type'が不正です")

    if branch.get("type") not in branch_types:
        errors.append(f"{context} {branch.get('key', '?')} の'type'が不正です")

    return ValidationResult(len(errors) == 0, errors, [])


def validate_branch_parameters(branch: dict[str, Any], branch_types: dict[str, dict[str, list[str]]], context: str) -> ValidationResult:
    errors: list[str] = []
    required = branch_types[branch["type"]].get("required", [])
    for param in required:
        if param not in branch:
            errors.append(f"{context} {branch['key']} に'{param}'が指定されていません")
    return ValidationResult(len(errors) == 0, errors, [])


def _normalize_pressure_loss_fields(branch: dict[str, Any], context: str) -> list[str]:
    """
    pressure_loss の入力を正規化する。
    許可形式:
      1) k_total 直接指定
      2) friction_factor * length / diameter (+ zeta_total)
    """
    errors: list[str] = []
    key = branch.get("key", "?")
    prefix = f"{context} {key}"

    # 互換入力: lambda -> friction_factor
    if "lambda" in branch and "friction_factor" not in branch:
        branch["friction_factor"] = branch.get("lambda")

    def _as_float(name: str) -> float | None:
        if name not in branch:
            return None
        try:
            return float(branch[name])
        except Exception:
            errors.append(f"{prefix} の'{name}'は数値である必要があります")
            return None

    area = _as_float("area")
    if area is not None:
        branch["area"] = area
        if area <= 0.0:
            errors.append(f"{prefix} の'area'は正の値である必要があります")

    k_total = _as_float("k_total")
    ff = _as_float("friction_factor")
    length = _as_float("length")
    diameter = _as_float("diameter")
    zeta_total = _as_float("zeta_total")
    if zeta_total is None:
        zeta_total = 0.0

    has_formula = (ff is not None) or (length is not None) or (diameter is not None)
    if k_total is None and not has_formula:
        errors.append(
            f"{prefix} は 'k_total' か "
            "'friction_factor'+'length'+'diameter' のいずれかが必要です"
        )
        return errors

    if k_total is None:
        missing_formula_fields: list[str] = []
        if ff is None:
            missing_formula_fields.append("friction_factor")
        if length is None:
            missing_formula_fields.append("length")
        if diameter is None:
            missing_formula_fields.append("diameter")
        if missing_formula_fields:
            errors.append(
                f"{prefix} の式入力が不足しています: {', '.join(missing_formula_fields)}"
            )
            return errors
        if diameter is not None and diameter <= 0.0:
            errors.append(f"{prefix} の'diameter'は正の値である必要があります")
            return errors
        if ff is not None and ff < 0.0:
            errors.append(f"{prefix} の'friction_factor'は0以上である必要があります")
        if length is not None and length < 0.0:
            errors.append(f"{prefix} の'length'は0以上である必要があります")
        if zeta_total < 0.0:
            errors.append(f"{prefix} の'zeta_total'は0以上である必要があります")
        if errors:
            return errors
        assert ff is not None and length is not None and diameter is not None
        k_total = ff * length / diameter + zeta_total

    if k_total is not None:
        branch["k_total"] = float(k_total)
        if k_total <= 0.0:
            errors.append(f"{prefix} の'k_total'は正の値である必要があります")

    # solver に渡すために正規化済みの式項も保持
    if ff is not None:
        branch["friction_factor"] = float(ff)
    if length is not None:
        branch["length"] = float(length)
    if diameter is not None:
        branch["diameter"] = float(diameter)
    branch["zeta_total"] = float(zeta_total)
    return errors


def _as_float_list(value: Any, *, allow_empty: bool) -> list[float]:
    if value is None:
        return [] if allow_empty else None  # type: ignore[return-value]
    if isinstance(value, (list, tuple, np.ndarray)):
        seq = list(value)
    else:
        # scalar は許容しない（誤入力を早期検出）
        return None  # type: ignore[return-value]
    if (not allow_empty) and len(seq) == 0:
        return None  # type: ignore[return-value]
    out: list[float] = []
    for x in seq:
        try:
            out.append(float(x))
        except Exception:
            return None  # type: ignore[return-value]
    return out


def _validate_response_conduction(branch: dict[str, Any]) -> list[str]:
    """
    response_conduction の係数整合チェック。
    想定している ARX 形式（src/tgtそれぞれ）:
      q''(k) = sum_{j=0..m} a[j]*T_src(k-j) + sum_{j=0..m} b[j]*T_tgt(k-j) + sum_{i=0..n-1} c[i]*q''(k-1-i)

    - a/b は同じ長さ（m+1）
    - c は (m) と同じ次数が一般的だが、ここでは「aの長さ-1」と一致する場合のみ厳密チェックする。
      （手入力の簡略系として c=[] も許容）
    """
    errors: list[str] = []
    ctx = f"熱ブランチ {branch.get('key', '?')} (response_conduction)"

    # area
    area = branch.get("area")
    try:
        if area is None:
            raise TypeError("area is missing")
        area_f = float(area)
    except Exception:
        errors.append(f"{ctx} の 'area' は数値である必要があります")
        return errors
    if area_f <= 0:
        errors.append(f"{ctx} の 'area' は正である必要があります（per m2 係数のため）")
    branch["area"] = area_f

    # coefficients
    a_src = _as_float_list(branch.get("resp_a_src"), allow_empty=False)
    b_src = _as_float_list(branch.get("resp_b_src"), allow_empty=False)
    a_tgt = _as_float_list(branch.get("resp_a_tgt"), allow_empty=False)
    b_tgt = _as_float_list(branch.get("resp_b_tgt"), allow_empty=False)
    c_src = _as_float_list(branch.get("resp_c_src"), allow_empty=True)
    c_tgt = _as_float_list(branch.get("resp_c_tgt"), allow_empty=True)

    if a_src is None:
        errors.append(f"{ctx} の 'resp_a_src' は数値配列である必要があります")
    if b_src is None:
        errors.append(f"{ctx} の 'resp_b_src' は数値配列である必要があります")
    if a_tgt is None:
        errors.append(f"{ctx} の 'resp_a_tgt' は数値配列である必要があります")
    if b_tgt is None:
        errors.append(f"{ctx} の 'resp_b_tgt' は数値配列である必要があります")
    if c_src is None:
        errors.append(f"{ctx} の 'resp_c_src' は数値配列である必要があります（省略時は []）")
    if c_tgt is None:
        errors.append(f"{ctx} の 'resp_c_tgt' は数値配列である必要があります（省略時は []）")
    if errors:
        return errors

    assert a_src is not None and b_src is not None and a_tgt is not None and b_tgt is not None
    assert c_src is not None and c_tgt is not None

    if len(a_src) != len(b_src):
        errors.append(f"{ctx}: 'resp_a_src' と 'resp_b_src' の長さが一致しません")
    if len(a_tgt) != len(b_tgt):
        errors.append(f"{ctx}: 'resp_a_tgt' と 'resp_b_tgt' の長さが一致しません")

    # c 次数の目安（builder自動生成系は len(c)=len(a)-1）
    if len(c_src) not in (0, max(len(a_src) - 1, 0)):
        errors.append(f"{ctx}: 'resp_c_src' の長さが不正です（推奨: len(resp_a_src)-1 または 0）")
    if len(c_tgt) not in (0, max(len(a_tgt) - 1, 0)):
        errors.append(f"{ctx}: 'resp_c_tgt' の長さが不正です（推奨: len(resp_a_tgt)-1 または 0）")

    # 正規化（list[float] に揃える）
    branch["resp_a_src"] = a_src
    branch["resp_b_src"] = b_src
    branch["resp_a_tgt"] = a_tgt
    branch["resp_b_tgt"] = b_tgt
    branch["resp_c_src"] = c_src
    branch["resp_c_tgt"] = c_tgt
    return errors


def set_default_generation(branch: dict[str, Any], sim_config: SimConfigType, field: str, calc_flag: str) -> None:
    """発湿/発塵を length 正規化する。calc_flag が真で欠落していれば 0 系列を埋める。"""
    length = int(sim_config["index"]["length"])
    normalize_optional_series(
        branch,
        field,
        length=length,
        default=0.0,
        fill_if_missing=bool(sim_config["calc_flag"][cast(Literal["p", "t", "x", "c"], calc_flag)]),
        expand_scalars=True,
        element_type="number",
    )


# 未知数（calc_*=True）の状態量。値は初期値だけで、2時刻目以降は前の時刻の解を引き継ぐ。
# solver は配列を各時刻の値として読み、前の解を上書きするため、配列のまま渡さない。
_STATE_FIELD_CALC_FLAG = {"x": "calc_x", "w": "calc_x", "c": "calc_c"}


def _collapse_state_initial_value(node: dict[str, Any], field: str, errors: list[str]) -> None:
    """未知数ノードの状態量の配列を初期値（スカラー）にする。

    全要素が同じ値（長さ1を含む）ならその値を初期値とする。時刻で変わる配列は、
    初期値なのか固定境界なのかが決まらないため拒否する。
    """
    flag = _STATE_FIELD_CALC_FLAG.get(field)
    if flag is None or not node.get(flag):
        return
    values = node.get(field)
    if not isinstance(values, list) or not values:
        return
    first = values[0]
    if all(v == first for v in values):
        node[field] = first
        return
    errors.append(
        f"ノード {node.get('key', '?')} の'{field}': {flag}=True のノードでは初期値だけを使うため、"
        "時刻で変わる配列は指定できません。初期値をスカラーで与えるか、"
        f"時系列で値を固定するなら {flag}=False にしてください"
    )


def _normalize_node_series_fields(node: dict[str, Any], sim_length: int, errors: list[str]) -> None:
    """ノードの時系列候補フィールドを正規化する（スカラーは維持、配列は length/型検査）。

    未知数ノードの x / w / c は初期値なので、一定の配列はスカラーにし、変化する配列は拒否する。
    """
    for field in ("x", "c", "beta", "w"):
        if field not in node or node[field] is None:
            continue
        try:
            normalize_optional_series(
                node,
                field,
                length=sim_length,
                expand_scalars=False,
                element_type="number",
            )
        except ValueError as e:
            errors.append(f"ノード {node.get('key', '?')} の'{field}': {e}")
            continue
        _collapse_state_initial_value(node, field, errors)


def _normalize_branch_enable(branch: dict[str, Any], sim_length: int, errors: list[str], ctx: str) -> None:
    """enable はスカラー True のまま巨大化を避け、配列なら length 正規化する。"""
    if "enable" not in branch or branch["enable"] is None:
        branch["enable"] = True
        return
    try:
        normalize_optional_series(
            branch,
            "enable",
            length=sim_length,
            expand_scalars=False,
            element_type="bool",
        )
    except ValueError as e:
        errors.append(f"{ctx} {branch.get('key', '?')} の'enable': {e}")


def _normalize_scalar_eta(branch: dict[str, Any], errors: list[str]) -> None:
    """solver は eta を double スカラーのみ受理するため、配列は拒否する。"""
    if "eta" not in branch or branch["eta"] is None:
        return
    eta = branch["eta"]
    if isinstance(eta, (list, tuple, np.ndarray)):
        errors.append(
            f"換気ブランチ {branch.get('key', '?')} の'eta'はスカラーである必要があります"
            "（solver が時系列 eta を未対応）"
        )
        return
    if isinstance(eta, (bool, np.bool_)):
        errors.append(f"換気ブランチ {branch.get('key', '?')} の'eta'は数値である必要があります")
        return
    try:
        branch["eta"] = float(eta)
    except (TypeError, ValueError):
        errors.append(f"換気ブランチ {branch.get('key', '?')} の'eta'は数値である必要があります")
        return
    if not (0.0 <= branch["eta"] <= 1.0):
        errors.append(f"換気ブランチ {branch.get('key', '?')} の'eta'は 0 以上 1 以下である必要があります")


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
        SimulationSection, SimulationCoupling, SimulationIteration, SimulationLog,
        SimulationWarmup,
        dump_config_without_extras,
    )
    from pydantic import ValidationError as ModelValidationError

    for name, nested_model in (("coupling", SimulationCoupling),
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
    for name in ("coupling", "iteration", "log", "warmup", "max_inner_iteration",
                 "max_coupling_iteration", "max_aircon_control_iteration"):
        if name in normalized:
            sim_config[name] = normalized[name]

    try:
        datetime.fromisoformat(str(sim_config["index"]["start"]).replace("Z", "+00:00"))
        datetime.fromisoformat(str(sim_config["index"]["end"]).replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return _as_sim(), ValidationResult(False, ["startまたはendの日時形式が不正です"], [])

    result = validate_required_fields(
        sim_config["tolerance"], ["ventilation", "thermal", "convergence"], "toleranceセクション"
    )
    if not result.is_valid:
        return _as_sim(), result

    result = validate_required_fields(sim_config["calc_flag"], ["p", "t", "x", "c"], "calc_flagセクション")
    if not result.is_valid:
        return _as_sim(), result

    logger.info("sim_configのバリデーションが完了しました。")
    return _as_sim(), ValidationResult(True, [], warnings)


def validate_node_config(
    sim_config: SimConfigType,
    node_config: list[dict[str, Any]],
    ventilation_config: list[dict[str, Any]],
    thermal_config: list[dict[str, Any]],
    *,
    warning_details: list[WarningDetail] | None = None,
) -> tuple[list[NodeType], ValidationResult]:
    logger.info("node_configのバリデーションを開始します。")

    if not isinstance(node_config, list):
        return node_config, ValidationResult(False, ["node_configはリストである必要があります"], [])

    errors: list[str] = []
    warnings: list[str] = []

    # 換気・熱で使われるノード集合を抽出
    ventilation_nodes = set()
    for branch in ventilation_config:
        parts = str(branch["key"]).split(CHAIN_DELIMITER)
        if len(parts) == 2:
            ventilation_nodes.add(parts[0])
            ventilation_nodes.add(parts[1])

    thermal_nodes = set()
    for branch in thermal_config:
        parts = str(branch["key"]).split(CHAIN_DELIMITER)
        if len(parts) == 2:
            thermal_nodes.add(parts[0])
            thermal_nodes.add(parts[1])

    for node in node_config:
        result = validate_required_fields(node, ["key"], "ノード")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        # 未知キーはログ出力して削除（例: thermal_mass などはここで落とす）
        warnings.extend(
            strip_unknown_fields(
                node,
                _allowed_keys(NodeType),
                f"ノード {node.get('key', '?')}",
                warning_details=warning_details,
            )
        )

        # ノードタイプの既定値
        node["type"] = node.get("type", NodeTypeEnum.NORMAL)

        # p の既定値・形式（換気に関与するノードのみ）
        if node["key"] in ventilation_nodes:
            p_val = node.get("p")
            if p_val is None:
                node["p"] = 0.0
            elif isinstance(p_val, (int, float)):
                node["p"] = float(p_val)
            elif isinstance(p_val, (list, np.ndarray)):
                try:
                    node["p"] = ensure_timeseries(p_val, int(sim_config["index"]["length"]))
                except ValueError as e:
                    errors.append(f"ノード {node['key']} の'p': {e}")
            else:
                errors.append(f"ノード {node['key']} の'p'は数値または配列である必要があります")
        elif "p" in node:
            del node["p"]

        # t の既定値・形式（どちらかに関与するノード）
        if node["key"] in thermal_nodes or node["key"] in ventilation_nodes:
            t_val = node.get("t")
            if t_val is None:
                node["t"] = 20.0
            elif isinstance(t_val, (int, float)):
                node["t"] = float(t_val)
            elif isinstance(t_val, (list, np.ndarray)):
                try:
                    node["t"] = ensure_timeseries(t_val, int(sim_config["index"]["length"]))
                except ValueError as e:
                    errors.append(f"ノード {node['key']} の't': {e}")
            else:
                errors.append(f"ノード {node['key']} の't'は数値または配列である必要があります")
        elif "t" in node:
            del node["t"]

        # エアコン特有の pre_temp / pre_rh
        if node.get("type") == NodeTypeEnum.AIRCON:
            sim_length = int(sim_config["index"]["length"])
            pre = node.get("pre_temp")
            mode = node.get("mode")
            if pre is None:
                errors.append(
                    f"ノード {node['key']}: 空調には pre_temp（設定温度）が必要です。"
                    "省略すると全時刻 20°C になるため、省略できません。"
                )
            elif isinstance(pre, (int, float, list, np.ndarray)):
                try:
                    pre_series = ensure_timeseries(pre, sim_length)
                    mode_series = ensure_timeseries(mode, sim_length) if mode is not None else None
                except ValueError as e:
                    errors.append(f"ノード {node['key']} の pre_temp/mode: {e}")
                    continue
                for idx, val in enumerate(pre_series):
                    if not _is_nan_like(val):
                        continue
                    mode_val = mode_series[idx] if mode_series and idx < len(mode_series) else None
                    if _aircon_mode_is_off(mode_val):
                        # 停止中は設定温度が使われないため、安全な既定値へ置換する。
                        pre_series[idx] = 20.0
                    else:
                        errors.append(
                            f"ノード {node['key']} の pre_temp[{idx}] が NaN/None です。"
                            "mode が OFF 以外の時刻では数値が必要です。"
                        )
                node["pre_temp"] = pre_series

            control = node.get("control_mode", "temperature_priority")
            if control == "temperature_humidity" and "max_overcooling" in node:
                message = f"ノード {node['key']}: temperature_humidity では max_overcooling は使用しません（再熱で設定室温を維持）"
                warnings.append(message)
                if warning_details is not None:
                    warning_details.append({"code": "ignored_control_option", "message": message,
                                            "field": "max_overcooling", "context": f"node {node['key']}"})
            try:
                validate_aircon_spec(node)
            except ValueError as exc:
                errors.append(f"ノード {node['key']}: {exc}")
            if control not in ("temperature_priority", "humidity_priority", "temperature_humidity", "ideal_room_load"):
                errors.append(f"ノード {node['key']} の control_mode が不正です: {control}")
            if control in ("humidity_priority", "temperature_humidity"):
                if not sim_config["calc_flag"]["x"]:
                    errors.append(f"ノード {node['key']}: 湿度制御には calc_flag.x=true が必要です")
                if node.get("pre_rh") is None:
                    errors.append(f"ノード {node['key']}: 湿度制御には pre_rh が必要です")
                if any(str(m).upper() == "AUTO" or m == 3 for m in ensure_timeseries(mode, sim_length)):
                    errors.append(f"ノード {node['key']}: 湿度制御は COOLING/HEATING/OFF を明示してください")
                set_node = next((n for n in node_config if n.get("key") == node.get("set_node")), None)
                if set_node is None or not set_node.get("calc_x") or not set_node.get("calc_t"):
                    errors.append(f"ノード {node['key']}: 設定対象室は calc_x=true, calc_t=true が必要です")
            if control == "ideal_room_load":
                if not sim_config["calc_flag"]["x"]:
                    errors.append(f"ノード {node['key']}: ideal_room_load には calc_flag.x=true が必要です")
                if any(str(m).upper() == "AUTO" or m == 3 for m in ensure_timeseries(mode, sim_length)):
                    errors.append(f"ノード {node['key']}: ideal_room_load は COOLING/HEATING/OFF を明示してください")
                modes_series = ensure_timeseries(mode, sim_length)
                needs_pre_rh = any(str(m).upper() == "COOLING" or m == 2 for m in modes_series)
                if needs_pre_rh and node.get("pre_rh") is None:
                    errors.append(f"ノード {node['key']}: ideal_room_load の冷房時には pre_rh が必要です")
                set_node = next((n for n in node_config if n.get("key") == node.get("set_node")), None)
                if set_node is None or not set_node.get("calc_x") or not set_node.get("calc_t"):
                    errors.append(f"ノード {node['key']}: ideal_room_load の設定対象室は calc_x=true, calc_t=true が必要です")
                if (node.get("ac_spec") or {}).get("latent_method") is not None:
                    message = f"ノード {node['key']}: ideal_room_load では latent_method は無視します（理想温湿度負荷）"
                    warnings.append(message)
                    if warning_details is not None:
                        warning_details.append({"code": "ignored_control_option", "message": message,
                                                "field": "latent_method", "context": f"node {node['key']}"})
            for field, default, lower, upper in (("max_overcooling", 2.0, 0.0, float("inf")),
                                                 ("min_coil_temperature", 5.0, 0.0, 20.0),
                                                 ("reheat_cop", 1.0, 1e-12, float("inf"))):
                value = node.get(field, default)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not lower <= value <= upper:
                    errors.append(f"ノード {node['key']} の {field} が不正です")

            pre_rh = node.get("pre_rh")
            if pre_rh is None:
                node.pop("pre_rh", None)
            elif isinstance(pre_rh, (int, float, list, np.ndarray)):
                try:
                    rh_series = ensure_timeseries(pre_rh, sim_length)
                except ValueError as e:
                    errors.append(f"ノード {node['key']} の pre_rh: {e}")
                    continue
                for idx, val in enumerate(rh_series):
                    if _is_nan_like(val):
                        requested_mode = ensure_timeseries(mode, sim_length)[idx]
                        if control in ("humidity_priority", "temperature_humidity", "ideal_room_load") and requested_mode in ("COOLING", 2):
                            errors.append(f"ノード {node['key']}: 冷房時の湿度制御/ideal_room_load には有効な pre_rh が必要です")
                        # 当該時刻は理想除湿オフ（従来 latent_method）
                        continue
                    try:
                        rh_f = float(val)
                    except (TypeError, ValueError):
                        errors.append(f"ノード {node['key']} の pre_rh[{idx}] が数値ではありません。")
                        continue
                    if not (0.0 < rh_f <= 100.0):
                        errors.append(
                            f"ノード {node['key']} の pre_rh[{idx}]={rh_f} は (0, 100] % である必要があります。"
                        )
                node["pre_rh"] = rh_series
            else:
                errors.append(f"ノード {node['key']} の pre_rh は数値または配列である必要があります")
        else:
            if "pre_temp" in node:
                del node["pre_temp"]
            if "pre_rh" in node:
                del node["pre_rh"]

        # x / c / beta / w の時系列長
        _normalize_node_series_fields(node, int(sim_config["index"]["length"]), errors)

        # 参照ノード
        if "ref_node" in node:
            result = validate_node_exists(
                str(node["ref_node"]),
                cast(list[NodeType], node_config),
                f"ノード {node['key']} の参照先",
            )
            if not result.is_valid:
                errors.extend(result.errors)

        # 体積・沈着率（必要時）
        if sim_config["calc_flag"]["x"] or sim_config["calc_flag"]["c"]:
            node["v"] = node.get("v", 0.0)
        if sim_config["calc_flag"]["c"]:
            node["beta"] = node.get("beta", 0.0)

    logger.info("node_configのバリデーションが完了しました。")
    return cast(list[NodeType], node_config), ValidationResult(len(errors) == 0, errors, warnings)


def validate_ventilation_config(
    sim_config: SimConfigType,
    node_config: list[NodeType],
    ventilation_config: list[dict[str, Any]],
    *,
    warning_details: list[WarningDetail] | None = None,
) -> tuple[list[VentilationBranchType], ValidationResult]:
    logger.info("ventilation_configのバリデーションを開始します。")

    if not isinstance(ventilation_config, (list, np.ndarray)):
        return ventilation_config, ValidationResult(False, ["ventilation_configはリストまたは配列である必要があります"], [])
    if isinstance(ventilation_config, np.ndarray):
        ventilation_config = ventilation_config.tolist()

    errors: list[str] = []
    warnings: list[str] = []

    for branch in ventilation_config:
        result = validate_required_fields(branch, ["key"], "換気ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        # 未知キーは事前に除去（タイプ判定に影響しないものは捨てる）
        allowed_keys = _allowed_keys(VentilationBranchType)
        # 互換入力: Python予約語都合で TypedDict に持てない "lambda" を許可する。
        allowed_keys.add("lambda")
        warnings.extend(
            strip_unknown_fields(
                branch,
                allowed_keys,
                f"換気ブランチ {branch.get('key', '?')}",
                warning_details=warning_details,
            )
        )

        source, target = parse_chain(branch["key"])
        if source == "" and target == "":
            errors.append(f"換気ブランチ {branch.get('key', '?')} の'key'形式が不正です")
            continue
        branch["source"], branch["target"] = source, target

        result = validate_node_chain(branch["key"], source, target, "換気ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        result = validate_node_exists(source, node_config, f"換気ブランチ {branch['key']} の'source'")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        result = validate_node_exists(target, node_config, f"換気ブランチ {branch['key']} の'target'")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        # enable はデフォルトでスカラー True（巨大化回避）。配列なら length 正規化。
        sim_length = int(sim_config["index"]["length"])
        _normalize_branch_enable(branch, sim_length, errors, "換気ブランチ")

        # タイプ判定と必須確認
        result = validate_branch_type(branch, VENTILATION_BRANCH_TYPES, "換気ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        result = validate_branch_parameters(branch, VENTILATION_BRANCH_TYPES, "換気ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        if branch["type"] == VentilationBranchTypeEnum.PRESSURE_LOSS:
            pressure_loss_errors = _normalize_pressure_loss_fields(branch, "換気ブランチ")
            errors.extend(pressure_loss_errors)
            if pressure_loss_errors:
                continue

        # FIXED_FLOW の vol はスカラーのまま（配列は length に正規化）
        if branch["type"] == VentilationBranchTypeEnum.FIXED_FLOW:
            vol_value = branch.get("vol")
            if isinstance(vol_value, (int, float)) and not isinstance(vol_value, bool):
                branch["vol"] = float(vol_value)
            elif isinstance(vol_value, (list, np.ndarray)):
                try:
                    normalize_optional_series(
                        branch,
                        "vol",
                        length=sim_length,
                        expand_scalars=True,
                        element_type="number",
                    )
                except ValueError as e:
                    errors.append(f"換気ブランチ {branch['key']} の'vol': {e}")
            else:
                errors.append(f"換気ブランチ {branch['key']} の'vol'は数値または配列である必要があります")

        # 付加情報
        branch["h_from"] = branch.get("h_from", 0.0)
        branch["h_to"] = branch.get("h_to", 0.0)
        _normalize_scalar_eta(branch, errors)
        # 発湿/発塵（必要時はデフォルトゼロを入れて solver 側の分岐を減らす）
        try:
            set_default_generation(branch, sim_config, "humidity_generation", "x")
            set_default_generation(branch, sim_config, "dust_generation", "c")
        except ValueError as e:
            errors.append(f"換気ブランチ {branch['key']}: {e}")
        src_type = branch.get("humidity_source_type")
        if src_type is not None and str(src_type) not in HUMIDITY_SOURCE_TYPES:
            errors.append(
                f"換気ブランチ {branch['key']}: humidity_source_type は "
                f"{'|'.join(HUMIDITY_SOURCE_TYPES)} のいずれかである必要があります"
            )
        # set_default_generation(branch, sim_config, "eta", "c")  # 必要に応じて

    logger.info("ventilation_configのバリデーションが完了しました。")
    return cast(list[VentilationBranchType], ventilation_config), ValidationResult(
        len(errors) == 0, errors, warnings
    )


def validate_thermal_config(
    sim_config: SimConfigType,
    node_config: list[NodeType],
    thermal_config: list[dict[str, Any]],
    *,
    warning_details: list[WarningDetail] | None = None,
) -> tuple[list[ThermalBranchType], ValidationResult]:
    logger.info("thermal_configのバリデーションを開始します。")

    if not isinstance(thermal_config, (list, np.ndarray)):
        return thermal_config, ValidationResult(False, ["thermal_configはリストまたは配列である必要があります"], [])
    if isinstance(thermal_config, np.ndarray):
        thermal_config = thermal_config.tolist()

    errors: list[str] = []
    warnings: list[str] = []

    for branch in thermal_config:
        result = validate_required_fields(branch, ["key"], "熱ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        # 未知キーを削除
        warnings.extend(
            strip_unknown_fields(
                branch,
                _allowed_keys(ThermalBranchType),
                f"熱ブランチ {branch.get('key', '?')}",
                warning_details=warning_details,
            )
        )

        source, target = parse_chain(branch["key"])
        if source == "":
            source = "void"
        branch["source"], branch["target"] = source, target

        result = validate_node_chain(branch["key"], source, target, "熱ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        if source != "void":
            result = validate_node_exists(source, node_config, f"熱ブランチ {branch['key']} の'source'")
            if not result.is_valid:
                errors.extend(result.errors)
                continue

        result = validate_node_exists(target, node_config, f"熱ブランチ {branch['key']} の'target'")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        # enable はデフォルトでスカラー True。配列なら length 正規化。
        sim_length = int(sim_config["index"]["length"])
        _normalize_branch_enable(branch, sim_length, errors, "熱ブランチ")

        # 自動タイプ判定（u_value × area → conductance）
        if "type" not in branch:
            if "conductance" in branch:
                branch["type"] = ThermalBranchTypeEnum.CONDUCTANCE
            elif "u_value" in branch and "area" in branch:
                branch["type"] = ThermalBranchTypeEnum.CONDUCTANCE
                branch["conductance"] = float(branch["u_value"]) * float(branch["area"])
            elif "heat_generation" in branch:
                branch["type"] = ThermalBranchTypeEnum.HEAT_GENERATION
            else:
                errors.append(
                    f"熱ブランチ {branch['key']} に'conductance'または'heat_generation'が指定されていません"
                )
                continue

        result = validate_branch_type(branch, THERMAL_BRANCH_TYPES, "熱ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        result = validate_branch_parameters(branch, THERMAL_BRANCH_TYPES, "熱ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        xfer = branch.get("moisture_transfer_type")
        if xfer is not None and str(xfer) not in MOISTURE_TRANSFER_TYPES:
            errors.append(
                f"熱ブランチ {branch['key']}: moisture_transfer_type は "
                f"{'|'.join(MOISTURE_TRANSFER_TYPES)} のいずれかである必要があります"
            )

        if branch["type"] == ThermalBranchTypeEnum.RESPONSE_CONDUCTION:
            errors.extend(_validate_response_conduction(branch))

        # heat_generation 時系列長の正規化（スカラーも length 展開）
        if "heat_generation" in branch and branch.get("heat_generation") is not None:
            try:
                normalize_optional_series(
                    branch,
                    "heat_generation",
                    length=sim_length,
                    expand_scalars=True,
                    element_type="number",
                )
            except ValueError as e:
                errors.append(f"熱ブランチ {branch['key']} の'heat_generation': {e}")

        # air_capacity: conductance は ρ·cp·V/Δt と一致させる（moist_enthalpy ON 時は体積から再計算するため）
        if str(branch.get("subtype") or "") == "air_capacity":
            node_by_key = {str(n.get("key")): n for n in node_config if isinstance(n, dict)}
            air_key = str(branch.get("target") or "")
            air_node = node_by_key.get(air_key)
            if air_node is None:
                errors.append(f"熱ブランチ {branch['key']}: air_capacity の target ノードが見つかりません")
            else:
                volume = float(air_node.get("v") or 0.0)
                if volume <= 0.0:
                    errors.append(
                        f"熱ブランチ {branch['key']}: air_capacity の対象ノード {air_key} に v>0 が必要です"
                    )
                elif "conductance" in branch:
                    dt = float(sim_config.get("index", {}).get("timestep") or 0.0)
                    if dt > 0.0:
                        expected = _DRY_AIR_RHO_CP * volume / dt
                        cond = float(branch["conductance"])
                        if expected > 0.0 and abs(cond - expected) > max(1e-6, 1e-6 * expected):
                            errors.append(
                                f"熱ブランチ {branch['key']}: air_capacity の conductance ({cond:.6g}) が "
                                f"ρ·cp·V/Δt ({expected:.6g}) と一致しません。"
                                f" moist_enthalpy ON 時は体積基準になるため揃えてください。"
                            )

    logger.info("thermal_configのバリデーションが完了しました。")
    return cast(list[ThermalBranchType], thermal_config), ValidationResult(
        len(errors) == 0, errors, warnings
    )


# ------------------------------
# 重複チェックとリネーム処理
# ------------------------------
def _rename_duplicate_keys_in_place(
    branches: list[dict[str, Any]],
    warning_prefix: str,
    *,
    warning_details: list[WarningDetail] | None = None,
) -> list[str]:
    """ブランチ配列内の 'key' 重複を (01), (02) ... でリネームする（source/target は保持）。"""
    warnings: list[str] = []
    key_count: dict[str, int] = {}
    for branch in branches:
        if "key" in branch:
            original_key = str(branch["key"])
            key_count[original_key] = key_count.get(original_key, 0) + 1

    key_index: dict[str, int] = {}
    for branch in branches:
        if "key" in branch:
            original_key = str(branch["key"])
            if key_count.get(original_key, 0) > 1:
                if original_key not in key_index:
                    key_index[original_key] = 1
                else:
                    key_index[original_key] += 1
                new_key = f"{original_key}({key_index[original_key]:02d})"
                branch["key"] = new_key
                msg = f"{warning_prefix}の'key' '{original_key}' が重複していたため、'{new_key}' に変更しました。"
                warnings.append(msg)
                if warning_details is not None:
                    warning_details.append(
                        {
                            "code": "duplicate_key_renamed",
                            "message": msg,
                            "section": str(warning_prefix),
                            "original_key": original_key,
                            "new_key": new_key,
                        }
                    )
    return warnings


def _check_and_rename_duplicate_keys(
    node_config: list[Any],
    ventilation_config: list[Any],
    thermal_config: list[Any],
    *,
    warning_details: list[WarningDetail] | None = None,
) -> tuple[list[str], list[str]]:
    """
    ノードのkey重複をチェック（エラーを返す）し、
    ブランチのkey重複をリネームする。
    戻り値: (errors, warnings)
    """
    errors: list[str] = []
    warnings: list[str] = []

    # ノードのkey重複チェック
    seen_keys: set[str] = set()
    for node in node_config:
        if "key" in node:
            node_key = str(node["key"])
            if node_key in seen_keys:
                errors.append(f"ノードの'key' '{node_key}' が重複しています")
            else:
                seen_keys.add(node_key)

    # 換気ブランチのkey重複をチェックし、重複があれば(01)、(02)を付けてリネーム
    warnings.extend(_rename_duplicate_keys_in_place(ventilation_config, "換気ブランチ", warning_details=warning_details))

    # 熱ブランチのkey重複をチェックし、重複があれば(01)、(02)を付けてリネーム
    warnings.extend(_rename_duplicate_keys_in_place(thermal_config, "熱ブランチ", warning_details=warning_details))

    return errors, warnings


# ------------------------------
# エントリポイント
# ------------------------------
def _validate_sections(config: dict[str, Any], *, continue_on_error: bool = True) -> dict[str, Any]:
    """ファイル I/O を伴わない共通バリデーション処理。正規化済み JSON 互換 dict を返す。"""
    output_json, _warnings = _validate_sections_with_warnings(config, continue_on_error=continue_on_error)
    return output_json


def _validate_sections_with_warnings(config: dict[str, Any], *, continue_on_error: bool = True) -> tuple[dict[str, Any], list[str]]:
    """ファイル I/O を伴わない共通バリデーション処理。正規化済み JSON 互換 dict と warnings を返す。"""
    sim_config = config["simulation"]
    node_config = config["nodes"]
    ventilation_config = config["ventilation_branches"]
    thermal_config = config["thermal_branches"]

    # セクション別バリデーション（集約モード対応）
    all_errors: list[str] = []
    all_warnings: list[str] = []

    sim_config, sim_result = validate_sim_config(sim_config)
    if not sim_result.is_valid:
        all_errors.extend(sim_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(sim_result.warnings)

    node_config, node_result = validate_node_config(sim_config, node_config, ventilation_config, thermal_config)
    if not node_result.is_valid:
        all_errors.extend(node_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(node_result.warnings)

    ventilation_config, vent_result = validate_ventilation_config(sim_config, node_config, ventilation_config)
    if not vent_result.is_valid:
        all_errors.extend(vent_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(vent_result.warnings)

    thermal_config, thermal_result = validate_thermal_config(sim_config, node_config, thermal_config)
    if not thermal_result.is_valid:
        all_errors.extend(thermal_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(thermal_result.warnings)

    # すべてのバリデーションが完了した後、重複チェックとリネームを実行
    duplicate_errors, duplicate_warnings = _check_and_rename_duplicate_keys(
        node_config, ventilation_config, thermal_config
    )
    all_errors.extend(duplicate_errors)
    for warning in duplicate_warnings:
        logger.warning(warning)
    all_warnings.extend(duplicate_warnings)

    if all_errors:
        raise ValidationError("\n".join(all_errors))

    output_json: dict[str, Any] = {
        "simulation": sim_config,
        "nodes": node_config,
        "ventilation_branches": ventilation_config,
        "thermal_branches": thermal_config,
    }
    return convert_to_json_compatible(output_json), all_warnings


def _validate_sections_with_warning_details(
    config: dict[str, Any], *, continue_on_error: bool = True
) -> tuple[dict[str, Any], list[str], list[WarningDetail]]:
    """
    ファイル I/O を伴わない共通バリデーション処理。
    正規化済み JSON 互換 dict と warnings（文字列/構造化）を返す。
    """
    sim_config = config["simulation"]
    node_config = config["nodes"]
    ventilation_config = config["ventilation_branches"]
    thermal_config = config["thermal_branches"]

    all_errors: list[str] = []
    all_warnings: list[str] = []
    all_warning_details: list[WarningDetail] = []

    sim_config, sim_result = validate_sim_config(sim_config)
    if not sim_result.is_valid:
        all_errors.extend(sim_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(sim_result.warnings)

    node_config, node_result = validate_node_config(
        sim_config, node_config, ventilation_config, thermal_config, warning_details=all_warning_details
    )
    if not node_result.is_valid:
        all_errors.extend(node_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(node_result.warnings)

    ventilation_config, vent_result = validate_ventilation_config(
        sim_config, node_config, ventilation_config, warning_details=all_warning_details
    )
    if not vent_result.is_valid:
        all_errors.extend(vent_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(vent_result.warnings)

    thermal_config, thermal_result = validate_thermal_config(
        sim_config, node_config, thermal_config, warning_details=all_warning_details
    )
    if not thermal_result.is_valid:
        all_errors.extend(thermal_result.errors)
        if not continue_on_error:
            raise ValidationError("\n".join(all_errors))
    all_warnings.extend(thermal_result.warnings)

    duplicate_errors, duplicate_warnings = _check_and_rename_duplicate_keys(
        node_config, ventilation_config, thermal_config, warning_details=all_warning_details
    )
    all_errors.extend(duplicate_errors)
    for warning in duplicate_warnings:
        logger.warning(warning)
    all_warnings.extend(duplicate_warnings)

    if all_errors:
        raise ValidationError("\n".join(all_errors))

    output_json: dict[str, Any] = {
        "simulation": sim_config,
        "nodes": node_config,
        "ventilation_branches": ventilation_config,
        "thermal_branches": thermal_config,
    }
    return convert_to_json_compatible(output_json), all_warnings, all_warning_details


def validate(config_path: str, *, continue_on_error: bool = True) -> dict[str, Any]:
    """
    指定した JSON 設定のバリデーションを行い、正規化後の JSON を返す。
    成功時は temp ディレクトリに JSON を保存する。
    """
    logger.info("validationを開始します。")

    # 設定ファイルの基本検証
    raw_config = validate_config_file(config_path)

    output_json = _validate_sections(raw_config, continue_on_error=continue_on_error)

    # temp へ保存
    input_stem = Path(config_path).stem.replace("_02", "")
    output_dir = Path(__file__).resolve().parent.parent / "temp"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_stem}.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=4, ensure_ascii=False)

    logger.info("validationが正常に終了しました。")
    return output_json


def validate_with_warnings(config_path: str, *, continue_on_error: bool = True) -> tuple[dict[str, Any], list[str]]:
    """
    指定した JSON 設定のバリデーションを行い、正規化後の JSON と warnings を返す。
    成功時は temp ディレクトリに JSON を保存する。
    """
    logger.info("validation(with_warnings)を開始します。")

    raw_config = validate_config_file(config_path)
    output_json, warnings = _validate_sections_with_warnings(raw_config, continue_on_error=continue_on_error)

    # temp へ保存（validate と同様）
    input_stem = Path(config_path).stem.replace("_02", "")
    output_dir = Path(__file__).resolve().parent.parent / "temp"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_stem}.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=4, ensure_ascii=False)

    logger.info("validation(with_warnings)が正常に終了しました。")
    return output_json, warnings


def validate_dict(config: dict[str, Any], *, continue_on_error: bool = True) -> dict[str, Any]:
    """
    既にロード済みの設定 dict を検証・正規化し、JSON 互換化した dict を返す。
    ファイル I/O は行わない。
    """
    # 必須セクション確認
    for section in ["simulation", "nodes", "ventilation_branches", "thermal_branches"]:
        if section not in config:
            raise ConfigFileError(f"設定データに'{section}'セクションがありません")
    return _validate_sections(config, continue_on_error=continue_on_error)


def validate_dict_with_warnings(config: dict[str, Any], *, continue_on_error: bool = True) -> tuple[dict[str, Any], list[str]]:
    """
    既にロード済みの設定 dict を検証・正規化し、JSON 互換化した dict と warnings を返す。
    ファイル I/O は行わない。
    """
    for section in ["simulation", "nodes", "ventilation_branches", "thermal_branches"]:
        if section not in config:
            raise ConfigFileError(f"設定データに'{section}'セクションがありません")
    return _validate_sections_with_warnings(config, continue_on_error=continue_on_error)


def validate_dict_with_warning_details(
    config: dict[str, Any], *, continue_on_error: bool = True
) -> tuple[dict[str, Any], list[str], list[WarningDetail]]:
    """
    既にロード済みの設定 dict を検証・正規化し、JSON 互換化した dict と warnings（文字列/構造化）を返す。
    ファイル I/O は行わない。
    """
    for section in ["simulation", "nodes", "ventilation_branches", "thermal_branches"]:
        if section not in config:
            raise ConfigFileError(f"設定データに'{section}'セクションがありません")
    return _validate_sections_with_warning_details(config, continue_on_error=continue_on_error)


