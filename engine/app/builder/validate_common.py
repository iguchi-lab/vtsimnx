from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import AbstractSet, Any, Iterable, Iterator, Literal, TypedDict, cast

import numpy as np

from .logger import get_logger
from .utils import (
    CHAIN_DELIMITER,
    normalize_optional_series,
)
from .config_types import (
    SimConfigType,
    NodeType,
    VentilationBranchTypeEnum,
    ThermalBranchTypeEnum,
)

logger = get_logger(__name__)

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


def build_node_key_set(node_config: Iterable[Any]) -> frozenset[str]:
    """ノード一覧から str の key 集合を一度だけ作る（存在確認を O(1) にするため）。"""
    keys: set[str] = set()
    for n in node_config:
        if isinstance(n, dict):
            k = n.get("key")
            if isinstance(k, str):
                keys.add(k)
    return frozenset(keys)


def validate_node_exists(
    node_key: str,
    node_config: list[NodeType] | AbstractSet[str],
    context: str,
) -> ValidationResult:
    """
    ノード存在確認。node_config はノード dict のリスト、または `build_node_key_set` の結果。
    大量参照時は集合を渡すと線形探索を避けられる。
    """
    if isinstance(node_config, (set, frozenset)):
        exists = node_key in node_config
    else:
        # AbstractSet は上で弾く。list[NodeType] として key を線形探索する。
        nodes = cast(list[NodeType], node_config)
        exists = any(n.get("key") == node_key for n in nodes)
    if not exists:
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
