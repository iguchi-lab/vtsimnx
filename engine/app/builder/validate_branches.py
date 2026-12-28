from __future__ import annotations

import math

from typing import Any, cast
from app.wall_model import check_wall_fields

import numpy as np

from .config_types import (
    HUMIDITY_SOURCE_TYPES,
    MOISTURE_TRANSFER_TYPES,
    NodeType,
    SimConfigType,
    ThermalBranchType,
    ThermalBranchTypeEnum,
    VentilationBranchType,
    VentilationBranchTypeEnum,
)
from .logger import get_logger
from .physical_constants import DRY_AIR_RHO_CP as _DRY_AIR_RHO_CP
from .utils import normalize_optional_series
from .validate_common import (
    THERMAL_BRANCH_TYPES,
    VENTILATION_BRANCH_TYPES,
    ValidationResult,
    WarningDetail,
    _allowed_keys,
    _normalize_branch_enable,
    _normalize_pressure_loss_fields,
    _normalize_scalar_eta,
    parse_chain,
    set_default_generation,
    strip_unknown_fields,
    validate_branch_parameters,
    validate_branch_type,
    validate_node_chain,
    build_node_key_set,
    validate_node_exists,
    validate_required_fields,
)

logger = get_logger(__name__)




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

    node_keys = build_node_key_set(node_config)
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

        result = validate_node_exists(source, node_keys, f"換気ブランチ {branch['key']} の'source'")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        result = validate_node_exists(target, node_keys, f"換気ブランチ {branch['key']} の'target'")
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

    node_keys = build_node_key_set(node_config)
    node_by_key: dict[str, Any] | None = None  # air_capacity 検証時に遅延構築
    for branch in thermal_config:
        result = validate_required_fields(branch, ["key"], "熱ブランチ")
        if not result.is_valid:
            errors.extend(result.errors)
            continue

        try:
            check_wall_fields(branch)
        except ValueError as exc:
            errors.append(f"{branch['key']}: {exc}")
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
            result = validate_node_exists(source, node_keys, f"熱ブランチ {branch['key']} の'source'")
            if not result.is_valid:
                errors.extend(result.errors)
                continue

        result = validate_node_exists(target, node_keys, f"熱ブランチ {branch['key']} の'target'")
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

        conductance = branch.get("conductance")
        if conductance is not None and (not isinstance(conductance, (int, float))
                                        or not math.isfinite(conductance) or conductance < 0):
            errors.append(f"熱ブランチ {branch['key']} の'conductance'は有限の非負値である必要があります")
            continue

        xfer = branch.get("moisture_transfer_type")
        if xfer is not None and str(xfer) not in MOISTURE_TRANSFER_TYPES:
            errors.append(
                f"熱ブランチ {branch['key']}: moisture_transfer_type は "
                f"{'|'.join(MOISTURE_TRANSFER_TYPES)} のいずれかである必要があります"
            )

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
            if node_by_key is None:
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
def _comment_of(branch: dict[str, Any]) -> str:
    return str(branch.get("comment") or "").strip()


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

    # 同じ key の中で、コメント（"key || コメント"）が他と重ならない枝は書き分けられている。
    comment_count: dict[tuple[str, str], int] = {}
    for branch in branches:
        if "key" in branch:
            pair = (str(branch["key"]), _comment_of(branch))
            comment_count[pair] = comment_count.get(pair, 0) + 1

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
                # 利用者が "key || コメント" で書き分けた枝（コメントなしが1本だけの場合を含む）と、builder が表面から生成した
                # void-> の枝（日射・夜間放射など）は、重複が意図どおりなので警告しない。
                # 番号付けと warning_details の記録は同じように行う。
                distinguished = comment_count.get((original_key, _comment_of(branch)), 0) == 1
                if not (distinguished or original_key.startswith("void->")):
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
