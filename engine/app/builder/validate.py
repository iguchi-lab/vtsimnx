"""
設定 JSON のバリデーション facade（Issue #167）。

実体は対象別に分割:
- `validate_common` … 例外・共通ヘルパ
- `validate_sim` … 計算設定 / ファイル読込
- `validate_nodes` … 節点
- `validate_aircon` … 空調ノード
- `validate_branches` … 換気・熱ブランチ
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .logger import get_logger
from .utils import convert_to_json_compatible
from .validate_aircon import validate_aircon_node
from .validate_branches import (
    _check_and_rename_duplicate_keys,
    validate_thermal_config,
    validate_ventilation_config,
)
from .validate_common import (
    BranchError,
    ConfigFileError,
    NodeError,
    UnknownKeysMode,
    ValidationError,
    ValidationResult,
    WarningDetail,
    log_and_strip_unknown_fields,
    parse_chain,
    set_default_generation,
    strip_unknown_fields,
    use_unknown_keys_mode,
    validate_branch_parameters,
    validate_branch_type,
    validate_node_chain,
    validate_node_exists,
    validate_required_fields,
)
from .validate_nodes import validate_node_config
from .validate_sim import mass_balance_tolerance_warning, validate_config_file, validate_sim_config

logger = get_logger(__name__)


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
    tolerance_warning = mass_balance_tolerance_warning(sim_config)
    if tolerance_warning is not None:
        all_warning_details.append({"code": "ventilation_tolerance_too_small", "message": tolerance_warning,
                                    "field": "tolerance.ventilation", "section": "simulation"})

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


__all__ = [
    "BranchError",
    "ConfigFileError",
    "NodeError",
    "UnknownKeysMode",
    "ValidationError",
    "ValidationResult",
    "WarningDetail",
    "log_and_strip_unknown_fields",
    "parse_chain",
    "set_default_generation",
    "strip_unknown_fields",
    "use_unknown_keys_mode",
    "validate",
    "validate_aircon_node",
    "validate_branch_parameters",
    "validate_branch_type",
    "validate_config_file",
    "validate_dict",
    "validate_dict_with_warning_details",
    "validate_dict_with_warnings",
    "validate_node_chain",
    "validate_node_config",
    "validate_node_exists",
    "validate_required_fields",
    "validate_sim_config",
    "validate_thermal_config",
    "validate_ventilation_config",
    "validate_with_warnings",
]
