from __future__ import annotations

from typing import Any, cast

import math

import numpy as np

from .config_types import NodeType, NodeTypeEnum, SimConfigType
from .logger import get_logger
from .utils import CHAIN_DELIMITER, ensure_timeseries
from .validate_aircon import validate_aircon_node
from .validate_common import (
    ValidationResult,
    WarningDetail,
    _allowed_keys,
    _normalize_node_series_fields,
    build_node_key_set,
    parse_chain,
    strip_unknown_fields,
    validate_node_exists,
    validate_required_fields,
)

logger = get_logger(__name__)


def _endpoint_nodes(branches: list[dict[str, Any]]) -> set[str]:
    nodes: set[str] = set()
    for branch in branches:
        key = str(branch["key"])
        if key.count(CHAIN_DELIMITER) != 1:
            continue
        source, target = parse_chain(key)
        nodes.add(source)
        nodes.add(target)
    return nodes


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
    ventilation_nodes = _endpoint_nodes(ventilation_config)
    thermal_nodes = _endpoint_nodes(thermal_config)

    node_keys = build_node_key_set(node_config)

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

        volume = node.get("v")
        if volume is not None and (not isinstance(volume, (int, float)) or not math.isfinite(volume) or volume < 0):
            errors.append(f"ノード {node['key']} の'v'は有限の非負値である必要があります")
            continue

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
            if validate_aircon_node(
                node,
                sim_config=sim_config,
                node_config=node_config,
                errors=errors,
                warnings=warnings,
                warning_details=warning_details,
            ):
                continue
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
                node_keys,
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


