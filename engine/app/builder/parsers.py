from __future__ import annotations

from typing import Any, cast
import json
import os

from .logger import get_logger
from .config_types import SimConfigType
from .utils import (
    _split_key_and_comment,
    _split_compound_key,
    _expand_chain,
    _append_with_comment,
)

logger = get_logger(__name__)


def _parse_simulation(raw: dict[str, Any]) -> SimConfigType:
    logger.info("シミュレーション設定の解析を開始します")
    sim: SimConfigType = {
        "index": {"start": "", "end": "", "timestep": 0, "length": 0},
        "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
        "calc_flag": {"p": False, "t": False, "x": False, "c": False},
    }
    sim_data = raw.get("simulation", {})
    if not isinstance(sim_data, dict):
        raise TypeError("simulation セクションは dict である必要があります。")

    if "index" in sim_data and isinstance(sim_data["index"], dict):
        cast(dict[str, Any], sim["index"]).update(sim_data["index"])
    if "tolerance" in sim_data and isinstance(sim_data["tolerance"], dict):
        cast(dict[str, Any], sim["tolerance"]).update(sim_data["tolerance"])
    # 計算フラグはnodeから再構成する。それ以外は検証へ渡し、設定を黙って落とさない。
    sim_mut = cast(dict[str, Any], sim)
    for name, value in sim_data.items():
        if name not in ("index", "tolerance", "calc_flag") and value is not None:
            sim_mut[name] = value
    return sim


def _parse_nodes(raw: dict[str, Any]) -> list[dict[str, Any]]:
    logger.info("ノードの解析を開始します")
    node_config: list[dict[str, Any]] = [{"key": "void"}]

    nodes = raw.get("nodes")
    if nodes is None:
        raise ValueError("ノードの設定が見つかりませんでした。")
    if not isinstance(nodes, list):
        raise TypeError("nodes セクションは list である必要があります。")

    for node in nodes:
        if not isinstance(node, dict) or "key" not in node:
            raise ValueError(f"不正なノード定義: {node!r}")
        key_raw = str(node["key"])
        key_no_comment, comment = _split_key_and_comment(key_raw)
        for sub_key in _split_compound_key(key_no_comment):
            if sub_key == "void":
                raise ValueError("ノード名には 'void' を使用できません。")
            node_dict = _append_with_comment(node, key=sub_key, comment=comment)
            node_config.append(node_dict)
            logger.info(f"ノードを解析しました: {sub_key}")

    return node_config


def _parse_chain_branches(raw: dict[str, Any], field: str) -> list[dict[str, Any]]:
    items = raw.get(field)
    config: list[dict[str, Any]] = []
    if items is None:
        logger.info(f"{field} の設定が見つかりませんでした。")
        return config

    if not isinstance(items, list):
        raise TypeError(f"{field} セクションは list である必要があります。")

    logger.info(f"{field} の解析を開始します")
    for branch in items:
        if not isinstance(branch, dict) or "key" not in branch:
            raise ValueError(f"不正なブランチ定義（{field}）: {branch!r}")
        key_raw = str(branch["key"])
        key_no_comment, comment = _split_key_and_comment(key_raw)
        for sub_key in _expand_chain(key_no_comment):
            branch_dict = _append_with_comment(branch, key=sub_key, comment=comment)
            config.append(branch_dict)
            logger.info(f"{field} を解析しました: {sub_key}")
    return config


def _parse_surface(raw: dict[str, Any]) -> list[dict[str, Any]]:
    items = raw.get("surfaces")
    surface_config: list[dict[str, Any]] = []
    if items is None:
        logger.info("表面の設定が見つかりませんでした。")
        return surface_config

    if not isinstance(items, list):
        raise TypeError("surface セクションは list である必要があります。")

    logger.info("表面の解析を開始します")
    for surface in items:
        if not isinstance(surface, dict) or "key" not in surface:
            raise ValueError(f"不正な表面定義: {surface!r}")
        key_raw = str(surface["key"])
        key_no_comment, comment = _split_key_and_comment(key_raw)
        surface_config.append(_append_with_comment(surface, key=key_no_comment, comment=comment))
    return surface_config


def _parse_aircon(raw: dict[str, Any]) -> list[dict[str, Any]]:
    items = raw.get("aircon")
    if items is None:
        logger.info("エアコンの設定が見つかりませんでした。")
        return []
    if not isinstance(items, list):
        raise TypeError("aircon セクションは list である必要があります。")

    from .utils import _normalize_timeseries_mapping

    logger.info("エアコンの解析を開始します")
    out: list[dict[str, Any]] = []
    for ac in items:
        if not isinstance(ac, dict):
            raise ValueError(f"不正なエアコン定義: {ac!r}")
        out.append(_normalize_timeseries_mapping(ac))
    return out


def load_raw_config(raw: Any) -> dict[str, Any]:
    """dict / JSON文字列 / ファイル / file-like を raw 設定 dict に揃える。"""
    if isinstance(raw, (bytes, bytearray)):
        logger.info("raw が bytes のため UTF-8 デコードして JSON パースを試みます")
        raw = raw.decode("utf-8")
    if hasattr(raw, "read") and callable(getattr(raw, "read")):
        logger.info("raw が file-like のため read() して JSON パースを試みます")
        contents = raw.read()
        if isinstance(contents, (bytes, bytearray)):
            contents = contents.decode("utf-8")
        raw = json.loads(contents)
    if isinstance(raw, os.PathLike):
        logger.info("raw が PathLike のためファイルから JSON を読み込みます")
        with open(os.fspath(raw), "r", encoding="utf-8") as f:
            raw = json.load(f)
    if isinstance(raw, str):
        logger.info("raw が文字列のため JSON パース（失敗時はファイル読み込み）を試みます")
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as cause:
            if os.path.exists(raw):
                with open(raw, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            else:
                raise TypeError("raw は dict、JSON文字列、または既存のJSONファイルパスである必要があります。") from cause
    if not isinstance(raw, dict):
        type_name = type(raw).__name__
        preview = repr(raw)
        if len(preview) > 200:
            preview = preview[:200] + "..."
        raise TypeError(f"raw は dict である必要があります。受領タイプ: {type_name}; 値の先頭: {preview}")
    return raw


def parse_all(raw: dict[str, Any]) -> tuple[SimConfigType, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    各セクションのパースを一括で行い、タプルで返す。
    戻り値: (sim_config, node_config, ventilation_config, thermal_config, surface_config, aircon_config)
    """
    raw = load_raw_config(raw)
    sim_config = _parse_simulation(raw)
    node_config = _parse_nodes(raw)
    ventilation_config = _parse_chain_branches(raw, "ventilation_branches")
    thermal_config = _parse_chain_branches(raw, "thermal_branches")
    surface_config = _parse_surface(raw)
    aircon_config = _parse_aircon(raw)
    return sim_config, node_config, ventilation_config, thermal_config, surface_config, aircon_config


