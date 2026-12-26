"""計算は通るが、モデル意図として疑わしい入力の警告。"""
from __future__ import annotations

from typing import Any

from .utils import CHAIN_DELIMITER, _expand_chain, _split_compound_key, _split_key_and_comment

_FLOW_IMBALANCE_M3S = 1e-9
_SKIP_NODE_KEYS = frozenset({"void"})


def _issue(
    *,
    code: str,
    message: str,
    path: list[Any],
    hint: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "code": code,
        "message": message,
        "path": path,
        "severity": "warning",
    }
    if hint:
        out["hint"] = hint
    return out


def _segments(item: dict[str, Any]) -> list[tuple[str, str]]:
    """枝・面が結ぶノードの組。key の連鎖（A->B->C）とコメント（||）は builder と同じ規則で読む。"""
    src = item.get("source")
    dst = item.get("target")
    if isinstance(src, str) and src and isinstance(dst, str) and dst:
        return [(src, dst)]
    key = item.get("key")
    if not isinstance(key, str):
        return []
    chain, _ = _split_key_and_comment(key)
    if CHAIN_DELIMITER not in chain:
        return []
    pairs = (segment.split(CHAIN_DELIMITER, 1) for segment in _expand_chain(chain))
    return [(left, right) for left, right in pairs]


def _expanded_nodes(raw: dict[str, Any]) -> list[tuple[int, str, dict[str, Any]]]:
    """(入力での位置, ノード名, 設定)。複合キー（A&&B）とコメント（||）は builder と同じ規則で読む。"""
    out: list[tuple[int, str, dict[str, Any]]] = []
    for i, node in enumerate(raw.get("nodes") or []):
        if not isinstance(node, dict) or node.get("key") is None:
            continue
        names, _ = _split_key_and_comment(str(node["key"]))
        out.extend((i, name, node) for name in _split_compound_key(names))
    return out


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list) and value:
        try:
            return max(abs(float(x)) for x in value if isinstance(x, (int, float)))
        except (TypeError, ValueError):
            return None
    return None


def _mentioned_nodes(raw: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for section in ("ventilation_branches", "thermal_branches"):
        for item in raw.get(section) or []:
            if not isinstance(item, dict):
                continue
            for pair in _segments(item):
                keys.update(pair)
    for surface in raw.get("surfaces") or []:
        if not isinstance(surface, dict):
            continue
        for pair in _segments({"key": surface.get("key")}):
            keys.update(pair)
    for ac in raw.get("aircon") or []:
        if not isinstance(ac, dict):
            continue
        for field in ("set", "in", "out", "outside"):
            val = ac.get(field)
            if isinstance(val, str) and val:
                keys.add(val)
    for hrv in raw.get("heat_recovery_vent") or []:
        if not isinstance(hrv, dict):
            continue
        for field in ("outdoor", "room", "set", "oa", "sa", "ra", "ea", "in", "out"):
            val = hrv.get(field)
            if isinstance(val, str) and val:
                keys.add(val)
    for src in raw.get("heat_source") or []:
        if isinstance(src, dict):
            room = src.get("room")
            if isinstance(room, str) and room:
                keys.add(room)
    for src in raw.get("humidity_source") or []:
        if isinstance(src, dict):
            room = src.get("room") or src.get("target_node") or src.get("set")
            if isinstance(room, str) and room:
                keys.add(room)
    return keys


def lint_raw_config(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """raw_config（prepare 後）を見て、意図のずれを警告する。エラーにはしない。"""
    issues: list[dict[str, Any]] = []
    nodes = _expanded_nodes(raw)
    node_index = {key: i for i, key, _ in nodes}
    node_by_key = {key: node for _, key, node in nodes}

    net_flow: dict[str, float] = {}
    for i, branch in enumerate(raw.get("ventilation_branches") or []):
        if not isinstance(branch, dict):
            continue
        btype = str(branch.get("type") or "fixed_flow")
        if btype != "fixed_flow":
            continue
        vol = _as_float(branch.get("vol"))
        if vol is None or abs(vol) <= _FLOW_IMBALANCE_M3S:
            continue
        for src, dst in _segments(branch):
            if src == "void" or dst == "void":
                continue
            net_flow[src] = net_flow.get(src, 0.0) - vol
            net_flow[dst] = net_flow.get(dst, 0.0) + vol

    for key, net in sorted(net_flow.items()):
        if key in _SKIP_NODE_KEYS or abs(net) <= _FLOW_IMBALANCE_M3S:
            continue
        idx = node_index.get(key)
        path: list[Any] = ["nodes", idx] if idx is not None else ["ventilation_branches"]
        issues.append(
            _issue(
                code="fixed_flow_imbalance",
                message=(
                    f"ノード '{key}' の固定流量の出入りが釣り合っていません"
                    f"（正味 {net:.6g} m³/s）。給気だけ、または排気だけの設定になっていないか確認してください。"
                ),
                path=path,
                hint="還気・排気の fixed_flow を追加するか、開口/圧損枝でバランスを取ってください。",
            )
        )

    mentioned = _mentioned_nodes(raw)
    for i, key, node in nodes:
        if not key or key in _SKIP_NODE_KEYS:
            continue
        calc_t = bool(node.get("calc_t"))
        volume = node.get("v")
        has_volume = isinstance(volume, (int, float)) and not isinstance(volume, bool) and float(volume) > 0.0
        has_mass = isinstance(node.get("thermal_mass"), (int, float)) and float(node.get("thermal_mass") or 0) > 0.0
        if calc_t and not has_volume and not has_mass:
            issues.append(
                _issue(
                    code="missing_room_capacity",
                    message=f"ノード '{key}' は calc_t=true ですが気積 v も thermal_mass もありません。",
                    path=["nodes", i, "v"],
                    hint="室の空気熱容量のため v [m³] を指定するか、家具等の thermal_mass [J/K] を指定してください。",
                )
            )
        if key not in mentioned:
            issues.append(
                _issue(
                    code="isolated_node",
                    message=f"ノード '{key}' は換気枝・熱枝・壁・空調のいずれにも接続されていません。",
                    path=["nodes", i, "key"],
                    hint="ventilation_branches / thermal_branches / surfaces / aircon のいずれかから参照してください。",
                )
            )

    for i, src in enumerate(raw.get("humidity_source") or []):
        if not isinstance(src, dict):
            continue
        room = src.get("room") or src.get("target_node") or src.get("set")
        if not isinstance(room, str) or not room:
            continue
        room_node = node_by_key.get(room)
        if room_node is not None and not bool(room_node.get("calc_x")):
            idx = node_index.get(room)
            issues.append(
                _issue(
                    code="humidity_source_without_calc_x",
                    message=f"発湿先 '{room}' に calc_x が立っていません。湿度計算に反映されないことがあります。",
                    path=["humidity_source", i, "room"],
                    hint="対象室ノードに calc_x=true を指定してください（builder が後で立てる場合もあります）。",
                )
            )

    for i, ac in enumerate(raw.get("aircon") or []):
        if not isinstance(ac, dict):
            continue
        for field, hint in (
            ("set", "温度制御対象の室ノード"),
            ("outside", "外気ノード"),
            ("pre_temp", "設定温度"),
            ("mode", "運転モード（HEATING/COOLING/OFF 等）"),
        ):
            if field == "pre_temp" and all(ac.get(k) is not None for k in ("heating_setpoint", "cooling_setpoint")):
                continue
            if ac.get(field) is None:
                issues.append(
                    _issue(
                        code="aircon_missing_field",
                        message=f"aircon[{i}] に '{field}' がありません。",
                        path=["aircon", i, field],
                        hint=hint,
                    )
                )

    return issues


def lint_built_config(built: dict[str, Any]) -> list[dict[str, Any]]:
    """展開後 JSON の補助警告。"""
    issues: list[dict[str, Any]] = []
    flags = (built.get("simulation") or {}).get("calc_flag") or {}
    if not any(bool(flags.get(k)) for k in ("p", "t", "x", "c")):
        issues.append(
            _issue(
                code="no_calc_flag",
                message="展開後の calc_flag がすべて false です。未知数のない計算になっています。",
                path=["simulation", "calc_flag"],
                hint="室ノードに calc_t / calc_p / calc_x / calc_c のいずれかを指定してください。",
            )
        )
    return issues
