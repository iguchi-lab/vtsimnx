from __future__ import annotations

from typing import Any

import numpy as np
from app.aircon_validation import validate_aircon_spec

from .config_types import SimConfigType
from .utils import ensure_timeseries
from .validate_common import WarningDetail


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


def validate_aircon_node(
    node: dict[str, Any],
    *,
    sim_config: SimConfigType,
    node_config: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
    warning_details: list[WarningDetail] | None = None,
) -> bool:
    """AIRCON ノード固有の検証・正規化。True なら当該ノードの後続検証をスキップ。"""
    sim_length = int(sim_config["index"]["length"])
    pre = node.get("pre_temp")
    mode = node.get("mode")
    heat, cool = node.get("heating_setpoint"), node.get("cooling_setpoint")
    if heat is not None or cool is not None:
        if (not isinstance(heat, (float, int)) or isinstance(heat, bool) or not np.isfinite(heat)
                or not isinstance(cool, (float, int)) or isinstance(cool, bool) or not np.isfinite(cool)
                or heat >= cool):
            errors.append(f"{node['key']}: require finite heating_setpoint < cooling_setpoint")
            return True
        if pre is not None:
            errors.append(f"{node['key']}: pre_temp cannot be combined with dual setpoints")
            return True
        series = ensure_timeseries(mode, sim_length)
        if node.get("control_mode", "temperature_priority") != "temperature_priority" or any(
            v not in (0, 3, "OFF", "AUTO") for v in series
        ):
            errors.append(f"{node['key']}: dual setpoints require temperature_priority and AUTO/OFF")
            return True
        node.pop("pre_temp", None)
        node["mode"] = series
    elif pre is None:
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
            return True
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
            return True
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
    return False
