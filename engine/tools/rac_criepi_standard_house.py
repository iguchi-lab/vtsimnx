"""Helpers for RAC vs CRIEPI comparisons on the standard-house AC4 case (issue #146)."""

from __future__ import annotations

import copy
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))
SOURCE = ROOT / "engine/app/test_json/vs_simheat_8760.json.gz"
CASE_ID = "standard_house_ac4"
DEFAULT_TATAMI = (6, 14)
AC_SET_ROOMS = ("LD", "寝室", "子供室1", "子供室2")
WEEK_HOURS = 168
AC_MODE_HEATING = 1
AC_MODE_COOLING = 2

REPORT_REQUIRED_TOP = frozenset(
    {
        "case_id",
        "case_name",
        "parent_issue",
        "issue",
        "source_path",
        "building",
        "uniform_tatami_profile",
        "ventilation",
        "hours",
        "quick",
        "extreme_weeks",
        "comparisons",
    }
)


def load_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz" or path.suffixes[-2:] == [".json", ".gz"]:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def load_standard_house_source(path: Path | None = None) -> dict[str, Any]:
    return load_json(path or SOURCE)


def _source_length(raw: Mapping[str, Any]) -> int:
    return int(raw["simulation"]["index"]["length"])


def truncate_raw(raw: Mapping[str, Any], hours: int, *, start_hour: int = 0) -> dict[str, Any]:
    if hours < 1:
        raise ValueError("hours must be at least 1")
    source_length = _source_length(raw)
    if start_hour + hours > source_length:
        raise ValueError(f"slice [{start_hour}:{start_hour + hours}) exceeds source length {source_length}")

    def slice_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: slice_value(item) for key, item in value.items()}
        if isinstance(value, list):
            if len(value) == source_length and all(not isinstance(x, (dict, list)) for x in value):
                return value[start_hour : start_hour + hours]
            return [slice_value(item) for item in value]
        return value

    out = slice_value(copy.deepcopy(raw))
    index = out["simulation"]["index"]
    index["length"] = hours
    start = datetime.fromisoformat(index["start"]) + timedelta(hours=start_hour)
    index["start"] = start.isoformat()
    index["end"] = (start + timedelta(hours=hours - 1)).isoformat()
    return out


def outdoor_temperature_series(raw: Mapping[str, Any]) -> list[float]:
    for node in raw["nodes"]:
        if node.get("key") == "外部":
            values = node.get("t")
            if not isinstance(values, list):
                raise ValueError("外部ノードに時系列外気温がありません")
            return [float(v) for v in values]
    raise ValueError("外部ノードが見つかりません")


def find_extreme_weeks(
    outdoor_c: Sequence[float], *, week_hours: int = WEEK_HOURS
) -> dict[str, dict[str, Any]]:
    if week_hours < 1 or week_hours > len(outdoor_c):
        raise ValueError("week_hours must fit inside the climate series")
    arr = np.asarray(outdoor_c, dtype=float)
    windows = np.lib.stride_tricks.sliding_window_view(arr, week_hours)
    means = windows.mean(axis=1)
    coldest = int(np.argmin(means))
    hottest = int(np.argmax(means))
    return {
        "coldest": _week_descriptor(coldest, week_hours, float(means[coldest])),
        "hottest": _week_descriptor(hottest, week_hours, float(means[hottest])),
    }


def _week_descriptor(start_hour: int, week_hours: int, mean_outdoor_c: float) -> dict[str, Any]:
    return {
        "start_hour": start_hour,
        "hours": week_hours,
        "end_hour_exclusive": start_hour + week_hours,
        "mean_outdoor_c": mean_outdoor_c,
    }


def configure_uniform_room_ac(
    raw: Mapping[str, Any],
    tatami: int,
    model: str,
    *,
    profile: str = "standard",
) -> dict[str, Any]:
    from vtsimnx.models.room_ac import make_room_ac_spec

    out = copy.deepcopy(raw)
    spec = make_room_ac_spec(tatami, model, profile=profile)
    model_upper = model.upper()
    if len(out.get("aircon", [])) != 4:
        raise ValueError("standard_house_ac4 must contain four air conditioners")
    for aircon in out["aircon"]:
        aircon["model"] = model_upper
        aircon["ac_spec"] = copy.deepcopy(spec)
    return out


def empty_report(
    *,
    hours: int,
    quick: bool,
    extreme_weeks: dict[str, dict[str, Any]],
    profile: str = "standard",
) -> dict[str, Any]:
    return {
        "case_id": "standard_house_rac_criepi_compare",
        "case_name": "標準住宅・RACとCRIEPIの年間比較（同一畳数・同一ac_spec）",
        "parent_issue": 71,
        "issue": 146,
        "source_path": SOURCE.relative_to(ROOT).as_posix(),
        "building": CASE_ID,
        "uniform_tatami_profile": profile,
        "ventilation": "prescribed flows from vs_simheat_8760; no added window/door gaps",
        "hours": hours,
        "quick": quick,
        "extreme_weeks": extreme_weeks,
        "comparisons": [],
    }


def validate_report_schema(report: Mapping[str, Any]) -> None:
    missing = REPORT_REQUIRED_TOP - set(report)
    if missing:
        raise ValueError(f"report missing keys: {sorted(missing)}")
    if not isinstance(report["comparisons"], list):
        raise ValueError("comparisons must be a list")
    for row in report["comparisons"]:
        _validate_comparison_row(row)


def _validate_comparison_row(row: Mapping[str, Any]) -> None:
    for key in ("tatami", "rac", "criepi", "delta"):
        if key not in row:
            raise ValueError(f"comparison row missing {key!r}")
    for side in ("rac", "criepi"):
        block = row[side]
        for key in ("model", "ac_spec", "metrics"):
            if key not in block:
                raise ValueError(f"{side} block missing {key!r}")
        _validate_metrics(block["metrics"])


def _validate_metrics(metrics: Mapping[str, Any]) -> None:
    for key in (
        "electricity_kwh_total",
        "peak_power_w_total",
        "cop_mean_heating",
        "cop_mean_cooling",
        "rooms",
    ):
        if key not in metrics:
            raise ValueError(f"metrics missing {key!r}")
    if not isinstance(metrics["rooms"], dict):
        raise ValueError("metrics.rooms must be a dict")


def summarize_artifact(
    artifact_dir: Path,
    output: Mapping[str, Any],
    raw: Mapping[str, Any],
    *,
    hour_slice: slice | None = None,
) -> dict[str, Any]:
    from tests_py.physics.helpers import read_series, read_series_matrix

    power_keys, power_rows = read_series_matrix(artifact_dir, output, "aircon_power")
    cop_keys, cop_rows = read_series_matrix(artifact_dir, output, "aircon_cop")
    temp_keys, temp_rows = read_series_matrix(artifact_dir, output, "thermal_temperature")
    humidity_keys, humidity_rows = read_series_matrix(artifact_dir, output, "humidity_x")

    if hour_slice is not None:
        power_rows = power_rows[hour_slice]
        cop_rows = cop_rows[hour_slice]
        temp_rows = temp_rows[hour_slice]
        humidity_rows = humidity_rows[hour_slice] if humidity_rows else humidity_rows

    mode_by_key = {a["key"]: a["mode"] for a in raw["aircon"]}
    if hour_slice is not None:
        mode_by_key = {key: values[hour_slice] for key, values in mode_by_key.items()}

    power_arr = np.asarray(power_rows, dtype=float)
    cop_arr = np.asarray(cop_rows, dtype=float)
    hours = power_arr.shape[0] if power_arr.size else 0

    electricity_by_unit = {
        key: float(power_arr[:, idx].sum() / 1000.0) if hours else 0.0
        for idx, key in enumerate(power_keys)
    }
    peak_by_unit = {
        key: float(power_arr[:, idx].max()) if hours else 0.0 for idx, key in enumerate(power_keys)
    }
    total_power_ts = power_arr.sum(axis=1) if hours else np.asarray([], dtype=float)

    rooms: dict[str, dict[str, float | None]] = {}
    for room in AC_SET_ROOMS:
        rooms[room] = _room_comfort(room, temp_keys, temp_rows, humidity_keys, humidity_rows)

    return {
        "electricity_kwh_total": float(total_power_ts.sum() / 1000.0) if hours else 0.0,
        "electricity_kwh_by_unit": electricity_by_unit,
        "peak_power_w_total": float(total_power_ts.max()) if hours else 0.0,
        "peak_power_w_by_unit": peak_by_unit,
        "cop_mean_heating": _mean_cop_for_mode(
            power_arr, cop_arr, power_keys, mode_by_key, AC_MODE_HEATING
        ),
        "cop_mean_cooling": _mean_cop_for_mode(
            power_arr, cop_arr, power_keys, mode_by_key, AC_MODE_COOLING
        ),
        "rooms": rooms,
        "series_hours": hours,
    }


def _room_comfort(
    room: str,
    temp_keys: Sequence[str],
    temp_rows: Sequence[Sequence[float]],
    humidity_keys: Sequence[str],
    humidity_rows: Sequence[Sequence[float]],
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "temperature_c_min": None,
        "temperature_c_max": None,
        "temperature_c_mean": None,
        "humidity_x_mean": None,
    }
    if room in temp_keys and temp_rows:
        idx = temp_keys.index(room)
        series = np.asarray([row[idx] for row in temp_rows], dtype=float)
        if series.size:
            out["temperature_c_min"] = float(series.min())
            out["temperature_c_max"] = float(series.max())
            out["temperature_c_mean"] = float(series.mean())
    if room in humidity_keys and humidity_rows:
        idx = humidity_keys.index(room)
        hseries = np.asarray([row[idx] for row in humidity_rows], dtype=float)
        if hseries.size:
            out["humidity_x_mean"] = float(hseries.mean())
    return out


def _mean_cop_for_mode(
    power_arr: np.ndarray,
    cop_arr: np.ndarray,
    power_keys: Sequence[str],
    mode_by_key: Mapping[str, Sequence[int] | int],
    mode_value: int,
) -> float | None:
    if power_arr.size == 0:
        return None
    weighted = []
    weights = []
    hour_count = power_arr.shape[0]
    for idx, key in enumerate(power_keys):
        modes = mode_by_key.get(key, [])
        if isinstance(modes, int):
            modes = [modes] * hour_count
        if len(modes) != hour_count:
            continue
        mask = np.asarray(
            [(m == mode_value and p > 0.0 and np.isfinite(c) and c > 0.0)
             for m, p, c in zip(modes, power_arr[:, idx], cop_arr[:, idx])],
            dtype=bool,
        )
        if not mask.any():
            continue
        cops = cop_arr[:, idx][mask]
        powers = power_arr[:, idx][mask]
        weighted.append(float((cops * powers).sum()))
        weights.append(float(powers.sum()))
    if not weights or sum(weights) <= 0:
        return None
    return sum(weighted) / sum(weights)


def comparison_delta(rac: Mapping[str, Any], criepi: Mapping[str, Any]) -> dict[str, Any]:
    def diff(path: str, rac_metrics: Mapping[str, Any], criepi_metrics: Mapping[str, Any]) -> Any:
        left = rac_metrics.get(path)
        right = criepi_metrics.get(path)
        if left is None or right is None:
            return None
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return float(right - left)
        return None

    rm, cm = rac["metrics"], criepi["metrics"]
    return {
        "electricity_kwh_total": diff("electricity_kwh_total", rm, cm),
        "peak_power_w_total": diff("peak_power_w_total", rm, cm),
        "cop_mean_heating": diff("cop_mean_heating", rm, cm),
        "cop_mean_cooling": diff("cop_mean_cooling", rm, cm),
    }


def iter_tatami_sizes(values: Iterable[int] | None) -> tuple[int, ...]:
    if values is None:
        return DEFAULT_TATAMI
    sizes = tuple(int(v) for v in values)
    if not sizes:
        raise ValueError("at least one tatami size is required")
    return sizes