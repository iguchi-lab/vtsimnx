"""Catalog-derived Japanese room AC specs for vtsimNX (2026 standard class)."""

from __future__ import annotations

import csv
from functools import lru_cache
from importlib.resources import files
from statistics import median

__all__ = ["make_room_ac_spec", "room_ac_catalog"]

_MODES = ("cooling", "heating")
_NUMERIC_FIELDS = {"model_year", "tatami", "voltage_v", "annual_energy_kwh_jis_2013"}
CatalogValue = str | int | float | None
AirconSpec = dict[str, dict[str, dict[str, float]] | bool]


@lru_cache(maxsize=1)
def _catalog() -> tuple[dict[str, CatalogValue], ...]:
    with files(__package__).joinpath("catalog_2026.csv").open(encoding="utf-8", newline="") as stream:
        return tuple({
            key: (int(value) if key in _NUMERIC_FIELDS else
                  (float(value) if value else None) if key.startswith(_MODES + ("apf_",)) else value or None)
            for key, value in row.items()
        } for row in csv.DictReader(stream))


def room_ac_catalog() -> list[dict[str, CatalogValue]]:
    """Return independent copies of the source rows, in catalog units."""
    return [dict(row) for row in _catalog()]


def make_room_ac_spec(
    tatami: int,
    model: str = "RAC",
    *,
    profile: str = "standard",
) -> AirconSpec:
    """Build an ac_spec for RAC or CRIEPI. See docs/room_ac_catalog.md.

    "standard" uses the same real GE-series unit for either model.
    "median" (RAC only) takes field-wise medians over the three makers.
    A manufacturer ID selects that maker's catalog row explicitly.
    """
    model = model.upper()
    if model not in ("RAC", "CRIEPI"):
        raise ValueError(f"Unsupported room AC model: {model!r}")
    if profile == "median" and model != "RAC":
        raise ValueError("The three-maker median has no verified airflow for CRIEPI")
    maker = "mitsubishi_electric" if profile == "standard" else profile
    rows = [
        row for row in _catalog()
        if row["tatami"] == tatami and (profile == "median" or row["manufacturer"] == maker)
    ]
    if not rows:
        raise ValueError(f"No room AC catalog entry for {tatami!r} tatami and profile {profile!r}")

    def value(field: str) -> float:
        values = [row[field] for row in rows]
        if not all(isinstance(v, (int, float)) for v in values):
            raise ValueError(f"No verified {field} for {rows[0]['model_id']}; cannot build {model} ac_spec")
        return float(median(v for v in values if isinstance(v, (int, float))))

    points = ("rtd", "max") if model == "RAC" else ("min", "rtd", "max")
    spec: AirconSpec = {
        "Q": {m: {p: value(f"{m}_capacity_{p}_kw") for p in points} for m in _MODES},
        "P": {m: {p: value(f"{m}_power_{p}_w") / 1000 for p in points} for m in _MODES},
    }
    if model == "CRIEPI":
        for key, side in (("V_inner", "inner"), ("V_outer", "outer")):
            spec[key] = {m: {"rtd": value(f"{m}_{side}_m3h") / 3600} for m in _MODES}
    else:
        # Use the vtsimNX RAC default coefficients. This is not a catalog measurement.
        spec["dualcompressor"] = False
    return spec
