from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from rac_criepi_standard_house import (
    configure_uniform_room_ac,
    empty_report,
    find_extreme_weeks,
    load_standard_house_source,
    outdoor_temperature_series,
    truncate_raw,
    validate_report_schema,
)


def test_configure_uniform_room_ac_matches_catalog_for_rac_and_criepi():
    raw = load_standard_house_source()
    for tatami in (6, 14):
        rac = configure_uniform_room_ac(raw, tatami, "RAC")
        criepi = configure_uniform_room_ac(raw, tatami, "CRIEPI")
        rac_spec = rac["aircon"][0]["ac_spec"]
        criepi_spec = criepi["aircon"][0]["ac_spec"]
        for key in ("Q", "P"):
            for mode in ("cooling", "heating"):
                for point in ("rtd", "max"):
                    assert rac_spec[key][mode][point] == criepi_spec[key][mode][point]
        for unit in rac["aircon"]:
            assert unit["model"] == "RAC"
            assert unit["ac_spec"] == rac_spec
        for unit in criepi["aircon"]:
            assert unit["model"] == "CRIEPI"
            assert "V_inner" in unit["ac_spec"]


def test_truncate_and_extreme_weeks_are_deterministic():
    raw = load_standard_house_source()
    short = truncate_raw(raw, 24)
    assert short["simulation"]["index"]["length"] == 24
    assert len(outdoor_temperature_series(short)) == 24
    weeks = find_extreme_weeks(outdoor_temperature_series(raw))
    assert weeks["coldest"]["hours"] == 168
    assert weeks["hottest"]["start_hour"] >= 0
    assert weeks["coldest"]["mean_outdoor_c"] < weeks["hottest"]["mean_outdoor_c"]


def test_report_schema_accepts_placeholder_comparison():
    weeks = {"coldest": {"start_hour": 0, "hours": 168, "mean_outdoor_c": 1.0},
             "hottest": {"start_hour": 100, "hours": 168, "mean_outdoor_c": 30.0}}
    report = empty_report(hours=168, quick=True, extreme_weeks=weeks)
    metrics = {
        "electricity_kwh_total": 1.0,
        "peak_power_w_total": 100.0,
        "cop_mean_heating": 3.0,
        "cop_mean_cooling": None,
        "rooms": {
            "LD": {"temperature_c_min": 20.0, "temperature_c_max": 26.0,
                   "temperature_c_mean": 23.0, "humidity_x_mean": None},
        },
    }
    rac_block = {"model": "RAC", "ac_spec": {"Q": {}}, "metrics": copy.deepcopy(metrics)}
    criepi_block = {"model": "CRIEPI", "ac_spec": {"Q": {}}, "metrics": copy.deepcopy(metrics)}
    report["comparisons"].append(
        {"tatami": 6, "rac": rac_block, "criepi": criepi_block, "delta": {"electricity_kwh_total": 0.0}}
    )
    validate_report_schema(report)


from physics.conftest import requires_solver


@requires_solver
@pytest.mark.physics
def test_quick_compare_smoke(solver_workdir, tmp_path):
    pytest.importorskip("numpy")
    from pathlib import Path
    import app.solver_runner as sr
    from app.builder import build_config

    sr.SOLVER_EXE = Path(sr.SOLVER_EXE)
    if not sr.SOLVER_EXE.is_file():
        pytest.skip("solver binary not found")

    raw = truncate_raw(load_standard_house_source(), 2)
    for model in ("RAC", "CRIEPI"):
        configured = configure_uniform_room_ac(raw, 6, model)
        built = build_config(configured, output_path=None)
        built["simulation"].setdefault("log", {})["verbosity"] = 0
        out = sr.run_solver(built, run_id=f"rac_criepi_smoke_{model}")
        assert out.get("status") == "ok", out