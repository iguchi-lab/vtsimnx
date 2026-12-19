"""Synthetic winter history with two ERVs. Not the Tokyo 300 input (#354)."""
from pathlib import Path

import numpy as np
import pytest

import vtsimnx as vt
from tools.compare_solvers import synthetic_weather, window
from .conftest import requires_solver
from .helpers import read_series, run_from_raw


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("gap_scale, steps", [(1, 408), (8, 1416)])
@pytest.mark.parametrize("enthalpy", [False, True], ids=["sensible", "enthalpy"])
def test_two_erv_winter_history(gap_scale, steps, enthalpy, monkeypatch, solver_workdir):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    import standard_house_05p as central

    weather = synthetic_weather()
    monkeypatch.setattr(vt, "read_hasp", lambda _: weather.copy())
    raw = central.build_input_data(Path("synthetic"), gap_scale=gap_scale)
    # Use the same calendar interval as warmup, but retain these outputs.
    raw = window(raw, -408, steps)
    assert raw["simulation"]["index"]["start"].startswith("2025-12-15")
    raw["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = enthalpy
    out, art = run_from_raw(raw_config=raw, run_id="erv_history", tmp_base_dir=solver_workdir,
                            add_aircon=True, log_verbosity=0)

    def series(field, key):
        values = np.asarray(read_series(art, out, field, key), dtype=float)
        assert values.shape == (steps,) and np.isfinite(values).all()
        return values

    for unit in raw["heat_recovery_vent"]:
        h, oa, ra = unit["key"], unit["oa"], unit["ra"]
        ms = series("vent_mass_flow_rate", f"{oa}->{h}")
        me = series("vent_mass_flow_rate", f"{ra}->{h}_exhaust")
        assert np.all(ms > 0.) and np.all(me > 0.)
        eff = np.minimum(ms, me)
        if enthalpy:
            # Recover the exhaust state from both streams, independently
            # of the solver's effectiveness calculation.
            def h_air(key):
                t = series("thermal_temperature", key)
                return 1006.*t + (2500800. + 1846.*t)*series("humidity_x", key)

            exhaust = h + "_exhaust"
            gain = ms*(h_air(h)-h_air(oa))
            he = h_air(ra) - gain/me
            xe = series("humidity_x", exhaust)
            te = (he - 2500800.*xe)/(1006. + 1846.*xe)
            np.testing.assert_allclose(gain, me*(h_air(ra)-h_air(exhaust)), atol=.01, rtol=0)

        for field, eta, tol in (("thermal_temperature", unit["eta_t"], .0011),
                                ("humidity_x", unit["eta_x"], 1.3e-8)):
            outdoor, inlet = series(field, oa), series(field, ra)
            transfer = eff*eta*(inlet-outdoor)
            for key, expected in ((h, outdoor + transfer/ms), (h+"_exhaust", inlet - transfer/me)):
                if enthalpy and field == "thermal_temperature" and key == exhaust:
                    expected = te
                gap = abs(series(field, key)-expected)
                assert gap.max() < tol, (key, field, gap.argmax()+1, gap.max(), gap[248])


def test_year_boundary_window():
    hours = list(range(8760))
    config = {"simulation": {"index": {"start": "2026-01-01 00:00:00"}, "warmup": 408},
              "nodes": [{"t": hours}]}
    cut = window(config, -408, 1416)
    assert cut["nodes"][0]["t"] == hours[-408:] + hours[:1008]
    assert cut["simulation"]["index"]["end"] == "2026-02-11 23:00:00"
    assert "warmup" not in cut["simulation"]
    assert window(config, -408, 408)["nodes"][0]["t"] == hours[-408:]
    assert window(config, 24, 400)["nodes"][0]["t"] == hours[24:424]
    assert len(hours) == 8760
