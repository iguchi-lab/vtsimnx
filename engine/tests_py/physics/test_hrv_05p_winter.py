"""Synthetic December history with two ERVs. Not the Tokyo 300 input (#354)."""
from pathlib import Path

import numpy as np
import pytest

import vtsimnx as vt
from tools.compare_solvers import synthetic_weather, window
from .conftest import requires_solver
from .helpers import read_series, run_from_raw


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("gap_scale", [1, 8])
def test_two_erv_winter_history(gap_scale, monkeypatch, solver_workdir):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    import standard_house_05p as central

    weather = synthetic_weather()
    monkeypatch.setattr(vt, "read_hasp", lambda _: weather.copy())
    raw = central.build_input_data(Path("synthetic"), gap_scale=gap_scale)
    # Use the same calendar interval as warmup, but retain these outputs.
    raw = window(raw, 8760 - 408, 408)
    assert raw["simulation"]["index"]["start"].startswith("2026-12-15")
    out, art = run_from_raw(raw_config=raw, run_id="erv_history", tmp_base_dir=solver_workdir,
                            add_aircon=True, log_verbosity=0)

    def series(field, key):
        values = np.asarray(read_series(art, out, field, key), dtype=float)
        assert values.shape == (408,) and np.isfinite(values).all()
        return values

    for unit in raw["heat_recovery_vent"]:
        h, oa, ra = unit["key"], unit["oa"], unit["ra"]
        ms = series("vent_mass_flow_rate", f"{oa}->{h}")
        me = series("vent_mass_flow_rate", f"{ra}->{h}_exhaust")
        assert np.all(ms > 0.) and np.all(me > 0.)
        eff = np.minimum(ms, me)
        for field, eta, tol in (("thermal_temperature", unit["eta_t"], .0011),
                                ("humidity_x", unit["eta_x"], 1.3e-8)):
            outdoor, inlet = series(field, oa), series(field, ra)
            transfer = eff*eta*(inlet-outdoor)
            for key, expected in ((h, outdoor + transfer/ms), (h+"_exhaust", inlet - transfer/me)):
                gap = abs(series(field, key)-expected)
                assert gap.max() < tol, (key, field, gap.argmax()+1, gap.max(), gap[248])
