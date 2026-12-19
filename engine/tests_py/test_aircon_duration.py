"""Minimum off time starts at the accepted schedule stop (#417)."""
import numpy as np
import pytest

from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_duct_operating_point import circuit, solve


@pytest.mark.parametrize("mode,outside", [("HEATING", 15.), ("COOLING", 39.)])
@pytest.mark.parametrize("scope", ["unit", "global", "override", "default"])
def test_schedule_stop_counts_toward_lockout(mode, outside, scope, tmp_path, monkeypatch):
    raw = circuit(monkeypatch, False)
    raw["simulation"]["index"].update(timestep=3600, end="2000-01-01T09:00:00")
    raw["nodes"][0].update(t=[outside] * 10, x=[.005] * 10)
    ac = raw["aircon"][0]
    ac["mode"] = [mode] * 3 + ["OFF"] + [mode] * 6
    if scope in ("global", "override"):
        raw["simulation"]["control"] = {"min_off_timesteps": 3}
    if scope == "unit":
        ac["min_off_seconds"] = 3 * 3600
    if scope == "override":
        ac["min_off_timesteps"] = 0
    s, _ = solve(raw, tmp_path)
    # Schedule forces the first hour off, even though the load persists.
    count = 3 if scope in ("global", "unit") else 1
    expected = [True] * 3 + [False] * count + [True] * (7 - count)
    np.testing.assert_array_equal(s("aircon_sensible_heat") > 0., expected)
    assert not s("aircon_power")[3:3+count].any()
