"""#342: do not confuse hot return air with thermal non-convergence."""
import math

import pytest

from app.builder import build_config
import app.solver_runner as sr
from tests_py.physics.helpers import read_series
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("return_temp, cooling, rejected", [
    (34.9, True, False),
    (35.0, True, False),
    (35.0001, True, True),
    (35.0001, False, False),
    (40.3, True, True),
    (40.3, False, False),
])
def test_remote_return_power_domain(return_temp, cooling, rejected):
    # Fixed temperature/humidity boundary represents a hot adjacent return
    # space, not the room being controlled. The fan has a real PQ network.
    raw = fan_case("none", control="temperature_priority")
    raw["simulation"]["index"].update(length=2, end="2000-01-01T01:00:00")
    raw["nodes"][0].update(t=32.0, x=0.005)
    raw["nodes"][1].update(t=27.0, x=0.005, calc_p=False, thermal_mass=240000.)
    raw["nodes"][2].update(t=return_temp, x=0.005, calc_t=False, calc_x=False, v=0.)
    raw["nodes"][3]["x"] = 0.005
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    raw["aircon"][0]["mode"] = ["OFF", "COOLING" if cooling else "OFF"]
    raw["aircon"][0]["vol_zero"] = 0.0
    built = build_config(raw, output_path=None, add_surface=False, add_aircon=True,
                         add_capacity=True, add_moisture_capacity=False)
    out = sr.run_solver(built)
    if rejected:
        assert out["status"] == "error", out
        assert out["error_code"] == "aircon_power_failed", out
        for field in ("model=DUCT_CENTRAL", "mode=cooling", "in_node=return",
                      "outside_node=outside", "step_index=1", f"{return_temp:.6f}"):
            assert field in out["error"], out
        return

    assert out["status"] == "ok", out
    art = sr.resolve_artifact_path(out["artifact_dir"])
    inlet = read_series(art, out, "thermal_temperature", "return")
    power = read_series(art, out, "aircon_power", "AC")
    sensible = read_series(art, out, "aircon_sensible_heat", "AC")
    assert inlet == pytest.approx([return_temp] * 2, abs=1e-5)
    assert power[0] == sensible[0] == 0.0
    if cooling:
        assert math.isfinite(power[1]) and power[1] > 0.0
        assert sensible[1] > 0.0
    else:
        assert power[1] == sensible[1] == 0.0
