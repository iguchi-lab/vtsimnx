"""RAC cooling power estimated with the rated COP is visible in the result (#759)."""
import numpy as np
import pytest

from app.services.simulation import _rated_cop_estimate_warning
from tests_py.physics.helpers import read_series
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_rac_enthalpy_capacity import _configure_room, _run, case

DT = 1800
# The unit of #759: its power relation turns negative at 475 W and 7.9 degC.
SPEC = {
    "Q": {"cooling": {"min": .7, "rtd": 5.6, "max": 5.94462},
          "heating": {"min": .7, "rtd": 6.6853, "max": 10.04705}},
    "P": {"cooling": {"min": .1, "rtd": 1.7266896891958559, "max": 2.},
          "heating": {"min": .1, "rtd": 1.6080869795299833, "max": 3.}},
    "latent_method": "rh95",
}


@pytest.fixture
def cool_outdoor(tmp_path, monkeypatch):
    """475 W of cooling at 27 degC with 8 and 35 degC outdoors, both for two steps."""
    outside = np.array([7.9, 7.9, 35., 35.])
    raw = case("temperature_priority", count=4, x=.004, moist=False)
    _configure_room(raw, DT, False, 27., .004, 20., .277778, 27., ["COOLING"] * 4, "rh95")
    raw["nodes"][0]["t"] = outside.tolist()
    raw["aircon"][0]["ac_spec"] = SPEC
    gain = 475. + 20. * (27. - outside)
    raw["ventilation_branches"] = []
    raw["heat_source"] = [{"key": "gain", "room": "room", "generation_rate": gain.tolist(),
                           "convection": 1., "radiation": 0.}]
    return _run(raw, None, tmp_path, monkeypatch)


def test_estimated_steps_and_energy_are_recorded(cool_outdoor):
    out, art = cool_outdoor
    power = np.asarray(read_series(art, out, "aircon_power", "AC"))
    events = out["metrics"]["rac_rated_cop_estimates"]
    assert [(e["step"], e["key"]) for e in events] == [(1, "AC"), (2, "AC")]
    np.testing.assert_allclose([e["power_w"] for e in events], power[:2], rtol=1e-6)
    np.testing.assert_allclose([e["energy_kwh"] for e in events], power[:2] * DT / 3.6e6, rtol=1e-6)


def test_warning_excludes_warmup(cool_outdoor):
    out, _ = cool_outdoor
    total = sum(e["energy_kwh"] for e in out["metrics"]["rac_rated_cop_estimates"])
    warning = _rated_cop_estimate_warning(out, 0)
    assert warning["code"] == "rac_cooling_power_rated_cop_estimate"
    assert f"AC 2時刻 {total:.3g} kWh" in warning["message"]
    assert "AC 1時刻" in _rated_cop_estimate_warning(out, 1)["message"]
    assert _rated_cop_estimate_warning(out, 2) is None
    assert _rated_cop_estimate_warning({"status": "error"}, 0) is None
