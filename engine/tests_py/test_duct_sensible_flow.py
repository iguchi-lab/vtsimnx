"""#394. With dehumidification, only sensible heat sets the fan command."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.physics.test_coil_latent_continuity import _raw_coil_case
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401


@pytest.mark.parametrize("moist", [False, True])
def test_duct_flow_per_sensible_watt(moist, tmp_path):
    raw = _raw_coil_case([.018]*12, moist=moist, duct=True)
    raw["simulation"]["ventilation_balance"] = "volume"
    raw["nodes"][0]["t"] = 31.
    raw["nodes"][1]["x"] = .014
    raw["aircon"][0]["ac_spec"]["latent_method"] = "rh95"
    out, art = run_from_raw(raw_config=raw, run_id="duct_sensible", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=False, add_surface=False,
                            add_moisture_capacity=False)
    def last(field, key):
        return float(read_series(art, out, field, key)[-1])

    flow = last("vent_flow_rate", "room->AC")
    tin, tout = (last("thermal_temperature", key) for key in ("room", "AC"))
    xin, xout = (last("humidity_x", key) for key in ("room", "AC"))
    cp = 1006 + (1846 * (xin+xout)/2 if moist else 0)
    qs = 1.2 * flow * cp * (tin-tout)
    assert xin > xout and last("aircon_latent_heat", "AC") > 0
    assert 766.4646 < qs < 7664.646
    np.testing.assert_allclose(flow/qs, .361468/7664.646, rtol=.002, atol=0)
