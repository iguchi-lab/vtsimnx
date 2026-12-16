"""One-room active heating constraint against an independent backward Euler solution."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from vtsimnx.models.room_ac import make_room_ac_spec


@pytest.mark.parametrize("size, flow, rating", [(6, 0.1, 3900.), (14, 0.2, 7300.)])
@pytest.mark.parametrize("solver", ["sequential_hvac", "auto_hvac"])
def test_heating_constraint(size, flow, rating, solver, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    raw = case("temperature_priority", count=10)
    raw["simulation"]["index"].update(length=600, timestep=60, end="2000-01-01T09:59:00")
    raw["simulation"]["calc_flag"]["p"] = True
    outside = np.repeat([5, 0, -2, 2, 8, 11, 5, 0, -3, 2], 60)
    raw["nodes"][0].update(t=outside.tolist(), x=[0.003] * 600)
    raw["nodes"][1].update(calc_p=True, p=0., t=18., x=0.005, thermal_mass=240000.)
    raw["ventilation_branches"].append({"key": "room->outside || gap", "a": 1., "n": 1.5})
    raw["thermal_branches"][0]["conductance"] = 150.
    modes = ["HEATING"] * 240 + ["OFF"] * 120 + ["HEATING"] * 180 + ["OFF"] * 60
    spec = make_room_ac_spec(size, "CRIEPI")
    spec["latent_method"] = "rh95"
    raw["aircon"][0].update(model="CRIEPI", ac_spec=spec, vol=flow, pre_temp=21., mode=modes)
    out, art = run_from_raw(raw_config=raw, run_id=solver, tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)
    # Balance with fixed outdoor ventilation, including the two off periods.
    storage = 240000. / 60
    loss = 150. + 1.2 * 0.05 * 1006.
    room = 18.
    expected = []
    for ambient, mode in zip(outside, modes):
        demand = storage * (21. - room) + loss * (21. - ambient)
        q = min(rating, max(0., demand)) if mode == "HEATING" else 0.
        room = (storage * room + loss * ambient + q) / (storage + loss)
        expected.append((room, q))
    temperature, heat = np.array(expected).T
    np.testing.assert_allclose(read_series(art, out, "thermal_temperature", "room"),
                               temperature, rtol=0, atol=1e-4)
    np.testing.assert_allclose(read_series(art, out, "aircon_sensible_heat", "AC"),
                               heat, rtol=0, atol=0.01)
    assert out["metrics"]["aircon_recalc_total"] == 0
