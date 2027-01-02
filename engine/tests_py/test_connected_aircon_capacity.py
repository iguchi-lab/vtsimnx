"""Storage and inter-room flow during simultaneous capacity searches."""
import datetime as dt
from copy import deepcopy

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from vtsimnx.models.room_ac import make_room_ac_spec


def connected_case(n, heating, seconds):
    # Stagger the scheduled outages, then restart several rooms together.
    delta = np.array([1., -2., 3., 18., 25., 2., -1., 22., 4., 1., 8., -2., 2., 15., 2., -1.])
    sign = 1 if heating else -1
    target = 21. if heating else 27.
    outdoor = target - sign * delta.clip(max=25. if heating else 15.)
    count = len(outdoor)
    raw = case("temperature_priority", count=count)
    end = dt.datetime(2000, 1, 1) + dt.timedelta(seconds=(count - 1) * seconds)
    raw["simulation"]["index"].update(end=end.isoformat(), timestep=seconds)
    raw["nodes"] = raw["nodes"][:1]
    raw["nodes"][0].update(t=outdoor.tolist(), x=[.005] * count)
    ac = raw["aircon"][0]
    raw["aircon"] = []
    raw["thermal_branches"] = []
    raw["ventilation_branches"] = []
    ua = np.array([150., 110., 130., 90.])[:n]
    scheduled = np.ones((n, count), dtype=bool)
    scheduled[:, [0, 6, 11]] = False
    for i in range(n):
        scheduled[i, 3 + i] = False
        room = f"R{i}"
        raw["nodes"].append(dict(key=room, t=target - sign, x=.005, v=40., thermal_mass=240000.,
                                 calc_t=True, calc_x=True))
        raw["thermal_branches"].append(dict(key="outside->" + room, conductance=ua[i]))
        neighbours = [("outside", .05)]
        if i:
            neighbours.append((f"R{i-1}", .03))
        for other, flow in neighbours:
            for a, b in ((other, room), (room, other)):
                raw["ventilation_branches"].append(dict(key=f"{a}->{b}", vol=flow))
        spec = make_room_ac_spec(6, "CRIEPI")
        spec["latent_method"] = "rh95"
        mode = "HEATING" if heating else "COOLING"
        unit = deepcopy(ac)
        unit.update({"key": f"AC{i}", "in": room, "out": room, "set": room, "pre_temp": target,
                     "model": "CRIEPI", "ac_spec": spec, "vol": .1,
                     "mode": [mode if active else "OFF" for active in scheduled[i]]})
        raw["aircon"].append(unit)
    return raw, scheduled, outdoor, ua, target, sign


def simulate(raw, root, name):
    out, art = run_from_raw(raw_config=raw, run_id=name, tmp_base_dir=root, add_aircon=True,
                            add_capacity=True, add_surface=False, add_moisture_capacity=False)
    keys = {unit["set"]: unit["key"] for unit in raw["aircon"]}
    rooms = sorted(keys)

    def field(label, nodes):
        return np.array([read_series(art, out, label, key) for key in nodes])

    units = [keys[r] for r in rooms]
    return np.stack([field("thermal_temperature", rooms), field("humidity_x", rooms),
                     field("thermal_temperature", units), field("humidity_x", units),
                     field("aircon_sensible_heat", units), field("aircon_latent_heat", units),
                     field("aircon_power", units), field("aircon_temperature_unmet", units)])


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("heating", [False, True])
@pytest.mark.parametrize("seconds", [60, 300, 600, 3600])
def test_connected_capacity_and_balances(tmp_path, n, heating, seconds):
    raw, scheduled, outdoor, ua, target, sign = connected_case(n, heating, seconds)
    results = simulate(raw, tmp_path, "forward")
    assert np.isfinite(results).all()
    t, x, supply, outlet_x, sensible, latent, power, unmet = results
    total = sensible + latent
    rating = 3900. if heating else 2800.
    assert np.max(total) <= rating + .001
    assert np.any((total > .99 * rating) & (np.abs(unmet) > .1))
    assert np.all(total[~scheduled] == 0.)
    # A feasible total load can still violate the discharge limit at low flow.
    active = total > 0.
    assert np.all(supply[active] <= 60.) if heating else np.all(supply[active] >= 5.)
    assert np.all(power[~scheduled] == 0.)

    # Independent backward-Euler balances, including storage and both directions of exchange.
    links = np.diff(np.eye(n), axis=0)
    exchange = .03 * links.T @ links
    dt_room = np.diff(t, axis=1, prepend=target - sign)
    dx_room = np.diff(x, axis=1, prepend=.005)
    heat = (ua[:, None] + 1.2 * 1006 * .05) * (outdoor - t) + 1.2 * 1006 * (.1 * (supply - t) - exchange @ t)
    moisture = 1.2 * (.05 * (.005 - x) + .1 * (outlet_x - x) - exchange @ x)
    coil = sign * 1.2 * .1 * ((1006 + 1846 * x) * (supply - t) + (2500800 + 1846 * supply) * (outlet_x - x))
    # f32 temperatures are amplified by up to 4000 W/K at a one-minute step.
    np.testing.assert_allclose(240000 * dt_room / seconds, heat, atol=.01, rtol=0)
    np.testing.assert_allclose(1.2 * 40 * dx_room / seconds, moisture, atol=1e-9, rtol=0)
    np.testing.assert_allclose(total, coil, atol=.001, rtol=0)

    raw["aircon"].reverse()
    np.testing.assert_allclose(simulate(raw, tmp_path, "reverse"), results, atol=1e-8, rtol=0)

    # Reversing the list alone leaves the sorted equipment keys unchanged.
    # Reverse the keys too, keeping all controls attached to their rooms.
    for i, unit in enumerate(raw["aircon"]):
        unit["key"] = f"AC{i}"
    np.testing.assert_allclose(simulate(raw, tmp_path, "rename"), results, atol=1e-8, rtol=0)
