"""Independent water, latent heat and film-transfer balances for surface condensation."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.physics.test_humidity_balance import _raw_humidity_advection_case
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from vtsimnx.archenv.archenv import humidity_ratio_from_rh

DT = 3600.
M = 1.2 * 20 / 3600
G = 10 / 1006
X_IN = .012


def surface_case(surface_t=10., floating=False, reverse=False):
    raw = _raw_humidity_advection_case()
    raw["nodes"][0].update(t=25., x=X_IN)
    raw["nodes"][1].update(t=20., x=X_IN, calc_t=False)
    raw["nodes"][1].pop("thermal_mass")
    raw["nodes"].append(dict(key="surface", type="layer", t=surface_t, calc_t=floating))
    raw["ventilation_branches"] = [dict(key=a+"->"+b, source=a, target=b,
                                          type="fixed_flow", vol=20/3600)
                                   for a, b in (("outside", "room"), ("room", "outside"))]
    a, b = ("surface", "room") if reverse else ("room", "surface")
    raw["thermal_branches"] = [dict(key=a+"->"+b, source=a, target=b, type="conductance",
                                      subtype="convection", conductance=10.)]
    if floating:
        raw["nodes"].append(dict(key="cold", t=0.))
        raw["thermal_branches"].append(dict(key="surface->cold", source="surface", target="cold",
                                            type="conductance", subtype="conduction", conductance=10.))
    if not floating:
        # The builder disables thermal solving if every node is prescribed.
        # Keep an independent thermal unknown so this is a coupled t/x test.
        raw["nodes"].append(dict(key="dummy", t=25., calc_t=True))
        raw["thermal_branches"].append(dict(key="outside->dummy", type="conductance",
                                            source="outside", target="dummy", conductance=1.))
    raw.pop("humidity_source")
    return raw


def solve(raw, tmp_path, *, add_capacity=False):
    out, art = run_from_raw(raw_config=raw, run_id="surface", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=add_capacity, add_moisture_capacity=False)
    def read(name, key):
        return np.asarray(read_series(art, out, name, key))

    return out["metrics"], read


def event_rates(events, n, field):
    rates = np.zeros(n)
    for e in events:
        rates[e["step"] - 1] += e[field]
    return rates


@pytest.mark.parametrize("enabled,surface_t,reverse", [
    (False, 10., False), (True, 20., False), (True, 10., False),
    (True, 10., True), (True, -2., False),
])
def test_fixed_surface(enabled, surface_t, reverse, monkeypatch, tmp_path):
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", str(int(enabled)))
    metrics, read = solve(surface_case(surface_t, reverse=reverse), tmp_path)
    x = read("humidity_x", "room")
    if not enabled:
        assert "surface_condensation" not in metrics
        np.testing.assert_allclose(x, X_IN)
        return
    events = metrics["surface_condensation"]
    if surface_t >= 20 or surface_t <= 0:
        assert not events
        np.testing.assert_allclose(x, X_IN)
        assert len(metrics["surface_frost_unmodeled"]) == (len(x) if surface_t <= 0 else 0)
        return
    assert len(events) == len(x)
    assert all(e["room"] == "room" and e["surface"] == "surface" for e in events)
    assert not metrics["room_condensation"]
    assert not metrics["surface_frost_unmodeled"]
    rate = event_rates(events, len(x), "kg_s")
    xs = humidity_ratio_from_rh(surface_t, 100.)
    # Closed-form backward-Euler solution, not a solver-to-solver comparison.
    expected = []
    prev = X_IN
    for _ in x:
        prev = (36 / DT * prev + M * X_IN + G * xs) / (36 / DT + M + G)
        expected.append(prev)
    np.testing.assert_allclose(x, expected, atol=2e-8, rtol=0)
    np.testing.assert_allclose(rate, G * (x-xs), atol=1e-10, rtol=0)
    np.testing.assert_allclose(36 * np.diff(x, prepend=X_IN) / DT, M*(X_IN-x)-rate, atol=1e-10)
    np.testing.assert_allclose(event_rates(events, len(x), "latent_W"), rate*(2500800-2366.8*surface_t))


def test_floating_surface(monkeypatch, tmp_path):
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    metrics, read = solve(surface_case(floating=True), tmp_path)
    t, x = read("thermal_temperature_layer", "surface"), read("humidity_x", "room")
    events = metrics["surface_condensation"]
    rate, heat = (event_rates(events, len(x), k) for k in ("kg_s", "latent_W"))
    assert len(events) == len(x)
    assert np.all(t > 10.)
    assert not metrics["room_condensation"]
    np.testing.assert_allclose(36*np.diff(x, prepend=X_IN)/DT, M*(X_IN-x)-rate, atol=1e-10)
    np.testing.assert_allclose(rate, G*np.maximum(0, x-humidity_ratio_from_rh(t, 100.)), atol=1e-10)
    np.testing.assert_allclose(heat, rate*(2500800-2366.8*t), atol=1e-5)
    # Equal 10 W/K convection and conduction; latent heat is deposited at the surface.
    np.testing.assert_allclose(10*(20-t)+heat, 10*t, atol=1e-4)


@pytest.mark.parametrize("standard", [False, True])
@pytest.mark.parametrize("moist,with_capacity", [(False, False), (True, True), (True, False)],
                         ids=["sensible", "enthalpy", "vapour_only"])
def test_two_surfaces_and_bulk_air(moist, with_capacity, standard, monkeypatch, tmp_path):
    if standard:
        monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    else:
        monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    raw = surface_case(5.)
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    capacity = 100000. if with_capacity else 1e9
    raw["nodes"][1].update(t=10., calc_t=True, thermal_mass=capacity)
    raw["nodes"].append(dict(key="surface2", type="layer", t=7., calc_t=False))
    raw["thermal_branches"].append(dict(key="surface2->room", type="conductance",
                                        source="surface2", target="room", subtype="convection", conductance=10.))
    metrics, read = solve(raw, tmp_path, add_capacity=with_capacity)
    t, x = read("thermal_temperature", "room"), read("humidity_x", "room")
    surface = metrics["surface_condensation"]
    bulk = metrics["room_condensation"]
    assert {e["surface"] for e in surface} == {"surface", "surface2"}
    assert bulk
    # Fixed surfaces absorb their own latent heat. Only bulk condensation
    # warms the air directly. Retain the original steady sensible fixture.
    bulk_heat = event_rates(bulk, len(x), "latent_W")
    np.testing.assert_allclose(bulk_heat, event_rates(bulk, len(x), "kg_s") *
                               (2500800 - 2366.8*t), atol=1e-5)
    residual = M*1006*(25.-t) + 10*(5.-t) + 10*(7.-t)
    if moist:
        if with_capacity:
            residual -= capacity*np.diff(t, prepend=10.)/DT
        vapour = x*(2500800 + 1846*t)
        residual += M*(X_IN*(2500800 + 1846*25) - vapour)
        residual -= 36*np.diff(vapour, prepend=X_IN*(2500800 + 1846*10))/DT
        residual -= 4212.8*t*event_rates(bulk, len(x), "kg_s")
        for key, temp in (("surface", 5.), ("surface2", 7.)):
            events = [e for e in surface if e["surface"] == key]
            residual -= event_rates(events, len(x), "latent_W")
            residual -= 4212.8*temp*event_rates(events, len(x), "kg_s")
    else:
        residual += bulk_heat
    np.testing.assert_allclose(residual, 0., atol=.001)
    total = event_rates(surface+bulk, len(x), "kg_s")
    np.testing.assert_allclose(36*np.diff(x, prepend=X_IN)/DT, M*(X_IN-x)-total, atol=1e-10)
    for key, temp in (("surface", 5.), ("surface2", 7.)):
        rate = event_rates([e for e in surface if e["surface"] == key], len(x), "kg_s")
        np.testing.assert_allclose(rate, G*np.maximum(0, x-humidity_ratio_from_rh(temp, 100.)), atol=1e-10)
    assert np.all(x <= humidity_ratio_from_rh(t, 100.))
    for e in bulk:
        assert x[e["step"]-1] == pytest.approx(humidity_ratio_from_rh(t[e["step"]-1], 100.), abs=2e-8)


@pytest.mark.parametrize("explicit_transfer", [False, True])
def test_no_automatic_drain_for_disabled_or_explicit_transfer(monkeypatch, tmp_path, explicit_transfer):
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    raw = surface_case()
    if explicit_transfer:
        raw["nodes"][2].update(x=.007, calc_x=False)
        raw["thermal_branches"].append(dict(key="surface->room", source="surface", target="room",
                                            type="conductance", conductance=0., moisture_conductance=G))
    else:
        raw["thermal_branches"][0]["enable"] = False
    metrics, _ = solve(raw, tmp_path)
    assert metrics["surface_condensation"] == []


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("reverse", [False, True])
def test_intermittent_surface_drain(dt, reverse, monkeypatch, tmp_path):
    """Cooling and reheating a surface must start and stop liquid removal."""
    monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    wall = np.array([20., 10., 7., 20., 20., 9.])
    raw = surface_case(wall.tolist(), reverse=reverse)
    end = datetime(2000, 1, 1) + timedelta(seconds=dt*(len(wall)-1))
    raw["simulation"]["index"].update(timestep=dt, end=end.isoformat())
    metrics, read = solve(raw, tmp_path)
    x = read("humidity_x", "room")
    events = metrics["surface_condensation"]
    assert not metrics["room_condensation"] and not metrics["surface_frost_unmodeled"]
    assert [e["step"] for e in events] == [2, 3, 6]
    # First solve the room with no condensation. Add the film term only
    # if the free humidity exceeds saturation at this step's surface.
    xs = humidity_ratio_from_rh(wall, 100.)
    prev = X_IN
    expected = []
    for limit in xs:
        rhs = 36./dt*prev + M*X_IN
        diag = 36./dt + M
        free = rhs/diag
        prev = (rhs + G*limit)/(diag + G) if free > limit else free
        expected.append(prev)
    rate = event_rates(events, len(x), "kg_s")
    heat = event_rates(events, len(x), "latent_W")
    expected_rate = G*np.maximum(np.array(expected)-xs, 0.)
    np.testing.assert_allclose(x, expected, atol=2e-8, rtol=0)
    np.testing.assert_allclose(rate, expected_rate, atol=1e-10, rtol=0)
    np.testing.assert_allclose(heat, rate*(2500800.-2366.8*wall), atol=1e-5, rtol=0)
    # Integrate independently to catch a leaked drain on dry steps.
    np.testing.assert_allclose(36.*(x[-1]-X_IN),
                               dt*np.sum(M*(X_IN-x)-rate), atol=1e-7, rtol=0)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
def test_two_warm_wet_surfaces(dt, tmp_path):
    """Latent warming can reverse the film residual on successive passes."""
    raw = surface_case(floating=True)
    raw["simulation"]["index"].update(
        timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    raw["nodes"][0].update(t=34., x=.026)
    raw["nodes"][1].update(t=34., x=.026, v=50.)
    raw["nodes"][3]["t"] = 5.
    raw["thermal_branches"][1]["conductance"] = 5.
    raw["nodes"].append(dict(key="second", type="layer", t=20., calc_t=True))
    raw["thermal_branches"].extend([
        dict(key="room->second", source="room", target="second", type="conductance",
             subtype="convection", conductance=20.),
        dict(key="second->cold", source="second", target="cold", type="conductance",
             subtype="conduction", conductance=10.),
    ])
    metrics, read = solve(raw, tmp_path)
    x = read("humidity_x", "room")
    events = metrics["surface_condensation"]
    assert len(events) == 2*len(x) and not metrics["room_condensation"]
    rate = event_rates(events, len(x), "kg_s")
    np.testing.assert_allclose(60*np.diff(x, prepend=.026)/dt, M*(.026-x)-rate, atol=3e-9)
    for key, ua in (("surface", 10.), ("second", 20.)):
        t = read("thermal_temperature_layer", key)
        r = event_rates([e for e in events if e["surface"] == key], len(x), "kg_s")
        assert np.all(r > 0.)
        np.testing.assert_allclose(r, ua/1006*(x-humidity_ratio_from_rh(t, 100)), atol=1e-10)
        np.testing.assert_allclose(ua*(34-t) + .5*ua*(5-t) + r*(2500800-2366.8*t),
                                   0., atol=1e-4)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("explicit", [False, True])
def test_moist_air_and_surface_drain_energy(dt, explicit, monkeypatch, tmp_path):
    if explicit:
        monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    else:
        monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    raw = surface_case(5.)
    raw["simulation"]["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = True
    raw["nodes"][1].update(t=10., calc_t=True, thermal_mass=1e7)
    out, art = run_from_raw(raw_config=raw, run_id="moist_drain", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    t = np.asarray(read_series(art, out, "thermal_temperature", "room"), dtype=float)
    x = np.asarray(read_series(art, out, "humidity_x", "room"), dtype=float)
    bulk, surface = (out["metrics"][k] for k in ("room_condensation", "surface_condensation"))
    assert bulk and surface
    b, s = (event_rates(events, len(t), "kg_s") for events in (bulk, surface))
    np.testing.assert_allclose(36*np.diff(x, prepend=X_IN)/dt, M*(X_IN-x)-s-b, atol=1e-9)
    h = 1006*t + x*(2500800 + 1846*t)
    storage = (1e7-36*1006)*np.diff(t, prepend=10.)/dt + 36*np.diff(
        h, prepend=10060 + X_IN*(2500800 + 18460))/dt
    q = M*(1006*25 + X_IN*(2500800 + 1846*25) - h) + 10*(5.-t)
    # Room + surface: heat exported at fixed surface and liquid drains at both sites.
    loss = event_rates(surface, len(t), "latent_W") + 4212.8*(s*5. + b*t)
    np.testing.assert_allclose(storage, q-loss, atol=1e7*1e-6/dt+.003, rtol=0)

@pytest.mark.parametrize("moist", [False, True])
def test_constant_humidity_without_dry_storage(moist, tmp_path):
    """Changing T at constant x exercises the cached RHS with fresh T_n."""
    raw = _raw_humidity_advection_case()
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    raw["nodes"][0].update(t=[25., 30., 20., 28., 19., 23.])
    raw["ventilation_branches"] = []
    raw.pop("humidity_source")
    raw["thermal_branches"][0]["conductance"] = 10.
    _, read = solve(raw, tmp_path)
    t = read("thermal_temperature", "room")
    x = read("humidity_x", "room")
    np.testing.assert_allclose(x, .006)
    storage = 36*.006*1846*np.diff(t, prepend=20.)/DT if moist else 0.
    np.testing.assert_allclose(10*(np.array(raw["nodes"][0]["t"])-t), storage,
                               atol=3e-5, rtol=0)


@pytest.mark.parametrize("surface_ua,twin,moist", [
    (100., False, False), (120., False, False), (120., True, False), (120., True, True),
])
def test_slow_bulk_and_film_convergence(tmp_path, surface_ua, twin, moist):
    """At 120 W/K the undamped two-film correction exhausted all 64 iterations."""
    raw = surface_case(10., floating=True)
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    raw["nodes"][0].update(t=32., x=.024)
    raw["nodes"][1].update(t=25., x=.020, calc_t=True, thermal_mass=1e6)
    raw["nodes"][3]["t"] = 24.
    raw["thermal_branches"][0]["conductance"] = surface_ua
    surfaces = {"surface": surface_ua, "wall": 10.}
    if twin:
        # Two symmetric roof faces share air and a third wet film (#758).
        raw["simulation"]["index"].update(end="2000-01-01T00:00:00", length=1)
        raw["nodes"].append(dict(key="north", type="layer", t=10., calc_t=True))
        raw["thermal_branches"].extend([
            dict(key="room->north", source="room", target="north", type="conductance",
                 subtype="convection", conductance=surface_ua),
            dict(key="north->cold", source="north", target="cold", type="conductance",
                 subtype="conduction", conductance=10.),
        ])
        surfaces["north"] = surface_ua
    raw["nodes"].append(dict(key="wall", type="layer", t=24.95, calc_t=False))
    raw["thermal_branches"].append(dict(key="room->wall", source="room", target="wall",
                                        type="conductance", subtype="convection", conductance=10.))
    metrics, read = solve(raw, tmp_path, add_capacity=True)
    t = read("thermal_temperature", "room")
    x = read("humidity_x", "room")
    films = metrics["surface_condensation"]
    bulk = metrics["room_condensation"]
    assert bulk and {e["surface"] for e in films} == set(surfaces)
    if twin:
        # With the neighbouring temperatures frozen both modes took 14 corrections.
        assert metrics["room_condensation_corrections"] <= 8
        rates = {e["surface"]: e["kg_s"] for e in films}
        np.testing.assert_allclose(rates["surface"], rates["north"], rtol=0, atol=1e-12)
    assert np.all(x <= humidity_ratio_from_rh(t, 100))
    drain = event_rates(bulk + films, len(x), "kg_s")
    np.testing.assert_allclose(36 * np.diff(x, prepend=.020) / DT,
                               M * (.024 - x) - drain, atol=3e-9)
    room = M*1006*(32.-t) - 1e6*np.diff(t, prepend=25.)/DT + event_rates(bulk, len(x), "latent_W")
    if moist:
        vapour = x*(2500800. + 1846.*t)
        room += M*(.024*(2500800. + 1846.*32.) - vapour)
        room -= 36.*np.diff(vapour, prepend=.020*(2500800. + 1846.*25.))/DT
        room -= event_rates(bulk, len(x), "kg_s")*(2500800. + 1846.*t)
    for key, ua in surfaces.items():
        rate = event_rates([e for e in films if e["surface"] == key], len(x), "kg_s")
        ts = read("thermal_temperature_layer", key)
        room += ua*(ts-t)
        if moist:
            room -= rate*(2500800. + 1846.*ts)
        predicted = ua / 1006 * np.maximum(0., x - humidity_ratio_from_rh(ts, 100))
        np.testing.assert_allclose(rate, predicted, atol=3e-10)
        if twin and key != "wall":
            residual = ua*(t-ts) + 10.*(24.-ts) + rate*(2500800.-2366.8*ts)
            np.testing.assert_allclose(residual, 0., atol=3e-4)
    np.testing.assert_allclose(room, 0., atol=.001)


@pytest.mark.parametrize("dt", [60, 3600])
def test_two_fixed_films_wet_dry_rewet(dt, tmp_path):
    """The accelerated multi-film correction retains the exact water balance."""
    first = np.array([5., 5., 20., 20., 7., 7.])
    second = np.array([8., 8., 20., 20., 9., 9.])
    raw = surface_case(first.tolist())
    raw["simulation"]["index"].update(
        timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    raw["nodes"].append(dict(key="second", type="layer", t=second.tolist(), calc_t=False))
    raw["thermal_branches"].append(dict(key="room->second", source="room", target="second",
                                        type="conductance", subtype="convection", conductance=20.))
    metrics, read = solve(raw, tmp_path)
    x = read("humidity_x", "room")
    events = metrics["surface_condensation"]
    assert not metrics["room_condensation"] and not metrics["surface_frost_unmodeled"]
    s1, s2 = (humidity_ratio_from_rh(t, 100.) for t in (first, second))
    g1, g2 = G, 2*G
    expected = []
    prev = X_IN
    # Independent monotone scalar balance; bisection handles any wet set.
    for a, b in zip(s1, s2):
        lo, hi = 0., X_IN
        for _ in range(60):
            mid = (lo+hi)/2
            residual = 36/dt*(mid-prev) - M*(X_IN-mid) + g1*max(0., mid-a) + g2*max(0., mid-b)
            if residual > 0.:
                hi = mid
            else:
                lo = mid
        prev = (lo+hi)/2
        expected.append(prev)
    np.testing.assert_allclose(x, expected, atol=2e-8, rtol=0)
    total = np.zeros(len(x))
    for key, g, temp, sat in (("surface", g1, first, s1), ("second", g2, second, s2)):
        film = [e for e in events if e["surface"] == key]
        rate = event_rates(film, len(x), "kg_s")
        np.testing.assert_allclose(rate, g*np.maximum(np.asarray(expected)-sat, 0.),
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(event_rates(film, len(x), "latent_W"),
                                   rate*(2500800.-2366.8*temp), atol=1e-5, rtol=0)
        assert np.all(rate[2:4] == 0.)
        total += rate
    # Check the independent (unrounded) solution against the actual drain
    # events, then account for only the float32 output quantization in storage.
    expected = np.asarray(expected)
    np.testing.assert_allclose(36*np.diff(expected, prepend=X_IN)/dt,
                               M*(X_IN-expected)-total, atol=1e-10, rtol=0)
    half_ulp = np.abs(np.spacing(x.astype(np.float32))).astype(float)/2
    bound = 1e-10 + 36/dt*(half_ulp + np.r_[0., half_ulp[:-1]]) + M*half_ulp
    residual = 36*np.diff(x, prepend=X_IN)/dt - M*(X_IN-x) + total
    assert np.all(np.abs(residual) <= bound)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_floating_films_share_air(reverse, tmp_path):
    """Different heat paths share one water balance, in either edge direction."""
    raw = surface_case(floating=True, reverse=reverse)
    raw["nodes"].append(dict(key="other", type="layer", t=8., calc_t=True))
    raw["thermal_branches"].extend([
        dict(key="other->room", source="other", target="room", type="conductance",
             subtype="convection", conductance=8.),
        dict(key="cold->other", source="cold", target="other", type="conductance",
             subtype="conduction", conductance=12.),
    ])
    metrics, read = solve(raw, tmp_path)
    # The first coupled update includes both surfaces' temperature response.
    x = read("humidity_x", "room")
    assert metrics["room_condensation_corrections"] <= 5 * len(x)
    total = np.zeros(len(x))
    for key, ua in (("surface", 10.), ("other", 8.)):
        t = read("thermal_temperature_layer", key)
        events = [e for e in metrics["surface_condensation"] if e["surface"] == key]
        rate = event_rates(events, len(x), "kg_s")
        assert np.all(rate > 0.)
        total += rate
        expected = ua / 1006 * np.maximum(0., x - humidity_ratio_from_rh(t, 100.))
        np.testing.assert_allclose(rate, expected, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(20*t - ua*20, rate*(2500800.-2366.8*t), atol=1e-4)
    np.testing.assert_allclose(36*np.diff(x, prepend=X_IN)/DT, M*(X_IN-x)-total, atol=1e-10)


@pytest.mark.parametrize("moist", [False, True])
def test_bulk_to_film_transition_in_light_room(moist, tmp_path):
    """Two wet surfaces remain after the room leaves saturation."""
    raw = surface_case(floating=True)
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    raw["simulation"]["index"].update(end="2000-01-01T02:00:00", length=3)
    raw["nodes"][0].update(t=34., x=.026)
    raw["nodes"][1].update(t=21., x=.026, calc_t=True, thermal_mass=84000.)
    raw["nodes"][3]["t"] = 13.
    for edge in raw["ventilation_branches"]:
        edge["vol"] = .019
    raw["thermal_branches"][0]["conductance"] = 4.
    raw["thermal_branches"][1]["conductance"] = 37.
    raw["nodes"].append(dict(key="other", type="layer", t=8., calc_t=True))
    raw["thermal_branches"].extend([
        dict(key="other->room", source="other", target="room", type="conductance",
             subtype="convection", conductance=8.),
        dict(key="cold->other", source="cold", target="other", type="conductance",
             subtype="conduction", conductance=12.),
    ])
    metrics, read = solve(raw, tmp_path, add_capacity=True)
    t, x = read("thermal_temperature", "room"), read("humidity_x", "room")
    bulk = metrics["room_condensation"]
    assert [e["step"] for e in bulk] == [1]
    assert np.all(x <= humidity_ratio_from_rh(t, 100.))
    drain = event_rates(bulk, len(x), "kg_s")
    for key, ua, wall in [("surface", 4., 37.), ("other", 8., 12.)]:
        ts = read("thermal_temperature_layer", key)
        events = [e for e in metrics["surface_condensation"] if e["surface"] == key]
        rate = event_rates(events, len(x), "kg_s")
        assert np.all(rate > 0.)
        np.testing.assert_allclose(ua*(ts-t) + wall*(ts-13.), rate*(2500800.-2366.8*ts), atol=1e-4)
        drain += rate
    np.testing.assert_allclose(36*np.diff(x, prepend=.026)/DT, 1.2*.019*(.026-x)-drain, atol=1e-10)
