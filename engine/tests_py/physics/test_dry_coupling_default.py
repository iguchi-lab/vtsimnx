"""Stages 1 and 2 of #320: a numerical method change, with independent balances."""
from copy import deepcopy
from datetime import datetime, timedelta

import pytest

from .conftest import requires_solver
from .helpers import read_series, read_solver_log, run_from_raw
from .test_multiroom_vent import _raw_two_room_opening_case

pytestmark = [pytest.mark.physics, requires_solver]


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_dry_default_newton_vs_sequential(solver_workdir, monkeypatch, dt, balance):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=False)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("enthalpy", [False, True], ids=["sensible", "enthalpy"])
def test_humidity_solver_selection(solver_workdir, monkeypatch, dt, balance, enthalpy):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=enthalpy)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("moist_trial", ["newton_moist", "newton_moist_repeat", "newton_moist_auto"])
def test_moist_newton_vs_sequential(solver_workdir, monkeypatch, dt, balance, moist_trial):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True, moist_trial=moist_trial)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("dry_storage", [True, False])
@pytest.mark.parametrize("source", ["vapor_injection", "room_evaporation"])
def test_moist_newton_sources(solver_workdir, monkeypatch, dt, dry_storage, source):
    _check_non_hvac(solver_workdir, monkeypatch, dt, "mass", humidity=True, enthalpy=True,
                    moist_trial="newton_moist_repeat", dry_storage=dry_storage, source=source)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("initial", [.002, .008])
def test_moist_newton_buffer(solver_workdir, monkeypatch, dt, balance, initial):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True,
                    moist_trial="newton_moist_repeat", buffer_initial=initial)


def _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity, enthalpy=False,
                    moist_trial=None, dry_storage=True, source=None, buffer_initial=None):
    raw = _raw_two_room_opening_case()
    raw["simulation"]["index"].update(
        timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5 * dt)).isoformat())
    raw["simulation"]["ventilation_balance"] = balance
    raw["nodes"][0]["p"] = [20., 20., -20., -20., 20., 20.]
    raw["nodes"][1]["t"] = [5.] * 6
    edges = ("out_h->room_a", "room_a->room_b", "room_b->out_l")

    generation = [0., 1e-5, 2e-5, 0., 1e-5, 0.] if source else [0.] * 6
    if source:
        raw["ventilation_branches"][0].update(humidity_generation=generation, humidity_source_type=source)
    if not dry_storage:
        for node in raw["nodes"][2:]:
            node.pop("thermal_mass", None)

    if humidity:
        raw["simulation"]["calc_flag"]["x"] = True
        raw["simulation"]["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": enthalpy}
        for node, x in zip(raw["nodes"], (.006, .003, .004, .005)):
            node["x"] = x
            node["calc_x"] = node["key"].startswith("room_")

    buffer_capacity = 18.
    if buffer_initial is not None:
        raw["nodes"][2].update(moisture_capacity=buffer_capacity, moisture_capacity_unit="kg/(kg/kg)")

    def solve(mode):
        monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
        if mode is None or mode == "newton_moist_auto":
            monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
            if mode == "newton_moist_auto":
                monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", mode)
        else:
            monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        if buffer_initial is None:
            out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"non_hvac_{humidity}_{mode}",
                                    tmp_base_dir=solver_workdir, add_surface=False,
                                    add_capacity=dry_storage, add_moisture_capacity=False)
        else:
            from app.builder import build_config
            import app.solver_runner as sr

            cfg = build_config(deepcopy(raw), output_path=None, add_aircon=False, add_surface=False,
                               add_capacity=True, add_moisture_capacity=True)
            material, = [n for n in cfg["nodes"] if n.get("subtype") == "moisture"]
            material["x"] = buffer_initial
            cfg["simulation"].setdefault("log", {})["verbosity"] = 1
            out = sr.run_solver(cfg, run_id=f"moist_buffer_{mode}", write_manifest=False)
            assert out.get("status") == "ok", out.get("error")
            art = sr.resolve_artifact_path(out["artifact_dir"])

        def series(name, key):
            return read_series(art, out, name, key)
        temps = [series("thermal_temperature", room) for room in ("room_a", "room_b")]
        flow = [series("vent_flow_rate", edge) for edge in edges]
        pressure = [series("vent_pressure", room) for room in ("room_a", "room_b")]
        mass = ([series("vent_mass_flow_rate", edge) for edge in edges] if balance == "mass"
                else [[1.2 * q for q in branch] for branch in flow])
        x = [series("humidity_x", room) for room in ("room_a", "room_b")] if humidity else []
        if buffer_initial is not None:
            x.append(series("humidity_x", material["key"]))
        return temps, flow, pressure, mass, x, read_solver_log(art, out)

    ref = solve("0")
    # Exercise the existing Newton path that continues into the moisture solve.
    mode = "newton_hvac" if humidity else None
    new = solve(moist_trial)
    assert "[beta-coupling]" not in ref[-1]
    if moist_trial:
        expected_mode = "newton_moist_repeat" if moist_trial == "newton_moist_auto" else moist_trial
        trials = [line for line in new[-1].splitlines() if f"[beta-coupling] {expected_mode} " in line]
        if moist_trial == "newton_moist":
            assert len(trials) == 6, trials
        else:
            assert len(trials) > 6, trials
        assert all(("direct=1" in line) == ("accepted=1" in line) for line in trials)
        assert any("accepted=1" in line for line in trials), trials
    elif enthalpy:
        # The experimental Newton trial is never automatically selected.
        assert "[beta-coupling]" not in new[-1]
    else:
        assert new[-1].count(f"[beta-coupling] {mode or 'newton_direct'} accepted=1") == 6, new[-1]
    for derived, atol in ((0, 5e-5), (1, 2e-6), (2, 2e-4), (3, 2e-6), (4, 2e-8)):
        for candidate, reference in zip(new[derived], ref[derived]):
            assert candidate == pytest.approx(reference, rel=0, abs=atol)
    ta, tb = new[0]
    m1, m2, m3 = new[3]
    # Independent backward-Euler balance using total thermal_mass, signed
    # mass flow and upstream temperature, not the solver's heat-rate output.
    prev_a, prev_b = 25., 15.
    if humidity:
        xa, xb = new[4][:2]
        previous_material = buffer_initial
        prev_xa, prev_xb = .004, .005
        assert len(xa) == len(xb) == 6
    for k in range(6):
        assert (m2[k] > 0) == (k not in (2, 3))
        assert abs(m1[k] - m2[k]) < 2e-6
        assert abs(m2[k] - m3[k]) < 2e-6
        qa = 1006. * (max(m1[k], 0.) * (10. - ta[k]) +
                     max(-m2[k], 0.) * (tb[k] - ta[k])) + 10. * (tb[k] - ta[k])
        qb = 1006. * (max(m2[k], 0.) * (ta[k] - tb[k]) +
                     max(-m3[k], 0.) * (5. - tb[k])) + 10. * (ta[k] - tb[k])
        if enthalpy:
            # Add upstream vapour advection and subtract vapour storage.
            def vapour(t, x):
                return (2500800. + 1846.*t)*x

            va, vb = vapour(ta[k], xa[k]), vapour(tb[k], xb[k])
            qa += max(m1[k], 0.)*(vapour(10., .006)-va) + max(-m2[k], 0.)*(vb-va)
            qb += max(m2[k], 0.)*(va-vb) + max(-m3[k], 0.)*(vapour(5., .003)-vb)
            qa -= 60.*(va-vapour(prev_a, prev_xa))/dt
            qb -= 60.*(vb-vapour(prev_b, prev_xb))/dt
        # Float32 T differencing at 60 s can amplify serialization errors.
        if source == "vapor_injection":
            qa += generation[k] * (2500800. + 1846.*ta[k])
        capacity = 1e6 if dry_storage else 0.
        assert abs(capacity * (ta[k] - prev_a) / dt - qa) < 0.1
        assert abs(capacity * (tb[k] - prev_b) / dt - qb) < 0.1
        prev_a, prev_b = ta[k], tb[k]
        if humidity:
            # 50 m³ per room, reference dry air density 1.2 kg/m³.
            wa = max(m1[k], 0.) * (.006 - xa[k]) + max(-m2[k], 0.) * (xb[k] - xa[k])
            wb = max(m2[k], 0.) * (xa[k] - xb[k]) + max(-m3[k], 0.) * (.003 - xb[k])
            if buffer_initial is not None:
                # The builder uses G = C/dt. Check both sides of the exchange
                # independently, including the material history after reversal.
                current = new[4][2][k]
                exchange = buffer_capacity * (xa[k] - current) / dt
                if k == 0:
                    assert (exchange > 0.) == (buffer_initial < .004)
                assert abs(buffer_capacity * (current - previous_material) / dt - exchange) < 2e-8
                wa -= exchange
                previous_material = current
            assert abs(60. * (xa[k] - prev_xa) / dt - wa - generation[k]) < 2e-8
            assert abs(60. * (xb[k] - prev_xb) / dt - wb) < 2e-8
            prev_xa, prev_xb = xa[k], xb[k]


@pytest.mark.parametrize("excluded", ["uncoupled", "relaxation", "source", "condensation", "enthalpy", "humidity_relaxation"])
def test_dry_default_only_applies_to_supported_inputs(solver_workdir, monkeypatch, excluded):
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    raw = _raw_two_room_opening_case()
    if excluded != "relaxation":
        coupling = {"moisture_enabled": excluded != "uncoupled"}
        raw["simulation"]["coupling"] = coupling
        if excluded == "source":
            raw["ventilation_branches"][0]["humidity_generation"] = [1e-6] * 6
        elif excluded == "condensation":
            monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
        elif excluded == "enthalpy":
            coupling["moist_enthalpy_enabled"] = True
        elif excluded == "humidity_relaxation":
            coupling["humidity_relaxation"] = 0.5
        raw["simulation"]["calc_flag"]["x"] = True
        for node in raw["nodes"]:
            node["x"] = .005
        for node in raw["nodes"][2:]:
            node["calc_x"] = True
    else:
        raw["simulation"]["coupling"] = {"temperature_relaxation": 0.5}
    out, art = run_from_raw(raw_config=raw, run_id=f"dry_excluded_{excluded}",
                            tmp_base_dir=solver_workdir, add_surface=False,
                            add_capacity=True, add_moisture_capacity=False)
    assert "[beta-coupling]" not in read_solver_log(art, out)


@pytest.mark.parametrize("unsupported", ["moist_density", "relaxed", "disabled"])
def test_moist_newton_fallback_is_sequential(solver_workdir, monkeypatch, unsupported):
    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": unsupported != "disabled"}
    if unsupported == "moist_density":
        sim["ventilation_density"] = "moist"
        sim["ventilation_balance"] = "mass"
    elif unsupported == "relaxed":
        sim["coupling"]["temperature_relaxation"] = 0.5
    for node, x in zip(raw["nodes"], (.006, .003, .004, .005)):
        node.update(x=x, calc_x=node["key"].startswith("room_"))

    def run(mode):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"fallback_{mode}",
                                 tmp_base_dir=solver_workdir, add_surface=False,
                                 add_moisture_capacity=False)
        data = {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}
        assert data
        return data, read_solver_log(path, out)

    ref, _ = run("0")
    trial, log = run("newton_moist_repeat")
    assert "[beta-coupling] newton_moist_repeat accepted=0" in log
    assert "[beta-coupling] newton_moist_repeat accepted=1" not in log
    assert trial == ref


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("operation", ["HEATING", "COOLING"])
def test_moist_newton_direct_return_fallback(solver_workdir, monkeypatch, dt, operation):
    """A passive trial must never bypass the RAC control and latent update."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import read_series_matrix, assert_artifact_no_nan_inf

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    cooling = operation == "COOLING"
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(calc_x=room, x=.013 if cooling else .004,
                    t=(30. if cooling else 16.) if room else (34. if cooling else 5.))
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a", outside="out_h", pre_temp=26. if cooling else 22.,
                            mode=["OFF"]*3 + [operation]*3)

    def run(mode):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"rac_{mode}",
                                 tmp_base_dir=solver_workdir, add_aircon=True,
                                 add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        _, rows = read_series_matrix(path, out, "aircon_sensible_heat")
        assert len(rows) == 6
        assert all(abs(row[0]) < 1e-3 for row in rows[:3])
        assert any(abs(row[0]) > 1. for row in rows[3:])
        data = {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}
        assert "humidity.x.f32.bin" in data and "thermal.temperature.f32.bin" in data
        return data, read_solver_log(path, out)

    ref, _ = run("0")
    trial, log = run("newton_moist_repeat")
    assert "[beta-coupling] newton_moist_repeat accepted=0" in log
    assert "[beta-coupling] newton_moist_repeat accepted=1" not in log
    assert trial == ref

    if cooling:
        # The first HVAC extension must leave cooling/latent control untouched.
        trial, log = run("newton_moist_rac")
        assert "newton_moist_rac accepted=0" in log
        assert "newton_moist_rac accepted=1" not in log
        assert trial == ref


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_moist_newton_fixed_return_heating(solver_workdir, monkeypatch, dt, balance):
    _check_moist_fixed_return(solver_workdir, monkeypatch, dt, balance, "HEATING", .004)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("x", [.006, .018], ids=["dry", "humid"])
def test_moist_newton_fixed_return_cooling(solver_workdir, monkeypatch, dt, balance, x):
    _check_moist_fixed_return(solver_workdir, monkeypatch, dt, balance, "COOLING", x)


def _check_moist_fixed_return(solver_workdir, monkeypatch, dt, balance, operation, x):
    """One running CRIEPI, no change to the outer controller."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = balance
    cooling = operation == "COOLING"
    target = 26. if cooling else 22.
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        temperature = (target + (.01 if cooling else -.01) if node["key"] == "room_a"
                       else (28. if cooling else 20.)) if room else (34. if cooling else 10.)
        node.update(calc_x=room, x=x, t=temperature)
    if cooling:
        raw["thermal_branches"].append({"key": "void->room_a", "heat_generation": 1300.})
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a", outside="out_h", pre_temp=target, mode=[operation]*6)

    def run(mode):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"fixed_return_{mode}",
                                 tmp_base_dir=solver_workdir, add_aircon=True,
                                 add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        series = {
            (name, key): read_series(path, out, name, key)
            for name, keys in (
                ("thermal_temperature", ("room_a", "room_b", "AC1")),
                ("humidity_x", ("room_a", "room_b", "AC1")),
                ("vent_pressure", ("room_a", "room_b")),
                ("vent_flow_rate", ("out_h->room_a", "room_a->room_b", "room_b->out_l",
                                    "room_a->AC1", "AC1->room_a")),
                ("aircon_sensible_heat", ("AC1",)),
                ("aircon_latent_heat", ("AC1",)),
                ("aircon_power", ("AC1",)),
            ) for key in keys
        }
        return series, read_solver_log(path, out)

    reference, _ = run("0")
    mode = "newton_moist_rac_cool" if cooling else "newton_moist_rac"
    trial, log = run(mode)
    assert f"{mode} accepted=1" in log
    tolerances = {"thermal_temperature": 5e-5, "humidity_x": 2e-8,
                  "vent_pressure": 2e-4, "vent_flow_rate": 2e-6,
                  "aircon_sensible_heat": .05, "aircon_latent_heat": .05,
                  "aircon_power": .05}
    for (name, key), expected in reference.items():
        assert trial[name, key] == pytest.approx(expected, rel=0, abs=tolerances[name]), (name, key)
    sensible = trial["aircon_sensible_heat", "AC1"]
    latent = trial["aircon_latent_heat", "AC1"]
    assert any(q > 1. for q in sensible)
    maximum = 3300.01 if cooling else 5400.01
    assert all(q + l <= maximum for q, l in zip(sensible, latent))
    if cooling and x > .01:
        assert any(l > 1. for l in latent), "humid cooling case must exercise dehumidification"
    else:
        assert all(abs(l) <= .05 for l in latent)

    # Independently reconstruct processed heat from serialized states.
    tr, ts = (trial["thermal_temperature", k] for k in ("room_a", "AC1"))
    xr, xs = (trial["humidity_x", k] for k in ("room_a", "AC1"))
    flow = trial["vent_flow_rate", "room_a->AC1"]
    def h(t, humidity):
        return 1006.*t + (2500800.+1846.*t)*humidity
    for k, q in enumerate(sensible):
        if q <= 1.:
            continue
        mass = 1.2 * flow[k]  # fixed-volume equipment branches use reference density
        expected = mass * abs(h(tr[k],xr[k])-h(ts[k],xs[k]))
        assert q + latent[k] == pytest.approx(expected, abs=.02, rel=0)


def test_moist_newton_fixed_return_cooling_limit_fallback(solver_workdir, monkeypatch):
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    dt = 300
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(calc_x=room, x=.006, t=26. if room else 34.)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["thermal_branches"].append({"key": "void->room_a", "heat_generation": 3800.})
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a", outside="out_h", pre_temp=26., mode=["COOLING"]*6)

    def run(mode):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"fixed_return_limit_{mode}",
                                 tmp_base_dir=solver_workdir, add_aircon=True,
                                 add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        return {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}, read_solver_log(path, out)

    reference, _ = run("0")
    trial, log = run("newton_moist_rac_cool")
    assert "newton_moist_rac_cool accepted=0" in log
    assert "newton_moist_rac_cool accepted=1" not in log
    assert trial == reference


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("layers", [2, 40])
@pytest.mark.parametrize("operation", ["PASSIVE", "HEATING", "COOLING"])
def test_moist_newton_dry_wall_schur(solver_workdir, monkeypatch, dt, layers, operation):
    """Dry solid layers are eliminated; fixed-X moist air retains its storage."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf, read_series_matrix

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = "mass"
    cooling = operation == "COOLING"
    hvac = operation != "PASSIVE"
    target = 26. if cooling else 22.
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(calc_x=room, x=.006 if cooling else .004,
                    t=(target + (.01 if cooling else -.01) if node["key"] == "room_a"
                       else (28. if cooling else 20.)) if room else (34. if cooling else 10.))
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    # Same resistance and thermal mass for both discretizations.
    raw["surfaces"] = [{"key": "room_a->out_h", "part": "wall", "area": 10.,
                        "layers": [{"lambda": 1.4, "t": .1/layers, "v_capa": 2e6}]*layers
                                  + [{"lambda": .04, "t": .05, "v_capa": 3e4}]}]
    if hvac:
        raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
        raw["aircon"][0].update(set="room_a", outside="out_h", pre_temp=target, mode=[operation]*6)
    if cooling:
        raw["thermal_branches"].append({"key": "void->room_a", "heat_generation": 1300.})

    def run(mode, cached=False):
        if cached:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE", "1")
        else:
            monkeypatch.delenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE", raising=False)
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"wall_{mode}_{cached}",
                                 tmp_base_dir=solver_workdir, add_aircon=hvac,
                                 add_surface=True, add_surface_radiation=False,
                                 add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        series = {}
        names = ["thermal_temperature", "thermal_temperature_layer", "humidity_x",
                 "vent_pressure", "vent_flow_rate", "vent_mass_flow_rate"]
        if hvac:
            names.extend(["aircon_sensible_heat", "aircon_latent_heat", "aircon_power"])
        for name in names:
            keys, values = read_series_matrix(path,out,name)
            assert keys and values, name
            series[name] = [v for row in values for v in row]
            if name == "thermal_temperature_layer":
                assert len(keys) >= layers
        return series, read_solver_log(path,out)

    ref, _ = run("0")
    mode = ("newton_moist_rac_cool" if cooling else "newton_moist_rac") if hvac else "newton_moist_repeat"
    new, log = run(mode)
    cached, cached_log = run(mode, True)
    assert cached == new
    assert any(f"{mode} accepted=1" in line and " assembly=1 " in line
               for line in cached_log.splitlines()), cached_log
    accepted = [line for line in log.splitlines() if f"{mode} accepted=1" in line]
    assert accepted and any(" walls=0 " not in line for line in accepted), log
    limits = {"thermal_temperature": 5e-5, "thermal_temperature_layer": 5e-5,
              "humidity_x": 2e-8, "vent_pressure": 2e-4,
              "vent_flow_rate": 2e-6, "vent_mass_flow_rate": 2e-6,
              "aircon_sensible_heat": .05, "aircon_latent_heat": .05, "aircon_power": .05}
    for name, expected in ref.items():
        assert new[name] == pytest.approx(expected, rel=0, abs=limits[name]), name


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("operations", [("HEATING", "HEATING"), ("COOLING", "COOLING"),
                                        ("HEATING", "COOLING"), ("HEATING", "OFF")])
@pytest.mark.parametrize("models", [("CRIEPI", "CRIEPI"), ("RAC", "CRIEPI")])
@pytest.mark.parametrize("recovery", [False, True])
def test_moist_newton_multi_direct_return(solver_workdir, monkeypatch, dt, balance, operations, models, recovery):
    """Independent physical setpoint rows and atomic acceptance of all coils."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf, read_series_matrix

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = balance
    outdoor = 34. if all(op == "COOLING" for op in operations) else 10.
    for node in raw["nodes"][:2]:
        node.update(calc_x=False, x=.006, t=outdoor)
    raw["aircon"] = []
    for i, (node, op) in enumerate(zip(raw["nodes"][2:], operations)):
        room = node["key"]
        cool = op == "COOLING"
        target = 26. if cool else 22.
        node.update(calc_x=True, x=.006, t=target + (.01 if cool else -.01))
        raw["thermal_branches"].append({"key": f"out_h->{room}", "conductance": 30.})
        if cool:
            raw["thermal_branches"].append({"key": f"void->{room}", "heat_generation": 1300.})
        ac = deepcopy(_raw_hvac_onoff_case()["aircon"][0])
        ac.update(key=f"AC{i+1}", set=room, outside="out_h", pre_temp=target, mode=[op]*6,
                  model=models[i])
        if models[i] == "RAC":
            from vtsimnx.models.standard_house.systems import make_aircon_specs
            ac["ac_spec"] = make_aircon_specs()["rac"]
        raw["aircon"].append(ac)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01

    if recovery:
        raw["heat_recovery_vent"] = [{"key": "HRV", "outdoor": "out_h", "room": "room_a",
                                     "vol": .015, "recovery": "total", "eta_t": .8, "eta_x": .6}]

    def run(mode, cached=False):
        if cached:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE", "1")
        else:
            monkeypatch.delenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE", raising=False)
        if models[0] == "RAC" or recovery:
            monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
            if mode == "0":
                monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
            else:
                monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", mode)
        else:
            monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"multi_rac_{mode}_{cached}",
                                 tmp_base_dir=solver_workdir, add_aircon=True,
                                 add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        result = {}
        for name in ("thermal_temperature", "humidity_x", "vent_pressure", "vent_flow_rate",
                     "aircon_sensible_heat", "aircon_latent_heat", "aircon_power"):
            keys, values = read_series_matrix(path, out, name)
            assert keys and values, name
            result[name] = {key: [row[i] for row in values] for i, key in enumerate(keys)}
        return result, read_solver_log(path, out)

    ref, _ = run("0")
    mode = "newton_moist_rac_multi"
    opt_in = "newton_moist_auto" if recovery else mode
    new, log = run(opt_in)
    if recovery:
        cached, cached_log = run(opt_in, True)
        assert cached == new
        assert any(f"{mode} accepted=1" in line and " assembly=1 " in line
                   for line in cached_log.splitlines()), cached_log
    n = sum(op != "OFF" for op in operations)
    accepted = [line for line in log.splitlines() if f"{mode} accepted=1" in line]
    assert any(f" setpoints={n} " in line and (not recovery or " recoveryRows=2 " in line)
               for line in accepted), log
    limits = {"thermal_temperature": 5e-5, "humidity_x": 2e-8,
              "vent_pressure": 2e-4, "vent_flow_rate": 2e-6,
              "aircon_sensible_heat": .05, "aircon_latent_heat": .05, "aircon_power": .05}
    for name, outputs in ref.items():
        assert new[name].keys() == outputs.keys()
        for key, expected in outputs.items():
            assert new[name][key] == pytest.approx(expected, rel=0, abs=limits[name]), (name,key)
    for i, op in enumerate(operations):
        sensible = new["aircon_sensible_heat"][f"AC{i+1}"]
        if op == "OFF":
            assert all(abs(q) < .05 for q in sensible)
        else:
            assert any(abs(q) > 1. for q in sensible)


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("variable_x", [False, True])
@pytest.mark.parametrize("operation", ["HEATING", "COOLING"])
@pytest.mark.parametrize("recovery", [False, True])
def test_moist_newton_duct(solver_workdir, monkeypatch, dt, balance, variable_x, operation, recovery):
    """Compare with the actual default moist controller, not a legacy beta controller."""
    from tests_py.test_humidistat_fan_network import fan_case
    from .helpers import assert_artifact_no_nan_inf, read_series_matrix

    raw = fan_case(control="temperature_priority")
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=9*dt)).isoformat())
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = balance
    cooling = operation == "COOLING"
    ambient = ([33., 35., 36., 38., 39., 37., 34., 38., 35., 36.] if cooling
               else [21., 19., 18., 15., 14., 17., 20., 15., 19., 18.])
    initial_x = .018 if cooling and variable_x else (.006 if cooling else .005)
    humidity = ([initial_x+v for v in (0.,-.001,.001,0.,.002,-.001,.001,0.,-.001,0.)]
                if variable_x else [initial_x]*10)
    raw["nodes"][0].update(t=ambient, x=humidity)
    for node in raw["nodes"][1:]:
        node.update(x=initial_x)
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = .06
    raw["aircon"][0]["mode"] = [operation]*9 + ["OFF"]
    trial_mode = "newton_moist_duct_cool" if cooling else "newton_moist_duct_heat"
    if recovery:
        raw["heat_recovery_vent"] = [{"key": "HRV", "outdoor": "outside", "room": "room",
                                     "vol": .015, "recovery": "total", "eta_t": .8, "eta_x": .6}]

    def run(trial, strict=False, cached=False):
        if cached:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE", "1")
        else:
            monkeypatch.delenv("VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE", raising=False)
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
        if trial:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_auto" if recovery else trial_mode)
        else:
            monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
        config = deepcopy(raw)
        if strict:
            config["simulation"]["tolerance"].update(
                coupling_humidity=1e-10, coupling_temperature=1e-8,
                coupling_pressure=1e-8, ventilation=1e-9)
        out, path = run_from_raw(raw_config=config, run_id=f"moist_duct_{trial}_{strict}_{cached}",
                                 tmp_base_dir=solver_workdir, add_aircon=True,
                                 add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        names = ["thermal_temperature", "humidity_x", "vent_pressure", "vent_flow_rate",
                 "aircon_sensible_heat", "aircon_latent_heat", "aircon_power"]
        if balance == "mass":
            names.append("vent_mass_flow_rate")
        values = {}
        for name in names:
            keys, rows = read_series_matrix(path, out, name)
            assert keys and rows, name
            values[name] = {key: [row[i] for row in rows] for i, key in enumerate(keys)}
        return values, read_solver_log(path, out)

    ref, _ = run(False)
    new, log = run(True)
    if recovery:
        cached, cached_log = run(True, cached=True)
        assert cached == new
        assert any(f"{trial_mode} accepted=1" in line and " assembly=1 " in line
                   for line in cached_log.splitlines()), cached_log
    assert any(f"{trial_mode} accepted=1" in line and
               (not recovery or " recoveryRows=2 " in line) for line in log.splitlines()), log
    def differences(actual, expected):
        failures = []
        for name, series in expected.items():
            assert actual[name].keys() == series.keys()
            # Existing fan-search tolerance is independent of the PT solve.
            for key, values in series.items():
                atol, rtol = {
                    "thermal_temperature": (1e-4, 0.),
                    "humidity_x": (2e-8, 0.),
                    "vent_pressure": (2e-4, .004),
                    "vent_flow_rate": (2e-6, .002),
                    "vent_mass_flow_rate": (2e-6, .002),
                    "aircon_sensible_heat": (.02, 0.),
                    "aircon_latent_heat": (.02, 0.),
                    "aircon_power": (.05, .002),
                }[name]
                if actual[name][key] != pytest.approx(values, rel=rtol, abs=atol):
                    failures.append((name, key, max(abs(a-b) for a,b in zip(actual[name][key], values))))
        return failures

    ordinary_diff = differences(new, ref)
    if ordinary_diff and cooling and variable_x and dt == 3600:
        # Distinguish the ordinary sequential stopping error from a Newton
        # discrepancy. All original comparison gates remain unchanged.
        assert all(name == "humidity_x" for name, _, _ in ordinary_diff), ordinary_diff
        strict_ref, _ = run(False, strict=True)
        strict_new, strict_log = run(True, strict=True)
        assert f"{trial_mode} accepted=1" in strict_log, strict_log
        sequential_error = differences(ref, strict_ref)
        candidate_error = differences(new, strict_ref)
        strict_error = differences(strict_new, strict_ref)
        print("moist duct ordinary/reference errors:", ordinary_diff,
              sequential_error, candidate_error, strict_error)
        assert not candidate_error, candidate_error
        assert not strict_error, strict_error
        if recovery:
            # HRV + wet duct can approach the common reference from
            # opposite sides. Both ordinary solutions must independently
            # satisfy the original gates vs that reference, and the strict
            # pair must also satisfy them. Retain ordinary_diff above.
            assert not sequential_error, sequential_error
        else:
            assert {(name, key) for name, key, _ in ordinary_diff} <= {
                (name, key) for name, key, _ in sequential_error
            }, sequential_error
    else:
        assert not ordinary_diff, ordinary_diff
    x = new["humidity_x"]["return"]
    t_in = new["thermal_temperature"]["return"]
    t_out = new["thermal_temperature"]["AC"]
    mass = (new["vent_mass_flow_rate"]["return->AC"] if balance == "mass"
            else [1.2*v for v in new["vent_flow_rate"]["return->AC"]])
    heat = new["aircon_sensible_heat"]["AC"]
    latent = new["aircon_latent_heat"]["AC"]
    supply_x = new["humidity_x"]["AC"]
    for j in range(9):
        if heat[j] > 1.:
            if cooling:
                assert 0. <= supply_x[j] <= x[j]+1e-8
            else:
                assert supply_x[j] == pytest.approx(x[j], abs=1e-8)
            def enthalpy(t, xx):
                return 1006.*t + (2500800.+1846.*t)*xx
            assert heat[j]+latent[j] == pytest.approx(
                mass[j]*abs(enthalpy(t_out[j],supply_x[j])-enthalpy(t_in[j],x[j])), abs=.02)
    assert abs(heat[-1]) < .05
    if cooling and variable_x:
        assert any(v > 1. for v in latent)


@pytest.mark.parametrize("enthalpy", [False, True])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_moist_auto_opt_in_precedence(solver_workdir, monkeypatch, enthalpy, balance):
    """The numerical switch cannot enable physics or override explicit sequential."""
    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["calc_flag"]["x"] = True
    sim["ventilation_balance"] = balance
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": enthalpy}
    for node, x in zip(raw["nodes"], (.006, .003, .004, .005)):
        node.update(x=x, calc_x=node["key"].startswith("room_"))
    if enthalpy:
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "0")
    else:
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)

    def run(opt_in):
        if opt_in:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_auto")
        else:
            monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"moist_auto_precedence_{opt_in}",
                                tmp_base_dir=solver_workdir, add_surface=False,
                                add_moisture_capacity=False)
        outputs = {p.name: p.read_bytes() for p in art.glob("*.f32.bin")}
        assert outputs
        return outputs, read_solver_log(art, out)

    baseline, _ = run(False)
    switched, log = run(True)
    assert switched == baseline
    assert "[beta-coupling] newton_moist" not in log


@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_moist_auto_humidity_priority_duct_fallback(solver_workdir, monkeypatch, balance):
    """Humidity-priority/reheat control must keep its ordinary controller path."""
    from tests_py.test_humidistat_fan_network import fan_case
    from .helpers import assert_artifact_no_nan_inf

    raw = fan_case(control="humidity_priority")
    sim = raw["simulation"]
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = balance
    # A fixed warm/humid outdoor condition provides dehumidification demand
    # without imposing a change of humidity-priority control state mid-hour.
    raw["nodes"][0].update(t=30., x=.016)
    raw["aircon"][0]["mode"] = ["COOLING"]*9 + ["OFF"]

    def run(trial):
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
        if trial:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_auto")
        else:
            monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"moist_humidity_priority_{trial}",
                                tmp_base_dir=solver_workdir, add_aircon=True,
                                add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art, out)
        return {p.name: p.read_bytes() for p in art.glob("*.f32.bin")}, read_solver_log(art, out)

    baseline, _ = run(False)
    switched, log = run(True)
    assert switched == baseline
    assert "newton_moist_duct_cool accepted=1" not in log
