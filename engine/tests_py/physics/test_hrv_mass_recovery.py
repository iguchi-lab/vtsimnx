"""Independent four-port mass, water and thermal balance for HRV (#331)."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import read_series, read_solver_log, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]
CP, LV, CPV = 1006., 2500800., 1846.


def fan(q):
    return {"p_max": 100., "p1": 50., "q1": .9*q, "q_max": q}


def case(qex, *, heat=True, moisture=True, coupled=True, moist=False, summer=False, fixed=False):
    t, x, gain = (32., .014, -300.) if summer else (0., .002, 300.)
    return {
        "simulation": {
            "index": {"start": "2026-01-01 00:00:00", "end": "2026-01-02 23:00:00",
                      "timestep": 3600, "length": 48},
            "tolerance": {"ventilation": 1e-9, "thermal": 1e-7, "convergence": 1e-7,
                          "coupling_humidity": 1e-10},
            "calc_flag": {"p": not fixed, "t": heat, "x": moisture, "c": False},
            "coupling": {"moisture_enabled": coupled, "moist_enthalpy_enabled": moist},
        },
        "nodes": [{"key": "OA", "t": t, "x": x, "p": 0.},
                  {"key": "R", "t": 20., "x": .008, "p": 0., "v": 30.,
                   "calc_t": heat, "calc_x": moisture, "calc_p": not fixed}],
        "ventilation_branches": (
            [] if fixed else [{"key": "R->OA", "type": "gap", "a": .01, "n": 1.5}]
        ) + [{"key": "void->R", "vol": 0., "humidity_generation": .1/3600}],
        "thermal_branches": [{"key": "OA->R", "conductance": 20.},
                             {"key": "void->R", "heat_generation": gain}],
        "heat_recovery_vent": [{"key": "H", "outdoor": "OA", "room": "R",
                               "recovery": "total", "eta_t": .8, "eta_x": .6,
                               **({"vol": .02} if fixed else
                                  {"supply": fan(.02), "exhaust": fan(qex)})}],
    }


def solve(raw, workdir):
    o, a = run_from_raw(raw_config=raw, run_id="hrv_balance", tmp_base_dir=workdir,
                        add_surface=False, add_capacity=False, add_moisture_capacity=False)
    def series(name, key):
        return np.array(read_series(a, o, name, key), dtype=float)[1:]
    return o, a, series


@pytest.mark.parametrize("qex", [.002, .01, .02, .04])
@pytest.mark.parametrize("newton", [False, True])
def test_hrv_pq_imbalance(qex, newton, solver_workdir, monkeypatch):
    if newton:
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "newton_hvac")
    else:
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    o, a, s = solve(case(qex), solver_workdir)
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    room = s("thermal_temperature", "R")
    supply = s("thermal_temperature", "H")
    exhaust = s("thermal_temperature", "H_exhaust")
    xr = s("humidity_x", "R")
    xs = s("humidity_x", "H")
    xe = s("humidity_x", "H_exhaust")
    eff = np.minimum(ms, me)
    assert np.max(abs(ms*CP*supply - .8*eff*CP*room)) < .001
    assert np.max(abs(me*CP*(room-exhaust) - ms*CP*supply)) < .001
    assert np.max(abs(ms*(xs-.002) - .6*eff*(xr-.002))) < 1e-9
    assert np.max(abs(me*(xr-xe) - ms*(xs-.002))) < 1e-9
    assert s("hrv_sensible_heat", "H") == pytest.approx(ms*CP*supply, abs=.001)
    assert s("hrv_latent_heat", "H") == pytest.approx(ms*LV*(xs-.002), abs=.003)
    assert room == pytest.approx(300./(20. + CP*(np.maximum(ms,me)-.8*eff)), abs=.0001)
    if newton:
        assert "[beta-coupling] newton_hvac accepted=1" in read_solver_log(a,o)


@pytest.mark.parametrize("coupled", [True, False])
@pytest.mark.parametrize("heat", [True, False])
@pytest.mark.parametrize("fixed", [True, False])
def test_hrv_moisture_feedback(coupled, heat, fixed, solver_workdir):
    _, _, s = solve(case(.02, heat=heat, coupled=coupled, fixed=fixed), solver_workdir)
    xr = s("humidity_x", "R")
    xs = s("humidity_x", "H")
    xe = s("humidity_x", "H_exhaust")
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    eff = np.minimum(ms, me)
    assert xs == pytest.approx(.002+.6*eff/ms*(xr-.002), abs=2e-9)
    assert xe == pytest.approx(xr-.6*eff/me*(xr-.002), abs=2e-9)
    assert xr[-1] == pytest.approx(.002+(.1/3600)/(max(ms[-1],me[-1])-.6*eff[-1]), abs=2e-8)
    if heat:
        assert s("thermal_temperature", "R") == pytest.approx(300./(20.+CP*(np.maximum(ms,me)-.8*eff)), abs=.0001)

@pytest.mark.parametrize("fixed", [True, False])
def test_hrv_temperature_only(fixed, solver_workdir):
    _, _, s = solve(case(.01, moisture=False, fixed=fixed), solver_workdir)
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    eff = np.minimum(ms,me)
    assert s("thermal_temperature", "R") == pytest.approx(300./(20.+CP*(np.maximum(ms,me)-.8*eff)), abs=.0001)


@pytest.mark.parametrize("summer", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_hrv_moist_enthalpy_four_port_balance(summer, fixed, solver_workdir):
    _, _, s = solve(case(.01, moist=True, summer=summer, fixed=fixed), solver_workdir)
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    def enthalpy(key):
        t = s("thermal_temperature", key)
        x = s("humidity_x", key)
        return CP*t+x*(LV+CPV*t)
    hs = ms*(enthalpy("H")-enthalpy("OA"))
    he = me*(enthalpy("R")-enthalpy("H_exhaust"))
    assert hs == pytest.approx(he, abs=.003)


def test_hrv_water_only_one_pass(solver_workdir, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "0")
    raw = case(.02, heat=False, coupled=True, fixed=True)
    raw["simulation"]["iteration"] = {"max_coupling": 1}
    _, _, s = solve(raw, solver_workdir)
    room = s("humidity_x", "R")
    assert s("humidity_x", "H") == pytest.approx(.002 + .6*(room-.002), abs=2e-9)
    assert s("humidity_x", "H_exhaust") == pytest.approx(room - .6*(room-.002), abs=2e-9)


@pytest.mark.parametrize("coupled, heat", [(True, True), (True, False), (False, False)])
def test_hrv_iteration_limit_diagnostics(coupled, heat, solver_workdir, monkeypatch):
    """Force a one-pass feedback failure, not the Tokyo house input."""
    from app.builder import build_config
    from app import solver_runner

    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "0")
    raw = case(.02, heat=heat, coupled=coupled, fixed=True)
    raw["simulation"]["iteration"] = {"max_coupling": 1}
    if coupled and not heat:
        # Full-step water now closes both HRV rows in one solve. Exercise
        # the iterative fallback separately with a damped humidity update.
        raw["simulation"]["coupling"]["humidity_relaxation"] = 0.5
    cfg = build_config(raw, output_path=None, add_surface=False,
                       add_capacity=False, add_moisture_capacity=False)
    result = solver_runner.run_solver(cfg, run_id="hrv-limit")
    assert result["status"] == "error", result
    message = str(result["error"])
    label = "recovery" if coupled else "humidity"
    assert f"HRV {label} boundaries did not converge" in message, message
    for field in ("tol_x_kg_kg=", "node=H ", "node=H_exhaust ", "dx_kg_kg=",
                  "dT_K=", "supply_kg_s=", "exhaust_kg_s="):
        assert field in message, message
    assert ("tol_T_K=" in message) == heat


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("coupled", [True, False])
@pytest.mark.parametrize("fixed, qex", [(True, .02), (False, .01), (False, .04)])
def test_recovery_transient_ledger(dt, coupled, fixed, qex, solver_workdir, monkeypatch):
    """Supply-limited, exhaust-limited and balanced HRV with changing boundaries."""
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "0")
    raw = case(qex, fixed=fixed, coupled=coupled)
    to = np.array([5., 5., 18., 28., 28., 10., 2., 12.])
    xo = np.array([.003, .003, .008, .012, .012, .006, .002, .006])
    end = datetime(2026, 1, 1) + timedelta(seconds=(len(to)-1)*dt)
    raw["simulation"]["index"].update(length=len(to), timestep=dt, end=end.isoformat())
    raw["nodes"][0].update(t=to.tolist(), x=xo.tolist())
    raw["nodes"][1]["thermal_mass"] = 240000.
    out, art = run_from_raw(raw_config=raw, run_id="hrv_transient", tmp_base_dir=solver_workdir,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)

    def series(name, key):
        a = np.array(read_series(art, out, name, key))
        assert a.shape == to.shape and np.isfinite(a).all()
        return a

    ms = series("vent_mass_flow_rate", "OA->H")
    me = series("vent_mass_flow_rate", "R->H_exhaust")
    assert np.all(np.minimum(ms, me) > 0.)
    if fixed:
        np.testing.assert_allclose(ms, me, atol=1e-8, rtol=0)
    else:
        assert np.all((ms-me)*(.02-qex) > 0.)
        gap = series("vent_mass_flow_rate", "R->OA")
        np.testing.assert_allclose(ms-me, gap, atol=2e-8, rtol=0)

    # Eliminate the two recovery outlets. Makeup air and excess exhaust
    # are represented by max(ms, me); only the smaller stream participates.
    small, large = np.minimum(ms, me), np.maximum(ms, me)
    for field, start, capacity, source, boundary, eff, unit, loss, tol in (
            ("thermal_temperature", 20., 240000., 300., to, .8, CP, 20., 1e-4),
            ("humidity_x", .008, 36., .1/3600., xo, .6, 1., 0., 2e-8)):
        room, supply, exhaust = [series(field, key) for key in ("R", "H", "H_exhaust")]
        previous = start
        expected = []
        for outside, conductance in zip(boundary, loss+unit*(large-eff*small)):
            previous = (capacity/dt*previous+source+conductance*outside)/(capacity/dt+conductance)
            expected.append(previous)
        np.testing.assert_allclose(room, expected, atol=tol, rtol=0)
        transfer = eff*small*(room-boundary)
        np.testing.assert_allclose(ms*(supply-boundary), transfer, atol=tol*.05, rtol=0)
        np.testing.assert_allclose(me*(room-exhaust), transfer, atol=tol*.05, rtol=0)


@pytest.mark.parametrize("recovery", ["total", "sensible"])
@pytest.mark.parametrize("balance", ["mass", "volume", "moist_mass"])
@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("summer", [False, True])
@pytest.mark.parametrize("qex", [.01, .04])
def test_reduced_ptx_hrv_transient(qex, summer, dt, balance, recovery, solver_workdir, monkeypatch):
    """Pressure, enthalpy, water and both recovery outlets in one trial."""
    from copy import deepcopy

    raw = case(qex, moist=True, summer=summer)
    n = 8
    end = datetime(2026, 1, 1) + timedelta(seconds=(n-1)*dt)
    raw["simulation"]["index"].update(length=n, timestep=dt, end=end.isoformat())
    if balance == "moist_mass":
        balance = "mass"
        raw["simulation"].update(ventilation_density="moist", ventilation_opening_density="upwind")
    raw["simulation"]["ventilation_balance"] = balance
    to = np.array([30., 30., 32., 33., 31., 29., 31., 30.] if summer else
                  [5., 5., 7., 6., 4., 5., 5., 6.])
    xo = np.array([.012, .012, .013, .014, .013, .012, .013, .012] if summer else
                  [.003, .003, .0038, .0035, .003, .003, .0032, .0035])
    raw["nodes"][0].update(t=to.tolist(), x=xo.tolist())
    # Keep this case in the non-condensing heat-exchanger domain. A
    # separate regression below covers the previously observed wet outlet.
    xi = .008 if summer else .004
    raw["nodes"][1].update(thermal_mass=240000., x=xi)
    raw["heat_recovery_vent"][0]["recovery"] = recovery
    raw["ventilation_branches"][-1]["humidity_source_type"] = "vapor_injection"
    eta_x = .6 if recovery == "total" else 0.
    gen = .1/3600.
    gain = -300. if summer else 300.

    def run(label):
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=label, tmp_base_dir=solver_workdir,
                                add_surface=False, add_capacity=True, add_moisture_capacity=False)
        def series(field, key):
            a = np.array(read_series(art,out,field,key), dtype=float)
            assert a.shape == to.shape and np.isfinite(a).all()
            return a
        return out, series, read_solver_log(art,out)

    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "moist_sequential")
    _, ref, _ = run("hrv_reference")
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    out, s, log = run("hrv_reduced_ptx")
    accepted = [line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert len(accepted) >= n, log[-12000:]
    assert all("xEliminated=3 " in line and "recoveryRows=2 " in line for line in accepted), accepted
    assert not out["metrics"].get("room_condensation")
    assert "Supersaturation:" not in log

    mass_field = "vent_mass_flow_rate" if balance == "mass" else "vent_flow_rate"
    density = 1. if balance == "mass" else 1.2
    ms, me, ss, ee, gap = [density*s(mass_field, k) for k in
                          ("OA->H", "R->H_exhaust", "H->R", "H_exhaust->OA", "R->OA")]
    tr, ts, te = [s("thermal_temperature", k) for k in ("R", "H", "H_exhaust")]
    xr, xs, xe = [s("humidity_x", k) for k in ("R", "H", "H_exhaust")]
    assert np.all(np.minimum(ms, me) > 0.)
    np.testing.assert_allclose(ss, ms, atol=2e-8, rtol=0)
    np.testing.assert_allclose(ee, me, atol=2e-8, rtol=0)
    np.testing.assert_allclose(ms-me, gap, atol=2e-8, rtol=0)
    small = np.minimum(ms, me)
    np.testing.assert_allclose(ms*(ts-to), .8*small*(tr-to), atol=1e-6, rtol=0)
    np.testing.assert_allclose(ms*(xs-xo), eta_x*small*(xr-xo), atol=1e-9, rtol=0)
    np.testing.assert_allclose(me*(xr-xe), ms*(xs-xo), atol=1e-9, rtol=0)
    h=lambda t,x: CP*t+x*(LV+CPV*t)
    np.testing.assert_allclose(ms*(h(ts,xs)-h(to,xo)), me*(h(tr,xr)-h(te,xe)), atol=.003, rtol=0)
    # Use the independently reconstructed room balance and the two
    # actual outgoing mass fluxes, not a converged-solver flag.
    water = 36./dt*(xr-np.r_[xi,xr[:-1]]) + me*xr + np.maximum(gap,0)*xr - ss*xs + np.minimum(gap,0)*xo - gen
    np.testing.assert_allclose(water, 0., atol=1e-8, rtol=0)
    vap = xr*(LV+CPV*tr)
    heat = (240000./dt*(tr-np.r_[20.,tr[:-1]]) +
            36./dt*(vap-np.r_[xi*(LV+CPV*20.),vap[:-1]]) +
            20.*(tr-to) + ss*(h(tr,xr)-h(ts,xs)) +
            np.maximum(-gap,0)*(h(tr,xr)-h(to,xo)) - gain - gen*(LV+CPV*tr))
    np.testing.assert_allclose(heat, 0., atol=.03, rtol=0)
    for field, tol in (("thermal_temperature", .0005), ("humidity_x", 1e-7), ("vent_pressure", .0005)):
        for key in ("R", "H", "H_exhaust"):
            np.testing.assert_allclose(s(field,key), ref(field,key), atol=tol, rtol=0)


@pytest.mark.parametrize("recovery", ["total","sensible"])
@pytest.mark.parametrize("balance", ["mass","volume"])
@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("qex", [.01,.04])
@pytest.mark.parametrize("mode,method", [("HEATING",None),("COOLING","rh95"),("COOLING","bf"),("COOLING","coil_aoaf")])
def test_reduced_ptx_hrv_direct_hvac(qex, dt, balance, recovery, mode, method, solver_workdir, monkeypatch, wet=False):
    """One P/T/X state includes the wet/dry coil and both HRV boundaries."""
    from copy import deepcopy
    from .test_hvac_onoff import _raw_hvac_onoff_case

    raw=case(qex,moist=True)
    sim=raw["simulation"]
    n=8
    sim["index"].update(length=n,timestep=dt,end=(datetime(2026,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["ventilation_balance"]=balance
    heating=mode=="HEATING"
    sign=1. if heating else -1.
    target=22. if heating else 26.
    to=np.array([5.,5.,7.,6.,4.,5.,5.,6.] if heating else [34.,34.,35.,36.,35.,34.,34.,35.])
    xo=np.array([.003,.003,.0038,.0035,.003,.003,.0032,.0035] if heating else [.018,.018,.017,.018,.018,.017,.018,.018])
    if wet and not heating:
        xo=np.full(n,.029)
    raw["nodes"][0].update(t=to.tolist(),x=xo.tolist())
    xi=(.012 if heating else .0125) if wet else (.004 if heating else .015)
    raw["nodes"][1].update(t=target,x=xi,thermal_mass=240000.)
    raw["heat_recovery_vent"][0]["recovery"]=recovery
    gen=.02/3600.
    raw["ventilation_branches"][-1].update(humidity_generation=gen,humidity_source_type="vapor_injection")
    ua=100. if heating else 150.
    raw["thermal_branches"][0]["conductance"]=ua
    eta_x=(.1 if wet else .6) if recovery=="total" else 0.
    raw["heat_recovery_vent"][0]["eta_x"]=eta_x
    raw["aircon"]=_raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="R",outside="OA",pre_temp=target,mode=[mode]*n)
    if not heating:
        raw["aircon"][0].update(vol=.16)
        raw["aircon"][0]["ac_spec"].update(latent_method=method,bf=.2,Af=.133,Ao=4.84)
        raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["max"]=5.4

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_capacity=True,add_moisture_capacity=False)
        def series(field,key):
            a=np.array(read_series(art,out,field,key),dtype=float)
            assert a.shape==to.shape and np.isfinite(a).all()
            return a
        return series,read_solver_log(art,out)

    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "moist_sequential")
    ref,_=run("hrv_hvac_reference")
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    s,log=run("hrv_hvac_ptx")
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert any("xEliminated=4 " in line and "recoveryRows=2 " in line and "setpoints=1 " in line
               for line in accepted),log[-12000:]
    if wet:
        assert any("setpoints=1 " in line and ("wetRecoveryRows=1 " in line or "wetRecoveryRows=2 " in line)
                   for line in accepted), log[-12000:]
    assert "Supersaturation:" not in log
    mass_field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    density=1. if balance=="mass" else 1.2
    ms,me,ss,ee,gap,mi,ma=[density*s(mass_field,k) for k in
                          ("OA->H","R->H_exhaust","H->R","H_exhaust->OA","R->OA","R->AC1","AC1->R")]
    tr,ts,te,ta=[s("thermal_temperature",k) for k in ("R","H","H_exhaust","AC1")]
    xr,xs,xe,xa=[s("humidity_x",k) for k in ("R","H","H_exhaust","AC1")]
    lat=s("aircon_latent_heat","AC1")
    q=s("aircon_sensible_heat","AC1")+lat
    h=lambda t,x: CP*t+x*(LV+CPV*t)
    small=np.minimum(ms,me)
    np.testing.assert_allclose(ss,ms,atol=2e-8,rtol=0)
    np.testing.assert_allclose(ee,me,atol=2e-8,rtol=0)
    np.testing.assert_allclose(ms-me,gap,atol=2e-8,rtol=0)
    np.testing.assert_allclose(mi,ma,atol=2e-8,rtol=0)
    if wet:
        transfer=eta_x*small*(xr-xo)
        ds=ms*(xo-xs)+transfer
        de=me*(xr-xe)-transfer
        assert np.min(ds)>=-2e-9 and np.min(de)>=-2e-9
        assert np.max(de if heating else ds)>1e-7
        hl=lambda t:(CPV+2366.8)*t
        ledger=ms*(h(ts,xs)-h(to,xo))+me*(h(te,xe)-h(tr,xr))+ds*hl(ts)+de*hl(te)
        np.testing.assert_allclose(ledger,0.,atol=.005,rtol=0)
    else:
        np.testing.assert_allclose(ms*(ts-to),.8*small*(tr-to),atol=1e-6,rtol=0)
        np.testing.assert_allclose(ms*(xs-xo),eta_x*small*(xr-xo),atol=1e-9,rtol=0)
        np.testing.assert_allclose(me*(xr-xe),ms*(xs-xo),atol=1e-9,rtol=0)
        np.testing.assert_allclose(ms*(h(ts,xs)-h(to,xo)),me*(h(tr,xr)-h(te,xe)),atol=.003,rtol=0)
    np.testing.assert_allclose(q,sign*ma*(h(ta,xa)-h(tr,xr)),atol=.03,rtol=0)
    assert np.max(q)<=5400.03 and np.max(q)>1.
    if heating:
        assert np.max(abs(lat))<.02
    else:
        assert np.min(lat)>=-.02 and np.max(lat)>1.
        assert np.all(xa<=xr+1e-8)
    water=36./dt*(xr-np.r_[xi,xr[:-1]])+me*xr+np.maximum(gap,0)*xr-ss*xs+np.minimum(gap,0)*xo-gen-ma*(xa-xr)
    np.testing.assert_allclose(water,0.,atol=1e-8,rtol=0)
    vap=xr*(LV+CPV*tr)
    heat=(240000./dt*(tr-np.r_[target,tr[:-1]])+
          36./dt*(vap-np.r_[xi*(LV+CPV*target),vap[:-1]])+
          ua*(tr-to)+ss*(h(tr,xr)-h(ts,xs))+
          np.maximum(-gap,0)*(h(tr,xr)-h(to,xo))-300.-gen*(LV+CPV*tr)-sign*q)
    np.testing.assert_allclose(heat,0.,atol=.03,rtol=0)
    for field,tol in (("thermal_temperature",.001),("humidity_x",1e-7),("vent_pressure",.001)):
        for key in ("R","H","H_exhaust","AC1"):
            np.testing.assert_allclose(s(field,key),ref(field,key),atol=tol,rtol=0)


@pytest.mark.parametrize("balance", ["mass", "volume"])
@pytest.mark.parametrize("recovery", ["sensible", "total"])
@pytest.mark.parametrize("mode,method", [("HEATING",None),("COOLING","bf")])
def test_reduced_ptx_hrv_wet_hvac(balance, recovery, mode, method, solver_workdir, monkeypatch):
    """A condensing HRV and a directly controlled coil in the same P/T/X system."""
    test_reduced_ptx_hrv_direct_hvac(.01 if mode=="HEATING" else .04, 60, balance,
                                    recovery, mode, method, solver_workdir, monkeypatch, wet=True)


@pytest.mark.parametrize("summer", [False, True])
@pytest.mark.parametrize("recovery", ["sensible", "total"])
@pytest.mark.parametrize("balance", ["mass", "volume", "moist_mass"])
def test_reduced_ptx_hrv_wet_outlet(summer, recovery, balance, solver_workdir, monkeypatch):
    """Direct P/T/X with a liquid drain and independent room/four-port ledgers."""
    from copy import deepcopy
    qex = .04 if summer else .01
    raw = case(qex, moist=True, summer=summer)
    n, dt = 8, 60
    end = datetime(2026, 1, 1) + timedelta(seconds=(n-1)*dt)
    raw["simulation"]["index"].update(length=n, timestep=dt, end=end.isoformat())
    if balance == "moist_mass":
        balance = "mass"
        raw["simulation"].update(ventilation_density="moist", ventilation_opening_density="upwind")
    raw["simulation"]["ventilation_balance"] = balance
    to, xo, xi = (32., .025, .0075) if summer else (5., .003, .0115)
    raw["nodes"][0].update(t=to, x=xo)
    raw["nodes"][1].update(thermal_mass=240000., x=xi)
    eta_x = .1 if recovery == "total" else 0.
    raw["heat_recovery_vent"][0].update(recovery=recovery, eta_x=eta_x)
    raw["ventilation_branches"][-1]["humidity_source_type"] = "vapor_injection"

    def run(label):
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=label, tmp_base_dir=solver_workdir,
                                add_surface=False, add_capacity=True, add_moisture_capacity=False)
        def s(field, key):
            a = np.asarray(read_series(art,out,field,key), dtype=float)
            assert a.shape == (n,) and np.isfinite(a).all()
            return a
        return s, read_solver_log(art,out)

    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "moist_sequential")
    ref, ref_log = run("hrv_wet_reference")
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    s, log = run("hrv_wet_ptx")
    accepted = [line for line in log.splitlines()
                if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert accepted, log[-12000:]
    assert any("wetRecoveryRows=1 " in line or "wetRecoveryRows=2 " in line for line in accepted), accepted
    assert "Supersaturation:" not in ref_log and "Supersaturation:" not in log
    massfield = "vent_mass_flow_rate" if balance == "mass" else "vent_flow_rate"
    density = 1. if balance == "mass" else 1.2
    ms,me,ss,ee,gap = [density*s(massfield,k) for k in
                       ("OA->H","R->H_exhaust","H->R","H_exhaust->OA","R->OA")]
    tr,ts,te = [s("thermal_temperature",k) for k in ("R","H","H_exhaust")]
    xr,xs,xe = [s("humidity_x",k) for k in ("R","H","H_exhaust")]
    small = np.minimum(ms,me)
    assert np.all(small>0.)
    np.testing.assert_allclose(ms,ss,atol=2e-8,rtol=0)
    np.testing.assert_allclose(me,ee,atol=2e-8,rtol=0)
    np.testing.assert_allclose(ms-me,gap,atol=2e-8,rtol=0)
    transfer = eta_x*small*(xr-xo)
    ds = ms*(xo-xs)+transfer
    de = me*(xr-xe)-transfer
    assert np.min(ds)>=-2e-9 and np.min(de)>=-2e-9
    assert np.max(ds if summer else de)>1e-7
    h=lambda t,x: CP*t+x*(LV+CPV*t)
    hl=lambda t: (CPV+2366.8)*t
    ledger = ms*(h(ts,xs)-h(to,xo))+me*(h(te,xe)-h(tr,xr))+ds*hl(ts)+de*hl(te)
    np.testing.assert_allclose(ledger,0.,atol=.005,rtol=0)
    gen=.1/3600.
    gain=-300. if summer else 300.
    water = 36./dt*(xr-np.r_[xi,xr[:-1]]) + me*xr + np.maximum(gap,0)*xr - ss*xs + np.minimum(gap,0)*xo - gen
    np.testing.assert_allclose(water,0.,atol=1e-8,rtol=0)
    vap = xr*(LV+CPV*tr)
    heat = (240000./dt*(tr-np.r_[20.,tr[:-1]]) +
            36./dt*(vap-np.r_[xi*(LV+CPV*20.),vap[:-1]]) +
            20.*(tr-to) + ss*(h(tr,xr)-h(ts,xs)) +
            np.maximum(-gap,0)*(h(tr,xr)-h(to,xo)) - gain - gen*(LV+CPV*tr))
    np.testing.assert_allclose(heat,0.,atol=.03,rtol=0)
    for field, tol in (("thermal_temperature",.0005),("humidity_x",1e-7),("vent_pressure",.0005)):
        for key in ("R","H","H_exhaust"):
            np.testing.assert_allclose(s(field,key),ref(field,key),atol=tol,rtol=0)


@pytest.mark.parametrize("summer", [False, True])
@pytest.mark.parametrize("recovery", ["sensible", "total"])
@pytest.mark.parametrize("balance", ["mass", "volume"])
@pytest.mark.parametrize("fixed", [False, True])
def test_hrv_liquid_equilibrium_four_port_ledger(summer, recovery, balance, fixed,
                                                solver_workdir, monkeypatch):
    """Liquid drain, both recovery types, both directions of heat transfer."""
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "moist_sequential")
    qex = .04 if summer else .01
    raw = case(qex, moist=True, summer=summer, fixed=fixed)
    n, dt = 8, 60
    raw["simulation"]["index"].update(length=n, timestep=dt,
        end=(datetime(2026,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    raw["simulation"]["ventilation_balance"] = balance
    to, xo, xi = (32., .025, .0075) if summer else (5., .003, .0115)
    raw["nodes"][0].update(t=to,x=xo)
    raw["nodes"][1].update(thermal_mass=240000., x=xi)
    eta_x = .1 if recovery == "total" else 0.
    raw["heat_recovery_vent"][0].update(recovery=recovery,eta_x=eta_x)
    raw["ventilation_branches"][-1]["humidity_source_type"] = "vapor_injection"
    out, art = run_from_raw(raw_config=raw, run_id="hrv_wet_ledger", tmp_base_dir=solver_workdir,
                           add_surface=False,add_capacity=True,add_moisture_capacity=False)
    def s(field,key):
        a=np.asarray(read_series(art,out,field,key),dtype=float)
        assert a.shape==(n,) and np.isfinite(a).all()
        return a
    massfield="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    density=1. if balance=="mass" else 1.2
    ms,me,ss,ee=[density*s(massfield,k) for k in
                 ("OA->H","R->H_exhaust","H->R","H_exhaust->OA")]
    tr,ts,te=[s("thermal_temperature",k) for k in ("R","H","H_exhaust")]
    xr,xs,xe=[s("humidity_x",k) for k in ("R","H","H_exhaust")]
    small=np.minimum(ms,me)
    assert np.all(small>0.)
    np.testing.assert_allclose(ms,ss,atol=2e-8,rtol=0)
    np.testing.assert_allclose(me,ee,atol=2e-8,rtol=0)
    # Dry law defines vapour transfer before either phase split; reconstruct
    # liquid rates and enthalpy independently from the saved node states.
    transfer=eta_x*small*(xr-xo)
    ds=ms*(xo-xs)+transfer
    de=me*(xr-xe)-transfer
    assert np.min(ds)>=-2e-9 and np.min(de)>=-2e-9
    assert np.max(ds if summer else de)>1e-7
    h=lambda t,x: CP*t+x*(LV+CPV*t)
    hl=lambda t: (CPV+2366.8)*t
    ledger=ms*(h(ts,xs)-h(to,xo))+me*(h(te,xe)-h(tr,xr))+ds*hl(ts)+de*hl(te)
    np.testing.assert_allclose(ledger,0.,atol=.005,rtol=0)
    # Intermediate dry temperatures can be below the dew point. The actual
    # outlet reported by the solver must not be supersaturated.
    log=read_solver_log(art,out)
    assert "Supersaturation: H " not in log and "Supersaturation: H_exhaust" not in log


@pytest.mark.parametrize("summer", [False, True])
@pytest.mark.parametrize("verification", ("physics", "comparison"))
def test_reduced_ptx_hrv_without_pressure(verification, summer, solver_workdir, monkeypatch):
    """Fixed-flow T/X uses the same recovery rows as P/T/X."""
    from copy import deepcopy
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "moist_sequential")
    raw = case(.01, moist=True, summer=summer, fixed=True)

    def run(label):
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=label, tmp_base_dir=solver_workdir,
                                 add_surface=False, add_capacity=False, add_moisture_capacity=False)
        files = {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}
        assert files
        return files, read_solver_log(path, out)

    if verification == "physics":
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
        out, path, _ = solve(raw, solver_workdir)
        def values(field, key):
            return np.asarray(read_series(path, out, field, key), dtype=float)
        def h(key):
            t = values("thermal_temperature", key)
            return CP*t + (LV+CPV*t)*values("humidity_x", key)
        ms = values("vent_mass_flow_rate", "OA->H")
        me = values("vent_mass_flow_rate", "R->H_exhaust")
        assert ms.size and np.all(ms > 0.) and np.all(me > 0.)
        np.testing.assert_allclose(ms*(h("H")-h("OA")), me*(h("R")-h("H_exhaust")),
                                   atol=.003, rtol=0)
        np.testing.assert_allclose(ms*(values("humidity_x", "H")-values("humidity_x", "OA")),
                                   me*(values("humidity_x", "R")-values("humidity_x", "H_exhaust")),
                                   atol=1e-9, rtol=0)
        return
    base, _ = run("base_hrv_fixed")
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    head, log = run("passive_pt_hrv_fixed")
    assert "[beta-coupling] newton_moist_coupled accepted=1" in log
    # Keep the exact comparison; identify the affected physical output blocks.
    differences = {}
    for name in sorted(head.keys() | base.keys()):
        a, b = head.get(name, b""), base.get(name, b"")
        if a == b:
            continue
        if len(a) == len(b) and len(a) % 4 == 0:
            x, y = np.frombuffer(a, dtype="<f4"), np.frombuffer(b, dtype="<f4")
            differences[name] = (int(np.count_nonzero(x != y)), float(np.max(np.abs(x-y))))
        else:
            differences[name] = (len(a), len(b))
    assert head == base, f"HRV_BINARY_DIFF {differences}"
