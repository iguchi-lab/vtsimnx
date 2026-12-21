"""Independent multi-duct fixed-setting moist PTX balances (#416)."""
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import assert_artifact_no_nan_inf, read_series, read_solver_log, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]


def multi_duct_case(dt, balance, fleet, units, n=10, stop=False):
    from tests_py.test_humidistat_fan_network import fan_case

    raw = {"nodes": [], "ventilation_branches": [], "thermal_branches": [], "aircon": []}
    for i in range(units):
        mode = fleet[i % len(fleet)]
        heat = mode == "H"
        sub = fan_case("bf", control="temperature_priority")
        target, initial_x = (22., .004) if heat else (27., .014)
        hour = np.arange(n) * dt / 3600.
        offset = np.sin(2.*np.pi*hour/24.)
        to = (14. if heat else 33.) + offset
        xo = np.full(n, .003 if heat else .016)
        sub["nodes"][0].update(t=to.tolist(), x=xo.tolist())
        for node in sub["nodes"][1:]:
            node.update(t=target,x=initial_x)
        sub["nodes"][1].update(calc_p=False, thermal_mass=240000.)
        sub["nodes"][2]["v"] = 0.
        for branch in sub["ventilation_branches"][-2:]:
            branch["area"] = .09
        modes = ["HEATING" if heat else "COOLING"]*n
        if stop and i == 1:
            modes[n//2] = "OFF"
        sub["aircon"][0].update(pre_temp=target, mode=modes)
        names = {key:f"{key}{i}" for key in ("outside","room","return","supply","AC")}
        for node in sub["nodes"]:
            node["key"] = names[node["key"]]
        for k in ("ventilation_branches","thermal_branches"):
            for edge in sub[k]:
                a,b = edge["key"].split("->")
                edge["key"] = names[a]+"->"+names[b]
        for k in ("key","in","out","set","outside"):
            sub["aircon"][0][k] = names[sub["aircon"][0][k]]
        for k in raw:
            raw[k].extend(sub[k])
        if i == 0:
            sim = deepcopy(sub["simulation"])
    # Couple zones via a real thermal edge, without inventing a shared
    # circulation or pressure reference. Each fan's network is distinct.
    raw["thermal_branches"].extend(dict(key=f"room{i}->room{i+1}",conductance=15.)
                                    for i in range(units-1))
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["ventilation_balance"] = balance
    sim["coupling"] = {"moisture_enabled":True,"moist_enthalpy_enabled":True}
    raw["simulation"] = sim
    return raw


def audit(raw, s, *, compare=None):
    dt = raw["simulation"]["index"]["timestep"]
    balance = raw["simulation"]["ventilation_balance"]
    field, rho = ("vent_mass_flow_rate",1.) if balance == "mass" else ("vent_flow_rate",1.2)
    h = lambda a,b: 1006.*a+(2500800.+1846.*a)*b
    units = len(raw["aircon"])
    for i, ac in enumerate(raw["aircon"]):
        k=lambda name: f"{name}{i}"
        node = next(n for n in raw["nodes"] if n["key"]==k("room"))
        outdoor = next(n for n in raw["nodes"] if n["key"]==k("outside"))
        initial_t, initial_x = node["t"],node["x"]
        to,xo = np.asarray(outdoor["t"]),np.asarray(outdoor["x"])
        mi,ma,ms,mr,mo,me = [rho*s(field,k(a)+"->"+k(b)) for a,b in
            (("return","AC"),("AC","supply"),("supply","room"),("room","return"),
             ("outside","room"),("room","outside"))]
        t,ti,ta,ts = [s("thermal_temperature",k(name)) for name in ("room","return","AC","supply")]
        x,xi,xa,xs = [s("humidity_x",k(name)) for name in ("room","return","AC","supply")]
        qs,ql = s("aircon_sensible_heat",k("AC")),s("aircon_latent_heat",k("AC"))
        for a,b in ((mi,ma),(ma,ms),(mr,mi),(mo,me)):
            np.testing.assert_allclose(a,b,atol=2e-7,rtol=0)
        on = np.array(ac["mode"])!="OFF"
        heat = np.array(ac["mode"])=="HEATING"
        cool = np.array(ac["mode"])=="COOLING"
        assert np.max(mi)>1e-5
        np.testing.assert_allclose(mi[~on],0.,atol=2e-7,rtol=0)
        np.testing.assert_allclose(qs[~on]+ql[~on],0.,atol=.02,rtol=0)
        np.testing.assert_allclose(xa[heat],xi[heat],atol=2e-8,rtol=0)
        assert np.all(xa[cool]<=xi[cool]+2e-8)
        np.testing.assert_allclose(xa[on],xs[on],atol=2e-8,rtol=0)
        if heat.any():
            np.testing.assert_allclose(qs[heat],(mi*(h(ta,xa)-h(ti,xi)))[heat],atol=.06,rtol=0)
            assert np.max(qs[heat])<=7733.992+.02 and np.max(qs[heat])>1. and np.max(abs(ql[heat]))<.02
        if cool.any():
            np.testing.assert_allclose((qs+ql)[cool],(mi*(h(ti,xi)-h(ta,xa)))[cool],atol=.08,rtol=0)
            assert np.max((qs+ql)[cool])<=7664.646+.03 and np.max(ql[cool])>1.
        # Independent water and enthalpy ledgers, for all hours including OFF.
        np.testing.assert_allclose(48./dt*(x-np.r_[initial_x,x[:-1]])+mr*x+me*x-ms*xs-mo*xo,
                                   0.,atol=5e-8,rtol=0)
        vap=x*(2500800.+1846.*t)
        cross=sum(15.*(t-s("thermal_temperature",f"room{j}"))
                  for j in (i-1,i+1) if 0<=j<units)
        energy=(240000./dt*(t-np.r_[initial_t,t[:-1]])+
                48./dt*(vap-np.r_[initial_x*(2500800.+1846.*initial_t),vap[:-1]])+
                500.*(t-to)+cross+ms*(h(t,x)-h(ts,xs))+mo*(h(t,x)-h(to,xo)))
        np.testing.assert_allclose(energy,0.,atol=.12,rtol=0)
        if compare is not None:
            # Stopped coil boundaries are intentionally retained; compare only
            # room and active node states, not arbitrary stagnant temperatures.
            for name in ("room","return","AC","supply"):
                active = np.ones_like(on) if name == "room" else on
                for f,tol in (("thermal_temperature",.04),("humidity_x",5e-7)):
                    np.testing.assert_allclose(s(f,k(name))[active],compare(f,k(name))[active],atol=tol,rtol=0)
            for f in ("aircon_sensible_heat","aircon_latent_heat"):
                np.testing.assert_allclose(s(f,k("AC")),compare(f,k("AC")),atol=5.,rtol=0)


@pytest.mark.parametrize("units",[2,4])
@pytest.mark.parametrize("fleet,balance",
    [(f,b) for f in ("H","C","HC") for b in ("mass","volume")] + [("H","moist")])
@pytest.mark.parametrize("dt",[60,3600])
def test_reduced_ptx_multi_duct(dt,balance,fleet,units,solver_workdir,monkeypatch):
    raw=multi_duct_case(dt,"mass" if balance=="moist" else balance,fleet,units)
    if balance=="moist":
        raw["simulation"].update(ventilation_density="moist",ventilation_opening_density="upwind")

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_capacity=True,add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        s=lambda f,k:np.asarray(read_series(art,out,f,k),dtype=float)
        return s,read_solver_log(art,out)
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT",raising=False)
    ref,_=run("multi_duct_reference")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
    s,log=run("multi_duct_reduced")
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert any(f"setpoints={units} " in line and f"xEliminated={4*units} " in line for line in accepted),log[-8000:]
    assert "Supersaturation:" not in log
    audit(raw,ref)
    audit(raw,s,compare=ref)
