"""Fixed fan-setting reduced PTX for a temperature-priority heating or cooling duct."""
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import assert_artifact_no_nan_inf, read_series, read_solver_log, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]


def duct_pair(raw, material, monkeypatch, initial_pressures=None):
    from app.builder import build_config
    import app.solver_runner as sr

    if material is not None:
        raw["simulation"]["coupling"].update(latent_coupling_mode="from_phase_change",
            latent_absolute_tolerance_w=1e-7,latent_relative_tolerance=1e-9)
        raw["nodes"].append(dict(key="mat",t=22.,x=material,calc_t=True,calc_x=True,v=0.))
        raw["thermal_branches"].extend([
            dict(key="outside->mat",conductance=10.),
            dict(key="mat->room",conductance=0.,moisture_conductance=.002)])
    cfg=build_config(raw,output_path=None,add_aircon=True,add_surface=False,
                     add_capacity=True,add_moisture_capacity=False)
    cfg["simulation"].setdefault("log",{})["verbosity"]=1
    for node in cfg["nodes"]:
        if initial_pressures and node["key"] in initial_pressures:
            node["p"]=initial_pressures[node["key"]]
    if material is not None:
        next(n for n in cfg["nodes"] if n["key"]=="mat")["moisture_capacity"]=50.

    def run(label):
        out=sr.run_solver(deepcopy(cfg),run_id=label,write_manifest=False)
        assert out["status"]=="ok",out.get("error")
        art=sr.resolve_artifact_path(out["artifact_dir"])
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key:np.asarray(read_series(art,out,field,key),dtype=float),read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","0")
    ref,_=run("duct_reference")
    monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT")
    s,log=run("duct_reduced")
    return ref,s,log


def material_balance(s,ref,initial,t,x,to,dt):
    if initial is None:
        return 0.,0.
    tm,xm=(s(k,"mat") for k in ("thermal_temperature","humidity_x"))
    g=.002*(x-xm)
    phase=g*(2500800.+1846.*np.where(g>=0.,t,tm))
    assert abs(g[0])>1e-7
    np.testing.assert_allclose(50./dt*(xm-np.r_[initial,xm[:-1]]),g,atol=5e-9,rtol=0)
    np.testing.assert_allclose(10.*(tm-to),phase,atol=.001,rtol=0)
    # Independently audit the sequential state too. Both paths share
    # timestep history, so matching each other cannot detect double counting.
    tr,xr=ref("thermal_temperature","mat"),ref("humidity_x","mat")
    gr=.002*(ref("humidity_x","room")-xr)
    qr=gr*(2500800.+1846.*np.where(gr>=0.,ref("thermal_temperature","room"),tr))
    np.testing.assert_allclose(10.*(tr-to),qr,atol=.001,rtol=0)
    np.testing.assert_allclose(tm,tr,atol=.001,rtol=0)
    np.testing.assert_allclose(xm,ref("humidity_x","mat"),atol=2e-7,rtol=0)
    return g,phase


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance,recovery,material",
    [(b,r,None) for b in ("mass","volume","moist") for r in (None,"sensible","total")] +
    [("moist","total",x) for x in (.002,.007)])
def test_reduced_ptx_duct_heating(dt,balance,recovery,material,solver_workdir,monkeypatch):
    check_duct(dt, balance, recovery, material, monkeypatch, mode="HEATING", method="rh95")


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance,method,recovery,material",
    [(b,m,r,None) for b in ("mass","volume","moist") for m in ("rh95","bf","coil_aoaf")
     for r in (None,"sensible","total")] + [(b,"bf","total",x) for b in ("mass","moist") for x in (.009,.017)])
def test_reduced_ptx_duct_cooling(dt,balance,method,recovery,material,solver_workdir,monkeypatch):
    check_duct(dt, balance, recovery, material, monkeypatch, mode="COOLING", method=method)


@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_fixed_duct_unbalanced_initial_pressure(balance, solver_workdir, monkeypatch):
    # The initial pressures can make the discharge branch feed the coil.
    # Re-establish the P block at fixed T/X before trying reduced PTX.
    check_duct(3600,balance,None,None,monkeypatch,mode="COOLING",method="rh95",
               initial_pressures={"return":0.,"supply":100.,"AC":0.})


def check_duct(dt, balance, recovery, material, monkeypatch, *, mode, method, initial_pressures=None):
    """Compare against sequential calculation and reconstruct physical balances."""
    from tests_py.test_humidistat_fan_network import fan_case

    raw=fan_case(method,control="temperature_priority")
    heating = mode == "HEATING"
    if heating:
        t0, x0, temp_tol, humidity_tol = 22., .004, .03, 2e-7
        to=np.array([15.,15.,15.,14.,14.,13.,13.,15.,15.,15.])
        xo=np.full(len(to),.003)
    else:
        t0, x0, temp_tol, humidity_tol = 27., .014, .04, 5e-7
        to=np.array([32.,32.,33.,33.,34.,34.,33.,32.,32.,33.])
        xo=np.full(len(to),.016)
    n=len(to)
    sim=raw["simulation"]
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    moist_density = balance=="moist"
    if moist_density:
        balance="mass"
        sim.update(ventilation_density="moist",ventilation_opening_density="upwind")
    sim["ventilation_balance"]=balance
    raw["nodes"][0].update(t=to.tolist(),x=xo.tolist())
    for node in raw["nodes"][1:]:
        node.update(t=t0,x=x0)
    raw["nodes"][1].update(calc_p=False,thermal_mass=240000.)
    raw["nodes"][2]["v"]=0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"]=.09
    raw["aircon"][0].update(pre_temp=t0,mode=[mode]*n)
    eta_x=.6 if recovery=="total" else 0.
    if recovery:
        raw["heat_recovery_vent"]=[dict(key="H",outdoor="outside",room="room",
                                           recovery=recovery,eta_t=.8,eta_x=eta_x,vol=.015)]

    ref,s,log=duct_pair(raw,material,monkeypatch,initial_pressures)
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    attempts=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=" in line]
    if initial_pressures:
        assert attempts and "accepted=1" in attempts[0], attempts[:1]
    nx=(6 if recovery else 4) + int(material is not None)
    assert any("setpoints=1 " in line and f"xEliminated={nx} " in line and
               (not recovery or "recoveryRows=2 " in line) for line in accepted),"\n".join(attempts[-20:]) or log[-3000:]
    assert "Supersaturation:" not in log
    if material is None and not moist_density:
        # The water step reproduces the accepted X although HRV outlets and
        # coils are boundaries there. Do not solve PTX again to confirm it.
        assert not [line for line in accepted if "iterations=0 " in line]
    mass_field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    rho=1. if balance=="mass" else 1.2
    mi,ma,ms,mr,mo,me=[rho*s(mass_field,k) for k in
        ("return->AC","AC->supply","supply->room","room->return","outside->room","room->outside")]
    t,ti,ta,ts=[s("thermal_temperature",k) for k in ("room","return","AC","supply")]
    x,xi,xa,xs=[s("humidity_x",k) for k in ("room","return","AC","supply")]
    if moist_density:
        for key,temp,humidity,mass in (("supply->room",ts,xs,ms),("room->return",t,x,mr)):
            flow=s("vent_flow_rate",key)
            assert np.min(flow)>0.
            dry=101325./(287.055*(temp+273.15))/(1.+humidity/.622)
            np.testing.assert_allclose(mass,flow*dry,atol=2e-7,rtol=0)
    q=s("aircon_sensible_heat","AC")
    lat=s("aircon_latent_heat","AC")
    h=lambda a,b:1006.*a+(2500800.+1846.*a)*b
    for a,b in ((mi,ma),(ma,ms),(mr,mi),(mo,me)):
        np.testing.assert_allclose(a,b,atol=2e-7,rtol=0)
    np.testing.assert_allclose(xa,xs,atol=2e-8,rtol=0)
    if heating:
        np.testing.assert_allclose(xa,xi,atol=2e-8,rtol=0)
        np.testing.assert_allclose(q,mi*(h(ta,xa)-h(ti,xi)),atol=.06,rtol=0)
        assert np.max(q)<=7733.992+.02 and np.max(q)>1.
        assert np.max(abs(lat))<.02
    else:
        assert np.max(mi)-np.min(mi)>1e-4
        assert np.all(xa<=xi+2e-8) and np.min(lat)>=-.02 and np.max(lat)>1.
        np.testing.assert_allclose(q+lat,mi*(h(ti,xi)-h(ta,xa)),atol=.08,rtol=0)
        assert np.max(q+lat)<=7664.646+.03
    hrv_water=0.; hrv_heat=0.
    if recovery:
        hs,he,ss,ee=[rho*s(mass_field,k) for k in
                     ("outside->H","room->H_exhaust","H->room","H_exhaust->outside")]
        ht,et=[s("thermal_temperature",k) for k in ("H","H_exhaust")]
        hx,ex=[s("humidity_x",k) for k in ("H","H_exhaust")]
        small=np.minimum(hs,he)
        assert np.min(small)>0.
        np.testing.assert_allclose(hs,ss,atol=2e-8,rtol=0)
        np.testing.assert_allclose(he,ee,atol=2e-8,rtol=0)
        np.testing.assert_allclose(mo+ss+ms,me+he+mr,atol=2e-7,rtol=0)
        np.testing.assert_allclose(hs*(ht-to),.8*small*(t-to),atol=1e-6,rtol=0)
        np.testing.assert_allclose(hs*(hx-xo),eta_x*small*(x-xo),atol=1e-9,rtol=0)
        np.testing.assert_allclose(hs*(hx-xo),he*(x-ex),atol=1e-9,rtol=0)
        np.testing.assert_allclose(hs*(h(ht,hx)-h(to,xo)),he*(h(t,x)-h(et,ex)),atol=.005,rtol=0)
        hrv_water=he*x-ss*hx
        hrv_heat=he*h(t,x)-ss*h(ht,hx)
        for key in ("H","H_exhaust"):
            np.testing.assert_allclose(s("thermal_temperature",key),ref("thermal_temperature",key),atol=temp_tol,rtol=0)
            np.testing.assert_allclose(s("humidity_x",key),ref("humidity_x",key),atol=humidity_tol,rtol=0)
    g,phase=material_balance(s,ref,material,t,x,to,dt)
    np.testing.assert_allclose(48./dt*(x-np.r_[x0,x[:-1]])+mr*x+me*x-ms*xs-mo*xo+hrv_water+g,0.,atol=5e-8,rtol=0)
    vap=x*(2500800.+1846.*t)
    heat=(240000./dt*(t-np.r_[t0,t[:-1]])+48./dt*(vap-np.r_[x0*(2500800.+1846.*t0),vap[:-1]])+
          500.*(t-to)+ms*(h(t,x)-h(ts,xs))+mo*(h(t,x)-h(to,xo))+hrv_heat)
    np.testing.assert_allclose(heat+phase,0.,atol=.12,rtol=0)
    for field,keys,tol in (("thermal_temperature",("room","return","AC","supply"),temp_tol),
                           ("humidity_x",("room","return","AC","supply"),humidity_tol),
                           ("aircon_sensible_heat",("AC",),5.),
                           ("aircon_latent_heat",("AC",),5.)):
        for key in keys:
            np.testing.assert_allclose(s(field,key),ref(field,key),atol=tol,rtol=0)


@pytest.mark.parametrize("balance", ["mass","volume"])
@pytest.mark.parametrize("newton", [False,True])
def test_two_room_duct_seasonal_stop_keeps_water_balance(balance,newton,solver_workdir,monkeypatch):
    """#607: first seasonal OFF hour of the previously failing annual case."""
    from tests_py.test_humidistat_fan_network import fan_case

    raw=fan_case(control="temperature_priority")
    n=2838
    hour=np.arange(n)
    cycle=np.sin(2*np.pi*(hour-2200)/8760)
    to=14.+7.*cycle+1.5*np.sin(2*np.pi*hour/24)
    xo=.0035+.001*cycle
    raw["simulation"]["index"].update(length=n,timestep=3600,end=(datetime(2000,1,1)+timedelta(hours=n-1)).isoformat())
    raw["simulation"]["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    raw["simulation"]["ventilation_balance"]=balance
    raw["simulation"]["tolerance"]={"ventilation":1e-6,"thermal":1e-6,"convergence":1e-6,"coupling_humidity":1e-8}
    raw["nodes"][0].update(t=to.tolist(),x=xo.tolist())
    for node in raw["nodes"][1:]:
        node.update(t=22.,x=.004)
    raw["nodes"][1].update(calc_p=False,thermal_mass=240000.)
    raw["nodes"][2]["v"]=0.
    raw["thermal_branches"][0]["conductance"]=250.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"]=.09
    raw["aircon"][0].update(pre_temp=22.,mode=["HEATING" if v<18.5 else "OFF" for v in to])
    assert raw["aircon"][0]["mode"][-2:]==["HEATING","OFF"]
    raw["nodes"].append(dict(key="R2",t=22.,x=.004,v=30.,thermal_mass=180000.,
                             calc_t=True,calc_x=True,calc_p=True,p=0.))
    raw["thermal_branches"].append(dict(key="outside->R2",conductance=80.))
    raw["ventilation_branches"].extend([dict(key="supply->R2",alpha=.65,area=.05),
                                         dict(key="R2->return",alpha=.65,area=.05)])
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    if newton:
        monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
    out,art=run_from_raw(raw_config=raw,run_id=f"seasonal-stop-{balance}-{newton}",tmp_base_dir=solver_workdir,
                         add_aircon=True,add_surface=False,add_capacity=True,add_moisture_capacity=False)
    assert_artifact_no_nan_inf(art,out)
    def read(field,key):
        return np.asarray(read_series(art,out,field,key),dtype=float)
    # Zero head, no fan, one fixed reference: the entire loop is stagnant.
    for edge in ("return->AC","AC->supply","supply->room","room->return","supply->R2","R2->return"):
        q=read("vent_flow_rate",edge)
        assert q[-2]>1e-6 and q[-1]==0.,edge
    assert read("aircon_sensible_heat","AC")[-1]==0.
    x=read("humidity_x","room")
    x2=read("humidity_x","R2")
    assert min(x[-2:])>0. and min(x2[-2:])>0.
    assert abs(x2[-1]-x2[-2])<1e-9
    # Room still exchanges with outdoors; the stopped loop adds no water.
    field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    m=(1. if balance=="mass" else 1.2)*read(field,"outside->room")[-1]
    assert abs(48./3600*(x[-1]-x[-2])+m*(x[-1]-xo[-1]))<5e-8
