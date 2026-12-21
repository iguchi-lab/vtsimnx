"""Fixed fan-setting reduced PTX for a temperature-priority heating duct."""
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import assert_artifact_no_nan_inf, read_series, read_solver_log, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance", ["mass","volume"])
def test_reduced_ptx_duct_heating(dt,balance,solver_workdir,monkeypatch):
    from tests_py.test_humidistat_fan_network import fan_case

    raw=fan_case(control="temperature_priority")
    n=10
    sim=raw["simulation"]
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    sim["ventilation_balance"]=balance
    to=np.array([15.,15.,15.,14.,14.,13.,13.,15.,15.,15.])
    xo=np.full(n,.003)
    raw["nodes"][0].update(t=to.tolist(),x=xo.tolist())
    for node in raw["nodes"][1:]:
        node.update(t=22.,x=.004)
    raw["nodes"][1].update(calc_p=False,thermal_mass=240000.)
    raw["nodes"][2]["v"]=0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"]=.09
    raw["aircon"][0].update(pre_temp=22.,mode=["HEATING"]*n)

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_capacity=True,add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key:np.asarray(read_series(art,out,field,key),dtype=float),read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT",raising=False)
    ref,_=run("duct_heating_reference")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
    s,log=run("duct_heating_reduced")
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert any("setpoints=1 " in line and "xEliminated=4 " in line for line in accepted),log[-12000:]
    assert "Supersaturation:" not in log
    mass_field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    rho=1. if balance=="mass" else 1.2
    mi,ma,ms,mr,mo,me=[rho*s(mass_field,k) for k in
        ("return->AC","AC->supply","supply->room","room->return","outside->room","room->outside")]
    t,ti,ta,ts=[s("thermal_temperature",k) for k in ("room","return","AC","supply")]
    x,xi,xa,xs=[s("humidity_x",k) for k in ("room","return","AC","supply")]
    q=s("aircon_sensible_heat","AC")
    lat=s("aircon_latent_heat","AC")
    h=lambda a,b:1006.*a+(2500800.+1846.*a)*b
    np.testing.assert_allclose(mi,ma,atol=2e-7,rtol=0)
    np.testing.assert_allclose(ma,ms,atol=2e-7,rtol=0)
    np.testing.assert_allclose(mr,mi,atol=2e-7,rtol=0)
    np.testing.assert_allclose(mo,me,atol=2e-7,rtol=0)
    np.testing.assert_allclose(xa,xi,atol=2e-8,rtol=0)
    np.testing.assert_allclose(xa,xs,atol=2e-8,rtol=0)
    np.testing.assert_allclose(q,mi*(h(ta,xa)-h(ti,xi)),atol=.06,rtol=0)
    assert np.max(q)<=7733.992+.02 and np.max(q)>1.
    assert np.max(abs(lat))<.02
    np.testing.assert_allclose(48./dt*(x-np.r_[.004,x[:-1]])+mr*x+me*x-ms*xs-mo*xo,0.,atol=5e-8,rtol=0)
    vap=x*(2500800.+1846.*t)
    heat=(240000./dt*(t-np.r_[22.,t[:-1]])+48./dt*(vap-np.r_[.004*(2500800.+1846.*22.),vap[:-1]])+
          500.*(t-to)+ms*(h(t,x)-h(ts,xs))+mo*(h(t,x)-h(to,xo)))
    np.testing.assert_allclose(heat,0.,atol=.12,rtol=0)
    for field,keys,tol in (("thermal_temperature",("room","return","AC","supply"),.03),
                           ("humidity_x",("room","return","AC","supply"),2e-7),
                           ("aircon_sensible_heat",("AC",),5.)):
        for key in keys:
            np.testing.assert_allclose(s(field,key),ref(field,key),atol=tol,rtol=0)
