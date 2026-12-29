"""Replay accepted heat and vapour sources at matching airflow."""
import pytest
import numpy as np
from tests_py.test_humidistat_fan_network import fan_case
from tests_py.test_aircon_saturation import isolated_solver, run  # noqa: F401

@pytest.mark.parametrize("method,area",[("bf",None),("coil_aoaf",2.),("coil_aoaf",4.84)])
@pytest.mark.parametrize("moist",[False,True])
def test_current_room_gain_with_humidistat(method,moist,area):
    raw=fan_case(method)
    if method=="coil_aoaf": raw["aircon"][0]["ac_spec"].update(Ao=area,Af=.133)
    raw["aircon"][0]["ac_spec"]["min_process"]={"cooling":2.7,"heating":2.7}
    if moist: raw["simulation"]["ventilation_balance"]="mass"
    raw["nodes"][1]["calc_p"]=False
    raw["nodes"][2]["v"]=0.
    raw["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=moist
    n=np.array([1.,1.,2.,0.,0.,0.,1.,2.,1.,0.])
    raw["occupants"]=[dict(room="room",count=n.tolist(),radiation=0.)]
    first=run(raw)
    t=first("thermal_temperature","room")
    q=n*np.clip(62+3.6*(24-t),0,106)
    w=(106*n-q)/((2500800+1846*t) if moist else 2501100)
    del raw["occupants"]
    raw.setdefault("heat_source",[]).append(dict(room="room",generation_rate=q.tolist(),convection=1.,radiation=0.))
    raw.setdefault("humidity_source",[]).append(dict(room="room",generation_rate=w.tolist()))
    replay=run(raw)
    for name,key,tol in [("vent_flow_rate","return->AC",1e-7),("thermal_temperature","room",2e-5),("humidity_x","room",1e-7),("aircon_operating_mode","AC",0),("aircon_sensible_heat","AC",.02),("aircon_latent_heat","AC",.02)]:
        x,y=first(name,key),replay(name,key)
        print(method,moist,name,np.max(abs(x-y)))
        np.testing.assert_allclose(x,y,rtol=0,atol=tol)
