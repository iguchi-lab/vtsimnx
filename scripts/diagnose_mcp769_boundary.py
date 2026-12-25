import os
from pathlib import Path
import json
import numpy as np
import pytest
import app.solver_runner as sr
from tests_py.test_duct_operating_point import circuit, solve
from tests_py.physics.helpers import read_series
from tests_py.physics import helpers

for heating in (True, False):
  for predict in (False, True):
    for reference in (True, False):
      data = {}
      for role in ("base", "head"):
        p = Path(f"diagnostic/{int(heating)}-{int(predict)}-{int(reference)}-{role}").resolve()
        p.mkdir(parents=True,exist_ok=True)
        with pytest.MonkeyPatch.context() as mp:
          mp.setattr(sr,"SOLVER_EXE",Path(f"binaries/{role}/vtsimnx_solver").resolve())
          mp.setattr(sr,"BASE_DIR",p)
          mp.setenv("VTSIMNX_BETA_DUCT_EARLY_STOP",str(int(predict)))
          raw=circuit(mp,reference)
          if heating: mp.setenv("VTSIMNX_BETA_DUCT_HEATING_RESTART","1")
          raw["simulation"].setdefault("coupling",{}).update(moisture_enabled=True,moist_enthalpy_enabled=True)
          sign=1 if heating else -1
          mode="HEATING" if heating else "COOLING"
          raw["nodes"].append(dict(key="buffer",t=27.+sign*8.,x=.005))
          raw["thermal_branches"].append({"key":"buffer->return","conductance":300.})
          outside=27.-sign*np.array([14,2,2,14,2,0,-2,2,4,3])
          raw["nodes"][0].update(t=outside.tolist(),x=[.005]*10)
          raw["aircon"][0]["mode"]=[mode]*8+["OFF",mode]
          s,log=solve(raw,p)
          (p/"trial.log").write_text(log)
          d={f"{name}:{key}":s(name,key).tolist() for name,key in [
             ("thermal_temperature","room"),("thermal_temperature","AC"),
             ("thermal_temperature","return"),("aircon_sensible_heat","AC"),
             ("aircon_latent_heat","AC"),("aircon_operating_mode","AC"),
             ("aircon_power","AC"),("vent_flow_rate","return->AC")]}
          data[role]=d
      print("BOUNDARY_PAIR",json.dumps(dict(heating=heating,predict=predict,reference=reference,data=data)),flush=True)
