"""Audit the vapour carried to a cold surface with separate air/layer series."""
import json
from pathlib import Path
import runpy

import numpy as np


def test_surface_vapour_uses_layer_temperature(tmp_path):
    audit = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                               "scripts/audit_standard_rooms.py"))["audit"]
    index = {"length": 2, "timestep": 60}
    simulation = {"index": index, "warmup": {"steps": 1},
                  "coupling": {"moist_enthalpy_enabled": True}}
    room = dict(key="air", calc_p=True, calc_t=True, calc_x=True, v=30.)
    rate = 1.e-5
    model = {"simulation": simulation, "nodes": [room],
             "ventilation_branches": [{"key": "source", "source": "outside",
                                       "target": "air", "humidity_generation": rate}],
             "thermal_branches": [{"key": "loss", "source": "air", "target": "glass"}]}
    schema = {}

    def write(name, key, value):
        schema[name.replace(".", "_")] = {"keys": [key]}
        np.array([value, value], dtype="<f4").tofile(tmp_path / (name + ".f32.bin"))

    write("thermal.temperature", "air", 25.)
    write("thermal.temperature.layer", "glass", 10.)
    write("vent.mass_flow_rate", "source", 0.)
    write("humidity.flux", "source", 0.)
    write("humidity.x", "air", .01)
    write("thermal.heat_rate.advection", "advection_source", 0.)
    # Equal injection and drain cancel the latent reference, leaving vapour sensible heat.
    write("thermal.heat_rate.conduction", "loss", rate * 1846. * (25. - 10.))
    for kind in ("capacity", "convection", "radiation", "heat_generation", "solar_gain", "nocturnal_loss"):
        write("thermal.heat_rate." + kind, kind, 0.)
    (tmp_path / "schema.json").write_text(json.dumps({"series": schema}))
    event = {"step": 2, "kg_s": rate, "room": "air", "surface": "glass"}
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"status": "ok", "artifact_dir": ".", "index": index,
                                  "metrics": {"surface_condensation": [event]}}))
    (_, residual), = audit(model, result, rooms=["air"])
    np.testing.assert_allclose(residual, 0., atol=2.e-8)
