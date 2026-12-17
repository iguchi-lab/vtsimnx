import json

import numpy as np
import pytest

from scripts.audit_room_condensation import audit, check_series
from vtsimnx.archenv import humidity_ratio_from_rh


def event():
    return {"room": "A", "step": 2, "kg_s": 1e-5, "latent_W": 1e-5 * (2500800 - 2366.8 * 10)}


def test_saved_states(tmp_path):
    index = {"length": 3, "timestep": 600}
    model = {"simulation": {"index": index, "warmup": {"steps": 1}},
             "nodes": [dict(key=name, type="normal", v=20, calc_t=True, calc_x=True)
                       for name in ("A", "B")]}
    meta = {"status": "ok", "index": index, "artifact_dir": ".",
            "metrics": {"room_condensation": [dict(event(), step=1), event()]}}
    path = tmp_path / "out.json"
    path.write_text(json.dumps(meta))
    schema = {"thermal_temperature": {"keys": ["B", "A"]}, "humidity_x": {"keys": ["A", "B"]}}
    (tmp_path / "schema.json").write_text(json.dumps({"series": schema}))
    np.array([[20, 10]] * 3, dtype="<f4").tofile(tmp_path / "thermal.temperature.f32.bin")
    wet = humidity_ratio_from_rh(10., 99.9999)
    np.array([[wet, .008], [wet, .008], [.005, .016]], dtype="<f4").tofile(tmp_path / "humidity.x.f32.bin")
    report = audit(model, path)
    a, b = report["nodes"]["A"], report["nodes"]["B"]
    assert a["drain_steps"] == 1 and a["drain_kg"] == pytest.approx(.006)
    assert a["latent_Wh"] == pytest.approx(event()["latent_W"] / 6)
    assert a["above_100_h"] == 0
    assert b["above_100_h"] == 1 and b["peak_step"] == 3


@pytest.mark.parametrize("change", [{"step": 0}, {"step": 3}, {"room": "B"}, {"kg_s": -1},
                                    {"latent_W": 0.1}, {"latent_W": float("nan")}, {"step": 1}, {}])
def test_invalid_or_duplicate_drain(change):
    x = np.array([[.005], [humidity_ratio_from_rh(10., 99.9999)]])
    with pytest.raises(ValueError):
        check_series(["A"], np.full_like(x, 10.), x, [dict(event(), **change)] if change else [event(), event()], 0, 3600)
