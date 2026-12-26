"""run_calc must not change the caller's config."""
import copy
import sys

import pandas as pd

import vtsimnx as vt


def test_config_is_not_modified(monkeypatch):
    module = sys.modules["vtsimnx.run_calc.run_calc"]
    sent = {}
    monkeypatch.setattr(module, "_submit_and_wait",
                        lambda base, *, payload, **k: sent.update(payload) or {"result": {"status": "ok"}})
    index = pd.date_range("2026-01-01", periods=24, freq="h", unit="ns")
    config = {"simulation": {"index": index, "tolerance": {"thermal": 1e-3}},
              "nodes": [{"key": "a", "t": [float(i) for i in range(24)]}]}
    before = copy.deepcopy(config)
    vt.run_calc("http://server", config, as_result=False)
    assert config["simulation"]["index"] is index
    assert config["simulation"]["tolerance"] == before["simulation"]["tolerance"]
    assert config["nodes"] == before["nodes"]
    assert sent["config"]["simulation"]["index"]["length"] == 24
    assert sent["config"]["nodes"][0]["t"] is not config["nodes"][0]["t"]
