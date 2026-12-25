"""run_calc sends repeated series once, only to servers that can read them."""
import sys

import pytest

import vtsimnx as vt
from vtsimnx.run_calc import _series_refs

module = sys.modules["vtsimnx.run_calc.run_calc"]

SERIES = [float(i) for i in range(48)]


@pytest.mark.parametrize("features, shared", [
    ({"input_features": ["series_refs"]}, True),
    ({"input_features": []}, False),
    ({"api_version": "2.5.0"}, False),
    (None, False),
])
def test_payload_follows_server_features(monkeypatch, features, shared):
    class Response:
        status_code = 200 if features is not None else 404

        def json(self):
            return features

    sent = {}
    monkeypatch.setattr(_series_refs.requests, "get", lambda *a, **k: Response())
    monkeypatch.setattr(module, "_submit_and_wait",
                        lambda base, *, payload, **k: sent.update(payload) or {"result": {"status": "ok"}})
    config = {"nodes": [{"key": "a", "t": SERIES}, {"key": "b", "t": list(SERIES)}]}
    vt.run_calc("http://server", config, as_result=False)
    if shared:
        assert sent["config"] == {"series": {"s0": SERIES},
                                  "nodes": [{"key": "a", "t": {"$series": "s0"}},
                                            {"key": "b", "t": {"$series": "s0"}}]}
    else:
        assert sent["config"] == config
    assert config == {"nodes": [{"key": "a", "t": SERIES}, {"key": "b", "t": SERIES}]}


def test_connection_error_falls_back(monkeypatch):
    def fail(*args, **kwargs):
        raise _series_refs.requests.ConnectionError()

    monkeypatch.setattr(_series_refs.requests, "get", fail)
    assert _series_refs.server_accepts_series_refs("http://server", None) is False
