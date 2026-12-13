"""builder 前後でもキャンセルを受理する。"""
from __future__ import annotations

import threading

import pytest

from app.cancellation import SimulationCancelled
from app.services import simulation as sim_svc


def test_execute_simulation_cancels_before_builder(monkeypatch):
    called = {"build": 0}

    def boom(*args, **kwargs):
        called["build"] += 1
        raise AssertionError("builder must not run")

    monkeypatch.setattr(sim_svc, "build_config_with_warning_details", boom)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(SimulationCancelled, match="startup"):
        sim_svc.execute_simulation({"simulation": {}}, cancel_event=cancel, keep_artifacts=False)
    assert called["build"] == 0


def test_execute_simulation_cancels_after_builder(monkeypatch):
    cancel = threading.Event()

    def fake_build(*args, **kwargs):
        cancel.set()
        return {"simulation": {"log": {"verbosity": 0}}}, [], []

    def fake_solver(*args, **kwargs):
        raise AssertionError("solver must not run")

    monkeypatch.setattr(sim_svc, "build_config_with_warning_details", fake_build)
    monkeypatch.setattr(sim_svc, "run_solver", fake_solver)
    with pytest.raises(SimulationCancelled, match="builder"):
        sim_svc.execute_simulation({"simulation": {}}, cancel_event=cancel, keep_artifacts=False)
