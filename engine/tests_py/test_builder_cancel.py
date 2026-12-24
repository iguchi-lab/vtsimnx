"""builder 前後でもキャンセルを受理する。"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading

import pytest

from app import solver_runner as sr
from app.cancellation import SimulationCancelled
from app.services import simulation as sim_svc


def test_execute_simulation_cancels_before_builder(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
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


def test_execute_simulation_cancels_after_builder(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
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


def test_cleanup_in_another_process_during_builder_log_mkdir(tmp_path, monkeypatch):
    """A foreign cleanup must not remove a run between mkdir and FileHandler."""
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    rid = "cancel-race"
    run_dir = tmp_path / "work" / "runs" / rid
    cancel = threading.Event()
    mkdir = Path.mkdir
    is_dir = Path.is_dir
    checking = False
    cleaned = False

    def mkdir_with_foreign_cleanup(path, *args, **kwargs):
        nonlocal checking
        previous = checking
        checking = path == run_dir and path.exists()
        try:
            return mkdir(path, *args, **kwargs)
        finally:
            checking = previous

    def is_dir_with_foreign_cleanup(path):
        nonlocal cleaned
        # Python 3.10 caches the os.mkdir accessor; hook the subsequent
        # pathlib is_dir() check in all supported Python versions instead.
        if checking and path == run_dir and not cleaned:
            cleaned = True
            subprocess.run(
                [
                    sys.executable, "-c",
                    "import sys; from pathlib import Path; "
                    "sys.path.insert(0, sys.argv[1]); "
                    "from app import solver_runner as sr; "
                    "sr.BASE_DIR = Path(sys.argv[2]); sr.cleanup_work_ephemera()",
                    str(Path(sr.__file__).resolve().parents[1]), str(tmp_path),
                ],
                cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30,
            )
        return is_dir(path)

    def fake_build(*args, **kwargs):
        cancel.set()
        return {"simulation": {"log": {"verbosity": 0}}}, [], []

    def fake_solver(*args, **kwargs):
        raise AssertionError("solver must not run")

    monkeypatch.setattr(Path, "mkdir", mkdir_with_foreign_cleanup)
    monkeypatch.setattr(Path, "is_dir", is_dir_with_foreign_cleanup)
    monkeypatch.setattr(sim_svc, "build_config_with_warning_details", fake_build)
    monkeypatch.setattr(sim_svc, "run_solver", fake_solver)
    with pytest.raises(SimulationCancelled, match="builder"):
        sim_svc.execute_simulation({"simulation": {}}, run_id=rid, cancel_event=cancel, keep_artifacts=False)

    assert cleaned
    assert not run_dir.exists()
