"""replay / 入力キャッシュ TTL と run 所有側の掃除。"""
from __future__ import annotations

import os
import time

import app.solver_runner as sr


def test_cleanup_work_ephemera_removes_stale_data_but_preserves_run_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    monkeypatch.setenv("VTSIMNX_REPLAY_TTL_SEC", "60")
    monkeypatch.setenv("VTSIMNX_INPUT_CACHE_TTL_SEC", "60")

    work = tmp_path / "work"
    stale_run = work / "runs" / "old1"
    fresh_run = work / "runs" / "new1"
    empty_run = work / "runs" / "empty1"
    in_progress_artifact = work / "runs" / "other" / "artifacts.pending"
    cache = work / "cache_inputs"
    for d in (stale_run / "replay", fresh_run / "replay", empty_run, in_progress_artifact, cache):
        d.mkdir(parents=True)

    stale_file = stale_run / "replay" / "input.json.gz"
    fresh_file = fresh_run / "replay" / "input.json.gz"
    stale_cache = cache / "aaa.json"
    fresh_cache = cache / "bbb.json"
    for p in (stale_file, fresh_file, stale_cache, fresh_cache):
        p.write_text("x", encoding="utf-8")

    now = time.time()
    old = now - 3600
    for p in (stale_file, stale_cache, empty_run):
        os.utime(p, (old, old))

    stats = sr.cleanup_work_ephemera(now=now)
    assert stats["deleted_replay"] >= 1
    assert stats["deleted_cache"] >= 1
    assert stats["deleted_empty_runs"] == 0
    assert not stale_file.exists()
    assert fresh_file.exists()
    assert not stale_cache.exists()
    assert fresh_cache.exists()
    assert empty_run.is_dir()
    assert in_progress_artifact.is_dir()

    # Only the finished run's owner removes its own empty workdir.
    sr.cleanup_run_workdir("empty1", keep_artifacts=True)
    assert not empty_run.exists()
    assert in_progress_artifact.is_dir()
