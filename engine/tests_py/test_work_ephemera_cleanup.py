"""replay / 入力キャッシュ TTL と空 run ディレクトリの掃除。"""
from __future__ import annotations

import time
from pathlib import Path

import app.solver_runner as sr


def test_cleanup_work_ephemera_removes_stale_replay_cache_and_empty_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    monkeypatch.setenv("VTSIMNX_REPLAY_TTL_SEC", "60")
    monkeypatch.setenv("VTSIMNX_INPUT_CACHE_TTL_SEC", "60")

    work = tmp_path / "work"
    stale_run = work / "runs" / "old1"
    fresh_run = work / "runs" / "new1"
    empty_run = work / "runs" / "empty1"
    cache = work / "cache_inputs"
    for d in (stale_run / "replay", fresh_run / "replay", empty_run, cache):
        d.mkdir(parents=True)

    stale_file = stale_run / "replay" / "input.json.gz"
    fresh_file = fresh_run / "replay" / "input.json.gz"
    stale_cache = cache / "aaa.json"
    fresh_cache = cache / "bbb.json"
    for p in (stale_file, fresh_file, stale_cache, fresh_cache):
        p.write_text("x", encoding="utf-8")

    now = time.time()
    old = now - 3600
    for p in (stale_file, stale_cache):
        Path(p).touch()
        import os

        os.utime(p, (old, old))

    stats = sr.cleanup_work_ephemera(now=now)
    assert stats["deleted_replay"] >= 1
    assert stats["deleted_cache"] >= 1
    assert stats["deleted_empty_runs"] >= 1
    assert not stale_file.exists()
    assert fresh_file.exists()
    assert not stale_cache.exists()
    assert fresh_cache.exists()
    assert not empty_run.exists()
