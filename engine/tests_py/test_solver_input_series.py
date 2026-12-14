"""ソルバ入力の時系列 float64 バイナリ（Issue #203）。"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import os
import struct
import time
from pathlib import Path

import pytest

import app.solver_runner as sr
from app.settings import Settings
from app.solver_input_series import (
    INPUT_SERIES_KEY,
    SERIES_PLACEHOLDER_KEY,
    read_input_with_binary_series,
    series_path_for,
    split_input_series,
    write_input_with_binary_series,
)
from physics.conftest import requires_solver

N = 24


def _payload() -> dict:
    t = [20.0 + 0.1 * i for i in range(N)]
    return {
        "simulation": {"index": {"length": N}},
        "nodes": [
            {"key": "a", "t": t, "p": 0.0, "mode": ["HEATING"] * N},
            {"key": "b", "t": list(t), "x": [0.008] * N},
            {"key": "c", "t": [1.0, 2.0]},
            {"key": "d", "beta": [True] * N},
            {"key": "e", "pre_temp": [float("nan")] + [1.0] * (N - 1)},
            {"key": "f", "w": [2**53] + [0] * (N - 1)},
        ],
        "ventilation_branches": [
            {"key": "v", "vol": [(-1) ** i * 1e-3 / 3.0 for i in range(N)]},
            {"key": "v2", "vol": [-0.0, 5e-324, 1e308] + [i for i in range(N - 3)]},
        ],
        "thermal_branches": [{"key": "h", "heat_generation": [0.1] * N, "area": [1.0] * N}],
    }


def test_split_round_trips_bit_identical_and_keeps_unsupported_arrays(tmp_path):
    payload = _payload()
    before = json.dumps(payload)
    split = split_input_series(payload)
    assert json.dumps(payload) == before, "input must not be mutated"

    nodes = split.config["nodes"]
    assert nodes[0]["t"] == {SERIES_PLACEHOLDER_KEY: 0}
    assert nodes[1]["t"] == {SERIES_PLACEHOLDER_KEY: 0}, "identical arrays share one entry"
    assert nodes[0]["mode"] == ["HEATING"] * N
    assert nodes[2]["t"] == [1.0, 2.0], "short arrays stay inline"
    assert nodes[3]["beta"] == [True] * N, "bool arrays stay inline (solver rejects them as JSON)"
    assert math.isnan(nodes[4]["pre_temp"][0]), "non-finite arrays stay inline"
    assert nodes[5]["w"][0] == 2**53, "integers beyond float64 precision stay inline"
    assert split.config["thermal_branches"][0]["area"] == [1.0] * N, "non-series fields stay inline"
    meta = split.config[INPUT_SERIES_KEY]
    assert meta["values"] == split.n_values == sum(length for _, length in meta["arrays"])
    assert meta["sha256"] == hashlib.sha256(b"".join(split.chunks)).hexdigest()

    path = tmp_path / "input.json"
    write_input_with_binary_series(payload, path=path, pretty=False, sort_keys=False)
    assert series_path_for(path).stat().st_size == 8 * meta["values"]
    restored = read_input_with_binary_series(path)
    for section in ("nodes", "ventilation_branches", "thermal_branches"):
        for got, want in zip(restored[section], payload[section]):
            for key, value in want.items():
                if isinstance(value, list) and value and isinstance(value[0], float):
                    packed_want = struct.pack(f"<{len(value)}d", *value)
                    assert struct.pack(f"<{len(value)}d", *got[key]) == packed_want, key


def test_split_rejects_input_that_already_has_series_metadata():
    with pytest.raises(ValueError, match=INPUT_SERIES_KEY):
        split_input_series({INPUT_SERIES_KEY: {}})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", "json"), ("json", "json"), ("binary", "binary"), (" Binary ", "binary"), ("msgpack", "json")],
)
def test_input_series_setting(raw, expected):
    env = {"VTSIMNX_INPUT_SERIES": raw} if raw else {}
    assert Settings.from_environ(env).input_series == expected


@pytest.mark.parametrize("cached", [False, True])
def test_run_solver_binary_mode_writes_series_and_cleans_up(tmp_path, monkeypatch, cached):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    monkeypatch.setenv("VTSIMNX_INPUT_SERIES", "binary")
    monkeypatch.delenv("VTSIMNX_KEEP_RUN_FILES", raising=False)
    if cached:
        monkeypatch.setenv("VTSIMNX_INPUT_CACHE", "1")
    else:
        monkeypatch.delenv("VTSIMNX_INPUT_CACHE", raising=False)
    seen = {}

    def invoke(input_path: Path, output_path: Path, **kwargs):
        seen["input"] = input_path
        seen["series"] = series_path_for(input_path)
        seen["restored"] = read_input_with_binary_series(input_path)
        output_path.write_text('{"status":"ok"}', encoding="utf-8")

    monkeypatch.setattr(sr, "_invoke_solver", invoke)
    payload = _payload()
    sr.run_solver(payload, run_id="bin1", write_manifest=False)
    assert seen["restored"]["nodes"][0]["t"] == payload["nodes"][0]["t"]
    assert seen["series"].is_file() == cached, "per-run series file is removed with the input"
    assert seen["input"].is_file() == cached
    if cached:
        assert seen["series"].name == seen["input"].stem + ".series.f64.bin"
        # 同じ入力の 2 回目はキャッシュを再利用する
        sr.run_solver(payload, run_id="bin2", write_manifest=False)
        assert sorted(p.name for p in (tmp_path / "work" / "cache_inputs").iterdir()) == sorted(
            [seen["input"].name, seen["series"].name]
        )


def test_failed_binary_run_preserves_series_for_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    monkeypatch.setenv("VTSIMNX_INPUT_SERIES", "binary")
    monkeypatch.delenv("VTSIMNX_INPUT_CACHE", raising=False)
    monkeypatch.delenv("VTSIMNX_KEEP_RUN_FILES", raising=False)
    exe = tmp_path / "solver"
    exe.write_bytes(b"solver under test")
    monkeypatch.setattr(sr, "SOLVER_EXE", exe)
    seen = {}

    def invoke(input_path: Path, output_path: Path, **kwargs):
        seen["series"] = series_path_for(input_path).read_bytes()
        output_path.write_text('{"status":"error","error_code":"x"}', encoding="utf-8")

    monkeypatch.setattr(sr, "_invoke_solver", invoke)
    sr.run_solver(_payload(), run_id="fail1", write_manifest=False)
    replay_dir = sr.run_workdir("fail1") / "replay"
    packed = (replay_dir / "input.series.f64.bin.gz").read_bytes()
    assert gzip.decompress(packed) == seen["series"]
    metadata = json.loads((replay_dir / "replay.json").read_text(encoding="utf-8"))
    assert metadata["input_series_sha256"] == hashlib.sha256(seen["series"]).hexdigest()

    spec = importlib.util.spec_from_file_location(
        "replay_failure", Path(__file__).resolve().parents[1] / "tools/replay_failure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ran = {}

    def fake_run(args, **kwargs):
        ran["series"] = (Path(args[1]).parent / "input.series.f64.bin").read_bytes()
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    module.replay(replay_dir, exe, tmp_path / "replayed")
    assert ran["series"] == seen["series"]

    (replay_dir / "input.series.f64.bin.gz").write_bytes(gzip.compress(b"tampered"))
    with pytest.raises(ValueError, match="Input series hash mismatch"):
        module.replay(replay_dir, exe, tmp_path / "tampered")


def test_cleanup_removes_stale_cached_series(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    monkeypatch.setenv("VTSIMNX_INPUT_CACHE_TTL_SEC", "60")
    cache = tmp_path / "work" / "cache_inputs"
    cache.mkdir(parents=True)
    stale = cache / "aaa.series.f64.bin"
    fresh = cache / "bbb.series.f64.bin"
    for p in (stale, fresh):
        p.write_bytes(b"\0" * 8)
    old = time.time() - 3600
    os.utime(stale, (old, old))
    sr.cleanup_work_ephemera()
    assert not stale.exists()
    assert fresh.exists()


def _run_standard_house(tmp_path, monkeypatch, mode: str, hours: int) -> tuple[dict, Path]:
    from app.builder import build_config

    from rac_criepi_standard_house import load_standard_house_source, truncate_raw

    (tmp_path / mode).mkdir()
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path / mode)
    monkeypatch.setenv("VTSIMNX_INPUT_SERIES", mode)
    monkeypatch.delenv("VTSIMNX_INPUT_CACHE", raising=False)
    built = build_config(truncate_raw(load_standard_house_source(), hours), output_path=None)
    built["simulation"].setdefault("log", {})["verbosity"] = 0
    out = sr.run_solver(built, run_id=f"identity_{mode}", write_manifest=False)
    assert out.get("status") == "ok", out
    art = sr.resolve_artifact_path(out["artifact_dir"])
    assert art is not None
    return out, art


@requires_solver
@pytest.mark.physics
def test_standard_house_artifacts_identical_json_vs_binary(tmp_path, monkeypatch):
    import sys

    tools = Path(__file__).resolve().parents[1] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))

    out_json, art_json = _run_standard_house(tmp_path, monkeypatch, "json", 48)
    out_bin, art_bin = _run_standard_house(tmp_path, monkeypatch, "binary", 48)
    assert INPUT_SERIES_KEY not in out_json
    assert out_bin[INPUT_SERIES_KEY]["values"] > 0
    assert out_bin["input_length"] < out_json["input_length"]

    files = out_json["result_files"]
    assert files == out_bin["result_files"]
    names = list(files.values()) if isinstance(files, dict) else list(files)
    assert len(names) >= 3
    for name in names:
        assert (art_json / name).read_bytes() == (art_bin / name).read_bytes(), name
