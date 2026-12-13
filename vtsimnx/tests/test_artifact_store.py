"""ArtifactStore 抽象（Local / Http）のテスト。"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from vtsimnx.artifacts import ArtifactClient, HttpArtifactStore, LocalArtifactStore
from vtsimnx.artifacts._schema import NormalizedManifest
from vtsimnx.units import VOLUME_FLOW_M3_S

ARTIFACT_DIR = "output.artifacts.store"


def _write_local_artifact_tree(base: Path) -> None:
    manifest = {
        "output": {
            "log_file": "solver.log",
            "result_files": {
                "schema": "schema.json",
                "vent_flow_rate": "vent.flow_rate.f32.bin",
            },
        }
    }
    schema = {
        "dtype": "f32le",
        "layout": "timestep-major",
        "length": 2,
        "series": {"vent_flow_rate": {"keys": ["c1", "c2"]}},
    }
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.dtype("<f4"))
    base.mkdir(parents=True, exist_ok=True)
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (base / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (base / "vent.flow_rate.f32.bin").write_bytes(arr.tobytes())
    (base / "solver.log").write_text("log-local\n", encoding="utf-8")


def test_local_artifact_store_fetch_bytes_schema_and_keys(tmp_path: Path):
    artifact_dir = tmp_path / "artifacts.demo"
    _write_local_artifact_tree(artifact_dir)
    store = LocalArtifactStore(artifact_dir)

    keys = store.list_keys()
    assert "vent_flow_rate" in keys
    assert "schema" in keys
    assert "log" in keys
    assert "manifest" in keys

    assert store.fetch_bytes("solver.log") == b"log-local\n"
    schema = store.fetch_schema()
    assert schema["length"] == 2
    # キャッシュ: 2 回目も同一オブジェクト
    assert store.fetch_schema() is schema

    seeded = store.seed_manifest({"output": {"result_files": {}}})
    assert isinstance(seeded, NormalizedManifest)


def test_local_artifact_store_open_under_runs(tmp_path: Path):
    work = tmp_path / "work"
    nested = work / "runs" / "run-1" / "artifacts.demo"
    _write_local_artifact_tree(nested)
    store = LocalArtifactStore.open(work, "artifacts.demo")
    assert store.fetch_bytes("solver.log") == b"log-local\n"


def test_artifact_client_is_http_store_subclass():
    client = ArtifactClient("http://example", "artifacts.x")
    assert isinstance(client, HttpArtifactStore)
    assert type(client) is ArtifactClient


class _HttpHandler(BaseHTTPRequestHandler):
    counts: dict[str, int] = {}

    def do_GET(self):
        _HttpHandler.counts[self.path] = _HttpHandler.counts.get(self.path, 0) + 1
        if self.path == f"/artifacts/{ARTIFACT_DIR}/manifest":
            body = json.dumps(
                {
                    "output": {
                        "log_file": "solver.log",
                        "result_files": {
                            "schema": "schema.json",
                            "vent_flow_rate": "vent.flow_rate.f32.bin",
                        },
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == f"/artifacts/{ARTIFACT_DIR}/download/schema":
            body = json.dumps(
                {
                    "dtype": "f32le",
                    "layout": "timestep-major",
                    "length": 2,
                    "series": {"vent_flow_rate": {"keys": ["c1", "c2"]}},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == f"/artifacts/{ARTIFACT_DIR}/download/vent_flow_rate":
            arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.dtype("<f4"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(arr.tobytes())
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        return


@pytest.fixture
def http_store_server():
    _HttpHandler.counts = {}
    server = HTTPServer(("127.0.0.1", 0), _HttpHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_http_artifact_store_caches_manifest_and_schema(http_store_server):
    store = HttpArtifactStore(http_store_server, ARTIFACT_DIR)
    df1 = store.get_series_df("vent_flow_rate")
    df2 = store.get_series_df("vent_flow_rate")
    assert df1.shape == (2, 2)
    assert df2.shape == (2, 2)
    assert df1.attrs["unit"] == VOLUME_FLOW_M3_S

    manifest_path = f"/artifacts/{ARTIFACT_DIR}/manifest"
    schema_path = f"/artifacts/{ARTIFACT_DIR}/download/schema"
    assert _HttpHandler.counts[manifest_path] == 1
    assert _HttpHandler.counts[schema_path] == 1
    assert _HttpHandler.counts[f"/artifacts/{ARTIFACT_DIR}/download/vent_flow_rate"] == 2