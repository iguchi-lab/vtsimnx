"""成果物ストア抽象（HTTP / ローカル）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, Union, runtime_checkable

import pandas as pd

from ._decode import decode_f32_series, load_json_bytes
from ._http import download_by_key, fetch_normalized_manifest
from ._schema import NormalizedManifest
from .errors import ArtifactNotFound


def _filename_for_key(nm: NormalizedManifest, key: str) -> str:
    if key == "manifest":
        return "manifest.json"
    if key == "log":
        name = nm.log_file or "solver.log"
        if not name:
            raise ArtifactNotFound("log_file not available")
        return name
    if key == "builder_log":
        name = nm.builder_log_file or "builder.log"
        if not name:
            raise ArtifactNotFound("builder_log_file not available")
        return name
    fname = nm.result_files.get(key)
    if not isinstance(fname, str) or not fname:
        raise ArtifactNotFound(f"unknown file key: {key!r}")
    return fname


def _list_download_keys(nm: NormalizedManifest) -> list[str]:
    keys: list[str] = []
    for k, v in sorted(nm.result_files.items()):
        if isinstance(v, str) and v:
            keys.append(k)
    if nm.log_file:
        keys.append("log")
    elif "solver.log" in {v for v in nm.result_files.values() if isinstance(v, str)}:
        keys.append("log")
    if nm.builder_log_file:
        keys.append("builder_log")
    keys.append("manifest")
    return keys


@runtime_checkable
class ArtifactStore(Protocol):
    """成果物の取得境界（remote/light 切替用）。"""

    def seed_manifest(self, manifest: Union[dict[str, Any], NormalizedManifest]) -> NormalizedManifest: ...

    def get_manifest(self, *, refresh: bool = False) -> NormalizedManifest: ...

    def fetch_bytes(
        self,
        name_or_filename: str,
        *,
        output_path: str | None = None,
        manifest: dict[str, Any] | None = None,
        use_cached_manifest: bool = True,
    ) -> bytes: ...

    def fetch_schema(self, *, refresh: bool = False) -> dict[str, Any]: ...

    def list_keys(self) -> list[str]: ...

    def clear_cache(self) -> None: ...


class HttpArtifactStore:
    """
    HTTP 経由の成果物ストア（manifest / schema キャッシュ付き）。

    ``ArtifactClient`` はこのクラスの別名（公開 API 互換）。
    """

    def __init__(
        self,
        base_url: str,
        artifact_dir: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.artifact_dir = artifact_dir
        self.api_key = api_key
        self.timeout = float(timeout)
        self._manifest: NormalizedManifest | None = None
        self._schema: dict[str, Any] | None = None

    def clear_cache(self) -> None:
        self._manifest = None
        self._schema = None

    def seed_manifest(self, manifest: Union[dict[str, Any], NormalizedManifest]) -> NormalizedManifest:
        if isinstance(manifest, NormalizedManifest):
            self._manifest = manifest
        else:
            self._manifest = NormalizedManifest.from_dict(manifest)
        return self._manifest

    def get_manifest(self, *, refresh: bool = False) -> NormalizedManifest:
        if self._manifest is None or refresh:
            self._manifest = fetch_normalized_manifest(
                self.base_url,
                self.artifact_dir,
                timeout=self.timeout,
                api_key=self.api_key,
            )
        return self._manifest

    def fetch_schema(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._schema is None or refresh:
            raw = self.fetch_bytes("schema", use_cached_manifest=True)
            self._schema = load_json_bytes(raw)
        return self._schema

    def get_schema(self, *, refresh: bool = False) -> dict[str, Any]:
        return self.fetch_schema(refresh=refresh)

    def list_keys(self) -> list[str]:
        return _list_download_keys(self.get_manifest())

    def fetch_bytes(
        self,
        name_or_filename: str,
        *,
        output_path: str | None = None,
        manifest: dict[str, Any] | None = None,
        use_cached_manifest: bool = True,
    ) -> bytes:
        if manifest is not None:
            nm = NormalizedManifest.from_dict(manifest)
        elif use_cached_manifest:
            nm = self.get_manifest()
        else:
            nm = self.get_manifest(refresh=True)
        key = nm.resolve_download_key(name_or_filename)
        data = download_by_key(
            self.base_url,
            self.artifact_dir,
            key,
            timeout=self.timeout,
            api_key=self.api_key,
        )
        if output_path is not None:
            with open(output_path, "wb") as f:
                f.write(data)
        return data

    def get_bytes(
        self,
        name_or_filename: str,
        *,
        output_path: str | None = None,
        manifest: dict[str, Any] | None = None,
        use_cached_manifest: bool = True,
    ) -> bytes:
        return self.fetch_bytes(
            name_or_filename,
            output_path=output_path,
            manifest=manifest,
            use_cached_manifest=use_cached_manifest,
        )

    def get_file(
        self,
        name_or_filename: str,
        output_path: str | None = None,
        *,
        index_spec: dict[str, Any] | None = None,
    ) -> Union[bytes, pd.DataFrame]:
        nm = self.get_manifest()
        key = nm.resolve_download_key(name_or_filename)
        data = download_by_key(
            self.base_url,
            self.artifact_dir,
            key,
            timeout=self.timeout,
            api_key=self.api_key,
        )
        if output_path is not None:
            with open(output_path, "wb") as f:
                f.write(data)

        result_files = nm.result_files
        bin_basename = result_files.get(key) if key in result_files else name_or_filename.split("/")[-1]
        if not isinstance(bin_basename, str):
            bin_basename = name_or_filename.split("/")[-1]

        if not bin_basename.endswith(".f32.bin"):
            return data

        series_name: str | None = None
        for k, v in result_files.items():
            if v == bin_basename:
                series_name = k
                break
        if series_name is None and key in result_files:
            series_name = key
        if series_name is None:
            raise ArtifactNotFound(f"manifest.json から {bin_basename} に対応する series 名が見つかりませんでした")

        schema = self.fetch_schema()
        if index_spec is None:
            index_spec = nm.index
        return decode_f32_series(
            data,
            schema,
            series_name,
            index_spec=index_spec,
            source_name=bin_basename,
        )

    def get_series_df(
        self,
        series_name: str,
        *,
        index_spec: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        nm = self.get_manifest()
        fname = nm.result_files.get(series_name)
        if not isinstance(fname, str) or not fname:
            raise ArtifactNotFound(f"series not in result_files: {series_name!r}")
        if not fname.endswith(".f32.bin"):
            raise ArtifactNotFound(f"series is not f32.bin: {series_name!r} -> {fname!r}")
        data = self.fetch_bytes(fname)
        schema = self.fetch_schema()
        if index_spec is None:
            index_spec = nm.index
        return decode_f32_series(
            data,
            schema,
            series_name,
            index_spec=index_spec,
            source_name=fname,
        )


class LocalArtifactStore:
    """ローカルディスク上の成果物ディレクトリを読むストア。"""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = artifact_path.resolve()
        if not self.artifact_path.is_dir():
            raise FileNotFoundError(f"artifact path is not a directory: {self.artifact_path}")
        self._manifest: NormalizedManifest | None = None
        self._schema: dict[str, Any] | None = None

    @classmethod
    def open(cls, work_root: Path, artifact_dir: str) -> "LocalArtifactStore":
        if "/" in artifact_dir or "\\" in artifact_dir or ".." in artifact_dir:
            raise ValueError("invalid artifact_dir")
        root = work_root.resolve()
        direct = (root / artifact_dir).resolve()
        if direct.is_dir() and root in direct.parents:
            return cls(direct)
        runs_candidate = root / "runs"
        if runs_candidate.is_dir():
            matches = [
                p.resolve()
                for p in runs_candidate.glob(f"*/{artifact_dir}")
                if p.is_dir() and root in p.resolve().parents
            ]
            if matches:
                return cls(max(matches, key=lambda p: p.stat().st_mtime))
        raise FileNotFoundError(f"artifact_dir not found under {root}: {artifact_dir!r}")

    def clear_cache(self) -> None:
        self._manifest = None
        self._schema = None

    def seed_manifest(self, manifest: Union[dict[str, Any], NormalizedManifest]) -> NormalizedManifest:
        if isinstance(manifest, NormalizedManifest):
            self._manifest = manifest
        else:
            self._manifest = NormalizedManifest.from_dict(manifest)
        return self._manifest

    def _load_manifest_from_disk(self) -> NormalizedManifest:
        manifest_path = self.artifact_path / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactNotFound(f"manifest.json not found: {manifest_path}")
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("manifest.json must be a JSON object")
        return NormalizedManifest.from_dict(raw)

    def get_manifest(self, *, refresh: bool = False) -> NormalizedManifest:
        if self._manifest is None or refresh:
            self._manifest = self._load_manifest_from_disk()
        return self._manifest

    def list_keys(self) -> list[str]:
        return _list_download_keys(self.get_manifest())

    def fetch_schema(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._schema is None or refresh:
            raw = self.fetch_bytes("schema", use_cached_manifest=True)
            self._schema = load_json_bytes(raw)
        return self._schema

    def fetch_bytes(
        self,
        name_or_filename: str,
        *,
        output_path: str | None = None,
        manifest: dict[str, Any] | None = None,
        use_cached_manifest: bool = True,
    ) -> bytes:
        if manifest is not None:
            nm = NormalizedManifest.from_dict(manifest)
        elif use_cached_manifest:
            nm = self.get_manifest()
        else:
            nm = self.get_manifest(refresh=True)
        key = nm.resolve_download_key(name_or_filename)
        filename = _filename_for_key(nm, key)
        file_path = (self.artifact_path / filename).resolve()
        if self.artifact_path not in file_path.parents and file_path != self.artifact_path:
            raise ArtifactNotFound(f"path escapes artifact dir: {filename!r}")
        if not file_path.is_file():
            raise ArtifactNotFound(f"artifact file not found: {file_path}")
        data = file_path.read_bytes()
        if output_path is not None:
            with open(output_path, "wb") as f:
                f.write(data)
        return data


__all__ = [
    "ArtifactStore",
    "HttpArtifactStore",
    "LocalArtifactStore",
]