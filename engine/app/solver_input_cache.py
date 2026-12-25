"""InputCache: solver 入力 JSON の書き出しと内容ハッシュキャッシュ（Issue #166 / M2）。"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from app.solver_input_series import (
    series_path_for,
    split_input_series,
    write_input_with_binary_series,
    write_series_file,
)


class _HashingWriter:
    """json.dump の出力をファイルへ書きつつ sha256 も計算する（全体をメモリに載せない）。"""

    def __init__(self, f, h: hashlib._Hash):
        self._f = f
        self._h = h

    def write(self, s: str) -> int:
        b = s.encode("utf-8")
        self._h.update(b)
        return self._f.write(s)

    def flush(self) -> None:
        return self._f.flush()


def write_input_json(
    input_data: dict[str, Any],
    *,
    path: Path,
    pretty: bool,
    sort_keys: bool,
    binary_series: bool = False,
) -> None:
    """
    solver 入力 JSON を書き出す。
    - デフォルトは compact（indent なし）でサイズと parse 時間を削減
    - pretty はデバッグ用（KEEP_RUN_FILES と併用されがち）
    - binary_series=True で時系列を `<stem>.series.f64.bin` に分離する（Issue #203）
    """
    if binary_series:
        write_input_with_binary_series(input_data, path=path, pretty=pretty, sort_keys=sort_keys)
        return
    with path.open("w", encoding="utf-8") as f:
        if pretty:
            json.dump(input_data, f, ensure_ascii=False, indent=2, sort_keys=sort_keys)
        else:
            # json.dump は Python 実装で1要素ずつ書くため、大きな入力では dumps より数倍遅い
            f.write(json.dumps(input_data, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys))


def get_cached_input_path(
    work_dir: Path,
    input_data: dict[str, Any],
    *,
    pretty: bool,
    binary_series: bool = False,
) -> Path:
    """
    入力 JSON の内容に基づいてキャッシュファイルを返す（無ければ作成）。
    ハッシュは json.dump の出力バイト列（UTF-8）に対して計算する。
    binary_series=True のときは slim JSON（系列の sha256 を含む）をハッシュし、
    系列は `<digest>.series.f64.bin` に置く。
    """
    cache_dir = work_dir / "cache_inputs"
    cache_dir.mkdir(parents=True, exist_ok=True)

    series_chunks: list[bytes] | None = None
    if binary_series:
        split = split_input_series(input_data)
        input_data = split.config
        series_chunks = split.chunks

    h = hashlib.sha256()
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=str(work_dir),
        delete=False,
        prefix="input.cache.tmp.",
        suffix=".json",
    ) as tf:
        tmp_path = Path(tf.name)
        hw = _HashingWriter(tf, h)
        if pretty:
            json.dump(input_data, hw, ensure_ascii=False, indent=2, sort_keys=True)
        else:
            json.dump(input_data, hw, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        tf.write("\n")
        tf.flush()

    digest = h.hexdigest()
    cached = cache_dir / f"{digest}.json"
    if series_chunks is not None:
        _ensure_cached_series(series_path_for(cached), series_chunks)

    try:
        if cached.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
            return cached
        tmp_path.replace(cached)
        return cached
    finally:
        if tmp_path.exists() and cached.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def _ensure_cached_series(series_path: Path, chunks: list[bytes]) -> None:
    # JSON より先に置く（JSON があれば系列もある状態を保つ）。TTL 掃除で系列だけ消えた場合も書き直す。
    if series_path.exists():
        return
    with tempfile.NamedTemporaryFile(
        "wb", dir=str(series_path.parent), delete=False, prefix=series_path.name + ".tmp."
    ) as tf:
        tmp = Path(tf.name)
    try:
        write_series_file(tmp, chunks)
        tmp.replace(series_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
