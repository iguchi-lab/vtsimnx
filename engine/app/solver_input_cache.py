"""InputCache: solver 入力 JSON の書き出しと内容ハッシュキャッシュ（Issue #166 / M2）。"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any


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
) -> None:
    """
    solver 入力 JSON を書き出す。
    - デフォルトは compact（indent なし）でサイズと parse 時間を削減
    - pretty はデバッグ用（KEEP_RUN_FILES と併用されがち）
    """
    with path.open("w", encoding="utf-8") as f:
        if pretty:
            json.dump(input_data, f, ensure_ascii=False, indent=2, sort_keys=sort_keys)
        else:
            json.dump(input_data, f, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)


def get_cached_input_path(
    work_dir: Path,
    input_data: dict[str, Any],
    *,
    pretty: bool,
) -> Path:
    """
    入力 JSON の内容に基づいてキャッシュファイルを返す（無ければ作成）。
    ハッシュは json.dump の出力バイト列（UTF-8）に対して計算する。
    """
    cache_dir = work_dir / "cache_inputs"
    cache_dir.mkdir(parents=True, exist_ok=True)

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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
