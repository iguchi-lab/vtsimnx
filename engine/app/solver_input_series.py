"""ソルバ入力の時系列を float64 バイナリに分離する（Issue #203）。

入力 JSON の時系列（ノード・枝の 8760 点配列など）を、JSON の横に置く
float64 リトルエンディアンの連続配列ファイルへ移し、JSON には
`{"$series": k}` というプレースホルダとメタデータ（`input_series`）だけを残す。

- 既定の形式。`VTSIMNX_INPUT_SERIES=json` で全 JSON 入力に戻せる。
- 値は Python の float をそのまま float64 で書くので、JSON 経由（repr → strtod）と
  ビット単位で同じ値がソルバに渡る。
- JSON のままだとソルバがエラーにする配列（bool・非有限値・数値以外を含む）は
  変換せず JSON に残し、エラー挙動を変えない。

形式の正本: docs/records/solver_input_binary_series_2026-12-14.md
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

INPUT_SERIES_KEY = "input_series"
INPUT_SERIES_FORMAT = "vtsimnx.input_series"
INPUT_SERIES_VERSION = 1
SERIES_PLACEHOLDER_KEY = "$series"
SERIES_FILE_SUFFIX = ".series.f64.bin"

# 時系列として扱うフィールド（ソルバが readScalarOrSeries で読むもの）
SERIES_FIELDS: dict[str, tuple[str, ...]] = {
    "nodes": ("p", "t", "x", "c", "beta", "w", "pre_temp", "pre_rh"),
    "ventilation_branches": ("vol", "humidity_generation", "dust_generation"),
    "thermal_branches": ("heat_generation",),
}

# これより短い配列は JSON のほうが小さいので残す
DEFAULT_MIN_LENGTH = 16

_MAX_EXACT_INT = 2**53
_LITTLE_F64 = np.dtype("<f8")


@dataclass(frozen=True)
class SplitResult:
    """split_input_series の結果。config は入力を共有する浅いコピー。"""

    config: dict[str, Any]
    chunks: list[bytes]
    n_arrays: int
    n_values: int
    n_replaced: int


def series_path_for(json_path: Path) -> Path:
    """入力 JSON に対応する系列ファイル（`<stem>.series.f64.bin`）。"""
    return json_path.with_name(json_path.stem + SERIES_FILE_SUFFIX)


def _to_f64_bytes(value: Any, min_length: int) -> bytes | None:
    if not isinstance(value, list) or len(value) < min_length:
        return None
    types = set(map(type, value))
    if not types or any(t is bool or not issubclass(t, (int, float)) for t in types):
        return None
    try:
        arr = np.asarray(value, dtype=_LITTLE_F64)
    except (OverflowError, ValueError, TypeError):
        return None
    if arr.ndim != 1 or not np.isfinite(arr).all():
        return None
    if any(issubclass(t, int) for t in types):
        if any(abs(v) >= _MAX_EXACT_INT for v in value if isinstance(v, int)):
            return None
    return arr.tobytes()


def split_input_series(
    input_data: dict[str, Any],
    *,
    min_length: int = DEFAULT_MIN_LENGTH,
) -> SplitResult:
    """時系列を float64 バイト列へ分離し、プレースホルダ入りの JSON 辞書を返す。

    入力辞書は変更しない。同じ内容の配列は 1 本にまとめる。
    """
    if INPUT_SERIES_KEY in input_data:
        raise ValueError(f"input already contains '{INPUT_SERIES_KEY}'")

    slim = dict(input_data)
    chunks: list[bytes] = []
    arrays: list[list[int]] = []
    index_by_content: dict[bytes, int] = {}
    n_values = 0
    n_replaced = 0

    for section, fields in SERIES_FIELDS.items():
        items = input_data.get(section)
        if not isinstance(items, list):
            continue
        new_items: list[Any] | None = None
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            replaced: dict[str, Any] | None = None
            for field in fields:
                blob = _to_f64_bytes(item.get(field), min_length)
                if blob is None:
                    continue
                k = index_by_content.get(blob)
                if k is None:
                    k = len(arrays)
                    length = len(blob) // 8
                    arrays.append([n_values, length])
                    chunks.append(blob)
                    index_by_content[blob] = k
                    n_values += length
                if replaced is None:
                    replaced = dict(item)
                replaced[field] = {SERIES_PLACEHOLDER_KEY: k}
                n_replaced += 1
            if replaced is not None:
                if new_items is None:
                    new_items = list(items)
                new_items[i] = replaced
        if new_items is not None:
            slim[section] = new_items

    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    slim[INPUT_SERIES_KEY] = {
        "format": INPUT_SERIES_FORMAT,
        "version": INPUT_SERIES_VERSION,
        "dtype": "float64",
        "byte_order": "little",
        "values": n_values,
        "sha256": digest.hexdigest(),
        "arrays": arrays,
    }
    return SplitResult(
        config=slim,
        chunks=chunks,
        n_arrays=len(arrays),
        n_values=n_values,
        n_replaced=n_replaced,
    )


def write_series_file(path: Path, chunks: Iterable[bytes]) -> None:
    with path.open("wb") as f:
        for chunk in chunks:
            f.write(chunk)


def _dump_json(config: dict[str, Any], f, *, pretty: bool, sort_keys: bool) -> None:
    if pretty:
        json.dump(config, f, ensure_ascii=False, indent=2, sort_keys=sort_keys)
    else:
        json.dump(config, f, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)


def write_input_with_binary_series(
    input_data: dict[str, Any],
    *,
    path: Path,
    pretty: bool,
    sort_keys: bool,
    min_length: int = DEFAULT_MIN_LENGTH,
) -> Path:
    """slim JSON を path に、系列を series_path_for(path) に書く。系列ファイルのパスを返す。"""
    split = split_input_series(input_data, min_length=min_length)
    series_path = series_path_for(path)
    write_series_file(series_path, split.chunks)
    with path.open("w", encoding="utf-8") as f:
        _dump_json(split.config, f, pretty=pretty, sort_keys=sort_keys)
    return series_path


def load_series_file(path: Path, expected_values: int | None = None) -> np.ndarray:
    data = np.fromfile(path, dtype=_LITTLE_F64)
    if expected_values is not None and data.size != expected_values:
        raise ValueError(
            f"{path.name}: expected {expected_values} float64 values, found {data.size}"
        )
    return data


def expand_input_series(config: dict[str, Any], series: np.ndarray) -> dict[str, Any]:
    """split_input_series の逆変換（検証・デバッグ用）。全 JSON の辞書を返す。"""
    meta = config.get(INPUT_SERIES_KEY)
    if not isinstance(meta, dict):
        return config
    arrays = meta["arrays"]
    out = {k: v for k, v in config.items() if k != INPUT_SERIES_KEY}
    for section in SERIES_FIELDS:
        items = config.get(section)
        if not isinstance(items, list):
            continue
        new_items = []
        for item in items:
            if isinstance(item, dict) and any(
                isinstance(v, dict) and SERIES_PLACEHOLDER_KEY in v for v in item.values()
            ):
                item = dict(item)
                for key, v in item.items():
                    if isinstance(v, dict) and SERIES_PLACEHOLDER_KEY in v:
                        offset, length = arrays[int(v[SERIES_PLACEHOLDER_KEY])]
                        item[key] = series[offset : offset + length].tolist()
            new_items.append(item)
        out[section] = new_items
    return out


def read_input_with_binary_series(json_path: Path) -> dict[str, Any]:
    """slim JSON + 系列ファイルを読み、全 JSON の辞書に戻す。"""
    config = json.loads(json_path.read_text(encoding="utf-8"))
    meta = config.get(INPUT_SERIES_KEY)
    if not isinstance(meta, dict):
        return config
    name = meta.get("file") or series_path_for(json_path).name
    series = load_series_file(json_path.parent / name, int(meta["values"]))
    return expand_input_series(config, series)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_split = sub.add_parser("split", help="全 JSON 入力 → slim JSON + <stem>.series.f64.bin")
    p_split.add_argument("input", type=Path)
    p_split.add_argument("output", type=Path)
    p_split.add_argument("--min-length", type=int, default=DEFAULT_MIN_LENGTH)
    p_expand = sub.add_parser("expand", help="slim JSON + 系列ファイル → 全 JSON 入力")
    p_expand.add_argument("input", type=Path)
    p_expand.add_argument("output", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "split":
        data = json.loads(args.input.read_text(encoding="utf-8"))
        series_path = write_input_with_binary_series(
            data, path=args.output, pretty=False, sort_keys=False, min_length=args.min_length
        )
        print(f"wrote {args.output} and {series_path}", file=sys.stderr)
    else:
        data = read_input_with_binary_series(args.input)
        with args.output.open("w", encoding="utf-8") as f:
            _dump_json(data, f, pretty=False, sort_keys=False)
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
