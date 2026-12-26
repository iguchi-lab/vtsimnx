"""計算結果の系列 DataFrame 復元（取得・助走除去・日時の付け直し）。"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd

from vtsimnx.artifacts import decode_f32_series
from vtsimnx.artifacts._decode import apply_time_index
from vtsimnx.artifacts.store import ArtifactStore
from vtsimnx.run_calc._index import (
    _index_spec_from_config,
    _pick_index_spec,
    _warmup_skip_rows,
)
from vtsimnx.run_calc._response import _output_block


def _schema_was_cached(store: ArtifactStore) -> bool:
    checker = getattr(store, "schema_is_cached", None)
    return bool(checker()) if callable(checker) else False


def load_series_dataframe(
    store: ArtifactStore,
    *,
    series_name: str,
    filename: str,
    output: dict[str, Any],
    config: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """ストアから系列を読み、評価期間の DataFrame と取得時間を返す。"""
    t0 = time.perf_counter()

    t_schema0 = time.perf_counter()
    schema_was_cached = _schema_was_cached(store)
    schema = store.fetch_schema()
    t_schema1 = time.perf_counter()
    schema_fetch_ms = 0.0 if schema_was_cached else (t_schema1 - t_schema0) * 1000.0

    length = schema.get("length")
    if not isinstance(length, int):
        raise TypeError(f"schema.json length が不正です: {length!r}")

    index_spec = _pick_index_spec(output, config, expected_length=length)

    t_bin0 = time.perf_counter()
    data = store.fetch_bytes(filename)
    t_bin1 = time.perf_counter()

    df = decode_f32_series(
        data,
        schema,
        series_name,
        index_spec=index_spec,
        source_name=filename,
    )
    server_warmup = _output_block(output).get("warmup")
    if isinstance(server_warmup, dict):
        skip = _warmup_skip_rows({"simulation": {"warmup": server_warmup}}, length)
    else:
        skip = _warmup_skip_rows(config, length)
    if skip:
        df = df.iloc[skip:].copy()
        eval_spec = _index_spec_from_config(config)
        if eval_spec is not None:
            apply_time_index(df, eval_spec, expected_length=int(df.shape[0]))
        else:
            idx = (config or {}).get("simulation", {}).get("index")
            if hasattr(idx, "__len__") and len(idx) == len(df):
                df.index = idx
    t_df = time.perf_counter()
    t_end = time.perf_counter()
    profile = {
        "total_ms": (t_end - t0) * 1000.0,
        "schema_fetch_ms": schema_fetch_ms,
        "bin_download_ms": (t_bin1 - t_bin0) * 1000.0,
        "dataframe_build_ms": (t_df - t_bin1) * 1000.0,
        "bytes": len(data),
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
    }
    return df, profile
