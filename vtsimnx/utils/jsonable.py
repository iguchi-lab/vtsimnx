from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def _is_nan_or_inf(x: float) -> bool:
    return math.isnan(x) or math.isinf(x)


def _float_to_jsonable(value: float, path: str, *, allow_nan_as_none: bool) -> Any:
    """
    浮動小数を JSON 互換にする。

    - 配列・Series 内の NaN/Inf: None（欠損として送る）
    - スカラー（dict の葉など）の NaN/Inf: ValueError（未指定と区別できないため拒否）
    """
    if not _is_nan_or_inf(value):
        return value
    if allow_nan_as_none:
        return None
    kind = "NaN" if math.isnan(value) else "Inf"
    raise ValueError(f"to_jsonable: {kind} は許可されていません: {path}")


def _is_finite_float_list(values: list[Any]) -> bool:
    """要素がすべて Python の有限な float なら True。年間の時系列を1要素ずつ変換しないための判定。"""
    # 有限値の和が溢れたときも False になるが、通常の変換へ回るだけで結果は変わらない。
    return set(map(type, values)) == {float} and math.isfinite(sum(values))


def to_jsonable(obj: Any, *, _path: str = "$", _allow_nan_as_none: bool = False) -> Any:
    """
    JSON化できない型（pandas/numpy 等）を、JSON互換の型へ再帰変換する。

    - pd.Series -> list
    - pd.DataFrame -> dict[str, list]
    - numpy scalar/ndarray -> python scalar / list
    - Timestamp/datetime/date -> ISO文字列
    - NaT / 配列内の NaN/Inf -> None
    - スカラーの NaN/Inf -> ValueError（キー位置付き）
    """
    # None / bool / int / str はそのまま
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj

    # float
    if isinstance(obj, float):
        return _float_to_jsonable(obj, _path, allow_nan_as_none=_allow_nan_as_none)

    if obj is pd.NaT:
        return None

    # datetime/date
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()

    # pathlib.Path
    if isinstance(obj, Path):
        return str(obj)

    # pandas
    if isinstance(obj, (pd.Series, pd.Index)):
        return to_jsonable(obj.tolist(), _path=_path, _allow_nan_as_none=True)

    if isinstance(obj, pd.DataFrame):
        # orient="list" で列->配列の形にしてから再帰変換
        as_dict = obj.to_dict(orient="list")
        out_df: dict[str, Any] = {}
        for k, vals in as_dict.items():
            key = str(k)
            col_path = f"{_path}.{key}"
            out_df[key] = to_jsonable(vals, _path=col_path, _allow_nan_as_none=True)
        return out_df

    # numpy（依存は環境によっては optional の可能性があるので遅延import）
    try:
        import numpy as np  # type: ignore

        if isinstance(obj, np.generic):
            return to_jsonable(obj.item(), _path=_path, _allow_nan_as_none=_allow_nan_as_none)

        if isinstance(obj, np.ndarray):
            return to_jsonable(obj.tolist(), _path=_path, _allow_nan_as_none=True)
    except ImportError:
        pass

    # dict / list / tuple
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = str(k)
            # dict の葉にあるスカラー NaN は拒否する
            out[key] = to_jsonable(v, _path=f"{_path}.{key}", _allow_nan_as_none=False)
        return out

    if isinstance(obj, (list, tuple)):
        if type(obj) is list and _is_finite_float_list(obj):
            return obj.copy()
        return [
            to_jsonable(v, _path=f"{_path}[{i}]", _allow_nan_as_none=True)
            for i, v in enumerate(obj)
        ]

    # pandas の NaT などスカラ判定の最後の砦
    try:
        if pd.isna(obj):  # type: ignore[arg-type]
            if _allow_nan_as_none:
                return None
            # float NaN は isinstance(float) で先に処理済み。ここは稀な欠損スカラ。
            raise ValueError(f"to_jsonable: 欠損スカラーは許可されていません: {_path}")
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("to_jsonable:"):
            raise
        pass

    raise TypeError(f"to_jsonable: JSONに変換できない型です: {type(obj).__name__} ({_path})")


__all__ = ["to_jsonable"]
