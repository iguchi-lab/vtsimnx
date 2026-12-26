from __future__ import annotations

from typing import Any, Iterable
import copy
import re
import numpy as np
import pandas as pd

# ------------------------------
# 定数（区切り文字）
# ------------------------------
CHAIN_DELIMITER = "->"      # ノード連鎖の区切り
COMMENT_DELIMITER = "||"    # インラインコメントの区切り
COMPOUND_DELIMITER = "&&"   # 複合キー（AND条件）の区切り

_INT_RE   = re.compile(r'^[+-]?\d+\Z')
_FLOAT_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')


# ------------------------------
# ユーティリティ
# ------------------------------
def _split_key_and_comment(key: str) -> tuple[str, str]:
    k = key.strip()
    if COMMENT_DELIMITER in k:
        head, tail = k.split(COMMENT_DELIMITER, 1)
        return head.strip(), tail.strip()
    return k, ""


def _split_compound_key(key: str, delimiter: str = COMPOUND_DELIMITER) -> list[str]:
    k = key.strip()
    if delimiter in k:
        return [part.strip() for part in k.split(delimiter)]
    return [k]


def _expand_chain(key: str) -> list[str]:
    nodes = [n.strip() for n in key.split(CHAIN_DELIMITER)]
    if len(nodes) < 2:
        raise ValueError(f"連鎖の定義が短すぎます: '{key}'")
    segs: list[str] = []
    for i in range(len(nodes) - 1):
        left = nodes[i] if nodes[i] else "void"
        right = nodes[i + 1] if nodes[i + 1] else "void"
        segs.append(f"{left}{CHAIN_DELIMITER}{right}")
    return segs


def _normalize_timeseries_mapping(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, pd.Series):
            out[k] = v.tolist()
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


def _append_with_comment(base: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    merged = {**base, **overrides}
    return _normalize_timeseries_mapping(merged)


def series_summary_for_log(value: Any) -> str:
    """
    ログ用の時系列サマリ。配列は len / 先頭・末尾のみ表示する。
    heat_sources / moisture などで共通利用。
    """
    if isinstance(value, list):
        if not value:
            return "series[len=0]"
        return f"series[len={len(value)} first={value[0]} last={value[-1]}]"
    return f"scalar[{value}]"


def normalize_number_or_series(value: Any, *, error_prefix: str) -> Any:
    """
    number または array<number> に正規化する。
    numpy/pandas 等は list へ直し、配列要素とスカラーは float にする。
    """
    from .validate_common import ConfigFileError

    v = convert_to_json_compatible(value)
    if isinstance(v, (list, tuple, np.ndarray)):
        out: list[float] = []
        for x in list(v):
            try:
                out.append(float(x))
            except Exception as cause:
                raise ConfigFileError(
                    f"{error_prefix} must be number or array<number>, got element {x!r}"
                ) from cause
        return out
    try:
        return float(v)
    except Exception as cause:
        raise ConfigFileError(f"{error_prefix} must be number or array<number>, got {value!r}") from cause


def convert_numeric_values(
    obj: Any,
    *,
    bool_keys: Iterable[str] | None = None,
    _parent_key: str | None = None,
) -> Any:
    bool_keys_set = set(bool_keys or ())

    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            converted = convert_numeric_values(v, bool_keys=bool_keys_set, _parent_key=str(k))
            if (
                str(k) in bool_keys_set
                and isinstance(converted, (int, np.integer))
                and converted in (0, 1)
            ):
                out[k] = bool(converted)
            else:
                out[k] = converted
        return out

    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return obj
        converted = [convert_numeric_values(x, bool_keys=bool_keys_set, _parent_key=_parent_key) for x in obj]
        if all(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))
               for x in converted):
            return np.array(converted)
        return converted if isinstance(obj, list) else tuple(converted)

    if isinstance(obj, str):
        s = obj.strip()
        if _INT_RE.match(s):
            return int(s)
        if _FLOAT_RE.match(s):
            return float(s)
        return obj

    if isinstance(obj, (bool, np.bool_)):
        return obj

    if isinstance(obj, (int, float, np.integer, np.floating)):
        return obj

    return obj


# 厳密な型一致で「すでに JSON 互換」とみなせるスカラー型（np.float64 などの派生型は含めない）。
_JSON_PRIMITIVE_TYPES = frozenset({float, int, str, bool, type(None)})


def _is_flat_json_primitives(seq: list | tuple) -> bool:
    """seq の全要素が厳密に JSON プリミティブ型なら True（C 速度の型走査）。"""
    return set(map(type, seq)) <= _JSON_PRIMITIVE_TYPES


def convert_to_json_compatible(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: convert_to_json_compatible(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        # 時系列のようにすでに JSON 互換な float/int の平坦リストは要素ごとの再帰を省く。
        if _is_flat_json_primitives(obj):
            return list(obj)
        return [convert_to_json_compatible(x) for x in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    else:
        return obj


def fast_deepcopy(obj: Any, _memo: dict[int, Any] | None = None) -> Any:
    """
    `copy.deepcopy` 互換のディープコピー（共有参照も memo で保持）。
    素の dict / list は直接複製し、JSON プリミティブだけの平坦リスト（時系列）は
    要素ごとの再帰なしでスライスコピーする。その他の型は `copy.deepcopy` に委譲する。
    """
    memo: dict[int, Any] = {} if _memo is None else _memo
    t = type(obj)
    if t in _JSON_PRIMITIVE_TYPES:
        return obj
    key = id(obj)
    hit = memo.get(key)
    if hit is not None:
        return hit
    if t is dict:
        out_d: dict[Any, Any] = {}
        memo[key] = out_d
        for k, v in obj.items():
            out_d[fast_deepcopy(k, memo)] = fast_deepcopy(v, memo)
        return out_d
    if t is list:
        if _is_flat_json_primitives(obj):
            out_l = obj[:]
            memo[key] = out_l
            return out_l
        out_l = []
        memo[key] = out_l
        out_l.extend(fast_deepcopy(x, memo) for x in obj)
        return out_l
    return copy.deepcopy(obj, memo)


def ensure_timeseries(value, length: int):
    """
    時系列を sim length に正規化する。

    - スカラー / 0次元 ndarray: length まで展開
    - 長さ 1 の配列: length まで展開
    - 長さ length: そのまま
    - それ以外（空・不一致長）: ValueError
    """
    if length <= 0:
        raise ValueError(f"ensure_timeseries: length must be positive, got {length}")

    if isinstance(value, np.ndarray) and value.ndim == 0:
        return [value.item()] * length

    if isinstance(value, (list, tuple, np.ndarray)):
        seq = list(value)
        n = len(seq)
        if n == length:
            return seq
        if n == 1:
            return [seq[0]] * length
        raise ValueError(
            f"timeseries length mismatch: got {n}, expected {length} (or 1 to broadcast)"
        )

    return [value] * length


def _is_sequence_like(value) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, (list, tuple))


def _coerce_series_element(value, element_type: str):
    """時系列要素を number / bool に強制する。文字列数値や int-as-bool は拒否。"""
    if element_type == "number":
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"timeseries element must be a number, got bool {value!r}")
        if isinstance(value, (int, float, np.integer, np.floating)):
            out = float(value)
            if not np.isfinite(out):
                raise ValueError(f"timeseries element must be finite, got {value!r}")
            return out
        raise ValueError(f"timeseries element must be a number, got {type(value).__name__}: {value!r}")

    if element_type == "bool":
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        raise ValueError(f"timeseries element must be bool, got {type(value).__name__}: {value!r}")

    raise ValueError(f"unsupported element_type={element_type!r}")


_NUMBER_SCALAR_TYPES = (int, float, np.integer, np.floating)
_BOOL_SCALAR_TYPES = (bool, np.bool_)


def _coerce_series_values(seq: list, element_type: str | None) -> list:
    """
    時系列要素を number(float) / bool に強制する。

    型が揃っている通常ケースは numpy でまとめて変換・有限性検査し、
    それ以外（不正な型・非有限値）は要素ごとの検査にフォールバックして同じエラーを出す。
    """
    if element_type is None:
        return seq

    if len(seq) > 0 and element_type in ("number", "bool"):
        types = set(map(type, seq))
        if element_type == "number":
            if not any(issubclass(t, _BOOL_SCALAR_TYPES) for t in types) and all(
                issubclass(t, _NUMBER_SCALAR_TYPES) for t in types
            ):
                try:
                    arr = np.asarray(seq, dtype=np.float64)
                except (OverflowError, TypeError, ValueError):
                    arr = None
                if arr is not None and bool(np.isfinite(arr).all()):
                    return arr.tolist()
        else:
            if all(issubclass(t, _BOOL_SCALAR_TYPES) for t in types):
                return [bool(x) for x in seq]

    return [_coerce_series_element(x, element_type) for x in seq]


def normalize_optional_series(
    obj: dict,
    field: str,
    *,
    length: int,
    default=None,
    fill_if_missing: bool = False,
    expand_scalars: bool = True,
    element_type: str | None = None,
) -> None:
    """
    obj[field] を時系列長 length に正規化する（破壊的）。

    - 欠落時: fill_if_missing なら default を length 展開
    - 存在時: ensure_timeseries で正規化
    - expand_scalars=False: スカラー（非シーケンス）はそのまま残す（巨大化回避用）
    - element_type: "number" | "bool" | None（要素型検査）
    """
    if field not in obj or obj[field] is None:
        if fill_if_missing:
            seq = ensure_timeseries(default, length)
            obj[field] = _coerce_series_values(seq, element_type)
        return

    value = obj[field]
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
        if expand_scalars:
            seq = ensure_timeseries(value, length)
            obj[field] = _coerce_series_values(seq, element_type)
        else:
            obj[field] = _coerce_series_element(value, element_type) if element_type else value
        return

    if not expand_scalars and not _is_sequence_like(value):
        if element_type is not None:
            obj[field] = _coerce_series_element(value, element_type)
        return

    seq = ensure_timeseries(value, length)
    obj[field] = _coerce_series_values(seq, element_type)



