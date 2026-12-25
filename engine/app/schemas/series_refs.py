"""raw_config の時系列の共有。

同じ時系列を多くの面や枝で使うとき、`series` に名前を付けて一度だけ書き、
使う場所には `{"$series": "名前"}` と書ける。スキーマ検証の前に配列へ戻すので、
builder から先の処理と計算結果は、配列を直接書いた場合と同じになる。
"""
from __future__ import annotations

from typing import Any

SERIES_SECTION = "series"
SERIES_REF_KEY = "$series"
# クライアントが /version で確認する機能名
SERIES_REF_FEATURE = "series_refs"
# 展開後の値の総数の上限。小さな本文から巨大な入力を作れないようにする（標準住宅の年間入力は約320万）
MAX_EXPANDED_VALUES = 50_000_000


def resolve_series_refs(config: dict[str, Any]) -> dict[str, Any]:
    """参照を配列へ戻した新しい dict を返す。`series` が無ければ入力をそのまま返す。"""
    if config.get(SERIES_SECTION) is None:
        return config
    series = config[SERIES_SECTION]
    if not isinstance(series, dict) or not all(isinstance(v, list) for v in series.values()):
        raise ValueError("series は {名前: 配列} の形で指定してください")
    expanded = 0

    def resolve(value: Any, path: str) -> Any:
        nonlocal expanded
        if isinstance(value, dict):
            if value.keys() != {SERIES_REF_KEY}:
                return {k: resolve(v, f"{path}.{k}") for k, v in value.items()}
            name = value[SERIES_REF_KEY]
            if not isinstance(name, str) or name not in series:
                raise ValueError(f"{path}: series に {name!r} がありません")
            expanded += len(series[name])
            if expanded > MAX_EXPANDED_VALUES:
                raise ValueError(f"series の展開後の値の数が上限（{MAX_EXPANDED_VALUES}）を超えました")
            # 後の処理が一方の配列を書き換えても、ほかの参照先へ影響しないように複製する
            return list(series[name])
        # 時系列は数値だけなので、要素が入れ子の配列だけをたどる
        if isinstance(value, list) and value and isinstance(value[0], (dict, list)):
            return [resolve(v, f"{path}[{i}]") for i, v in enumerate(value)]
        return value

    return {k: resolve(v, k) for k, v in config.items() if k != SERIES_SECTION}


__all__ = ["SERIES_REF_FEATURE", "resolve_series_refs"]
