"""送信する config の中で繰り返し現れる時系列を、一度だけ書く形にまとめる。"""
from __future__ import annotations

from array import array
from typing import Any

import requests

from vtsimnx._http_auth import api_key_headers

SERIES_SECTION = "series"
SERIES_REF_KEY = "$series"
SERIES_REF_FEATURE = "series_refs"
# これより短い配列は、参照にしても小さくならない
_MIN_LENGTH = 16


def _content_key(value: Any) -> bytes | None:
    """まとめる対象（float だけの長い配列）なら内容をビット単位で表すキー、それ以外は None。"""
    if type(value) is not list or len(value) < _MIN_LENGTH or set(map(type, value)) != {float}:
        return None
    return array("d", value).tobytes()


def share_repeated_series(config: dict[str, Any]) -> dict[str, Any] | None:
    """2回以上現れる時系列を `series` へ移した dict を返す。まとめるものが無ければ None。

    config は to_jsonable を通した JSON 互換の dict とし、変更しない。
    """
    if SERIES_SECTION in config:
        return None
    count: dict[bytes, int] = {}

    def index(value: Any) -> Any:
        """配列をキーに置き換えた写しを作り、出現回数を数える。"""
        if isinstance(value, dict):
            return {k: index(v) for k, v in value.items()}
        key = _content_key(value)
        if key is not None:
            count[key] = count.get(key, 0) + 1
            return _Found(key, value)
        if isinstance(value, list) and value and isinstance(value[0], (dict, list)):
            return [index(v) for v in value]
        return value

    names: dict[bytes, str] = {}
    series: dict[str, list[float]] = {}

    def build(value: Any) -> Any:
        if isinstance(value, _Found):
            if count[value.key] < 2:
                return value.values
            if value.key not in names:
                names[value.key] = f"s{len(names)}"
                series[names[value.key]] = value.values
            return {SERIES_REF_KEY: names[value.key]}
        if isinstance(value, dict):
            return {k: build(v) for k, v in value.items()}
        if isinstance(value, list) and value and isinstance(value[0], (dict, list, _Found)):
            return [build(v) for v in value]
        return value

    shared = build(index(config))
    return {SERIES_SECTION: series, **shared} if series else None


class _Found:
    __slots__ = ("key", "values")

    def __init__(self, key: bytes, values: list[float]) -> None:
        self.key = key
        self.values = values


def server_accepts_series_refs(base_url: str, api_key: str | None) -> bool:
    """接続先が参照を読めるか。確認できなければ False とし、従来の形で送る。"""
    try:
        resp = requests.get(base_url.rstrip("/") + "/version", headers=api_key_headers(api_key), timeout=10.0)
        body = resp.json() if resp.status_code == 200 else {}
    except (requests.RequestException, ValueError):
        return False
    features = body.get("input_features") if isinstance(body, dict) else None
    return isinstance(features, list) and SERIES_REF_FEATURE in features
