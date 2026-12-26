"""HTTP API 認証（run_calc / artifacts 共用）。"""
from __future__ import annotations

import os


API_KEY_HEADER = "X-API-Key"


def resolve_api_key(api_key: str | None) -> str | None:
    """明示キーがあればそれを使い、None のときだけ環境変数 VTSIMNX_API_KEY を読む。"""
    if api_key is not None:
        key = api_key.strip()
        return key or None
    env_key = os.getenv("VTSIMNX_API_KEY", "").strip()
    return env_key or None


def api_key_headers(api_key: str | None) -> dict[str, str]:
    key = (api_key or "").strip()
    if not key:
        return {}
    return {API_KEY_HEADER: key}


__all__ = ["API_KEY_HEADER", "api_key_headers", "resolve_api_key"]
