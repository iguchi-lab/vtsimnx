"""空調・熱交換換気で共通の PQ ファン指定。"""
from __future__ import annotations

from typing import Any

FAN_PQ_KEYS = ("p_max", "p1", "q1", "q_max")
DEFAULT_CONNECTOR_AREA = 0.05
DEFAULT_CONNECTOR_K = 1.0


def fan_pq_params(block: dict[str, Any] | None, *, label: str) -> dict[str, float] | None:
    """定格 PQ が揃っていれば返す。一部だけならエラー。無ければ固定風量。"""
    if not isinstance(block, dict):
        return None
    present = [key for key in FAN_PQ_KEYS if block.get(key) is not None]
    if not present:
        return None
    missing = [key for key in FAN_PQ_KEYS if block.get(key) is None]
    if missing:
        raise ValueError(
            f"{label}: PQ を使うときは {FAN_PQ_KEYS} をすべて指定してください"
            f"（不足: {', '.join(missing)}）"
        )
    return {key: float(block[key]) for key in FAN_PQ_KEYS}
