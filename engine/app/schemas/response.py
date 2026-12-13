"""API レスポンスモデル。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SimulationResponse(BaseModel):
    """
    ソルバの計算結果を表すデータモデル。

    - result: ソルバから返却される任意の JSON 互換オブジェクト
    """

    result: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    warning_details: list[dict[str, Any]] = Field(default_factory=list)


class Issue(BaseModel):
    """検査・展開 API の統一指摘。path は JSON ポインタに近い配列。"""

    code: str
    message: str
    path: list[Any] = Field(default_factory=list)
    severity: Literal["error", "warning"] = "warning"
    hint: str | None = None


class ValidateResponse(BaseModel):
    ok: bool
    issues: list[Issue] = Field(default_factory=list)


class BuildStats(BaseModel):
    nodes: int
    thermal_branches: int
    ventilation_branches: int


class BuildResponse(BaseModel):
    ok: bool
    issues: list[Issue] = Field(default_factory=list)
    stats: BuildStats | None = None
    config: dict[str, Any] | None = None
