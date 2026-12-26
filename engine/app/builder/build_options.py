"""builder オプションの解決（関数引数 / builder JSON / トップレベル / 既定値）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from app.wall_model import check_wall_fields


_BOOL_FLAGS_DEFAULT_TRUE = (
    "add_surface",
    "add_aircon",
    "add_heat_recovery_vent",
    "add_capacity",
    "add_moisture_capacity",
    "add_surface_solar",
    "add_surface_nocturnal",
    "add_surface_radiation",
)

_BOOL_FLAGS_DEFAULT_FALSE = (
    "add_surface_radiation_exclude_glass",
)

_DEFAULT_SURFACE_LAYER_METHOD = "rc"


def _pick_bool(obj: dict[str, Any], name: str) -> bool | None:
    v = obj.get(name)
    return v if isinstance(v, bool) else None


def _pick_str(obj: dict[str, Any], name: str) -> str | None:
    v = obj.get(name)
    return v if isinstance(v, str) and v else None


def reject_removed_response_options(
    response_method: str | None,
    response_terms: int | None,
    *,
    replacement: str,
) -> None:
    """削除済みの応答係数オプションを拒否する。replacement は案内する現行キー名。"""
    if response_method is not None or response_terms is not None:
        raise ValueError(
            f"response_method and response_terms were removed. Use {replacement}='rc'."
        )


@dataclass(frozen=True)
class BuildOptions:
    """展開処理の有無と表面モデル設定（解決済みの最終値）。"""

    add_surface: bool = True
    add_aircon: bool = True
    add_heat_recovery_vent: bool = True
    add_capacity: bool = True
    add_moisture_capacity: bool = True
    add_surface_solar: bool = True
    add_surface_nocturnal: bool = True
    add_surface_radiation: bool = True
    add_surface_radiation_exclude_glass: bool = False
    surface_layer_method: str = _DEFAULT_SURFACE_LAYER_METHOD

    @classmethod
    def resolve(
        cls,
        raw: dict[str, Any],
        *,
        add_surface: bool | None = None,
        add_aircon: bool | None = None,
        add_heat_recovery_vent: bool | None = None,
        add_capacity: bool | None = None,
        add_moisture_capacity: bool | None = None,
        add_surface_solar: bool | None = None,
        add_surface_nocturnal: bool | None = None,
        add_surface_radiation: bool | None = None,
        add_surface_radiation_exclude_glass: bool | None = None,
        surface_layer_method: str | None = None,
        response_method: str | None = None,
        response_terms: int | None = None,
    ) -> "BuildOptions":
        """
        優先順位:
          1. 関数引数（None 以外）
          2. raw["builder"] 内の同名キー
          3. raw トップレベルの同名キー
          4. 既定値
        """
        check_wall_fields(raw)
        check_wall_fields(raw.get("builder"))
        check_wall_fields({"surface_layer_method": surface_layer_method})
        reject_removed_response_options(
            response_method, response_terms, replacement="surface_layer_method"
        )
        for section in ("surfaces", "thermal_branches"):
            items = raw.get(section)
            if isinstance(items, list):
                for item in items:
                    check_wall_fields(item)

        pending: dict[str, bool | None] = {
            "add_surface": add_surface,
            "add_aircon": add_aircon,
            "add_heat_recovery_vent": add_heat_recovery_vent,
            "add_capacity": add_capacity,
            "add_moisture_capacity": add_moisture_capacity,
            "add_surface_solar": add_surface_solar,
            "add_surface_nocturnal": add_surface_nocturnal,
            "add_surface_radiation": add_surface_radiation,
            "add_surface_radiation_exclude_glass": add_surface_radiation_exclude_glass,
        }

        builder_opt = raw.get("builder") if isinstance(raw.get("builder"), dict) else None

        if builder_opt is not None:
            for name in pending:
                if pending[name] is None:
                    pending[name] = _pick_bool(builder_opt, name)

        for name in pending:
            if pending[name] is None and isinstance(raw.get(name), bool):
                pending[name] = raw.get(name)  # type: ignore[assignment]

        resolved_bools: dict[str, bool] = {}
        for name in _BOOL_FLAGS_DEFAULT_TRUE:
            v = pending[name]
            resolved_bools[name] = True if v is None else bool(v)
        for name in _BOOL_FLAGS_DEFAULT_FALSE:
            v = pending[name]
            resolved_bools[name] = False if v is None else bool(v)

        resolved_layer = surface_layer_method

        if resolved_layer is None and builder_opt is not None:
            resolved_layer = _pick_str(builder_opt, "surface_layer_method")
        if resolved_layer is None:
            resolved_layer = _pick_str(raw, "surface_layer_method")
        if resolved_layer is None:
            resolved_layer = _DEFAULT_SURFACE_LAYER_METHOD

        return cls(
            **resolved_bools,
            surface_layer_method=resolved_layer,
        )


__all__ = ["BuildOptions", "reject_removed_response_options"]
