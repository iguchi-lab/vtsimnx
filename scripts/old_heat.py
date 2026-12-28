from __future__ import annotations

from typing import Any

from app.builder.logger import get_logger
from app.builder.surface_constants import DEFAULT_ETA_LW
from app.builder.surface_radiation import collect_room_side_surfaces
from app.builder.utils import normalize_number_or_series, series_summary_for_log
from app.builder.validate import ConfigFileError

logger = get_logger(__name__)


def _as_float(value: Any, *, field: str, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        return float(value)
    except Exception as cause:
        raise ConfigFileError(f"heat_source.{field} must be number, got {value!r}") from cause


def _normalize_fractions(item: dict[str, Any]) -> tuple[float, float]:
    """
    戻り値: (convection_frac, radiation_frac)
    - 両方未指定: (1.0, 0.0)
    - 片方だけ: 残りは 1-指定値
    - 両方指定: そのまま（合計が0..1に収まらない場合はエラー）
    """
    conv = _as_float(item.get("convection"), field="convection", default=None)
    rad = _as_float(item.get("radiation"), field="radiation", default=None)

    if conv is None and rad is None:
        conv, rad = 1.0, 0.0
    elif conv is None and rad is not None:
        conv = 1.0 - rad
    elif conv is not None and rad is None:
        rad = 1.0 - conv

    assert conv is not None and rad is not None
    if conv < 0.0 or rad < 0.0 or (conv + rad) > 1.0 + 1e-9:
        raise ConfigFileError(
            f"heat_source convection+radiation must be within [0,1] and sum<=1, got convection={conv}, radiation={rad}"
        )
    return float(conv), float(rad)


def _normalize_heat_series(value: Any) -> Any:
    """solver は heat_generation を number または array<number> として受ける。"""
    return normalize_number_or_series(value, error_prefix="heat_source.generation_rate")


def _scale_series(value: Any, factor: float) -> Any:
    if isinstance(value, list):
        return [float(x) * factor for x in value]
    return float(value) * factor


def _series_is_nonzero(value: Any) -> bool:
    if isinstance(value, list):
        return any(x != 0.0 for x in value)
    return value != 0.0


def _append_heat_branch(
    branches: list[dict[str, Any]],
    *,
    target: str,
    generation: Any,
    subtype: str,
    comment: str,
    log_message: str,
    log_args: tuple[Any, ...],
) -> None:
    branch_key = f"void->{target}"
    logger.info(log_message, branch_key, *log_args)
    branches.append(
        {
            "key": branch_key,
            "heat_generation": generation,
            "subtype": subtype,
            "comment": comment,
        }
    )


def _append_radiation_branches(
    branches: list[dict[str, Any]],
    *,
    room: str,
    q_rad: Any,
    surfaces: list[tuple[str, float, float]],
    key: Any,
) -> None:
    """放射分を対象室の表面へ面積按分する。surfaces が無ければ室へ入れる。"""
    if not surfaces:
        _append_heat_branch(
            branches,
            target=room,
            generation=q_rad,
            subtype="internal_radiation",
            comment=str(key),
            log_message="　発熱(放射)熱ブランチ【%s】を追加します: src=void tgt=%s key=%s rate=%s (surfacesなし→室へ集約)",
            log_args=(room, key, series_summary_for_log(q_rad)),
        )
        return

    sum_area = sum(area for _node, area, _eta in surfaces)
    for surf_node, area, eta_lw in surfaces:
        frac = area / sum_area
        q_abs = _scale_series(q_rad, frac * eta_lw)
        _append_heat_branch(
            branches,
            target=surf_node,
            generation=q_abs,
            subtype="internal_radiation",
            comment=f"{key} (area_fraction={frac:.6g}, eta={eta_lw:.6g})",
            log_message=(
                "　発熱(放射)熱ブランチ【%s】を追加します: src=void tgt=%s room=%s key=%s "
                "rate=%s area=%.6g/%.6g frac=%.6g eta=%.6g"
            ),
            log_args=(surf_node, room, key, series_summary_for_log(q_abs), area, sum_area, frac, eta_lw),
        )


def _room_surfaces(surface_config: list[dict[str, Any]], room: str) -> list[tuple[str, float, float]]:
    """
    対象 room の「室内側表面ノード」一覧を返す。
    戻り値: [(surface_node_key, area, eta_lw), ...]
    """
    out: list[tuple[str, float, float]] = []
    for s, room_node_key, _part, a in collect_room_side_surfaces(room, surface_config):
        # 長波放射の吸収率は epsilon を優先（互換で eta も許容）
        eta_lw = _as_float(s.get("epsilon", s.get("eta")), field="epsilon", default=DEFAULT_ETA_LW)
        assert eta_lw is not None
        out.append((room_node_key, a, float(eta_lw)))
    return out


def build_heat_generation_branches(
    *,
    raw_config: dict[str, Any],
    surface_config: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    raw_config.heat_source を thermal_branches（heat_generation）へ変換して返す。

    入力（例）:
      "heat_source": [
        {"key": "LD_人体", "room": "LD", "generation_rate": [..W..], "convection": 0.5, "radiation": 0.5}
      ]
    """
    hs = raw_config.get("heat_source", raw_config.get("heat_sources"))
    if hs is None:
        return []
    if not isinstance(hs, list):
        raise ConfigFileError("heat_source must be list[dict]")

    branches: list[dict[str, Any]] = []
    for i, item in enumerate(hs):
        if not isinstance(item, dict):
            raise ConfigFileError(f"heat_source[{i}] must be dict, got {item!r}")
        key = item.get("key", f"heat_source_{i}")
        room = item.get("room")
        if not isinstance(room, str) or not room:
            raise ConfigFileError(f"heat_source[{i}].room must be non-empty string")
        if "generation_rate" not in item:
            raise ConfigFileError(f"heat_source[{i}] missing required field: generation_rate")

        conv_frac, rad_frac = _normalize_fractions(item)
        q_total = _normalize_heat_series(item.get("generation_rate"))
        q_conv = _scale_series(q_total, conv_frac)
        q_rad = _scale_series(q_total, rad_frac)

        if _series_is_nonzero(q_conv):
            _append_heat_branch(
                branches,
                target=room,
                generation=q_conv,
                subtype="internal_convection",
                comment=str(key),
                log_message="　発熱(対流)熱ブランチ【%s】を追加します: src=void tgt=%s key=%s rate=%s",
                log_args=(room, key, series_summary_for_log(q_conv)),
            )

        surfaces = _room_surfaces(surface_config, room)
        if surfaces:
            sum_area = sum(a for _k, a, _eta in surfaces)
            if sum_area <= 0.0:
                surfaces = []
        if _series_is_nonzero(q_rad):
            _append_radiation_branches(branches, room=room, q_rad=q_rad, surfaces=surfaces, key=key)

        logger.info("発熱を追加しました: key=%s room=%s (conv=%.3f, rad=%.3f)", key, room, conv_frac, rad_frac)

    return branches


