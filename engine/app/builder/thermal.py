from __future__ import annotations

from .logger import get_logger
from .physical_constants import dry_air_capacity
from .surface_layers import _scalar_initial_temperature

logger = get_logger(__name__)


def add_capacity(node: dict, time_step: float) -> tuple[list, list]:
    """熱容量を追加する。

    v>0 のとき空気熱容量 ρ·cp·V を subtype=air_capacity として分離し、
    残り（家具等）を従来の subtype=capacity とする。

    thermal_mass < ρ·cp·V は入力エラー（切り詰めない）。
    moist_enthalpy ON 時は air_capacity が体積から ρV/Δt を再計算するため、
    切り詰めるとフラグ切替で顕熱容量が変わってしまう。
    """
    nodes: list = []
    thermal_branches: list = []

    thermal_mass = float(node["thermal_mass"])
    volume = float(node.get("v") or 0.0)
    air_capacity = dry_air_capacity(volume)
    if air_capacity > thermal_mass + 1e-9:
        raise ValueError(
            f"ノード【{node['key']}】: thermal_mass ({thermal_mass:.6g} J/K) が "
            f"空気熱容量 ρ·cp·V ({air_capacity:.6g} J/K, v={volume}) 未満です。"
            f" thermal_mass を空気分以上にするか、体積 v を減らしてください。"
        )
    furniture_capacity = max(0.0, thermal_mass - air_capacity)
    init_t = _scalar_initial_temperature(node.get("t"))

    # 家具、空気の順序は出力系列の並びにも使われる。気積ゼロなら全量が家具側。
    for capacity, suffix, subtype, label in (
        (furniture_capacity, "_c", "capacity", "熱容量"),
        (air_capacity, "_air", "air_capacity", "空気熱容量"),
    ):
        if capacity <= 0.0:
            continue
        key = f"{node['key']}{suffix}"
        branch = f"{key}->{node['key']}"
        logger.info("　%sノード【%s】を追加します。", label, key)
        nodes.append({
            "key": key,
            "calc_t": False,
            "type": "capacity",
            "ref_node": node["key"],
            **({"t": init_t} if init_t is not None else {}),
        })
        logger.info("　%sブランチ【%s】を追加します。", label, branch)
        thermal_branches.append({
            "key": branch,
            "conductance": capacity / time_step,
            "subtype": subtype,
        })

    return nodes, thermal_branches


def process_capacities(node_config: list, time_step: float) -> tuple[list, list]:
    """
    ノード配列を走査し、thermal_mass を持つノードに熱容量ノード/ブランチを付与。
    付与後は元のノードの thermal_mass フィールドを削除する。
    戻り値は (add_nodes, add_thermal_branches)。
    """
    add_nodes_all: list = []
    add_tb_all: list = []
    logger.info("熱容量を追加します")
    for node in node_config:
        if "thermal_mass" in node:
            add_nodes, add_tb = add_capacity(node, time_step)
            add_nodes_all.extend(add_nodes)
            add_tb_all.extend(add_tb)
            node.pop("thermal_mass", None)
    logger.info("熱容量の追加が完了しました。")
    return add_nodes_all, add_tb_all
