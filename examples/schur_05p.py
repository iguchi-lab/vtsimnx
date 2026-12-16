"""⑤PのRC外皮で放射等価変換とSchur消去を検査。気象・設備の代わりに合成入力を使う。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu

from app.builder.parsers import _parse_surface
from app.builder.surface_constants import DEFAULT_ALPHA_R
from app.builder.surface_layers import process_surface
from app.builder.surface_radiation import _collect_room_to_node_area, process_radiation
from vtsimnx.models.standard_house.envelope import (
    ROOM_VOLUME, T_CAPA_PER_M3, bind_surface_types, compose_surfaces, face_to_face_u,
)
from vtsimnx.models.standard_house.foundation import foundation_layers
from vtsimnx.models.standard_house.grades import grade_surface_rows, grade_surface_types


def static_surfaces():
    # standard_house_05p.envelope のうち熱行列を決める条件だけを使う。
    layers = foundation_layers(6)
    rows = grade_surface_rows(6)
    types = grade_surface_types(6)
    layers["基礎外壁"][-1]["t"] = 0.130
    walls = [r for r in rows if r["surface"].endswith("_基礎外壁")]
    area = sum(r["area"] for r in walls)
    for row in walls:
        row["area"] *= 35.49 * 0.4 / area
    for item in types.values():
        if item["part"] == "glass":
            item["u_value"] = face_to_face_u(1.70)
        item.pop("solar_key", None)
        item.pop("nocturnal_key", None)
    return compose_surfaces(rows, bind_surface_types(types, layers))


def assemble(raw):
    surfaces = _parse_surface({"surfaces": raw})
    rooms = list(ROOM_VOLUME)
    mass = {k: ROOM_VOLUME[k] * T_CAPA_PER_M3 for k in rooms}
    edges = []
    for surface in surfaces:
        nodes, branches = process_surface(surface, verbose=False)
        for node in nodes:
            if node["key"] in mass:
                raise ValueError(node["key"])
            mass[node["key"]] = node["thermal_mass"]
        edges.extend(branches)
    ix = {key: i for i, key in enumerate(mass)}
    n = len(ix)
    groups = _collect_room_to_node_area(surfaces)
    base = np.zeros((n, n))
    boundary = {"外部": np.zeros(n), "地下1m": np.zeros(n)}

    def connect(a, i, j, g):
        a[i, i] += g
        a[j, j] += g
        a[i, j] -= g
        a[j, i] -= g

    for edge in edges:
        a, b = edge["key"].split("->")
        g = edge["conductance"]
        if a in boundary:
            a, b = b, a
        if b in boundary:
            boundary[b][ix[a]] += g
        else:
            connect(base, ix[a], ix[b], g)
    capacity = np.array(list(mass.values())) / 3600
    base[np.diag_indices(n)] += capacity + sum(boundary.values())
    star = np.pad(base, ((0, len(groups)), (0, len(groups))))
    pairs = spokes = 0
    for j, (room, faces) in enumerate(groups.items(), n):
        for edge in process_radiation(room, faces, verbose=False):
            a, b = edge["key"].split("->")
            connect(base, ix[a], ix[b], edge["conductance"])
            pairs += 1
        for key, area in faces:
            connect(star, ix[key], j, DEFAULT_ALPHA_R * area)
            spokes += 1
    # 放射節点のみの消去で全表面の行列係数が戻るかを独立に検査
    coupling = star[:n, n:]
    restored = star[:n, :n] - (coupling / star.diagonal()[n:]) @ coupling.T
    np.testing.assert_allclose(restored, base, atol=1e-10, rtol=1e-12)
    print(dict(surfaces=len(surfaces), full=n, retained=len(rooms),
               radiation_nodes=len(groups), pairs=pairs, spokes=spokes))
    return csc_matrix(base), csc_matrix(star), capacity, boundary, rooms


def check(raw, hours):
    full, star, cap, boundary, rooms = assemble(raw)
    n, r = len(cap), len(rooms)
    wall = splu(star[r:, r:])
    coupling = star[r:, :r].toarray()
    gain = wall.solve(coupling)
    reduced = star[:r, :r].toarray() - coupling.T @ gain
    # 三つの外気導入条件を各時刻で試行。両解法で同じ条件を最後に採用する。
    modes = []
    for scale in (0., 1., 3.):
        vent = scale * np.linspace(1., 12., r)
        addition = diags(np.pad(vent, (0, n-r)), format="csc")
        modes.append((vent, splu(full + addition), reduced + np.diag(vent)))
    x = np.full(n, 20.)
    y = x.copy()
    errors = np.zeros(3)
    for t in range(hours):
        day = np.cos(2*np.pi*t/24)
        outside = 14 - 12*np.cos(2*np.pi*t/8760) - 4*day
        load = outside*boundary["外部"] + 15*boundary["地下1m"]
        load[rooms.index("LD")] += 800*max(0., -day)
        load[r] += 70*max(0., -day)
        bx = cap*x + load
        by = cap*y + load
        history = wall.solve(np.pad(by[r:], (0, star.shape[0]-n)))
        rhs = by[:r] - coupling.T @ history
        for k in range(len(modes)):
            vent, direct, small = modes[(t+k) % len(modes)]
            b = bx.copy()
            b[:r] += vent*outside
            u = direct.solve(b)
            a = np.linalg.solve(small, rhs + vent*outside)
            # 検査用に全試行を復元。履歴の更新は最後の試行だけ。
            v = np.concatenate((a, (history - gain @ a)[:n-r]))
            residual = full @ v - b
            residual[:r] += vent*a
            errors = np.maximum(errors, [max(abs(u[:r]-a)), np.max(abs(u-v)),
                                         np.max(abs(residual))])
        x, y = u, v
    print(dict(hours=hours, trials=hours*len(modes), room_K=float(errors[0]),
               all_K=float(errors[1]), residual_W=float(errors[2])))
    if not np.all(errors < [1e-8, 1e-8, 1e-6]):
        raise AssertionError(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=168)
    parser.add_argument("--config", type=Path, help="standard_house_05p.py --output で生成したJSON")
    args = parser.parse_args()
    if args.hours < 1:
        parser.error("--hours must be positive")
    data = json.loads(args.config.read_text(encoding="utf8"))["surfaces"] if args.config else static_surfaces()
    check(data, args.hours)
