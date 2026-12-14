"""simulation.ventilation_balance="mass"（#155 第3段）の出力と湿気の質量保存。"""

import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]

P_STD, R_DRY, RHO0 = 101325.0, 287.055, 1.2
T_OUT, T_ROOM, X_OUT = 0.0, 20.0, 0.003
SUPPLY = 0.02


def density(t):
    return P_STD / (R_DRY * (t + 273.15))


def raw(balance=None):
    def window(key, s, t, h):
        return {"key": key, "type": "simple_opening", "alpha": 0.65, "area": 0.01,
                "h_from": h, "h_to": h, "source": s, "target": t}

    simulation = {
        "index": {"start": "2025-01-01T00:00:00", "end": "2025-01-01T03:00:00", "length": 4, "timestep": 3600},
        "tolerance": {"ventilation": 1e-10, "thermal": 1e-6, "convergence": 1e-6},
    }
    if balance is not None:
        simulation["ventilation_balance"] = balance
    return {
        "simulation": simulation,
        "nodes": [
            {"key": "外部", "t": T_OUT, "x": X_OUT},
            {"key": "室", "t": T_ROOM, "x": X_OUT, "v": 50, "calc_p": True, "calc_x": True},
        ],
        "ventilation_branches": [
            window("外部->室||下窓", "外部", "室", 0.5),
            window("室->外部||上窓", "室", "外部", 5.5),
            {"key": "外部->室||給気", "vol": SUPPLY},
            {"key": "室->外部||排気", "vol": SUPPLY},
        ],
        "thermal_branches": [],
    }


# builder は同じノード対の枝を (01), (02) に番号付けする（入力順）。
LOW, HIGH, SUP, EXH = "外部->室(01)", "室->外部(01)", "外部->室(02)", "室->外部(02)"


def solve(cfg, workdir, run_id):
    return run_from_raw(raw_config=cfg, run_id=run_id, tmp_base_dir=workdir,
                        add_surface=False, add_capacity=False, add_moisture_capacity=False)


def test_default_volume_has_no_mass_flow_series(solver_workdir):
    out, _ = solve(raw(), solver_workdir, "vent_volume")
    assert "vent_mass_flow_rate" not in out["result_files"]


def test_mass_flow_series_and_humidity_conservation(solver_workdir):
    out, art = solve(raw("mass"), solver_workdir, "vent_mass")
    assert "vent_mass_flow_rate" in out["result_files"]
    q = {k: read_series(art, out, "vent_flow_rate", k) for k in (LOW, HIGH, SUP, EXH)}
    m = {k: read_series(art, out, "vent_mass_flow_rate", k) for k in q}
    # 窓は風上 ρ(T)·Q、指定風量は ρ0·vol。
    assert m[SUP] == pytest.approx([RHO0 * SUPPLY] * 4, rel=1e-6)
    assert m[EXH] == pytest.approx([RHO0 * SUPPLY] * 4, rel=1e-6)
    for t in range(4):
        assert q[LOW][t] > 0 and q[HIGH][t] > 0  # 冬の煙突効果: 下から入り上から出る
        assert m[LOW][t] == pytest.approx(density(T_OUT) * q[LOW][t], rel=1e-6)
        assert m[HIGH][t] == pytest.approx(density(T_ROOM) * q[HIGH][t], rel=1e-6)
        # 質量は閉じ、体積は熱膨張の分だけ閉じない
        assert m[LOW][t] == pytest.approx(m[HIGH][t], rel=1e-6)
        assert q[HIGH][t] / q[LOW][t] == pytest.approx(density(T_OUT) / density(T_ROOM), rel=1e-6)
    # 発湿がないので、室の絶対湿度は外気のまま（見かけの加湿がない）
    assert read_series(art, out, "humidity_x", "室") == pytest.approx([X_OUT] * 4, rel=1e-6)
