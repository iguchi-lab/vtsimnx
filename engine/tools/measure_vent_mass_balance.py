"""Volume vs upwind-mass balance of accepted ventilation solutions (Issue #155).

Measurement only: the solver is run unchanged, then its accepted pressures are
re-evaluated in float64 with the documented flow laws (eq. 7-1 to 7-3) and

* the volume residual (what the solver accepts) and the upwind mass residual
  sum_j rho(T_up) Q_ij are compared at that solution, and
* two counterfactual balances are solved by Newton's method from it:
  M1 = mass balance with the same volume flow laws, and
  M2 = M1 with the opening coefficient alpha A sqrt(2/rho(T_up)) instead of rho0=1.2.

Only gap and simple_opening branches are supported.
"""
import argparse
import copy
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
from app import solver_runner as sr  # noqa: E402
from tests_py.physics.helpers import read_series_matrix, run_from_raw  # noqa: E402

P_STD = 101325.0
R_DRY = 287.055
G = 9.80665
RHO0 = 1.2
LINEAR_LIMIT = 1e-10
TEST_JSON = ROOT / "engine" / "app" / "test_json"

# (case id, input file, indoor T, outdoor T); None keeps the file's value.
CASES = [
    ("single_zone_dT0", "multinode_030_0-40.json", 20.0, 20.0),
    ("single_zone_dT40", "multinode_030_0-40.json", None, None),
    ("multinode_dT0", "multinode_236_0-40.json", 20.0, 20.0),
    ("multinode_dT14.9", "multinode_236_0-40.json", None, None),
    ("multinode_dT20", "multinode_236_0-40.json", 20.0, 0.0),
    ("multinode_dT40", "multinode_236_0-40.json", 20.0, -20.0),
    ("multinode_summer_dT-9", "multinode_236_0-40.json", 26.0, 35.0),
    ("open_dT20", "neutral_open.json", None, None),
    ("open_dT40", "neutral_open.json", 20.0, -20.0),
    ("open_summer_dT-9", "neutral_open.json", 26.0, 35.0),
    ("close_dT20", "neutral_close.json", None, None),
    ("close_dT40", "neutral_close.json", 20.0, -20.0),
    ("exterior_openings_dT20", None, 20.0, 0.0),
    ("exterior_openings_dT40", None, 20.0, -20.0),
]


def exterior_openings_raw():
    """One room with a low and a high window to outdoors (test_json has interior openings only)."""
    def window(key, s, t, h):
        return {"key": key, "type": "simple_opening", "alpha": 0.65, "area": 0.05, "h_from": h, "h_to": h,
                "source": s, "target": t}
    return {
        "simulation": {
            "index": {"start": "2025-01-01 00:00:00", "end": "2025-01-01 01:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
        },
        "nodes": [{"key": "外部", "p": 0.0, "t": 0.0}, {"key": "室", "p": 0.0, "t": 20.0, "calc_p": True}],
        "ventilation_branches": [window("外部->室", "外部", "室", 0.5), window("室->外部", "室", "外部", 5.5)],
    }


def density(t):
    return P_STD / (R_DRY * (np.asarray(t, dtype=float) + 273.15))


class Network:
    def __init__(self, cfg):
        nodes = {n["key"]: n for n in cfg["nodes"]}
        branches = [b for b in cfg["ventilation_branches"] if b.get("enable", True)]
        used = {b["source"] for b in branches} | {b["target"] for b in branches}
        self.keys = [k for k in nodes if k in used]
        index = {k: i for i, k in enumerate(self.keys)}
        self.temp = np.array([float(nodes[k].get("t", 20.0)) for k in self.keys])
        self.rho = density(self.temp)
        self.calc = np.array([bool(nodes[k].get("calc_p", False)) for k in self.keys])
        self.p_fixed = np.array([float(nodes[k].get("p", 0.0)) for k in self.keys])
        self.unknown = np.flatnonzero(self.calc)
        self.branch_keys = [b["key"] for b in branches]
        self.src = np.array([index[b["source"]] for b in branches])
        self.dst = np.array([index[b["target"]] for b in branches])
        self.h_from = np.array([float(b.get("h_from", 0.0)) for b in branches])
        self.h_to = np.array([float(b.get("h_to", 0.0)) for b in branches])
        kinds = {b["type"] for b in branches}
        if not kinds <= {"gap", "simple_opening"}:
            raise ValueError(f"unsupported branch types: {sorted(kinds - {'gap', 'simple_opening'})}")
        self.is_gap = np.array([b["type"] == "gap" for b in branches])
        self.a = np.array([float(b.get("a", 0.0)) for b in branches])
        n = np.array([float(b.get("n", 1.0)) for b in branches])
        self.exponent = np.where(self.is_gap, 1.0 / np.where(n == 0.0, 1.0, n), 0.5)
        self.alpha_area = np.array([float(b.get("alpha", 0.0)) * float(b.get("area", 0.0)) for b in branches])

    def pressures(self, unknown_values):
        p = self.p_fixed.copy()
        p[self.unknown] = unknown_values
        return p

    def flows(self, p, opening_rho_upwind=False):
        dp = (p[self.src] - self.rho[self.src] * G * self.h_from) - (p[self.dst] - self.rho[self.dst] * G * self.h_to)
        upwind = np.where(dp >= 0.0, self.src, self.dst)
        coeff = np.where(self.is_gap, self.a,
                         self.alpha_area * np.sqrt(2.0 / (self.rho[upwind] if opening_rho_upwind else RHO0)))
        mag = np.abs(dp)
        power = mag >= LINEAR_LIMIT
        safe = np.where(power, mag, 1.0)
        q_power = np.sign(dp) * coeff * safe ** self.exponent
        slope_linear = coeff * LINEAR_LIMIT ** (self.exponent - 1.0)
        q = np.where(power, q_power, slope_linear * dp)
        dq = np.where(power, self.exponent * np.abs(q_power) / safe, slope_linear)
        return q, dq, upwind

    def balances(self, q, weight=None):
        w = np.ones_like(q) if weight is None else weight
        out = np.zeros(len(self.keys))
        np.add.at(out, self.dst, w * q)
        np.add.at(out, self.src, -w * q)
        return out

    def solve(self, start, mass=False, opening_rho_upwind=False, tol=1e-14, max_iter=200):
        x = np.array(start, dtype=float)
        m = len(self.unknown)
        pos = {v: i for i, v in enumerate(self.unknown)}

        def residual(xv):
            q, dq, up = self.flows(self.pressures(xv), opening_rho_upwind)
            w = self.rho[up] if mass else None
            return self.balances(q, w)[self.unknown], q, dq, up

        r, q, dq, up = residual(x)
        for _ in range(max_iter):
            if np.max(np.abs(r)) <= tol:
                break
            w = self.rho[up] if mass else np.ones_like(q)
            jac = np.zeros((m, m))
            for k in range(len(q)):
                g = w[k] * dq[k]
                s, t = self.src[k], self.dst[k]
                for node, sign in ((t, 1.0), (s, -1.0)):
                    if node in pos:
                        if s in pos:
                            jac[pos[node], pos[s]] += sign * g
                        if t in pos:
                            jac[pos[node], pos[t]] -= sign * g
            step = np.linalg.lstsq(jac, -r, rcond=None)[0]
            norm = np.max(np.abs(r))
            lam = 1.0
            while lam > 1e-6:
                cand = residual(x + lam * step)
                if np.max(np.abs(cand[0])) < norm:
                    break
                lam *= 0.5
            x = x + lam * step
            r, q, dq, up = cand
        return x, float(np.max(np.abs(r)))


def summarize(net, q, up):
    vol = net.balances(q)[net.unknown]
    mass = net.balances(q, net.rho[up])[net.unknown]
    through = np.zeros(len(net.keys))
    np.add.at(through, net.src, 0.5 * np.abs(net.rho[up] * q))
    np.add.at(through, net.dst, 0.5 * np.abs(net.rho[up] * q))
    through = through[net.unknown]
    rel = np.where(through > 0.0, np.abs(mass) / np.where(through > 0.0, through, 1.0), 0.0)
    worst = int(np.argmax(rel))
    boundary = ~net.calc
    inflow = np.where(boundary[net.src] & (q > 0.0), q, 0.0) + np.where(boundary[net.dst] & (q < 0.0), -q, 0.0)
    outflow = np.where(boundary[net.dst] & (q > 0.0), q, 0.0) + np.where(boundary[net.src] & (q < 0.0), -q, 0.0)
    m = net.rho[up] * np.abs(q)
    mass_in = float(np.sum(np.where(inflow > 0.0, m, 0.0)))
    mass_out = float(np.sum(np.where(outflow > 0.0, m, 0.0)))
    return {
        "max_abs_volume_residual_m3s": float(np.max(np.abs(vol))),
        "max_abs_mass_residual_kgs": float(np.max(np.abs(mass))),
        "max_abs_mass_residual_volume_equivalent_m3s": float(np.max(np.abs(mass) / net.rho[net.unknown])),
        "max_relative_mass_residual": float(rel[worst]),
        "max_relative_mass_residual_node": net.keys[net.unknown[worst]],
        "infiltration_m3h": float(np.sum(inflow)) * 3600.0,
        "exfiltration_m3h": float(np.sum(outflow)) * 3600.0,
        "infiltration_kgh": mass_in * 3600.0,
        "exfiltration_kgh": mass_out * 3600.0,
        "building_mass_imbalance_relative": (mass_in - mass_out) / (0.5 * (mass_in + mass_out))
        if mass_in + mass_out > 0.0 else 0.0,
    }


def compare(net, base_x, base_q, x, q):
    scale = float(np.max(np.abs(base_q))) or 1.0
    return {
        "max_abs_pressure_change_pa": float(np.max(np.abs(x - base_x))),
        "max_abs_branch_flow_change_m3s": float(np.max(np.abs(q - base_q))),
        "max_branch_flow_change_relative_to_max_flow": float(np.max(np.abs(q - base_q))) / scale,
    }


def apply_temperatures(raw, t_in, t_out):
    raw = copy.deepcopy(raw)
    for node in raw["nodes"]:
        if node.get("calc_p"):
            if t_in is not None:
                node["t"] = t_in
        elif t_out is not None and "t" in node:
            node["t"] = t_out
    return raw


def run_case(case_id, file_name, t_in, t_out, work):
    base = exterior_openings_raw() if file_name is None else json.loads((TEST_JSON / file_name).read_text(encoding="utf-8"))
    raw = apply_temperatures(base, t_in, t_out)
    output, artifact = run_from_raw(raw_config=raw, run_id=f"mass155_{case_id}", tmp_base_dir=work,
                                    add_capacity=False, add_surface=False, add_moisture_capacity=False,
                                    log_verbosity=0)
    from app.builder import build_config
    cfg = build_config(raw, output_path=None, add_surface=False, add_capacity=False, add_moisture_capacity=False)
    net = Network(cfg)

    p_keys, p_rows = read_series_matrix(artifact, output, "vent_pressure")
    q_keys, q_rows = read_series_matrix(artifact, output, "vent_flow_rate")
    p_solver = dict(zip(p_keys, p_rows[0]))
    q_solver = dict(zip(q_keys, q_rows[0]))
    start = np.array([p_solver[net.keys[i]] for i in net.unknown])

    x_v, res_v = net.solve(start)
    q_v, _, up_v = net.flows(net.pressures(x_v))
    q_solver_vec = np.array([q_solver[k] for k in net.branch_keys])

    x_m1, res_m1 = net.solve(x_v, mass=True)
    q_m1, _, up_m1 = net.flows(net.pressures(x_m1))
    record = {
        "case": case_id,
        "input": file_name or "synthetic:exterior_openings",
        "t_in": float(np.mean(net.temp[net.calc])),
        "t_out": [float(t) for t in sorted(set(net.temp[~net.calc]))],
        "calc_p_nodes": int(len(net.unknown)),
        "branches": {"gap": int(net.is_gap.sum()), "simple_opening": int((~net.is_gap).sum())},
        "input_sha256": hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "reproduction": {
            "float64_volume_newton_residual_m3s": res_v,
            "max_abs_pressure_vs_solver_float32_pa": float(np.max(np.abs(x_v - start))),
            "max_abs_flow_vs_solver_float32_m3s": float(np.max(np.abs(q_v - q_solver_vec))),
        },
        "volume_solution": summarize(net, q_v, up_v),
        "mass_solution_M1": {"newton_residual_kgs": res_m1, **summarize(net, q_m1, up_m1),
                             **compare(net, x_v, q_v, x_m1, q_m1)},
    }
    if (~net.is_gap).any():
        x_m2, res_m2 = net.solve(x_m1, mass=True, opening_rho_upwind=True)
        q_m2, _, up_m2 = net.flows(net.pressures(x_m2), opening_rho_upwind=True)
        record["mass_solution_M2"] = {"newton_residual_kgs": res_m2, **summarize(net, q_m2, up_m2),
                                      **compare(net, x_v, q_v, x_m2, q_m2),
                                      "vs_M1": compare(net, x_m1, q_m1, x_m2, q_m2)}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON record path")
    args = parser.parse_args()
    sr.SOLVER_EXE = args.solver.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sr.BASE_DIR = work
        records = [run_case(*case, work) for case in CASES]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report = {
        "issue": 155,
        "date": date.today().isoformat(),
        "commit": commit,
        "solver_sha256": hashlib.sha256(sr.SOLVER_EXE.read_bytes()).hexdigest(),
        "constants": {"P": P_STD, "R": R_DRY, "g": G, "rho0": RHO0, "linear_limit_pa": LINEAR_LIMIT},
        "cases": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in records:
        v, m1 = r["volume_solution"], r["mass_solution_M1"]
        line = (f"{r['case']:<24} rel_mass={v['max_relative_mass_residual']:.4f} "
                f"bldg={v['building_mass_imbalance_relative']:+.4f} "
                f"M1: dInf={m1['infiltration_m3h'] / v['infiltration_m3h'] - 1 if v['infiltration_m3h'] else 0:+.4f} "
                f"dP={m1['max_abs_pressure_change_pa']:.4f} dQrel={m1['max_branch_flow_change_relative_to_max_flow']:.4f}")
        if "mass_solution_M2" in r:
            m2 = r["mass_solution_M2"]
            line += (f" M2: dInf={m2['infiltration_m3h'] / v['infiltration_m3h'] - 1:+.4f} "
                     f"dQrel={m2['max_branch_flow_change_relative_to_max_flow']:.4f} "
                     f"vsM1 dQrel={m2['vs_M1']['max_branch_flow_change_relative_to_max_flow']:.2e}")
        print(line)
        if not math.isfinite(m1["newton_residual_kgs"]):
            raise SystemExit(f"{r['case']}: M1 did not converge")


if __name__ == "__main__":
    main()
