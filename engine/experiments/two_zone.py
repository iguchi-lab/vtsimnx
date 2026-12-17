"""Two-room beta experiment. Run directly with Python and NumPy.

Units: Pa, degC, kg/s, W. Independent dry-air test, not a production input.
"""
from dataclasses import dataclass

import numpy as np

CP = 1006.0
TOL = np.array([1e-8, 1e-8, 1e-4, 1e-4])
# Outdoors is node 2. Each zone has a low and high exterior opening.
EDGES = ((0, 2, 0.2), (0, 2, 2.6), (1, 2, 0.2), (1, 2, 2.6),
         (0, 1, 0.3), (0, 1, 2.4))


@dataclass(frozen=True)
class Case:
    outdoor: float
    wind: float
    heat: tuple
    previous: tuple = (20., 21.)
    dt: float = 3600.


def evaluate(y, case):
    """Mass and sensible energy out minus in, with analytic derivatives."""
    p = np.r_[y[:2], 0.]
    t = np.r_[y[2:], case.outdoor]
    rho = 101325. / (287.055 * (273.15 + t))
    basis = np.vstack((np.eye(4), np.zeros(4)))
    dp = basis[[0, 1, 4]]
    dt = basis[[2, 3, 4]]
    drho = (-rho / (273.15 + t))[:, None] * dt
    storage = np.array([300000., 500000.]) / case.dt
    ua = np.array([35., 50.])
    f = np.zeros(4)
    jac = np.zeros((4, 4))
    f[2:] = storage * (t[:2] - case.previous) + ua * (t[:2] - t[2]) - case.heat
    jac[2:, 2:] = np.diag(storage + ua)
    frozen = jac[2:, 2:].copy()
    signs = []
    for i, j, height in EDGES:
        wind = (1 if i == 0 else -1) * case.wind if j == 2 else 0.
        z = p[i] - p[j] - wind - 9.81 * height * (rho[i] - rho[j])
        dz = dp[i] - dp[j] - 9.81 * height * (drho[i] - drho[j])
        u = i if z >= 0 else j
        signs.append(int(np.sign(z)))
        # Smooth square-root volume law near zero pressure, eps = 0.02 Pa.
        k = 0.012 if j == 2 else 0.045
        a = z*z + 0.02**2
        q = k * z * a**(-0.25)
        dq = k * (a - 0.5*z*z) * a**(-1.25) * dz
        m = rho[u] * q
        dm = rho[u] * dq + q * drho[u]
        for node, sign in ((i, 1), (j, -1)):
            if node == 2:
                continue
            if u != 2:
                frozen[node, u] += sign * CP * m
            f[node] += sign * m
            jac[node] += sign * dm
            f[node+2] += sign * CP * m * t[u]
            jac[node+2] += sign * CP * (dm*t[u] + m*dt[u])
    return f, jac, tuple(signs), frozen


def norm(f):
    return np.max(np.abs(f) / TOL[:len(f)])


def step(y, case, n, residual, f, jac):
    delta = np.linalg.solve(jac[:n, :n], -f[:n])
    for i in range(20):
        candidate = y.copy()
        candidate[:n] += delta * 0.5**i
        if np.all((-80 < candidate[2:]) & (candidate[2:] < 120)):
            if norm(residual(candidate, case)[0][:n]) < norm(f[:n]):
                return candidate
    raise RuntimeError("line search stalled")


def solve(case, method):
    if method not in ("Picard", "Anderson", "Newton"):
        raise ValueError(method)
    y = np.array([0., 0., *case.previous], dtype=float)
    calls = 0

    def residual(state, params):
        nonlocal calls
        calls += 1
        return evaluate(state, params)

    history = []
    accepted = 0
    for it in range(101):
        f, jac, signs, h = residual(y, case)
        if norm(f) <= 1:
            return y, it, accepted, calls
        if method == "Newton":
            y = step(y, case, 4, residual, f, jac)
            continue
        for _ in range(50):
            if norm(f[:2]) <= 1:
                break
            y = step(y, case, 2, residual, f, jac)
            f, jac, signs, h = residual(y, case)
        else:
            raise RuntimeError("pressure did not converge")
        # Freeze mass flows for the temperature solve.
        r = np.linalg.solve(h, -f[2:])
        plain = y.copy()
        plain[2:] += r
        y = plain
        if method == "Anderson":
            if history and history[-1][2] != signs:
                history.clear()
            history.append((plain[2:], r, signs))
            history = history[-3:]
            if len(history) > 1:
                dr = np.diff(np.array([v[1] for v in history]), axis=0).T
                dg = np.diff(np.array([v[0] for v in history]), axis=0).T
                gamma = np.linalg.lstsq(dr, r, rcond=1e-10)[0]
                trial = plain.copy()
                trial[2:] -= dg @ gamma
                if np.all((-80 < trial[2:]) & (trial[2:] < 120)):
                    ft, _, st, _ = residual(trial, case)
                    if st == signs and norm(ft) < norm(residual(plain, case)[0]):
                        y = trial
                        accepted += 1
                        continue
                history.clear()
    raise RuntimeError("coupling did not converge")


CASES = {
    "winter": Case(0., 0., (1200., 0.)),
    "summer": Case(34., 1., (-800., 200.), (26., 27.)),
    "wind+": Case(20., 2., (200., 200.)),
    "wind-": Case(20., -2., (200., 200.)),
    "low": Case(20., 0.001, (5., 0.), (20., 20.)),
    "minute": Case(0., 0., (3500., 0.), dt=60.),
    "balanced": Case(20., 0., (0., 0.), (20., 20.)),
}


def check():
    # At zero flow upwinding changes side. Test both one-sided derivatives.
    case = CASES["balanced"]
    state = np.array([0., 0., 20., 20.])
    base, jac, _, _ = evaluate(state, case)
    for delta in (1e-6, -1e-6):
        fd = np.column_stack([(evaluate(state + d, case)[0] - base) / delta
                              for d in np.eye(4) * delta])
        np.testing.assert_allclose(jac, fd, rtol=2e-5, atol=1e-6)
    print("case | iterations [Picard, Anderson, Newton] | Anderson accepted | evaluations")
    wind_signs = []
    for name, case in CASES.items():
        y0 = np.array([0.53, -0.82, 21.3, 24.2])
        _, jac, _, _ = evaluate(y0, case)
        fd = np.column_stack([(evaluate(y0 + d, case)[0] - evaluate(y0 - d, case)[0]) / 2e-6
                              for d in np.eye(4) * 1e-6])
        np.testing.assert_allclose(jac, fd, rtol=2e-5, atol=1e-6)
        results = [solve(case, m) for m in ("Picard", "Anderson", "Newton")]
        for y, _, _, _ in results:
            np.testing.assert_allclose(y, results[0][0], atol=1e-5, rtol=0)
            assert norm(evaluate(y, case)[0]) <= 1
        if name.startswith("wind"):
            wind_signs.append(evaluate(results[0][0], case)[2][-1])
        print(name, [v[1] for v in results], results[1][2], [v[3] for v in results])
    assert wind_signs[0] * wind_signs[1] == -1


if __name__ == "__main__":
    check()
