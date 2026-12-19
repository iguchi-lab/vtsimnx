"""Hourly equipment diagnostics for the Tokyo matrix, excluding warmup."""
import numpy as np


def unmet_hours(unmet, power, sensible, latent):
    """Identify zero-power, zero-duty trials without inferring a control cause."""
    u, p, s, l = (np.asarray(a, dtype=float) for a in (unmet, power, sensible, latent))
    if u.ndim != 1 or not u.size or any(
        a.shape != u.shape or not np.isfinite(a).all() for a in (u, p, s, l)
    ):
        raise ValueError("Expected matching finite hourly series")
    if any((a < 0).any() for a in (p, s, l)):
        raise ValueError("Expected unsigned power and processed heat")
    missed = np.abs(u) > 0.1
    idle = (p == 0) & (s == 0) & (l == 0)
    return {
        "zero_power_and_load": np.flatnonzero(missed & idle).tolist(),
        "power_or_load": np.flatnonzero(missed & ~idle).tolist(),
    }
