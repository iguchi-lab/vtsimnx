"""Hourly equipment diagnostics for the Tokyo matrix, excluding warmup."""
import numpy as np


def _series(unmet, power, sensible, latent):
    u, p, s, l = (np.asarray(a, dtype=float) for a in (unmet, power, sensible, latent))
    if u.ndim != 1 or not u.size or any(
        a.shape != u.shape or not np.isfinite(a).all() for a in (u, p, s, l)
    ):
        raise ValueError("Expected matching finite hourly series")
    if any((a < 0).any() for a in (p, s, l)):
        raise ValueError("Expected unsigned power and processed heat")
    return np.abs(u) > 0.1, p, s, l


def unmet_hours(unmet, power, sensible, latent):
    """Identify zero-power, zero-duty trials without inferring a control cause."""
    missed, p, s, l = _series(unmet, power, sensible, latent)
    idle = (p == 0) & (s == 0) & (l == 0)
    return {
        "zero_power_and_load": np.flatnonzero(missed & idle).tolist(),
        "power_or_load": np.flatnonzero(missed & ~idle).tolist(),
    }


def hourly_operation(unmet, power, sensible, latent):
    """Split missed hours by observed output, independent of requested mode.

    Transitions count changes in positive processed heat within the evaluated
    period. Neither a positive power nor a positive load proves compressor state.
    """
    missed, p, s, l = _series(unmet, power, sensible, latent)
    active = (s > 0) | (l > 0)
    return {
        "unmet_zero_power_and_load": np.flatnonzero(missed & ~active & (p == 0)).tolist(),
        "unmet_power_only": np.flatnonzero(missed & ~active & (p > 0)).tolist(),
        "unmet_with_load": np.flatnonzero(missed & active).tolist(),
        "load_starts": int(np.count_nonzero(~active[:-1] & active[1:])),
        "load_stops": int(np.count_nonzero(active[:-1] & ~active[1:])),
        "sensible_kWh": float(s.sum() / 1000),
        "latent_kWh": float(l.sum() / 1000),
    }
