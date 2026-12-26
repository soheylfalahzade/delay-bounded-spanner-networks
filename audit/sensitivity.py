"""Do the round-trip savings depend on the synthetic congestion model?"""
import os

import numpy as np

from calibration import mu_calibration as M

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def metr_profiles():
    """Measured relative hourly travel-time factors (>= 1), one row per sensor."""
    speeds = M.load_speeds(os.path.join(ROOT, "data", "metr-la.h5"))
    free = speeds.quantile(0.95)
    hourly = speeds.groupby(speeds.index.hour).median()
    factors = (free / hourly).T.clip(lower=1.0)
    return factors.dropna().to_numpy()


def variants(W, profiles, seed=0):
    """Alternative hourly weights on the same topology and free-flow times."""
    rng = np.random.default_rng(seed)
    base = W.min(axis=1, keepdims=True)
    out = {"repository_model": W,
           "no_congestion": base,
           "noise_sigma_0.2": W * rng.lognormal(0.0, 0.2, W.shape)}
    if profiles is not None:
        out["metr_la_profiles"] = base * profiles[rng.integers(len(profiles), size=len(W))]
    return out
