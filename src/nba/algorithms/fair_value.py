"""Price a projected role by redistributing matched annual payroll, not predicting deals."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

REPLACEMENT = -2.0  # assume five replacements trail an average lineup by 10 per 100
MIN_MATCHES = 300  # at least ten contracts per team on average


def _weight(impact, k):
    # Nearly quadratic close to replacement, nearly linear for stars. At k=0 use
    # the linear limit, including for players with zero impact above replacement.
    return impact**2 / (impact + k) if k else impact


def fair_values(current, salaries):
    """Annual dollars indexed by NBA id, and the calibration behind them."""
    minutes = current.proj_minutes.clip(0, 48)
    impact = (current.avpm - REPLACEMENT).clip(lower=0) * minutes / 48
    matched = salaries.reindex(impact.dropna().index).dropna()
    x = np.sort(impact.loc[matched.index].to_numpy(dtype=float))
    if len(matched) < MIN_MATCHES or x[-1] <= 0:
        return pd.Series(index=current.index, dtype="Int64"), None

    floor = matched.quantile(0.10)
    budget = (matched - floor).sum()
    # Match distributions, not individual deals. The curve is increasing, so the
    # sorted impacts stay in salary order for every k. Logs measure relative error.
    target = np.log(np.sort(matched.to_numpy(dtype=float)))

    def loss(k):
        weights = _weight(x, k)
        estimates = floor + budget * weights / weights.sum()
        return np.mean((np.log(estimates) - target) ** 2)

    # If the shape doesn't improve the fit (e.g. identical roles), stay linear.
    fit = minimize_scalar(loss, bounds=(0, 10), method="bounded")
    k = float(fit.x) if fit.success and fit.fun < loss(0) - 1e-12 else 0.0
    multiplier = budget / _weight(x, k).sum()
    values = (floor + multiplier * _weight(impact, k)).round().astype("Int64")
    return values, {
        "matches": len(matched),
        "floor": round(floor),
        "k": k,
        "multiplier": round(multiplier),
    }
