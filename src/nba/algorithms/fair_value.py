"""Price a projected role by redistributing matched annual payroll, not predicting deals."""

import pandas as pd

REPLACEMENT = -2.0  # assume five replacements trail an average lineup by 10 per 100
MIN_MATCHES = 300  # at least ten contracts per team on average


def fair_values(current, salaries):
    """Annual dollars indexed by NBA id, and the calibration behind them."""
    minutes = current.proj_minutes.clip(0, 48)
    impact = (current.avpm - REPLACEMENT).clip(lower=0) * minutes / 48
    matched = salaries.reindex(impact.dropna().index).dropna()
    total = impact.loc[matched.index].sum()
    if len(matched) < MIN_MATCHES or total <= 0:
        return pd.Series(index=current.index, dtype="Int64"), None

    floor = matched.quantile(0.10)
    rate = (matched - floor).sum() / total
    values = (floor + impact * rate).round().astype("Int64")
    return values, {"matches": len(matched), "floor": round(floor), "per_point": round(rate)}
