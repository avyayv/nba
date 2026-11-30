"""Research candidates, not live ratings. Fit in units of five-game box AvPM error.

All three point corrections ask the same question: after accounting for the event
and its stage, does knowing the player's group improve the forecast? Small groups
borrow strength from all players at the same stage. No clinical assumptions.
"""

import numpy as np


def expected_error(train, future, *, group=None, prior_windows=40):
    """Shrink stage means toward zero, then group means toward their stage mean."""
    stage = train.groupby("phase").error.agg(["sum", "size"])
    pooled = future.phase.map(stage["sum"] / (stage["size"] + prior_windows)).fillna(0.0)
    if group is None:
        return pooled
    detail = train.groupby(["phase", group]).error.agg(["sum", "size"])
    counts = future.join(detail, on=["phase", group])[["sum", "size"]].fillna(0.0)
    return (counts["sum"] + prior_windows * pooled) / (counts["size"] + prior_windows)


def score_range(calibration, future, coverage, groups=()):
    """Equal-tail empirical prediction bounds relative to the unmodified forecast.

    Grouped quantiles shrink toward the global quantiles (100 pseudo-windows).
    This is empirical calibration, not a guaranteed conditional coverage level.
    """
    tail = (1 - coverage) / 2
    probabilities = [tail, 1 - tail]
    global_bounds = calibration.error.quantile(probabilities).to_numpy()
    if not groups:
        return np.tile(global_bounds, (len(future), 1))
    local = calibration.groupby(list(groups)).error
    summary = local.quantile(probabilities).unstack().assign(n=local.size())
    matched = future.join(summary, on=list(groups))
    weight = matched.n.fillna(0.0).to_numpy()[:, None] / (
        100 + matched.n.fillna(0.0).to_numpy()[:, None]
    )
    return global_bounds + weight * (matched[probabilities].fillna(0.0).to_numpy() - global_bounds)
