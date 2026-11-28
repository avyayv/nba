"""Per-stat box-score projections: tune both filters, then blend them with a GBDT.

For each stat:
  1. Priors: population means for veterans (on a roster when our data begins) and for
     newcomers (everyone who debuts later, who start out worse than average).
  2. Tune the decay filter (half-life, prior weight) and the Kalman filter (prior
     variance, daily drift, observation noise, extra drift on a team change) with
     differential evolution, minimising the exposure-weighted error of each player's
     pre-game projection against the game that followed.
  3. Fit a gradient-boosted tree that turns both filters' projections, plus how much
     data and how much rest a player has, into the final projection.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import differential_evolution
from sklearn.ensemble import HistGradientBoostingRegressor

from nba.algorithms.filters import Panel, StatData, decay_filter, kalman_filter, weighted_mse
from nba.algorithms.stats import Stat

log = logging.getLogger(__name__)

NEWCOMER_PRIOR_GAMES = 40  # a newcomer's prior is the average of debutants' first N games
FEATURES = (
    "decay",
    "kalman",
    "kalman_sd",
    "log_exposure_so_far",
    "log_games_so_far",
    "log_days_rest",
    "prior",
    "newcomer",
)


@dataclass
class StatParams:
    prior_veteran: float
    prior_newcomer: float
    half_life: float  # days
    kappa: float  # prior weight, in exposure units
    tau2: float
    q: float  # per day
    c: float
    q_move: float

    @property
    def priors(self) -> dict[str, float]:
        return {"veteran": self.prior_veteran, "newcomer": self.prior_newcomer}

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def estimate_priors(panel: Panel, data: StatData, first_season_end: float) -> dict[str, float]:
    games = np.arange(panel.shape[1])[None, :]
    seen = data.exposure > 0

    def mean(cells: np.ndarray) -> float:
        return float(data.made[cells & seen].sum() / data.exposure[cells & seen].sum())

    # Veterans in the first season this stat was tracked (fouls drawn start in 2005-06).
    first_seen = panel.day[seen].min()
    first_season_end += first_seen - np.nanmin(panel.day)
    in_first_season = (panel.day >= first_seen) & (panel.day < first_season_end)
    veteran = ~panel.newcomer[:, None] & in_first_season
    newcomer = panel.newcomer[:, None] & (games < NEWCOMER_PRIOR_GAMES)
    return {"veteran": mean(veteran), "newcomer": mean(newcomer)}


def tune(
    panel: Panel, data: StatData, priors: dict[str, float], train: np.ndarray, seed: int = 0
) -> StatParams:
    """Fit both filters' parameters on the ``train`` cells."""
    seen = train & (data.exposure > 0)
    rate = data.made[seen].sum() / data.exposure[seen].sum()
    mean_exposure = data.exposure[seen].mean()
    noise = float((data.exposure[seen] * (data.rate[seen] - rate) ** 2).mean())
    spread = _between_player_variance(data, seen, mean_exposure)

    def decay_loss(x: np.ndarray) -> float:
        return weighted_mse(
            decay_filter(panel, data, np.exp(x[0]), np.exp(x[1]) * mean_exposure), data, train
        )

    def kalman_loss(x: np.ndarray) -> float:
        tau2, q, c, q_move = _kalman_params(x, spread, noise)
        return weighted_mse(kalman_filter(panel, data, tau2, q, c, q_move)[0], data, train)

    search = {"seed": seed, "maxiter": 30, "popsize": 10, "tol": 1e-7, "polish": False}
    decay = differential_evolution(
        decay_loss, [(np.log(2), np.log(4000)), (np.log(0.05), np.log(1000))], **search
    )
    kalman = differential_evolution(kalman_loss, [(-5, 3), (-8, 4), (-3, 2), (-10, 2)], **search)
    tau2, q, c, q_move = _kalman_params(kalman.x, spread, noise)
    return StatParams(
        prior_veteran=priors["veteran"],
        prior_newcomer=priors["newcomer"],
        half_life=float(np.exp(decay.x[0])),
        kappa=float(np.exp(decay.x[1]) * mean_exposure),
        tau2=tau2,
        q=q,
        c=c,
        q_move=q_move,
    )


def _kalman_params(x: np.ndarray, spread: float, noise: float) -> tuple[float, float, float, float]:
    return (
        float(np.exp(x[0]) * spread),
        float(np.exp(x[1]) * spread / 365),
        float(np.exp(x[2]) * noise),
        float(np.exp(x[3]) * spread),
    )


def _between_player_variance(data: StatData, seen: np.ndarray, mean_exposure: float) -> float:
    made = np.where(seen, data.made, 0).sum(axis=1)
    exposure = np.where(seen, data.exposure, 0).sum(axis=1)
    big = exposure > 30 * mean_exposure
    means = made[big] / exposure[big]
    return float(
        max(
            np.average(
                (means - np.average(means, weights=exposure[big])) ** 2, weights=exposure[big]
            ),
            1e-12,
        )
    )


def feature_grid(panel: Panel, data: StatData, params: StatParams) -> np.ndarray:
    """[P, G, len(FEATURES)] pre-game features for every cell."""
    decay = decay_filter(panel, data, params.half_life, params.kappa)
    kalman_mean, kalman_var = kalman_filter(
        panel, data, params.tau2, params.q, params.c, params.q_move
    )
    exposure_so_far = np.cumsum(data.exposure, axis=1) - data.exposure
    games_so_far = np.cumsum(data.exposure > 0, axis=1) - (data.exposure > 0)
    rest = np.diff(panel.day, axis=1, prepend=np.nan)
    rest = np.where(np.isfinite(rest), rest, 1000.0)
    shape = panel.shape
    return np.stack(
        [
            decay,
            kalman_mean,
            np.sqrt(np.maximum(kalman_var, 0)),
            np.log1p(exposure_so_far),
            np.log1p(games_so_far),
            np.log1p(np.clip(rest, 0, None)),
            np.broadcast_to(data.prior[:, None], shape),
            np.broadcast_to(panel.newcomer[:, None].astype(float), shape),
        ],
        axis=-1,
    )


METHODS = ("decay", "kalman", "linear", "gbdt")


@dataclass
class Blender:
    """How one stat's final projection is made from its feature grid: either filter
    alone, a weighted linear mix of the two, or a gradient-boosted tree over all the
    features. ``fit`` keeps whichever predicts the held-out season best."""

    method: str
    linear: list[float] | None = None  # intercept, decay weight, kalman weight
    gbdt: HistGradientBoostingRegressor | None = None

    @classmethod
    def train(cls, method: str, grid: np.ndarray, data: StatData, cells: np.ndarray) -> Blender:
        use = cells & (data.exposure > 0)
        X, y, w = grid[use], data.rate[use], data.exposure[use]
        if method == "linear":
            A = np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1]])
            coef = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))
            return cls(method, linear=[float(c) for c in coef])
        if method == "gbdt":
            model = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=400,
                l2_regularization=1.0,
                random_state=0,
            )
            return cls(method, gbdt=model.fit(X, y, sample_weight=w))
        return cls(method)

    def predict(self, grid: np.ndarray, stat: Stat) -> np.ndarray:
        if self.method == "decay":
            out = grid[..., 0]
        elif self.method == "kalman":
            out = grid[..., 1]
        elif self.method == "linear":
            b0, b1, b2 = self.linear
            out = b0 + b1 * grid[..., 0] + b2 * grid[..., 1]
        else:
            flat = grid.reshape(-1, grid.shape[-1])
            finite = np.isfinite(flat).all(axis=1)
            pred = np.full(len(flat), np.nan)
            pred[finite] = self.gbdt.predict(flat[finite])
            out = pred.reshape(grid.shape[:2])
        return np.clip(out, 0, 1 if stat.is_pct else None)
