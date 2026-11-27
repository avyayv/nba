"""The two per-stat projection filters, run for every player at once.

Each player's games are laid out on one row of a [players x games] panel, ordered by
date, so a filter steps through game 1 for everyone, then game 2, and so on. Every
step produces the projection a player had going *into* that game (what we're trying
to predict), then folds the game in.

* Exponential decay: a weighted average of everything the player has done, where a
  game from ``t`` days ago counts ``0.5 ** (t / half_life)``. A prior worth ``kappa``
  units of exposure keeps small samples near the population mean.

* Kalman filter: the player's true rate is a hidden state that drifts as a random walk
  (``q`` variance per day, plus a jump ``q_move`` when he changes teams). Each game is a
  noisy reading of it with variance ``c / exposure``. Uncertainty grows over the
  offseason, so the filter learns faster at the start of a season and after a trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba.algorithms.stats import Stat, observations

EPOCH = pd.Timestamp("2000-01-01")


@dataclass(frozen=True)
class Panel:
    player_ids: np.ndarray  # [P]
    day: np.ndarray  # [P, G] days since EPOCH (nan past a player's last cell)
    moved: np.ndarray  # [P, G] team differs from the player's previous game
    length: np.ndarray  # [P] cells in use per player
    row: np.ndarray  # [P, G] index into the box table, -1 for padding or the as-of cell
    newcomer: np.ndarray  # [P] first seen after the data's opening month

    @property
    def shape(self) -> tuple[int, int]:
        return self.day.shape

    def place(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Spread a per-box-row array onto the panel."""
        out = np.full(self.shape, fill, dtype=float)
        used = self.row >= 0
        out[used] = values[self.row[used]]
        return out

    def gather(self, grid: np.ndarray) -> np.ndarray:
        """Inverse of ``place``: panel values back onto box rows."""
        out = np.full(int(self.row.max()) + 1, np.nan)
        used = self.row >= 0
        out[self.row[used]] = grid[used]
        return out


def build_panel(box: pd.DataFrame, as_of: pd.Timestamp | None = None) -> Panel:
    """Lay out ``box`` (one row per player-game, any order) by player and date. With
    ``as_of``, every player also gets a final empty cell on that date, where the filters
    leave their current projection."""
    order = np.lexsort(
        (box["game_id"].to_numpy(), box["game_date"].to_numpy(), box["player_id"].to_numpy())
    )
    sorted_box = box.iloc[order]
    pids, player_idx = np.unique(sorted_box["player_id"].to_numpy(), return_inverse=True)
    game_idx = sorted_box.groupby("player_id").cumcount().to_numpy()
    counts = np.bincount(player_idx)

    n_cells = counts + (1 if as_of is not None else 0)
    shape = (len(pids), int(n_cells.max()))
    day = np.full(shape, np.nan)
    row = np.full(shape, -1, dtype=np.int64)
    moved = np.zeros(shape, dtype=bool)

    days = (pd.to_datetime(sorted_box["game_date"]) - EPOCH).dt.days.to_numpy(dtype=float)
    day[player_idx, game_idx] = days
    row[player_idx, game_idx] = order
    teams = sorted_box["team"].to_numpy()
    prev_team = np.roll(teams, 1)
    moved[player_idx, game_idx] = (game_idx > 0) & (teams != prev_team)
    if as_of is not None:
        day[np.arange(len(pids)), counts] = (as_of - EPOCH).days

    first_day = np.nanmin(day[:, 0])
    return Panel(
        player_ids=pids,
        day=day,
        moved=moved,
        length=n_cells,
        row=row,
        newcomer=day[:, 0] > first_day + 30,
    )


@dataclass(frozen=True)
class StatData:
    made: np.ndarray  # [P, G]
    exposure: np.ndarray  # [P, G]
    prior: np.ndarray  # [P] prior mean per player

    @property
    def rate(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.exposure > 0, self.made / self.exposure, np.nan)


def stat_data(panel: Panel, box: pd.DataFrame, stat: Stat, priors: dict[str, float]) -> StatData:
    made, exposure = observations(box, stat)
    prior = np.where(panel.newcomer, priors["newcomer"], priors["veteran"])
    return StatData(panel.place(made), panel.place(exposure), prior)


def decay_filter(panel: Panel, data: StatData, half_life: float, kappa: float) -> np.ndarray:
    """Pre-game exponentially weighted projection for every cell."""
    n_players, n_cells = panel.shape
    sum_made = np.zeros(n_players)
    sum_exposure = np.zeros(n_players)
    last = panel.day[:, 0].copy()
    out = np.full(panel.shape, np.nan)
    prior_mass = kappa * data.prior
    for g in range(n_cells):
        active = g < panel.length
        day = np.where(active, panel.day[:, g], last)
        fade = 0.5 ** ((day - last) / half_life)
        sum_made *= fade
        sum_exposure *= fade
        out[:, g] = (sum_made + prior_mass) / (sum_exposure + kappa)
        sum_made += data.made[:, g]
        sum_exposure += data.exposure[:, g]
        last = day
    return out


def kalman_filter(
    panel: Panel, data: StatData, tau2: float, q: float, c: float, q_move: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-game Kalman mean and variance for every cell."""
    n_players, n_cells = panel.shape
    mean = data.prior.astype(float).copy()
    var = np.full(n_players, tau2)
    last = panel.day[:, 0].copy()
    means = np.full(panel.shape, np.nan)
    variances = np.full(panel.shape, np.nan)
    for g in range(n_cells):
        active = g < panel.length
        day = np.where(active, panel.day[:, g], last)
        var = var + q * (day - last) + q_move * panel.moved[:, g]
        means[:, g] = mean
        variances[:, g] = var

        exposure = data.exposure[:, g]
        seen = exposure > 0
        noise = c / np.where(seen, exposure, 1.0)
        gain = np.where(seen, var / (var + noise), 0.0)
        reading = np.where(seen, data.made[:, g] / np.where(seen, exposure, 1.0), mean)
        mean = mean + gain * (reading - mean)
        var = var * (1 - gain)
        last = day
    return means, variances


def weighted_mse(projection: np.ndarray, data: StatData, mask: np.ndarray) -> float:
    """Exposure-weighted squared error of pre-game projections against what happened."""
    use = mask & (data.exposure > 0)
    w = data.exposure[use]
    err = data.rate[use] - projection[use]
    return float((w * err * err).sum() / w.sum())
