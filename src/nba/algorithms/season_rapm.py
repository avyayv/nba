"""RAPM with a rating per player per season, tied together across seasons.

Plain RAPM (``rapm.py``) gives each player one rating and pulls it toward league
average. Here every player has an offensive and a defensive rating for each season, and
the prior says how a player's seasons relate to each other:

    rating[s]    = career + deviation[s]
    deviation[s] = rho * deviation[s - 1] + this season's change

A rating is expected to sit close to the player's neighbouring seasons, may drift
further from seasons long ago, and stays anchored to his career level. Written as a
covariance, two of his seasons ``gap`` apart have

    cov(rating[s], rating[s + gap]) = (career + rho ** gap) / alpha

Fitting is the usual possession-weighted least squares on stints, with the penalty
``alpha * rating' K^-1 rating`` for each player (K is the matrix above without the
alpha), in place of plain ridge's ``alpha * rating²``. Each season gets its own
unpenalized intercept, because league scoring drifts, and home court gets one too.

A player who hasn't played yet this season is projected from his earlier seasons: the
prior's best guess for this season given what was fitted for them.

The defaults were chosen by forecasting each season's later games from its earlier
games (``research/career-season-rapm.md``). Older games need no extra fading: the prior
already trusts last season more than five seasons ago.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

from nba.algorithms.stints import DEF_COLS, OFF_COLS, Stints


@dataclass(frozen=True)
class SeasonPrior:
    alpha: float = 4000.0  # overall strength: larger pulls every rating harder toward 0
    career: float = 0.5  # weight of the career level shared by all of a player's seasons
    rho: float = 0.8  # share of last season's deviation that carries into this one
    seasons: int = 6  # earlier seasons fit alongside the current one

    def covariance(self, seasons: np.ndarray) -> np.ndarray:
        """K: the prior covariance of one player's ratings in ``seasons``, times alpha."""
        gap = np.abs(np.subtract.outer(seasons, seasons))
        return self.career + self.rho**gap


def fit_season_rapm(stints: Stints, prior: SeasonPrior = SeasonPrior()) -> pd.DataFrame:
    """Every player's rating for the latest season in ``stints``.

    Fits that season together with the ``prior.seasons`` before it. Returns o_rapm,
    d_rapm and rapm in points per 100 possessions (positive d_rapm is good defense),
    indexed by player id."""
    table = stints.table
    season = int(table["season"].max())
    table = table[table["season"] >= season - prior.seasons]
    n_rows = len(table)
    row_season = table["season"].to_numpy()

    # One unknown per (player, season) on each side, sorted so each player's seasons
    # are adjacent: his penalty is then one block of the penalty matrix.
    off = pd.MultiIndex.from_arrays([table[OFF_COLS].to_numpy().ravel(), row_season.repeat(5)])
    dfn = pd.MultiIndex.from_arrays([table[DEF_COLS].to_numpy().ravel(), row_season.repeat(5)])
    cells = off.append(dfn).unique().sort_values()
    n = len(cells)
    player, cell_season = (cells.get_level_values(i).to_numpy() for i in (0, 1))

    # Columns: an intercept per season, home court, then offense cells, defense cells.
    # Each stint sets its season's intercept, the home flag, and its ten players' cells.
    seasons = np.unique(row_season)
    k = len(seasons) + 1
    stint = np.arange(n_rows)
    rows = np.concatenate([stint, stint, stint.repeat(5), stint.repeat(5)])
    cols = np.concatenate(
        [
            np.searchsorted(seasons, row_season),
            np.full(n_rows, k - 1),
            k + cells.get_indexer(off),
            k + n + cells.get_indexer(dfn),
        ]
    )
    home = table["off_home"].to_numpy(float)
    vals = np.concatenate([np.ones(n_rows), home, np.ones(10 * n_rows)])
    X = sp.csr_matrix((vals, (rows, cols)), shape=(n_rows, k + 2 * n))
    poss = table["poss"].to_numpy(float)
    y = 100 * table["pts"].to_numpy(float) / poss

    # Weighted least squares plus the prior: (X'WX + penalty) beta = X'Wy.
    XtW = X.T.multiply(poss).tocsr()
    A = (XtW @ X).toarray()
    by_player = np.split(np.arange(n), np.flatnonzero(np.diff(player)) + 1)
    penalty = scipy.linalg.block_diag(
        *(prior.alpha * np.linalg.inv(prior.covariance(cell_season[i])) for i in by_player)
    )
    A[k : k + n, k : k + n] += penalty
    A[k + n :, k + n :] += penalty
    beta = scipy.linalg.solve(A, XtW @ y, assume_a="pos")
    o, d = beta[k : k + n], beta[k + n :]

    ratings = {}
    for i in by_player:
        weights = _this_season(cell_season[i], season, prior)
        ratings[player[i[0]]] = (weights @ o[i], -(weights @ d[i]))
    out = pd.DataFrame.from_dict(ratings, orient="index", columns=["o_rapm", "d_rapm"])
    out.index.name = "player_id"
    out["rapm"] = out["o_rapm"] + out["d_rapm"]
    return out


def _this_season(seasons: np.ndarray, season: int, prior: SeasonPrior) -> np.ndarray:
    """Weights turning a player's fitted ratings in ``seasons`` into his rating for
    ``season``: that season's own rating if he has played in it, otherwise the prior's
    projection, E[rating[season] | ratings in ``seasons``]."""
    if seasons[-1] == season:
        return np.eye(len(seasons))[-1]
    K = prior.covariance(np.append(seasons, season))
    return np.linalg.solve(K[:-1, :-1], K[:-1, -1])
