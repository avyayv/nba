"""Regularized Adjusted Plus-Minus.

Each stint is one regression row. The target is the offense's points per 100
possessions; the row is weighted by its possessions, so a 30-possession stint counts
30 times as much as a single possession. The design has one offense column and one
defense column per player (1 if on court in that role), an intercept, and a
home-offense indicator:

    pts/100 = intercept + home * h + sum(offense players) - sum(defense players) + noise

Player effects get a ridge penalty, which shrinks low-sample players toward average and
splits credit between teammates who always share the floor; the intercept and home
term are left unpenalized. The penalty is chosen by cross-validation with folds split
by game, so held-out stints never share a game with training stints.

Solving: with G = X'WX and b = X'Wy partitioned into unpenalized (u) and penalized (p)
blocks, eliminating the unpenalized block gives

    (S + alpha I) beta_p = t,   S = Gpp - Gpu Guu^-1 Gup,   t = bp - Gpu Guu^-1 bu

One eigendecomposition of S then solves every alpha at once, so the full CV sweep
costs one eigh per fold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

from nba.algorithms.stints import DEF_COLS, OFF_COLS, Stints

log = logging.getLogger(__name__)

DEFAULT_ALPHAS = np.geomspace(100, 100_000, 31)
REPLACEMENT_ID = 0
_N_UNPENALIZED = 2  # intercept, home offense


@dataclass(frozen=True)
class RAPMResult:
    """``ratings`` is indexed by player id, sorted by RAPM, with columns
    name, team, poss_off, poss_def, o_rapm, d_rapm, rapm (points per 100 possessions;
    positive d_rapm means better defense). ``cv`` holds the mean held-out weighted MSE
    for each alpha tried, or is None when alpha was fixed."""

    ratings: pd.DataFrame
    alpha: float
    intercept: float
    home_advantage: float
    cv: pd.DataFrame | None


@dataclass(frozen=True)
class _Design:
    X: sp.csr_matrix
    y: np.ndarray
    w: np.ndarray
    games: np.ndarray
    player_ids: np.ndarray
    n_pooled: int


def fit_rapm(
    stints: Stints,
    alpha: float | None = None,
    alphas: np.ndarray = DEFAULT_ALPHAS,
    n_folds: int = 5,
    season_decay: float = 1.0,
    pool_under: float = 0,
    seed: int = 0,
    weights: np.ndarray | None = None,
) -> RAPMResult:
    """Fit RAPM.

    alpha:        ridge penalty; when None it is picked from ``alphas`` by CV.
    season_decay: weight multiplier per season before the most recent one
                  (0.5 = last season counts half, the one before a quarter).
    pool_under:   players with fewer total possessions (offense + defense) share a
                  single "replacement" rating instead of getting their own.
    weights:      extra per-stint weights (aligned with ``stints.table``), multiplied
                  into the possession weights, e.g. to fade older games.
    """
    design = _build_design(stints, season_decay, pool_under, weights)
    G, b = _normal_equations(design.X, design.y, design.w)

    cv = None
    if alpha is None:
        cv = _cross_validate(design, G, b, np.asarray(alphas, dtype=float), n_folds, seed)
        alpha = float(cv["alpha"][cv["mse"].idxmin()])
        if alpha in (alphas[0], alphas[-1]):
            log.warning("CV picked alpha=%g at the edge of the grid; widen `alphas`", alpha)

    beta_u, beta_p = _solve(G, b, np.array([alpha]))
    beta_u, beta_p = beta_u[:, 0], beta_p[:, 0]

    n = len(design.player_ids)
    ratings = pd.DataFrame(
        {
            "o_rapm": beta_p[:n],
            "d_rapm": -beta_p[n:],
        },
        index=pd.Index(design.player_ids, name="player_id"),
    )
    ratings["rapm"] = ratings["o_rapm"] + ratings["d_rapm"]
    ratings = _label(ratings, stints, design)

    return RAPMResult(
        ratings=ratings.sort_values("rapm", ascending=False),
        alpha=alpha,
        intercept=float(beta_u[0]),
        home_advantage=float(beta_u[1]),
        cv=cv,
    )


def _build_design(
    stints: Stints, season_decay: float, pool_under: float, weights: np.ndarray | None
) -> _Design:
    table = stints.table
    off = table[OFF_COLS].to_numpy()
    dfn = table[DEF_COLS].to_numpy()
    poss = table["poss"].to_numpy(dtype=float)

    totals = (
        pd.Series(np.repeat(poss, 5), index=off.ravel())
        .groupby(level=0)
        .sum()
        .add(pd.Series(np.repeat(poss, 5), index=dfn.ravel()).groupby(level=0).sum(), fill_value=0)
    )
    pooled = totals.index[totals < pool_under]
    if len(pooled):
        off = np.where(np.isin(off, pooled), REPLACEMENT_ID, off)
        dfn = np.where(np.isin(dfn, pooled), REPLACEMENT_ID, dfn)

    player_ids = np.unique(np.concatenate([off.ravel(), dfn.ravel()]))
    n_players = len(player_ids)
    off_col = _N_UNPENALIZED + np.searchsorted(player_ids, off)
    def_col = _N_UNPENALIZED + n_players + np.searchsorted(player_ids, dfn)

    n_rows = len(table)
    rows = np.repeat(np.arange(n_rows), 2 + 10)
    cols = np.column_stack([np.zeros(n_rows, int), np.ones(n_rows, int), off_col, def_col]).ravel()
    vals = np.column_stack(
        [np.ones(n_rows), table["off_home"].to_numpy(float), np.ones((n_rows, 10))]
    ).ravel()
    # Duplicate (row, col) pairs, e.g. two pooled players in one lineup, are summed.
    X = sp.csr_matrix((vals, (rows, cols)), shape=(n_rows, _N_UNPENALIZED + 2 * n_players))

    seasons = table["season"].to_numpy()
    w = poss * season_decay ** (seasons.max() - seasons)
    if weights is not None:
        w = w * np.asarray(weights, dtype=float)
    y = 100 * table["pts"].to_numpy(float) / poss
    return _Design(
        X=X,
        y=y,
        w=w,
        games=table["game_id"].to_numpy(),
        player_ids=player_ids,
        n_pooled=len(pooled),
    )


def _normal_equations(X: sp.csr_matrix, y: np.ndarray, w: np.ndarray):
    XtW = X.T.multiply(w).tocsr()
    return (XtW @ X).toarray(), XtW @ y


def _solve(G: np.ndarray, b: np.ndarray, alphas: np.ndarray):
    """Ridge solutions for every alpha; returns (beta_u, beta_p), one column per alpha."""
    k = _N_UNPENALIZED
    Guu, Gup, Gpp = G[:k, :k], G[:k, k:], G[k:, k:]
    bu, bp = b[:k], b[k:]

    Guu_inv_Gup = np.linalg.solve(Guu, Gup)
    S = Gpp - Gup.T @ Guu_inv_Gup
    t = bp - Guu_inv_Gup.T @ bu

    if len(alphas) == 1:  # one penalty: a Cholesky solve is much cheaper than eigh
        A = S + alphas[0] * np.eye(len(S))
        beta_p = scipy.linalg.solve(A, t, assume_a="pos")[:, None]
    else:
        eigvals, Q = np.linalg.eigh(S)
        eigvals = np.clip(eigvals, 0, None)  # S is PSD; clip round-off
        beta_p = Q @ ((Q.T @ t)[:, None] / (eigvals[:, None] + alphas[None, :]))
    beta_u = np.linalg.solve(Guu, bu[:, None] - Gup @ beta_p)
    return beta_u, beta_p


def _cross_validate(
    design: _Design, G: np.ndarray, b: np.ndarray, alphas: np.ndarray, n_folds: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    games, game_index = np.unique(design.games, return_inverse=True)
    fold = (rng.permutation(len(games)) % n_folds)[game_index]

    sq_err = np.zeros(len(alphas))
    total_w = 0.0
    for k in range(n_folds):
        test = fold == k
        X_te, y_te, w_te = design.X[test], design.y[test], design.w[test]
        G_te, b_te = _normal_equations(X_te, y_te, w_te)
        beta_u, beta_p = _solve(G - G_te, b - b_te, alphas)
        pred = X_te @ np.vstack([beta_u, beta_p])
        sq_err += w_te @ (y_te[:, None] - pred) ** 2
        total_w += w_te.sum()

    return pd.DataFrame({"alpha": alphas, "mse": sq_err / total_w})


def _label(ratings: pd.DataFrame, stints: Stints, design: _Design) -> pd.DataFrame:
    table = stints.table
    player_ids = design.player_ids
    poss = table["poss"].to_numpy()

    def possessions(cols: list[str]) -> pd.Series:
        ids = table[cols].to_numpy().ravel()
        return pd.Series(np.repeat(poss, len(cols)), index=ids).groupby(level=0).sum()

    info = stints.players.reindex(player_ids)
    labelled = ratings.join(info[["name", "team"]])
    labelled["poss_off"] = possessions(OFF_COLS).reindex(player_ids, fill_value=0).to_numpy()
    labelled["poss_def"] = possessions(DEF_COLS).reindex(player_ids, fill_value=0).to_numpy()

    if REPLACEMENT_ID in labelled.index:
        labelled.loc[REPLACEMENT_ID, ["name", "team"]] = (
            f"Replacement pool ({design.n_pooled} players)",
            "",
        )
        labelled.loc[REPLACEMENT_ID, ["poss_off", "poss_def"]] = np.nan

    cols = ["name", "team", "poss_off", "poss_def", "o_rapm", "d_rapm", "rapm"]
    return labelled[cols]
