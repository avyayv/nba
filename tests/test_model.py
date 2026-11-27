import numpy as np
import pandas as pd
import pytest

from nba.algorithms.rapm import REPLACEMENT_ID, fit_rapm
from nba.algorithms.stints import Stints

HOME_EDGE = 1.5
LEAGUE_RATE = 112.0


def _simulated_league(n_games, n_teams=10, roster=9, seed=0):
    """Stints from a league with known per-player offense/defense effects."""
    rng = np.random.default_rng(seed)
    rosters = np.arange(1, n_teams * roster + 1).reshape(n_teams, roster)
    n_players = rosters.size
    o_true = rng.normal(0, 3, n_players + 1)
    d_true = rng.normal(0, 3, n_players + 1)  # positive = prevents points

    rows = []
    for g in range(n_games):
        home, away = rng.choice(n_teams, 2, replace=False)
        for _ in range(12):
            lineups = {
                t: np.sort(rng.choice(rosters[t], 5, replace=False, p=_minutes(roster)))
                for t in (home, away)
            }
            for off, dfn in ((home, away), (away, home)):
                poss = int(rng.integers(2, 15))
                rate = (
                    LEAGUE_RATE
                    + HOME_EDGE * (off == home)
                    + o_true[lineups[off]].sum()
                    - d_true[lineups[dfn]].sum()
                )
                pts = rate * poss / 100 + rng.normal(0, 1.1 * np.sqrt(poss))
                row = {
                    "season": 2026 - (g % 2),
                    "game_id": f"g{g}",
                    "off_team": f"T{off}",
                    "def_team": f"T{dfn}",
                    "off_home": off == home,
                    "poss": poss,
                    "pts": pts,
                }
                row |= {f"off_{i}": p for i, p in enumerate(lineups[off])}
                row |= {f"def_{i}": p for i, p in enumerate(lineups[dfn])}
                rows.append(row)

    table = pd.DataFrame(rows)
    players = pd.DataFrame(
        {"name": [f"P{p}" for p in rosters.ravel()], "team": "", "games": 0},
        index=rosters.ravel(),
    )
    stints = Stints(table=table, players=players, dropped_points=0.0)
    return stints, o_true, d_true


def _minutes(roster):
    """Starters play more than the bench, as in real rotations."""
    weights = np.linspace(2.0, 0.4, roster)
    return weights / weights.sum()


@pytest.fixture(scope="module")
def small_league():
    return _simulated_league(n_games=200)


@pytest.fixture(scope="module")
def large_league():
    return _simulated_league(n_games=2000)


def _reference_fit(stints, alpha, season_decay, pool_under):
    """Weighted ridge solved directly on a dense design built independently of the model."""
    t = stints.table
    off = t[[f"off_{i}" for i in range(5)]].to_numpy()
    dfn = t[[f"def_{i}" for i in range(5)]].to_numpy()
    poss = t["poss"].to_numpy(float)

    total = {}
    for lineup in (off, dfn):
        for row, p in zip(lineup, poss, strict=True):
            for pid in row:
                total[pid] = total.get(pid, 0) + p
    col_of = {}
    for pid in sorted(total):
        key = REPLACEMENT_ID if total[pid] < pool_under else pid
        col_of[pid] = key
    ids = sorted(set(col_of.values()))
    index = {pid: i for i, pid in enumerate(ids)}
    n = len(ids)

    X = np.zeros((len(t), 2 + 2 * n))
    X[:, 0] = 1
    X[:, 1] = t["off_home"].to_numpy(float)
    for r in range(len(t)):
        for pid in off[r]:
            X[r, 2 + index[col_of[pid]]] += 1
        for pid in dfn[r]:
            X[r, 2 + n + index[col_of[pid]]] += 1

    seasons = t["season"].to_numpy()
    w = poss * season_decay ** (seasons.max() - seasons)
    y = 100 * t["pts"].to_numpy() / poss
    penalty = alpha * np.diag([0.0, 0.0] + [1.0] * (2 * n))
    beta = np.linalg.solve(X.T @ (w[:, None] * X) + penalty, X.T @ (w * y))
    return beta, ids


@pytest.mark.parametrize("season_decay, pool_under", [(1.0, 0), (0.5, 2500)])
def test_fixed_alpha_fit_matches_direct_weighted_ridge(small_league, season_decay, pool_under):
    stints, _, _ = small_league
    result = fit_rapm(stints, alpha=750.0, season_decay=season_decay, pool_under=pool_under)
    beta, ids = _reference_fit(stints, 750.0, season_decay, pool_under)
    n = len(ids)

    ratings = result.ratings.loc[ids]
    np.testing.assert_allclose(result.intercept, beta[0], atol=1e-6)
    np.testing.assert_allclose(result.home_advantage, beta[1], atol=1e-6)
    np.testing.assert_allclose(ratings["o_rapm"], beta[2 : 2 + n], atol=1e-6)
    np.testing.assert_allclose(ratings["d_rapm"], -beta[2 + n :], atol=1e-6)
    assert (REPLACEMENT_ID in ratings.index) == (pool_under > 0)


def test_cross_validated_fit_recovers_true_player_effects(large_league):
    stints, o_true, d_true = large_league
    result = fit_rapm(stints)
    ratings = result.ratings.drop(index=REPLACEMENT_ID, errors="ignore")
    ids = ratings.index.to_numpy()

    assert np.corrcoef(ratings["o_rapm"], o_true[ids])[0, 1] > 0.9
    assert np.corrcoef(ratings["d_rapm"], d_true[ids])[0, 1] > 0.9
    assert result.home_advantage == pytest.approx(HOME_EDGE, abs=1.0)  # ~3 standard errors
    cv = result.cv
    assert cv["alpha"].iloc[0] < result.alpha < cv["alpha"].iloc[-1]  # interior optimum
