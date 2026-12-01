import numpy as np
import pandas as pd
import pytest

from nba.algorithms.season_rapm import fit_season_rapm
from nba.algorithms.stints import Stints

SEASONS = (2024, 2025, 2026)
SITTER = 1  # plays 2024 and 2025 at +5 on offense, then misses all of 2026


def _league(games_per_season=400, n_teams=10, roster=8, seed=0):
    """Stints from a league where each player has a career level plus a different
    deviation every season, on offense and on defense."""
    rng = np.random.default_rng(seed)
    rosters = np.arange(1, n_teams * roster + 1).reshape(n_teams, roster)
    n = rosters.size + 1
    career_o, career_d = rng.normal(0, 2, n), rng.normal(0, 2, n)
    o_true = {s: career_o + rng.normal(0, 1.5, n) for s in SEASONS}
    d_true = {s: career_d + rng.normal(0, 1.5, n) for s in SEASONS}  # positive = good
    for s in SEASONS:
        o_true[s][SITTER] = 5.0

    rows = []
    for season in SEASONS:
        for g in range(games_per_season):
            home, away = rng.choice(n_teams, 2, replace=False)
            for _ in range(12):
                lineups = {}
                for t in (home, away):
                    pool = rosters[t]
                    if season == 2026:
                        pool = pool[pool != SITTER]
                    lineups[t] = rng.choice(pool, 5, replace=False)
                for off, dfn in ((home, away), (away, home)):
                    poss = int(rng.integers(2, 15))
                    rate = (
                        112
                        + 1.5 * (off == home)
                        + o_true[season][lineups[off]].sum()
                        - d_true[season][lineups[dfn]].sum()
                    )
                    row = {
                        "season": season,
                        "game_id": f"{season}-{g}",
                        "off_home": off == home,
                        "poss": poss,
                        # about the NBA's noise: 100 * points has variance ~3,500 per possession
                        "pts": rate * poss / 100 + rng.normal(0, 0.6 * np.sqrt(poss)),
                    }
                    row |= {f"off_{i}": p for i, p in enumerate(lineups[off])}
                    row |= {f"def_{i}": p for i, p in enumerate(lineups[dfn])}
                    rows.append(row)
    stints = Stints(table=pd.DataFrame(rows), players=pd.DataFrame(), dropped_points=0.0)
    return stints, o_true, d_true


@pytest.fixture(scope="module")
def fitted():
    stints, o_true, d_true = _league()
    return fit_season_rapm(stints), o_true, d_true


def test_ratings_are_for_the_latest_season(fitted):
    ratings, o_true, d_true = fitted
    played = ratings.index[ratings.index != SITTER]
    for fit, truth in ((ratings["o_rapm"], o_true), (ratings["d_rapm"], d_true)):
        latest = np.corrcoef(fit[played], truth[2026][played])[0, 1]
        oldest = np.corrcoef(fit[played], truth[2024][played])[0, 1]
        assert latest > 0.8
        assert latest > oldest + 0.1


def test_player_without_games_this_season_is_projected_from_earlier_seasons(fitted):
    ratings, _, _ = fitted
    assert 2 < ratings.loc[SITTER, "o_rapm"] < 5.5
