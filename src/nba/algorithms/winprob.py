"""Win probability from the score, the clock and who is playing.

The home team's margin over the rest of the game is modelled as normal, with mean
``drift * r`` and standard deviation ``SIGMA * sqrt(r)``, where ``r`` is the share of a
48-minute game still to play. So with margin ``m`` now,

    P(home wins) = Phi((m + drift * r) / (SIGMA * sqrt(r)))

``drift`` comes from the two rosters: ``HCA + SLOPE * diff``, where ``diff`` is the home
team's rating minus the away team's, each rating being its active players' AvPM weighted
by expected minutes (the team-page rating, with players who are out given no minutes).

The constants are fitted by maximum likelihood on every 20-second snapshot of 2015-16
to 2024-25 (``fit``), using each team's ratings going into the game for the players who
played. Refit after the capped on/off blend (December 2026). Checked on 2025-26, which the
fit never saw: Brier score 0.144, and each probability decile within about 2 points of how
often those teams won. On 2026-27's first 335 games the Brier score is 0.152: home teams
have won less often than forecast (home advantage is running low this season). Without the AvPM term
the Brier score is 0.169.

``SIGMA`` is larger than the spread of final margins (about 13 points) because leads
shrink: a trailing team plays harder and a leading one rests starters, so a lead is
worth less than a random walk would say.

    uv run --with scipy python -m nba.algorithms.winprob   # refit and print the check
"""

from __future__ import annotations

import math

SIGMA = 20.29
HCA = 3.73
SLOPE = 2.140
# Final margin = MARGIN_HCA + MARGIN_SLOPE * diff (least squares, same seasons; residual
# SD 13.2). Used only to show an expected margin, comparable with a betting spread.
MARGIN_HCA = 2.05
MARGIN_SLOPE = 1.12
MARGIN_SD = 13.2

REGULATION = 2880
QUARTER = 720
OVERTIME = 300
FLOOR = 0.001  # never show 0% or 100% while the game is on


def seconds_left(period: int, clock: float) -> float:
    """Seconds left in regulation, or in the current overtime."""
    return (4 - period) * QUARTER + clock if period <= 4 else clock


def elapsed(period: int, clock: float) -> float:
    """Seconds since tip-off."""
    if period <= 4:
        return (period - 1) * QUARTER + QUARTER - clock
    return REGULATION + (period - 5) * OVERTIME + OVERTIME - clock


def drift(diff: float) -> float:
    return HCA + SLOPE * diff


def expected_margin(diff: float, home_court: bool = True) -> float:
    """Expected final home margin. ``home_court`` False: a neutral floor, no home edge."""
    return (MARGIN_HCA if home_court else 0.0) + MARGIN_SLOPE * diff


def win_prob(margin: float, secs_left: float, diff: float, final: bool = False) -> float:
    """P(home wins). ``margin`` is home minus away; ``diff`` home rating minus away."""
    if final or (secs_left <= 0 and margin != 0):
        return 1.0 if margin > 0 else 0.0
    r = max(secs_left, 0.0) / REGULATION
    if r == 0:
        r = OVERTIME / REGULATION  # tied at the buzzer: an overtime still to play
    z = (margin + drift(diff) * r) / (SIGMA * math.sqrt(r))
    p = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return min(max(p, FLOOR), 1 - FLOOR)


def pregame(diff: float, home_court: bool = True) -> float:
    """P(home wins) before tip-off. ``home_court`` False: a neutral floor (no ``HCA``),
    so two equal teams are a coin flip."""
    if home_court:
        return win_prob(0, REGULATION, diff)
    p = 0.5 * (1 + math.erf(SLOPE * diff / SIGMA / math.sqrt(2)))
    return min(max(p, FLOOR), 1 - FLOOR)


# ------------------------------------------------------------------------------ fit


SAMPLES_SQL = """
WITH strength AS (  -- each team's rating going into the game, players who played
    SELECT game_id, team, sum(avpm * minutes) / sum(minutes) * 5 AS s
    FROM ratings WHERE game_minutes > 0 AND minutes > 0 GROUP BY ALL
), g AS (
    SELECT gm.game_id, h.s - a.s AS diff, gm.home_pts > gm.away_pts AS won
    FROM games gm
    JOIN strength h ON h.game_id = gm.game_id AND h.team = gm.home
    JOIN strength a ON a.game_id = gm.game_id AND a.team = gm.away
), c AS (
    SELECT game_id, season, period, secs_left,
           sum(pts_home - pts_away) OVER (PARTITION BY game_id ORDER BY period, -secs_left) AS m
    FROM events WHERE season BETWEEN ? AND ?
), x AS (
    SELECT *, row_number() OVER (
        PARTITION BY game_id, period, secs_left // 20 ORDER BY secs_left) AS rn
    FROM c
)
SELECT x.season, x.period, x.secs_left, x.m, g.diff, g.won
FROM x JOIN g USING (game_id) WHERE rn = 1
"""


def samples(conn, first: int, last: int):
    """One snapshot every 20 game-seconds of every game in the seasons given."""
    df = conn.execute(SAMPLES_SQL, [first, last]).df()
    df["left"] = [seconds_left(p, s) for p, s in zip(df["period"], df["secs_left"], strict=True)]
    return df


def _probs(params, df):
    import numpy as np
    from scipy.stats import norm

    sigma, hca, slope = params
    r = df["left"].to_numpy() / REGULATION
    r = np.where((r == 0) & (df["m"].to_numpy() == 0), OVERTIME / REGULATION, r)
    r = np.maximum(r, 1e-6)
    z = (df["m"].to_numpy() + (hca + slope * df["diff"].to_numpy()) * r) / (sigma * np.sqrt(r))
    return norm.cdf(z).clip(1e-9, 1 - 1e-9)


def fit(df) -> tuple[float, float, float]:
    """(SIGMA, HCA, SLOPE) maximising the likelihood of who won."""
    import numpy as np
    from scipy.optimize import minimize

    y = df["won"].to_numpy()

    def nll(params):
        p = _probs(params, df)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    return tuple(minimize(nll, [13.0, 2.0, 1.0], method="Nelder-Mead").x)


def check(df, params) -> dict:
    """Brier score and, per probability decile, the mean forecast and how often it won."""
    import numpy as np

    p, y = _probs(params, df), df["won"].to_numpy()
    bins = np.minimum((p * 10).astype(int), 9)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "deciles": [
            (round(float(p[bins == b].mean()), 3), round(float(y[bins == b].mean()), 3))
            for b in range(10)
            if (bins == b).any()
        ],
    }


if __name__ == "__main__":
    import duckdb

    conn = duckdb.connect("data/nba.duckdb", read_only=True)
    params = fit(samples(conn, 2016, 2025))
    print("SIGMA {:.2f}  HCA {:.2f}  SLOPE {:.3f}".format(*params))
    for season in (2026, 2027):
        print(season, check(samples(conn, season, season), params))
