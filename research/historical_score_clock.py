"""Learn what a lead means from earlier NBA seasons, not market quotes.

Freeze a historical scoring surface before the live training panel even starts.
A score-only map distinguishes one-/two-/three-possession leads, time left and
home court. A second map adds opponent-adjusted strength known before tip. Use
these maps, still with the modern rotation features, as candidates in forward CV.
"""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from opponent_form import history
from sklearn.linear_model import LogisticRegression
from standings_incentive import standings


def surface(x, strength):
    root = x.home.to_numpy()
    lead = x.lead.to_numpy()
    margin = lead * root
    remaining = root**2
    elapsed = 1 - remaining
    sign = np.sign(lead)
    # Piecewise-linear point-margin slopes: separate close games and blowouts.
    feats = [root, elapsed * root, lead, lead * elapsed, lead * elapsed**2]
    for pts in (3, 9, 18):
        hinge = sign * np.maximum(np.abs(margin) - pts, 0) / root
        feats.extend([hinge, hinge * elapsed])
    if strength:
        feats.extend([x.form, x.form * elapsed, x.form * (np.minimum(abs(margin), 20) / 20)])
    return np.column_stack(feats)


def earlier(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        g = c.sql("""select game_id id,game_date date,home,away,home_pts-away_pts margin from games
            where game_date<'2023-11-29' and game_id like '002%' order by game_date,game_id""").df()
        # All scoring through the sampled minute; no OT in the state.
        t = c.sql("""with by_minute as (select game_id id, (period-1)*12+
            greatest(0, least(11, floor((720-secs_left)/60)::int)) as bucket,
            sum(pts_home-pts_away) as points from events where season_type='regular'
            and season>=2009 and game_date<'2023-11-29' and period<=4 group by all)
            select id,bucket,sum(points) over(partition by id order by bucket) as margin
            from by_minute qualify bucket<42""").df()
    g["form"] = g.id.map(history(g, 0.12))
    g["won"] = (g.margin > 0).astype(int)
    q = t.merge(g[["id", "date", "form", "won"]], on="id", validate="many_to_one")
    q["home"] = np.sqrt(1 - (q.bucket + 1) / 48)
    q["lead"] = q.margin / q.home
    q["form"] *= q.home
    return q


if __name__ == "__main__":
    d = Path(sys.argv[1])
    q = earlier(d)
    x = panel()
    n = len(x)
    x = x.merge(
        pd.read_parquet(live.OUT / "inferred-five-features.parquet"),
        on=["id", "epoch"],
        validate="one_to_one",
    ).merge(standings(d), on="id", validate="many_to_one")
    assert len(x) == n and q.date.max() < x.date.min()
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [
        EXTRA[2],
        EXTRA[3],
        "season_rotation",
        "expected_starter_premium",
        "starting_surprise",
    ]
    specs = {"revealed_starters": base}
    print("Historical surface games", q.id.nunique(), "last date", q.date.max(), flush=True)
    weight = 2 ** (
        (pd.to_datetime(q.date) - pd.Timestamp("2023-11-29")).dt.days / (365 * 4)
    ) / q.groupby("id").id.transform("size")
    for name, prior in [("old_clock", False), ("old_strength_clock", True)]:
        model = LogisticRegression(C=10, fit_intercept=False, max_iter=600, tol=1e-8).fit(
            surface(q, prior), q.won, sample_weight=weight
        )
        x[name] = model.decision_function(surface(x, prior))
        specs[name] = [c for c in base if c not in ["lead", "home", *live.CLOCK]] + [name]
    evaluate(x, specs, "historical-clock")
