"""How strong is the announced five? Learn in points from past starting lineups.

A team component absorbs stable coaching/bench value. Credit the remaining
opponent-adjusted margin to the ten starters via ridge. Weekly refits see no
same-week results. Final boxes provide *historical training labels* only;
forecasts require the pre-tip timestamp gate on both archived NBA team sheets.
"""

import gzip
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from confirmed_fives import eligible, sheet
from creator_availability import EXTRA
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from standings_incentive import standings


def fit_strength(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        b = c.sql("""select game_id id, game_date,team,home,player_id from box where starter
            and season>=2019 and season_type='regular' """).df()
        g = c.sql("""select game_id id,game_date,home,away,home_pts-away_pts margin from games
            where season>=2019 and game_id like '002%' order by game_date""").df()
        h = c.sql("""select game_id id,2*sum(pts_home-pts_away) as half_target from events
            where season>=2019 and season_type='regular' and period<=2 group by game_id""").df()
    g = g.merge(h, on="id", validate="one_to_one")
    counts = b.groupby(["id", "home"]).size().unstack().reindex(columns=[True, False])
    g = g[g.id.isin(counts.index[counts.eq(5).all(axis=1)])].reset_index(drop=True)
    b = b[b.id.isin(g.id)]
    f = x[["id", "date"]].drop_duplicates().reset_index(drop=True)
    records = {rec["gameId"]: rec for d in f.date.unique() for rec in sheet(d)}
    known = []
    usable = []
    for p in f.itertuples():
        with gzip.open(data / "nba/boxscore" / f"{p.id}.json.gz") as stream:
            tip = datetime.fromisoformat(json.load(stream)["game"]["gameTimeUTC"]) - timedelta(
                minutes=5
            )
        rec = records.get(p.id)
        info = []
        for side, sign in [("homeTeam", 1), ("awayTeam", -1)]:
            rows = rec[side]["players"] if rec else []
            info.append(
                [(p.Index, r["personId"], sign) for r in rows if r["position"]]
                if eligible(rows, tip)
                else []
            )
        usable.append(all(len(z) == 5 for z in info))
        if usable[-1]:
            known.extend(info[0] + info[1])
    ii, pp, ss = map(np.array, zip(*known, strict=True))
    players = pd.Index(np.unique(np.r_[pp, b.player_id]))
    teams = pd.Index(sorted(set(g.home) | set(g.away)))
    idx = pd.Index(g.id)
    n = len(g)

    def team(h, a):
        i = np.arange(len(h))
        return csr_matrix(
            (
                np.r_[np.ones(len(h)), -np.ones(len(h))],
                (np.r_[i, i], np.r_[teams.get_indexer(h), teams.get_indexer(a)]),
            ),
            shape=(len(h), len(teams)),
        )

    Xp = csr_matrix(
        (np.where(b.home, 1.0, -1.0), (idx.get_indexer(b.id), players.get_indexer(b.player_id))),
        shape=(n, len(players)),
    )
    X = hstack([team(g.home, g.away), Xp * 0.6]).tocsr()
    z = g.set_index("id").reindex(f.id)
    assert not z.home.isna().any()
    Z = hstack(
        [
            team(z.home, z.away),
            csr_matrix((ss, (ii, players.get_indexer(pp))), shape=(len(f), len(players))) * 0.6,
        ]
    ).tocsr()
    dates = pd.to_datetime(g.game_date)
    day = (dates - dates.min()).dt.days.to_numpy()
    week = (pd.to_datetime(f.date) - dates.min()).dt.days.to_numpy() // 7
    keep = np.array(usable)
    for key, target, half in [
        ("five_full", g.margin, 200),
        ("five_recent", g.margin, 75),
        ("five_first_half", g.half_target, 200),
    ]:
        pred = np.zeros(len(f))
        for w in np.unique(week):
            tr = (day < w * 7) & (day >= w * 7 - half * 6)
            te = (week == w) & keep
            if not te.any():
                continue
            m = Ridge(alpha=16, solver="lsqr", tol=1e-6).fit(
                X[tr], target[tr].clip(-40, 40), sample_weight=2 ** ((day[tr] - w * 7) / half)
            )
            pred[te] = m.predict(Z[te]) - m.intercept_
        f[key] = pred
    return f.drop(columns="date")


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = fit_strength(d, x)
    x = (
        x.merge(f, on="id", validate="many_to_one")
        .merge(standings(d), on="id", validate="many_to_one")
        .merge(
            pd.read_csv(live.OUT / "confirmed-five-features.csv", dtype={"id": str}),
            on="id",
            validate="many_to_one",
        )
    )
    assert n == len(x)
    keys = list(f.columns[1:])
    cols = ["five_change", "starter_strength", *keys]
    x[cols] = x[cols].mul(x.home, axis=0)
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [
        EXTRA[2],
        EXTRA[3],
        "season_rotation",
        "five_change",
        "starter_strength",
    ]
    evaluate(x, {"announced_five": base, **{k: base + [k] for k in keys}}, "starting-strength")
