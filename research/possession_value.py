"""Price the *next* possession, including awarded but unattempted free throws.

Use only official foul qualifiers and events published by the tick. Substitutions
and timeouts at a dead ball do not erase outstanding shots. A made basket hands
the other team the ball; a missed shot leaves the next possession unresolved.
Stars' free-throw rates come only from earlier games, shrunk toward 78%.
"""

import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from standings_incentive import standings


def estimate(actions, h, a, ticks, prior):
    feed = []
    team_ids = {}
    loc = defaultdict(list)
    bonus = set()
    rows = []
    last = -1
    i = 0
    src = {}
    for seq, e in enumerate(actions):
        if not e.get("timeActual") or not e.get("edited"):
            continue
        at = datetime.fromisoformat(e["timeActual"]).timestamp()
        posted = max(at, datetime.fromisoformat(e["edited"]).timestamp())
        feed.append((posted, seq, at, e))
    feed.sort(key=lambda r: (r[0], r[1]))
    for tick in ticks:
        while i < len(feed) and feed[i][0] <= tick:
            _, seq, at, e = feed[i]
            i += 1
            key = e["period"], e["clock"]
            src[seq] = (at, e)
            loc[key].append(seq)
            last = max(last, seq)
            if e.get("teamTricode") in (h, a):
                team_ids[e["teamId"]] = 1 if e["teamTricode"] == h else -1
            if e["actionType"] == "foul" and "inpenalty" in e.get("qualifiers", []):
                bonus.add((key[0], e.get("teamTricode")))
        if last < 0:
            rows.append((0, 0, 0))
            continue
        _, e = src[last]
        key = e["period"], e["clock"]
        m, s = e["clock"][2:-1].split("M")
        sec = 60 * int(m) + float(s)
        ball = owed = expected = 0.0
        lastlive = 0.0
        for seq in sorted(loc[key]):
            at, p = src[seq]
            k = p["actionType"]
            sub = p.get("subType", "")
            side = team_ids.get(p.get("teamId"), 0)
            pos = team_ids.get(p.get("possession"), 0)
            if k in ("substitution", "timeout", "instantreplay", "stoppage"):
                continue
            lastlive = at
            if k == "foul":
                award = next(
                    (n for n in (1, 2, 3) if f"{n}freethrow" in p.get("qualifiers", [])), 0
                )
                shooter = p.get("foulDrawnPersonId")
                owed = -side * award
                expected = owed * prior.get(shooter, 0.78)
                ball = pos if not award else 0
            elif k == "freethrow" and " of " in sub:
                j, n = map(int, sub.split(" of "))
                owed = side * (n - j)
                expected = owed * prior.get(p.get("personId"), 0.78)
                ball = -side if not owed and p.get("shotResult") == "Made" else 0
            elif k in ("2pt", "3pt", "rebound", "turnover", "jumpball"):
                if k in ("2pt", "3pt"):
                    ball = -side if p.get("shotResult") == "Made" else 0
                elif k == "turnover":
                    ball = -side
                else:
                    ball = pos
                owed = expected = 0
        # The offense normally gains ~half a possession's points relative to a neutral
        # start. After a trip to the line, the defending team generally gets next ball.
        decay = max(0.0, 1 - (tick - lastlive) / 24)
        next_points = 0.55 * ball * decay
        award_points = (expected - 0.45 * np.sign(owed)) if owed else 0.0
        foul_advantage = (int((key[0], a) in bonus) - int((key[0], h) in bonus)) * sec / 720
        rows.append((next_points, award_points, foul_advantage))
    return np.array(rows)


def features(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        b = db.sql("""select game_date,player_id,ftm,fta from box where season>=2022
           and season_type='regular' and fta>0 order by game_date""").df()
        g = db.sql("select game_id id,home,away from games").df().set_index("id")
    days = dict(tuple(x.groupby("date")))
    hist = {}
    out = []
    for day, slate in b.groupby("game_date", sort=True):
        if day in days:
            prior = {p: (m + 39) / (n + 50) for p, (m, n) in hist.items()}
            for gid, v in days[day].groupby("id"):
                with gzip.open(data / "nba/playbyplay" / f"{gid}.json.gz") as f:
                    actions = json.load(f)["game"]["actions"]
                vals = estimate(actions, *g.loc[gid], v.epoch.to_numpy(), prior)
                z = v[["id", "epoch"]].copy()
                z[["ball_points", "awarded_points", "quarter_bonus"]] = (
                    vals / v.home.to_numpy()[:, None]
                )
                out.append(z)
        for p in slate.itertuples():
            m, n = hist.get(p.player_id, (0, 0))
            hist[p.player_id] = (0.98 * m + p.ftm, 0.98 * n + p.fta)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = features(d, x)
    f.to_parquet(live.OUT / "possession-value.parquet", index=False)
    x = (
        x.merge(f, on=["id", "epoch"], validate="one_to_one")
        .merge(
            pd.read_parquet(live.OUT / "inferred-five-features.parquet"),
            on=["id", "epoch"],
            validate="one_to_one",
        )
        .merge(standings(d), on="id", validate="many_to_one")
    )
    assert len(x) == n
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [
        EXTRA[2],
        EXTRA[3],
        "season_rotation",
        "expected_starter_premium",
        "starting_surprise",
    ]
    x["corrected_lead"] = x.lead + x.ball_points + x.awarded_points
    fixed = ["corrected_lead" if k == "lead" else k for k in base]
    evaluate(
        x,
        {
            "locked": base,
            "next_possession": fixed,
            "awards_and_bonus": base + ["awarded_points", "quarter_bonus"],
        },
        "possession-value",
    )
