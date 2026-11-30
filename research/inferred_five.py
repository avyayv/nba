"""Estimate the starting-five premium without reading an archived lineup sheet.

A prior comes from the team's last ten actual starting units. As the *current*
Q1 unfolds, classify only players with published evidence: an early touch or an
exit without a prior entry points to a starter; an initial check-in points to a
reserve. Fill unresolved slots from historical starters. No target box fields.
"""

import gzip
import json
import sys
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from standings_incentive import standings

ACTIONS = {
    "2pt",
    "3pt",
    "rebound",
    "jumpball",
    "turnover",
    "steal",
    "block",
    "freethrow",
    "substitution",
}


def roles(events):
    start = set()
    bench = set()
    subbed = False
    for _, pid, kind, sub in sorted(events):
        if kind == "substitution":
            if sub == "in" and pid not in start:
                bench.add(pid)
            elif sub == "out" and pid not in bench:
                start.add(pid)
            subbed = True
        elif not subbed and pid not in bench:
            start.add(pid)
    return start, bench


def features(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        b = db.sql("""select game_date,game_id,team,player_id from box where starter and
            season>=2022 and season_type='regular' order by game_date""").df()
        games = db.sql("select game_id id,home,away from games").df().set_index("id")
    rosters = dict(
        tuple(pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str}).groupby(["id", "team"]))
    )
    days = dict(tuple(x.groupby("date")))
    past = defaultdict(lambda: deque(maxlen=10))
    ratings = {}
    out = []
    for day, slate in b.groupby("game_date", sort=True):
        pending = {}
        if day in days:
            for gid, v in days[day].groupby("id"):
                h, a = games.loc[gid]
                t = v.epoch.to_numpy()
                acc = np.zeros((len(t), 2))
                feed = defaultdict(list)
                with gzip.open(data / "nba/playbyplay" / f"{gid}.json.gz") as f:
                    actions = json.load(f)["game"]["actions"]
                for seq, e in enumerate(actions):
                    if (
                        e.get("period") != 1
                        or not e.get("personId")
                        or e.get("actionType") not in ACTIONS
                        or not e.get("timeActual")
                        or not e.get("edited")
                    ):
                        continue
                    ts = max(
                        datetime.fromisoformat(e[k]).timestamp() for k in ("timeActual", "edited")
                    )
                    feed[e.get("teamTricode")].append(
                        (ts, (seq, e["personId"], e["actionType"], e.get("subType")))
                    )
                for team, sign in [(h, 1), (a, -1)]:
                    r = rosters[gid, team]
                    av = dict(zip(r.pid, r.avpm, strict=True))
                    pending.update(av)
                    avg = np.average(r.avpm, weights=r.share)
                    weight = Counter()
                    for j, five in enumerate(reversed(past[team])):
                        for pid in five:
                            if pid in av:
                                weight[pid] += 0.75**j
                    if not weight:
                        continue
                    expected = sum(av[p] * w for p, w in weight.items()) / weight.total()
                    acc[:, 0] += sign * (expected - avg)
                    timeline = sorted(feed[team])
                    eligible = []
                    i = 0
                    last = None
                    change = 0
                    for j, stamp in enumerate(t):
                        while i < len(timeline) and timeline[i][0] <= stamp:
                            eligible.append(timeline[i][1])
                            i += 1
                        if len(eligible) != last:
                            last = len(eligible)
                            starters, bench = roles(eligible)
                            missing = 5 - len(starters)
                            available = {
                                p: w for p, w in weight.items() if p not in starters | bench
                            }
                            den = sum(available.values())
                            fill = (
                                sum(av[p] * w for p, w in available.items()) / den if den else avg
                            )
                            change = (
                                (
                                    sum(av.get(p, ratings.get(p, 0)) for p in starters)
                                    + missing * fill
                                )
                                / 5
                                - expected
                                if 0 <= missing <= 5
                                else 0
                            )
                        acc[j, 1] += sign * change
                z = v[["id", "epoch"]].copy()
                z[["expected_starter_premium", "starting_surprise"]] = (
                    acc * v.home.to_numpy()[:, None]
                )
                out.append(z)
        ratings.update(pending)
        for (_, team), group in slate.groupby(["game_id", "team"]):
            if len(group) == 5:
                past[team].append(group.player_id.tolist())
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = features(d, x)
    f.to_parquet(live.OUT / "inferred-five-features.parquet", index=False)
    x = x.merge(f, on=["id", "epoch"], validate="one_to_one").merge(
        standings(d), on="id", validate="many_to_one"
    )
    assert n == len(x)
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3], "season_rotation"]
    keys = list(f.columns[2:])
    evaluate(
        x,
        {
            "season_rotation": base,
            "expected_starters": base + keys[:1],
            "revealed_starters": base + keys,
        },
        "inferred-five",
    )
