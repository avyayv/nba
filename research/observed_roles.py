"""Observe the coach's choices, not the final lineup sheet.

Before the first substitution in Q1 a player's own on-court event confirms a
start. A first-quarter check-in before any evidence of starting suggests a bench
role. Evidence is gated on both occurrence and publication of the action. No
inference from substitutions that are not yet published at the quote timestamp.
"""

import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from standings_incentive import standings


def observed(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        boxes = c.sql(
            "select game_date,game_id,team,player_id,starter,minutes from box "
            "where minutes>0 and season>=2022 and season_type='regular' order by game_date"
        ).df()
        games = c.sql("select game_id id,home,away from games").df().set_index("id")
    roles = {}
    ratings = {}
    out = []
    days = dict(tuple(x.groupby("date")))
    rosters = dict(
        tuple(pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str}).groupby("id"))
    )
    for day, hist in boxes.groupby("game_date", sort=True):
        pending = {}
        if day in days:
            for gid, v in days[day].groupby("id"):
                with gzip.open(data / "nba/playbyplay" / f"{gid}.json.gz") as f:
                    actions = json.load(f)["game"]["actions"]
                home, away = games.loc[gid]
                ticks = v.epoch.to_numpy()
                root = v.home.to_numpy()
                acc = np.zeros((len(v), 3))
                r = rosters[gid]
                av = dict(zip(r.pid, r.avpm, strict=True))
                pending.update(av)
                firstsub = {}
                observations = {}
                for a in actions:
                    if a.get("period") != 1:
                        continue
                    team = a.get("teamTricode")
                    kind = a["actionType"]
                    pid = a.get("personId")
                    sub = a.get("subType")
                    seq = a.get("actionNumber")
                    if team not in (home, away) or not pid or seq is None:
                        continue
                    # Skip unpublishable evidence, including later edits. Only certify
                    # starters in the first 60 seconds to avoid ambiguity from missed subs.
                    if not a.get("timeActual") or not a.get("edited"):
                        continue
                    when = max(
                        datetime.fromisoformat(a[k]).timestamp() for k in ("timeActual", "edited")
                    )
                    clock = a["clock"][2:-1].split("M")
                    elapsed = 720 - int(clock[0]) * 60 - float(clock[1])
                    started = (
                        elapsed <= 60
                        and kind
                        in (
                            "2pt",
                            "3pt",
                            "rebound",
                            "jumpball",
                            "steal",
                            "turnover",
                            "block",
                            "freethrow",
                        )
                        and team not in firstsub
                    )
                    if kind == "substitution":
                        firstsub[team] = True
                    status = (
                        1 if started else (0 if kind == "substitution" and sub == "in" else None)
                    )
                    if status is None:
                        continue
                    if pid not in observations:
                        observations[pid] = (team, status, when)
                for pid, (team, status, when) in observations.items():
                    prior = roles.get((team, pid))
                    if prior is None:
                        continue
                    starts, apps, startmins, benchmins = prior
                    usual = (starts + 1) / (apps + 2)
                    normal = (startmins + 60) / (starts + 2) - (benchmins + 36) / (
                        apps - starts + 2
                    )
                    value = av.get(pid, ratings.get(pid, 0)) + 2
                    sign = 1 if team == home else -1
                    seen = (ticks >= when) * root
                    # A check-in later in the quarter does not prove bench status:
                    # some starters exit and re-enter. Only positive confirmed starts
                    # go into the narrow candidate; the broad one also tests check-ins.
                    acc[:, status] += sign * (status - usual) * normal / 48 * value * seen
                    if pid not in av:
                        acc[:, 2] += (
                            sign * value * (startmins + benchmins + 36) / (apps + 2) / 48 * seen
                        )
                z = v[["id", "epoch"]].copy()
                z[["bench_signal", "early_start", "unprojected"]] = acc
                out.append(z)
        ratings.update(pending)
        for p in hist.itertuples():
            k = (p.team, p.player_id)
            starts = float(bool(p.starter))
            roles[k] = 0.9 * roles.get(k, np.zeros(4)) + np.array(
                [starts, 1, starts * p.minutes, (1 - starts) * p.minutes]
            )
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    x = panel()
    n = len(x)
    x = x.merge(observed(data, x), on=["id", "epoch"], validate="one_to_one").merge(
        standings(data), on="id", validate="many_to_one"
    )
    assert len(x) == n
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3], "season_rotation"]
    evaluate(
        x,
        {
            "season_rotation": base,
            "early_starters": base + ["early_start"],
            "new_roles": base + ["early_start", "bench_signal", "unprojected"],
        },
        "observed-roles",
    )
