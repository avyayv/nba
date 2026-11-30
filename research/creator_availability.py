"""Which expected creators and rim protectors are actually appearing? Pregame role
estimates use prior boxes only. At each tick use only timestamp-eligible participation.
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

ROLES = ["scoring", "creation", "rim"]
EXTRA = ["missing_alpha", "missing_avpm", "available_star", "creation_gap", "rim_gap"]


def build(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        b = c.sql(
            """select game_id id,game_date,player_id pid,team,home,minutes,pts,ast,blk
            from box where season>=2020 and minutes>0 order by game_date,game_id"""
        ).df()
        g = c.sql("select game_id id,home,away from games").df().set_index("id")
    # Keep a twelve-appearance equivalent prior on a player's recent per-minute rates.
    role = {}
    team = {}
    last = {}
    profiles = {}
    ids = set(x.id)
    clock = pd.to_datetime(b.game_date)
    b["day"] = (clock - clock.min()).dt.days
    for day, slate in b.groupby("day", sort=True):
        for gid in set(slate.id) & ids:
            h, a = g.loc[gid]
            profiles[gid] = {
                pid: (1 if t == h else -1, r)
                for pid, r in role.items()
                if (t := team[pid]) in (h, a) and day - last[pid] < 180
            }
        for p in slate.itertuples():
            prior = role.get(p.pid, np.array([0.43, 0.095, 0.017, 18.0]))
            v = np.array([p.pts, p.ast, p.blk])
            w = 0.94 ** min(20, max(1, (day - last.get(p.pid, day)) / 3))
            den = 12 * max(8, prior[3]) * w
            role[p.pid] = np.r_[
                (prior[:3] * den + v) / (den + p.minutes), 0.85 * prior[3] + 0.15 * p.minutes
            ]
            team[p.pid] = p.team
            last[p.pid] = day
    rot = {
        k: dict(zip(v.pid, zip(v.share, v.avpm, strict=True), strict=True))
        for k, v in pd.read_csv("output/rotations.csv.gz", dtype={"id": str}).groupby("id")
    }
    output = []
    for gid, v in x.groupby("id", sort=False):
        with gzip.open(data / "nba" / "playbyplay" / f"{gid}.json.gz") as f:
            acts = json.load(f)["game"]["actions"]
        first = {}
        for a in acts:
            if (
                a.get("actionType")
                not in (
                    "2pt",
                    "3pt",
                    "rebound",
                    "freethrow",
                    "jumpball",
                    "turnover",
                    "substitution",
                    "block",
                    "steal",
                    "foul",
                )
                or not a.get("personId")
                or not a.get("timeActual")
                or not a.get("edited")
            ):
                continue
            t = max(
                datetime.fromisoformat(a["timeActual"]).timestamp(),
                datetime.fromisoformat(a["edited"]).timestamp(),
            )
            pid = a["personId"]
            first[pid] = min(t, first.get(pid, t))
        ticks = v.epoch.to_numpy()
        r = v.home.to_numpy()
        elapsed = (1 - r**2) * 2880
        evidence = np.minimum(1, elapsed / 720)
        total = np.zeros((len(v), len(EXTRA)))
        for pid, (sign, prof) in profiles[gid].items():
            share, avpm = rot.get(gid, {}).get(pid, (0, 0))
            seen = ticks >= first.get(pid, np.inf)
            prior_share = prof[3] / 48
            total[:, 0] += sign * share * max(0, avpm - 2) * (~seen) * evidence
            total[:, 1] += sign * share * avpm * (~seen) * evidence
            # Returning player with a larger historical role than the five-game expectation.
            total[:, 2] += sign * max(0, prior_share - share) * max(0, prof[0] - 0.45) * 20 * seen
            total[:, 3] += (
                sign * (seen * prior_share - share * evidence) * max(0, prof[1] - 0.10) * 25
            )
            total[:, 4] += (
                sign * (seen * prior_share - share * evidence) * max(0, prof[2] - 0.02) * 60
            )
        t = v[["id", "epoch"]].copy()
        t[EXTRA] = total * r[:, None]
        output.append(t)
    return pd.concat(output, ignore_index=True)


if __name__ == "__main__":
    x = pd.read_parquet(live.OUT / "basketball-live-panel.parquet")
    cache = live.OUT / "creator-availability.parquet"
    if not cache.exists():
        build(Path(sys.argv[1]), x).to_parquet(cache, index=False)
    x = x.merge(pd.read_parquet(cache), on=["id", "epoch"], validate="one_to_one")
    base = live.SPECS["rotation"]
    live.SPECS = {
        "rotation": base,
        "alpha_availability": base + EXTRA[:3],
        "creators_rim": base + EXTRA,
        "creators_only": base + [EXTRA[2], EXTRA[3]],
    }
    live.run(x)
