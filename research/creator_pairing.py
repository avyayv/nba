"""Can the probable starting unit field a second high-volume scorer or passer?

Predict starting weights from the previous ten starting fives, then update with
published Q1 evidence only. Usage and assist estimates come from earlier player
boxes. Count pairs of creators, not just their summed AvPM: two ways to initiate
offense may matter more than loading the same workload onto one player.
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
from inferred_five import ACTIONS, roles
from standings_incentive import standings


def mix(weights, profile):
    # Center at the high-creation tail; divide workload by a fixed natural scale.
    # A pair contributes only for distinct players; capped weights aren't claimed
    # to be a joint lineup probability.
    total = np.zeros(2)
    squares = np.zeros(2)
    for p, w in weights.items():
        r = profile.get(p)
        if r is None:
            continue
        a = np.array(
            [
                max(0, (r[1] + 8) / (r[0] + 80) - 0.12) * 12,
                max(0, (r[2] + 32) / (r[0] + 80) - 0.46) * 4,
            ]
        )
        v = min(1, w) * a
        total += v
        squares += v * v
    return 0.5 * (total**2 - squares)


def features(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        b = db.sql("""select game_date,game_id,team,player_id,starter,minutes,ast,
          fg2a+fg3a+.44*fta+tov as used from box where season>=2022 and minutes>0
          and season_type='regular' order by game_date,game_id""").df()
        g = db.sql("select game_id id, home,away from games").df().set_index("id")
    ro = dict(
        tuple(pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str}).groupby(["id", "team"]))
    )
    days = dict(tuple(x.groupby("date")))
    hist = defaultdict(lambda: deque(maxlen=10))
    profiles = {}
    out = []
    for day, s in b.groupby("game_date", sort=True):
        if day in days:
            for gid, v in days[day].groupby("id"):
                acc = np.zeros((len(v), 2))
                ticks = v.epoch.to_numpy()
                events = defaultdict(list)
                with gzip.open(data / "nba/playbyplay" / f"{gid}.json.gz") as stream:
                    actions = json.load(stream)["game"]["actions"]
                for seq, e in enumerate(actions):
                    if (
                        e.get("period") != 1
                        or not e.get("personId")
                        or e["actionType"] not in ACTIONS
                        or not e.get("edited")
                        or not e.get("timeActual")
                    ):
                        continue
                    stamp = max(
                        datetime.fromisoformat(e[k]).timestamp() for k in ("edited", "timeActual")
                    )
                    events[e.get("teamTricode")].append(
                        (stamp, (seq, e["personId"], e["actionType"], e.get("subType")))
                    )
                for t, sign in zip(g.loc[gid], (1, -1), strict=True):
                    pool = set(ro[gid, t].pid)
                    weight = Counter()
                    for age, five in enumerate(reversed(hist[t])):
                        for p in five:
                            if p in pool:
                                weight[p] += 0.75**age
                    if not weight:
                        continue
                    schedule = sorted(events[t])
                    idx = 0
                    seen = []
                    last = None
                    value = np.zeros(2)
                    for j, tick in enumerate(ticks):
                        while idx < len(schedule) and schedule[idx][0] <= tick:
                            seen.append(schedule[idx][1])
                            idx += 1
                        if last != idx:
                            last = idx
                            starters, bench = roles(seen)
                            if len(starters) > 5:
                                starters = set()
                                bench = set()
                            rest = {p: w for p, w in weight.items() if p not in starters | bench}
                            den = sum(rest.values())
                            w = (
                                {p: (5 - len(starters)) * val / den for p, val in rest.items()}
                                if den
                                else {}
                            )
                            w.update(dict.fromkeys(starters, 1))
                            value = mix(w, profiles)
                        acc[j] += sign * value
                z = v[["id", "epoch"]].copy()
                z[["passer_pair", "scorer_pair"]] = acc * v.home.to_numpy()[:, None]
                out.append(z)
        for (_, t), teamrows in s.groupby(["game_id", "team"]):
            five = teamrows[teamrows.starter].player_id.tolist()
            if len(five) == 5:
                hist[t].append(five)
        for p in s.itertuples():
            profiles[p.player_id] = 0.94 * profiles.get(p.player_id, np.zeros(3)) + np.array(
                [p.minutes, p.ast, p.used]
            )
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = features(d, x)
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
    evaluate(
        x,
        {
            "locked": base,
            "passer_pair": base + ["passer_pair"],
            "dual_creators": base + ["passer_pair", "scorer_pair"],
        },
        "creator-pairing",
    )
