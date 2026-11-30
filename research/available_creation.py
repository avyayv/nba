"""Do verified pre-tip absences force shot creation onto a thin bench?

Measure the gap between the lost player's workload and the available backups'.
Count only a matched, timestamped Out report. Never use the game's final box
except for its scheduled tip timestamp. Player profiles lag the entire slate.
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
from availability_forecasts import norm
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from near_tip_reports import ARCHIVE, CACHE, candidates, read


def features(data, ids):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        b = db.sql("""select game_date,player_id,minutes,ast,fg2a+fg3a+0.44*fta+tov as used from box
            where season>=2021 and season_type='regular' and minutes>0 order by game_date""").df()
        games = (
            db.sql("select game_id, game_date,home,away from games")
            .df()
            .set_index("game_id")
            .loc[ids]
        )
    rot = pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str})
    rot["key"] = rot.name.map(norm)
    rosters = dict(tuple(rot.groupby(["id", "team"])))
    prior = {}
    bydate = dict(tuple(games.groupby("game_date")))
    result = []
    for day, slate in b.groupby("game_date", sort=True):
        if day in bydate:
            for g in bydate[day].itertuples():
                gid = g.Index
                with gzip.open(data / "nba/boxscore" / f"{gid}.json.gz") as f:
                    cutoff = datetime.fromisoformat(
                        json.load(f)["game"]["gameTimeUTC"]
                    ) - timedelta(minutes=5)
                match = (day, f"{g.away}@{g.home}")
                latest = None
                out = set()
                for path in [
                    CACHE / f"{day}.txt.gz",
                    *[ARCHIVE / f"{k}.txt.gz" for k in candidates(cutoff)],
                ]:
                    if path.exists():
                        stamp, groups = read(path)
                        if (
                            stamp <= cutoff
                            and match in groups
                            and (latest is None or stamp > latest)
                        ):
                            latest = stamp
                            out = {norm(n) for n in groups[match]}
                diff = np.zeros(3)
                for sign, t in [(1, g.home), (-1, g.away)]:
                    r = rosters[gid, t]
                    absent = r.key.isin(out).to_numpy()
                    share = r.share.to_numpy()
                    profile = np.array([prior.get(i, [0, 0, 0]) for i in r.pid])
                    rates = (profile[:, 1:] + [10, 40]) / (profile[:, :1] + 100)
                    # Backups have room to absorb minutes; cap projected roles at 38 min.
                    cap = np.maximum(0, 38 / 48 - share) * (~absent) * np.minimum(1, share * 4)
                    if absent.any() and cap.sum() > 0:
                        backups = np.average(rates, weights=cap, axis=0)
                        gap = (
                            np.maximum(0, rates - backups) * share[:, None] * absent[:, None]
                        ).sum(0)
                        diff[:2] -= sign * 48 * gap
                        diff[2] -= sign * 48 * max(0, share[absent].sum() - cap.sum())
                result.append((gid, *diff))
        for p in slate.itertuples():
            prior[p.player_id] = 0.93 * np.asarray(prior.get(p.player_id, [0, 0, 0])) + np.array(
                [p.minutes, p.ast, p.used]
            )
    return pd.DataFrame(result, columns=["id", "pass_loss", "usage_loss", "depth_loss"])


if __name__ == "__main__":
    x = panel()
    f = features(Path(sys.argv[1]), x.id.unique())
    x = x.merge(f, on="id", validate="many_to_one")
    keys = list(f.columns[1:])
    x[keys] = x[keys].mul(x.home, axis=0)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3]]
    evaluate(
        x,
        {"creators": base, "missing_playmaker": base + keys[:1], "vacated_workload": base + keys},
        "available-creation",
    )
