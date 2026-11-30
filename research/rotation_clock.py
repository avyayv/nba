"""Which part of a rotation remains? Learn past minute-by-minute shift patterns.

If a starter usually closes, his expected share of the last quarter differs
from his full-game share. Estimate that difference strictly from earlier dates.
"""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA


def features(data, x):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        # Historical shifts only cover one season. For older games sample the ten
        # players at the event nearest each minute midpoint; skip empty minutes.
        shifts = c.sql("""with ranked as (
            select *, (period-1)*12 + least(11,floor((720-secs_left)/60)::int) as minute_bin
            from events where season>=2023 and period<=4 and season_type='regular'
            qualify row_number() over (partition by game_id,minute_bin order by
              abs((720-secs_left)%60-30),secs_left,home_0,home_1,home_2,home_3,home_4,
              away_0,away_1,away_2,away_3,away_4)=1
        ), ons as (
          select game_id id,game_date,team_home team,minute_bin,
            unnest([home_0,home_1,home_2,home_3,home_4]) player_id from ranked
          union all select game_id,game_date,team_away,minute_bin,
            unnest([away_0,away_1,away_2,away_3,away_4]) from ranked
        ) select * from ons""").df()
        games = c.sql("select game_id id,game_date,home,away from games").df().set_index("id")
    # Never infer an absent player's status from this game's shift data.
    rot = pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str})
    rosters = dict(tuple(rot.groupby(["id", "team"])))
    days = dict(tuple(x.groupby("date")))
    profiles = {}
    output = []
    for day, hist in shifts.groupby("game_date", sort=True):
        if day in days:
            for gid, ticks in days[day].groupby("id"):
                minute = ticks.minute.to_numpy()
                adjustment = np.zeros((len(ticks), 2))
                h, a = games.loc[gid, ["home", "away"]]
                for sign, t in [(1, h), (-1, a)]:
                    roster = rosters[gid, t]
                    shares = roster.share.to_numpy()
                    rating = roster.avpm.to_numpy()
                    rating = rating - np.average(rating, weights=shares)
                    for share, pid, value in zip(shares, roster.pid, rating, strict=True):
                        if (t, pid) not in profiles:
                            continue
                        counts = profiles[t, pid]
                        typical = counts.mean()
                        relative = (counts - typical) / (typical + 3)
                        remaining = np.cumsum(relative[::-1])[::-1] / np.arange(48, 0, -1)
                        adjustment[:, 0] += sign * share * value * remaining[minute]
                        adjustment[:, 1] += sign * share * value * relative[minute]
                out = ticks[["id", "epoch"]].copy()
                out[["remaining_rotation", "current_rotation"]] = (
                    adjustment * ticks.home.to_numpy()[:, None]
                )
                output.append(out)
        # Update after predictions for the entire slate. Exponential decay per appearance.
        for (_gid, t, pid), v in hist.groupby(["id", "team", "player_id"], sort=False):
            prev = profiles.get((t, pid), np.zeros(48))
            profiles[t, pid] = 0.90 * prev + np.bincount(v.minute_bin, minlength=48).clip(0, 1)
    return pd.concat(output, ignore_index=True)


if __name__ == "__main__":
    x = panel()
    f = features(Path(sys.argv[1]), x)
    original = len(x)
    x = x.merge(f, on=["id", "epoch"], validate="one_to_one")
    assert len(x) == original
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3]]
    evaluate(
        x,
        {
            "creators": base,
            "closing_rotation": base + ["remaining_rotation"],
            "rotation_cycle": base + ["remaining_rotation", "current_rotation"],
        },
        "clock-rotation",
    )
