"""A lead is safer with fewer possessions left and less three-point variance.

Use each team's prior shot mix and pace. Estimate per-possession scoring variance
from the empirical credit of past 2s, 3s and FTs, deliberately approximating
FTs as singles. Contrast pace alone with pace plus shot-value second moment.
"""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from standings_incentive import standings


def variance(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        team = db.sql("""select game_id id,game_date,team,sum(off_poss)/5 as poss,
            sum(minutes)/5 as duration, sum(pts) points,
            sum(4*fg2m+9*fg3m+ftm) as moment_two from box where season>=2022
            and season_type='regular' group by all order by game_date""").df()
    prior = {}
    result = []
    for _, slate in team.groupby("game_date", sort=True):
        for gid, g in slate.groupby("id"):
            if len(g) != 2:
                continue
            pace, var = np.mean([prior.get(t, [100, 1.35]) for t in g.team], axis=0)
            result.append((gid, pace, var))
        for r in slate.itertuples():
            if r.poss < 60 or r.duration < 45:
                continue
            values = [48 * r.poss / r.duration, r.moment_two / r.poss - (r.points / r.poss) ** 2]
            prior[r.team] = 0.94 * np.asarray(prior.get(r.team, [100, 1.35])) + 0.06 * np.asarray(
                values
            )
    return pd.DataFrame(result, columns=["id", "pace", "variance"])


if __name__ == "__main__":
    data = Path(sys.argv[1])
    x = panel()
    n = len(x)
    x = x.merge(standings(data), on="id", validate="many_to_one").merge(
        variance(data), on="id", validate="many_to_one"
    )
    assert n == len(x)
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3], "season_rotation"]
    x["pace_scale"] = x.lead * (np.sqrt(100 / x.pace) - 1)
    x["three_scale"] = x.lead * (np.sqrt(1.35 / x.variance) - 1)
    evaluate(
        x,
        {
            "season_rotation": base,
            "pace": base + ["pace_scale"],
            "pace_and_variance": base + ["pace_scale", "three_scale"],
        },
        "scoring-variance",
    )
