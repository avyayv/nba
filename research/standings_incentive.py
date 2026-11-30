"""Does late-season playoff positioning change the strength represented by AvPM?

Use only completed earlier slates. Being far outside the play-in, or holding a
comfortable seed, may change rotations. These are proxies, not claims about intent.
"""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA

EAST = set(
    [
        "ATL",
        "BOS",
        "BKN",
        "CHA",
        "CHI",
        "CLE",
        "DET",
        "IND",
        "MIA",
        "MIL",
        "NYK",
        "ORL",
        "PHI",
        "TOR",
        "WAS",
    ]
)


def standings(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        g = c.sql(
            "select game_id id,game_date,season,home,away,home_pts>away_pts won from games "
            "where season>=2023 and game_id like '002%' order by game_date"
        ).df()
    out = []
    for _, s in g.groupby("season"):
        record = {t: [0, 0] for t in set(s.home) | set(s.away)}
        assert len(record) == 30 and record.keys() >= EAST
        for _, slate in s.groupby("game_date", sort=True):
            table = {}
            for east in (True, False):
                # Games above .500 tracks the usual games-back rule on uneven schedules.
                vals = sorted(
                    (
                        (w - losses, t, w + losses)
                        for t, (w, losses) in record.items()
                        if (t in EAST) == east
                    ),
                    reverse=True,
                )
                for rating, t, gp in vals:
                    left = max(1, 82 - gp)
                    phase = max(0, (gp - 50) / 32)
                    outside = max(0, (vals[9][0] - rating) / 2)
                    table[t] = (
                        gp / 82 - 0.5,
                        phase * min(1, outside / left),
                        phase * min(1, max(0, (rating - vals[6][0]) / 2) / left),
                    )
            for r in slate.itertuples():
                h, a = np.array(table[r.home]), np.array(table[r.away])
                out.append((r.id, (h[0] + a[0]) / 2, h[1] - a[1], h[2] - a[2]))
            for r in slate.itertuples():
                record[r.home][int(not r.won)] += 1
                record[r.away][int(r.won)] += 1
    return pd.DataFrame(out, columns=["id", "progress", "outside_playin", "seed_cushion"])


if __name__ == "__main__":
    x = panel().merge(standings(Path(sys.argv[1])), on="id", validate="many_to_one")
    x["season_form"] = x.progress * x.form
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    keys = ["outside_playin", "seed_cushion"]
    x[keys] = x[keys].mul(x.home, axis=0)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3]]
    evaluate(
        x,
        {
            "creators": base,
            "season_form": base + ["season_form"],
            "season_rotation": base + ["season_rotation"],
            "playin": base + keys,
            "season_and_playin": base + ["season_rotation", *keys],
        },
        "standings-incentive",
    )
