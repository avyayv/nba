"""A second night at altitude differs from a short bus ride. Home designation
approximates venue, so neutral games and temporary home courts are a limitation.
Effects decay with rest and use only the previous slate's locations. Historical
home/road margin residuals shrink to zero with 24 virtual games per team/site.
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

# Rounded home-city centroids, not arena-level tracking or actual flight itineraries.
CITY = {
    "ATL": (34, -84),
    "BOS": (42, -71),
    "BKN": (41, -74),
    "CHA": (35, -81),
    "CHI": (42, -88),
    "CLE": (41, -82),
    "DAL": (33, -97),
    "DEN": (40, -105),
    "DET": (42, -83),
    "GSW": (38, -122),
    "HOU": (30, -95),
    "IND": (40, -86),
    "LAC": (34, -118),
    "LAL": (34, -118),
    "MEM": (35, -90),
    "MIA": (26, -80),
    "MIL": (43, -88),
    "MIN": (45, -93),
    "NOP": (30, -90),
    "NYK": (41, -74),
    "OKC": (35, -98),
    "ORL": (29, -81),
    "PHI": (40, -75),
    "PHX": (33, -112),
    "POR": (46, -123),
    "SAC": (39, -121),
    "SAS": (29, -98),
    "TOR": (44, -79),
    "UTA": (41, -112),
    "WAS": (39, -77),
}


def strength(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        games = c.sql("""select game_id id, game_date,home,away,home_pts-away_pts margin
          from games where season>=2022 and game_id like '002%' order by game_date""").df()
    last = {}
    venue = {}
    team = {}
    rows = []
    for day, slate in games.groupby("game_date", sort=True):
        n = pd.Timestamp(day).toordinal()
        updates = []
        for g in slate.itertuples():
            fatigue = []
            bias = []
            for club, at_home in [(g.home, True), (g.away, False)]:
                date, origin = last.get(club, (n - 10, g.home))
                rest = n - date
                factor = 2 ** (-max(0, rest - 1))
                la, lo = CITY[origin]
                la2, lo2 = CITY[g.home]
                east = (lo2 - lo) * np.cos(np.deg2rad((la + la2) / 2))
                miles = 69 * np.hypot(la2 - la, east)
                fatigue.append(
                    np.array(
                        [
                            miles / 1000,
                            max(0, east) / 15,
                            int(g.home in ("DEN", "UTA") and origin not in ("DEN", "UTA")),
                        ]
                    )
                    * factor
                )
                total, count = venue.get((club, at_home), (0, 0))
                bias.append(total / (24 + count))
            err = np.clip(g.margin - 2 - team.get(g.home, 0) + team.get(g.away, 0), -30, 30)
            updates.append((g.home, g.away, err))
            rows.append((g.id, *(fatigue[0] - fatigue[1]), bias[0] - bias[1]))
        for h, a, e in updates:
            for club, sgn, at_home in [(h, 1, True), (a, -1, False)]:
                t, k = venue.get((club, at_home), (0, 0))
                venue[club, at_home] = (0.97 * t + sgn * e, 0.97 * k + 1)
                team[club] = team.get(club, 0) + 0.09 * sgn * e
                last[club] = (n, h)
    return pd.DataFrame(rows, columns=["id", "miles", "eastbound", "altitude", "venue_form"])


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = strength(d)
    x = (
        x.merge(f, on="id", validate="many_to_one")
        .merge(standings(d), on="id", validate="many_to_one")
        .merge(
            pd.read_csv(live.OUT / "confirmed-five-features.csv", dtype={"id": str}),
            on="id",
            validate="many_to_one",
        )
    )
    assert len(x) == n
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
    evaluate(
        x,
        {
            "announced_five": base,
            "short_rest_travel": base + keys[:3],
            "venue_form": base + keys[3:],
        },
        "venue-fatigue",
    )
