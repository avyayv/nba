"""Do opponents present repeatable matchup problems beyond overall team form?"""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from opponent_form import history
from standings_incentive import standings


def matchups(games):
    games = games.assign(date=pd.to_datetime(games.date))
    rating = history(games, 0.12)
    previous = {}
    rows = []
    for day, slate in games.groupby("date", sort=True):
        updates = {}
        for g in slate.itertuples():
            key = (g.season, *sorted((g.home, g.away)))
            sign = 1 if g.home == key[1] else -1
            total, count, last, error = previous.get(key, (0, 0, day, 0))
            rows.append(
                (g.id, sign * total / (3 + count), sign * error if (day - last).days <= 7 else 0)
            )
            residual = sign * np.clip(g.margin - 2 - rating[g.id], -20, 20)
            updates[key] = total + residual, count + 1, day, residual
        previous.update(updates)
    return pd.DataFrame(rows, columns=["id", "matchup", "quick_rematch"])


def possession_panel(data):
    x = panel()
    size = len(x)
    for filename in ["possession-value.parquet", "inferred-five-features.parquet"]:
        x = x.merge(pd.read_parquet(live.OUT / filename), on=["id", "epoch"], validate="one_to_one")
    x = x.merge(standings(data), on="id", validate="many_to_one")
    assert len(x) == size
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    x["corrected_lead"] = x.lead + x.ball_points + x.awarded_points
    cols = ["corrected_lead" if k == "lead" else k for k in live.SPECS["rotation"]] + [
        EXTRA[2],
        EXTRA[3],
        "season_rotation",
        "expected_starter_premium",
        "starting_surprise",
    ]
    return x, cols


def run(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        games = db.sql(
            "select game_id id, game_date date, season, home, away, home_pts-away_pts margin "
            "from games where game_id like '002%' order by game_date,game_id"
        ).df()
    x, cols = possession_panel(data)
    x = x.merge(matchups(games), on="id", validate="many_to_one", how="left")
    for k in ["matchup", "quick_rematch"]:
        x[k] *= x.home
    evaluate(
        x,
        {
            "next_possession": cols,
            "same_opponent": cols + ["matchup"],
            "last_week_rematch": cols + ["quick_rematch"],
        },
        "repeat-matchups",
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
