"""Opponent-adjusted team form: learn only from margin unexpected given the opponent."""

import sys
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd
from player_forecasts import forecast

BASE = ["avpm", "rest", "form", "impact", "injury_delta"]


def history(games, alpha):
    rating = defaultdict(float)
    last = {}
    rows = []
    for day, slate in games.groupby("date", sort=True):
        n = pd.Timestamp(day).toordinal()
        for g in slate.itertuples():
            for t in [g.home, g.away]:
                if t in last and n - last[t] > 75:
                    rating[t] *= 0.65
            diff = rating[g.home] - rating[g.away]
            rows.append((g.id, diff))
        for g in slate.itertuples():
            err = np.clip(g.margin - 2.0 - rating[g.home] + rating[g.away], -30, 30)
            rating[g.home] += alpha * err
            rating[g.away] -= alpha * err
            last[g.home] = last[g.away] = n
    return dict(rows)


def main(db_path):
    with duckdb.connect(db_path, read_only=True) as db:
        games = db.sql(
            "select game_id id,game_date date,home,away,home_pts-away_pts margin "
            "from games order by game_date,game_id"
        ).df()
    d = pd.read_csv("output/availability-features.csv", dtype={"id": str})
    models = [BASE]
    for a in (0.035, 0.07, 0.12):
        k = f"opponent_{a}"
        d[k] = d.id.map(history(games, a))
        models.extend([[x for x in BASE if x != "form"] + [k], BASE + [k]])
    tr = d.iloc[: int(0.8 * len(d))]
    te = d.iloc[len(tr) :].copy()
    best = None
    for fs in models:
        err = []
        scores = []
        for fold in np.array_split(tr.date.unique(), 4)[1:]:
            v = tr[tr.date.isin(fold)]
            p, _ = forecast(tr[tr.date < fold[0]], v, fs)
            e = (p - v.won) ** 2
            err.extend(e)
            scores.append(float(e.mean()))
        score = np.mean(err)
        print(fs, score, scores, flush=True)
        if best is None or score < best[0]:
            best = (score, fs)
    te["model"], coef = forecast(tr, te, best[1])
    te.to_csv("output/opponent-predictions.csv", index=False)
    d.to_csv("output/opponent-features.csv", index=False)
    print("selected", best, coef, "test", np.mean((te.model - te.won) ** 2))


if __name__ == "__main__":
    main(sys.argv[1])
