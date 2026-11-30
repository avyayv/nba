"""Do results exceed what this roster and its opponent should have produced?

First explain point margins with earlier AvPM, rest, injury news and form. Credit
remaining margin symmetrically to the teams. Fast/slow decay are two basketball
hypotheses: weeks of tactical change vs a stable coaching/chemistry effect.
Ratings and league regression coefficients are updated from past slates only.
"""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from sklearn.linear_model import Ridge
from standings_incentive import standings


def corrections(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        g = db.sql("select game_id id,home,away,home_pts-away_pts margin from games").df()
    a = pd.read_csv(live.OUT / "opponent-features.csv", dtype={"id": str}).merge(
        g, on="id", validate="one_to_one"
    )
    a = a.merge(standings(data), on="id", validate="one_to_one")
    a["phase_avpm"] = a.progress * (a.avpm + a.injury_delta)
    cols = ["avpm", "injury_delta", "impact", "rest", "opponent_0.12", "phase_avpm"]
    rates = {"system_fast": 0.18, "system_slow": 0.055}
    state = {k: {} for k in rates}
    out = []
    dates = pd.to_datetime(a.date)
    a["week"] = (dates - dates.min()).dt.days // 7
    fallback = np.array([0.35, 0.35, 0.25, 0.7, 0.4, 0.25])
    co = fallback
    intercept = 2.0
    prev = {}
    for week, block in a.groupby("week", sort=True):
        past = a[a.week < week]
        if len(past) > 160:
            m = Ridge(alpha=150).fit(
                past[cols], past.margin.clip(-35, 35), sample_weight=2 ** ((past.week - week) / 52)
            )
            co = m.coef_
            intercept = m.intercept_
        for day, slate in block.groupby("date", sort=True):
            n = pd.Timestamp(day).toordinal()
            updates = []
            for p in slate.itertuples():
                for t in (p.home, p.away):
                    if n - prev.get(t, n) > 75:
                        for k in rates:
                            state[k][t] = 0.35 * state[k].get(t, 0)
                resid = (
                    p.margin
                    - intercept
                    - sum(w * val for w, val in zip(co, slate.loc[p.Index, cols], strict=True))
                )
                vals = [state[k].get(p.home, 0) - state[k].get(p.away, 0) for k in rates]
                out.append((p.id, *vals))
                updates.append((p.home, p.away, resid, vals))
            for h, a_, err, vals in updates:
                prev[h] = prev[a_] = n
                for (k, lr), estimate in zip(rates.items(), vals, strict=True):
                    update = lr * np.clip(err - estimate, -24, 24)
                    state[k][h] = state[k].get(h, 0) + update
                    state[k][a_] = state[k].get(a_, 0) - update
    return pd.DataFrame(out, columns=["id", *rates])


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = corrections(d)
    x = x.merge(f, on="id", validate="many_to_one").merge(
        standings(d), on="id", validate="many_to_one"
    )
    assert len(x) == n
    keys = list(f.columns[1:])
    x[keys] = x[keys].mul(x.home, axis=0)
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3], "season_rotation"]
    evaluate(x, {"season_rotation": base, **{k: base + [k] for k in keys}}, "rotation-residual")
