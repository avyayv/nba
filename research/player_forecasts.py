"""Walk-forward player impact candidate, separate from production AvPM. Dates are NBA game dates."""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

START = "2023-11-29"
END = "2026-11-27"


def build(db, half_life, rotation):
    games = db.execute(
        """select game_id,game_date,home,away,home_pts-away_pts as margin
        from games where game_date between '2019-10-01' and ? order by game_date,game_id""",
        [END],
    ).df()
    boxes = db.execute(
        """select game_id,team,player_id,minutes,off_poss,def_poss from box
        where game_date between '2019-10-01' and ? and minutes>0""",
        [END],
    ).df()
    boxes["poss"] = (boxes.off_poss + boxes.def_poss) / 2
    appearances = {}
    possessions = {}
    for key, b in boxes.groupby(["game_id", "team"]):
        appearances[key] = dict(zip(b.player_id, b.minutes * 5 / b.minutes.sum(), strict=True))
        possessions[key] = b.poss.sum() / 5
    hist = defaultdict(lambda: deque(maxlen=rotation))
    last_team = {}
    last_day = {}
    form = {}
    train_x = []
    train_y = []
    train_day = []
    out = []
    vector = reg = None
    month = None
    for day, slate in games.groupby("game_date", sort=True):
        daynum = pd.Timestamp(day).toordinal()
        if day >= START and day[:7] != month:
            month = day[:7]
            vector = DictVectorizer()
            X = vector.fit_transform(train_x)
            reg = Ridge(alpha=15, solver="lsqr", tol=1e-7).fit(
                X, train_y, sample_weight=np.exp2((np.array(train_day) - daynum) / half_life)
            )
        for g in slate.itertuples():
            if day < START:
                continue
            teams = [g.home, g.away]
            projected = []
            for t in teams:
                mix = defaultdict(float)
                for age, roster in enumerate(reversed(hist[t])):
                    for player, share in roster.items():
                        if last_team.get(player) == t:
                            mix[player] += share * 0.8**age
                total = sum(mix.values())
                projected.append({p: 5 * v / total for p, v in mix.items()})
            diff = contrast(*projected)
            strength = reg.predict(vector.transform([diff]))[0]
            rest = [min(4, daynum - last_day.get(t, daynum - 4)) for t in teams]
            out.append(
                [
                    g.game_id,
                    day,
                    int(g.margin > 0),
                    strength,
                    rest[0] - rest[1],
                    form.get(g.home, 0) - form.get(g.away, 0),
                ]
            )
        # End-of-day updates: no forecast sees the target game's players or results.
        for g in slate.itertuples():
            key = [(g.game_id, t) for t in (g.home, g.away)]
            if any(k not in appearances for k in key):
                continue
            sides = [appearances[k] for k in key]
            pace = np.mean([possessions[k] for k in key])
            if pace <= 0:
                continue
            y = 100 * g.margin / pace
            train_day.append(daynum)
            train_y.append(y)
            train_x.append(contrast(*sides))
            for t, roster, m in zip((g.home, g.away), sides, (y, -y), strict=True):
                last_day[t] = daynum
                hist[t].append(roster)
                last_team.update(dict.fromkeys(roster, t))
                form[t] = 0.92 * form.get(t, 0) + 0.08 * m
    return pd.DataFrame(out, columns=["id", "date", "won", "impact", "rest", "form"])


def contrast(h, a):
    return {str(p): h.get(p, 0) - a.get(p, 0) for p in h.keys() | a.keys()}


def forecast(train, test, features):
    X = train[features].to_numpy()
    y = train.won.to_numpy()
    Z = test[features].to_numpy()

    def loss(b):
        return np.mean((expit(b[0] + X @ b[1:]) - y) ** 2)

    res = minimize(loss, np.zeros(X.shape[1] + 1), method="BFGS", tol=1e-7)
    if not res.success:
        raise ValueError(res.message)
    return expit(res.x[0] + Z @ res.x[1:]), res.x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("db")
    args = ap.parse_args()
    best = None
    Path("output").mkdir(exist_ok=True)
    with duckdb.connect(args.db, read_only=True) as db:
        for hl, rotation in [(180, 5), (365, 5), (365, 10)]:
            df = build(db, hl, rotation)
            n = int(len(df) * 0.8)
            train = df.iloc[:n]
            assert train.date.max() < df.iloc[n:].date.min()
            days = train.date.unique()
            cuts = np.array_split(days, 4)
            for features in [["impact"], ["impact", "rest", "form"], ["rest", "form"]]:
                errs = []
                for fold in cuts[1:]:
                    v = train[train.date.isin(fold)]
                    p, _ = forecast(train[train.date < fold[0]], v, features)
                    errs.extend((p - v.won) ** 2)
                score = np.mean(errs)
                print(hl, rotation, features, score, flush=True)
                if best is None or score < best[0]:
                    best = (score, df, features, hl, rotation)
    _, df, features, hl, rotation = best
    tr = df.iloc[:n]
    te = df.iloc[n:].copy()
    te["model"], coef = forecast(tr, te, features)
    te.to_csv("output/player-predictions.csv", index=False)
    print("Selected", hl, rotation, features, coef, "test", np.mean((te.model - te.won) ** 2))


if __name__ == "__main__":
    main()
