"""As-of AvPM research variant: frozen box mapping + monthly fading lineup RAPM, prior rotations."""

import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from player_forecasts import END, START, forecast
from scipy import sparse
from sklearn.linear_model import Ridge

from nba.algorithms.avpm import blend_avpm, fit_box_model
from nba.algorithms.stats import STATS, observations
from nba.algorithms.stints import DEF_COLS, OFF_COLS
from nba.pipeline.darko import league_averages, season_rates


def snapshots(db, *, prior_penalties=(), variants=None):
    box = db.sql(
        "select * from box where season>=2015 and minutes>0 and game_date<='2026-11-27'"
    ).df()
    old = box[box.season <= 2023]
    rates = season_rates(old, ["player_id", "season"])
    targets = (
        db.sql(
            "select id as player_id,season,o as o_rapm,d as d_rapm from rapm "
            "where season between 2015 and 2023"
        )
        .df()
        .set_index(["player_id", "season"])
    )
    fit = rates[rates.poss >= 300].join(targets, how="inner").dropna()
    model = fit_box_model(fit, fit, fit.poss, league_averages(old))
    ref = old[old.season >= 2019]
    priors = {}
    for stat in STATS:
        num, den = observations(ref, stat)
        priors[stat.name] = num.sum() / den.sum()
    s = db.sql("select * from stints where game_date>='2020-01-01' order by game_date").df()
    players = np.unique(s[OFF_COLS + DEF_COLS].values)
    n = len(players)
    rows = np.repeat(np.arange(len(s)), 10)
    cols = np.column_stack(
        (np.searchsorted(players, s[OFF_COLS]), n + np.searchsorted(players, s[DEF_COLS]))
    ).ravel()
    X = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(s), 2 * n))
    X = sparse.hstack((X, s.off_home.to_numpy(dtype=float)[:, None]), format="csr")
    sd = pd.to_datetime(s.game_date).to_numpy(dtype="datetime64[D]")
    bd = pd.to_datetime(box.game_date).to_numpy(dtype="datetime64[D]")
    dates = pd.period_range(START, END, freq="M")
    # Research switch (uncommitted): NBA_ONOFF=fade (default), fade<alpha>, ar, ar<window>.
    mode = os.environ.get("NBA_ONOFF", "fade")
    if mode.startswith("ar"):
        from ar_onoff import ar_onoff

        all_stints = db.sql(
            "select season, game_date, off_home, poss, pts, "
            + ", ".join(OFF_COLS + DEF_COLS)
            + " from stints where season >= 2014 and game_date <= '2026-11-27'"
        ).df()
    bymonth = {}
    if prior_penalties and variants is None:
        raise ValueError("pass an output mapping for prior-centered ratings")
    for month in dates:
        date = month.start_time.to_datetime64().astype("datetime64[D]")
        age = (date - sd).astype(int)
        use = (age > 0) & (age <= 1095)
        pos = s.poss.to_numpy()[use]
        y = 100 * s.pts.to_numpy()[use] / pos
        X_stints = X[use]
        weights = pos * np.exp2(-age[use] / 365)
        if mode.startswith("ar"):
            on = ar_onoff(all_stints, date, window=int(mode[2:] or 6))
        else:
            ridge = 1500 if mode == "fade" else float(mode[4:])
            reg = Ridge(alpha=ridge, solver="lsqr", tol=1e-6).fit(
                X_stints, y, sample_weight=weights
            )
            on = pd.DataFrame(
                {"onoff_o": reg.coef_[:n], "onoff_d": -reg.coef_[n : 2 * n]},
                index=pd.Index(players, name="player_id"),
            )
        print(month, mode, len(on), flush=True)
        age = (date - bd).astype(int)
        use = (age > 0) & (age <= 1095)
        b = box.loc[use]
        w = np.exp2(-age[use] / 180)
        data = {}
        for stat in STATS:
            num, den = observations(b, stat)
            data[stat.name + "n"] = num * w
            data[stat.name + "d"] = den * w
        sums = pd.DataFrame(data, index=b.player_id).groupby(level=0).sum()
        rr = pd.DataFrame(index=sums.index)
        for stat in STATS:
            k = 200 if stat.exposure == "poss" else 8 if stat.exposure == "game" else 30
            rr[stat.name] = (sums[stat.name + "n"] + k * priors[stat.name]) / (
                sums[stat.name + "d"] + k
            )
        career = (
            box[bd < date]
            .groupby("player_id")[["off_poss", "def_poss"]]
            .sum()
            .rename(columns={"off_poss": "poss_off", "def_poss": "poss_def"})
        )
        box_rating = model.predict(rr)
        bymonth[str(month)] = blend_avpm(box_rating, on, career).avpm.to_dict()
        if prior_penalties:
            aligned = box_rating.reindex(players).fillna(0.0)
            # Defensive lineup columns use positive indicators; a good defender lowers points.
            prior = np.r_[aligned.box_o, -aligned.box_d, 0.0]
            residual = y - X_stints @ prior
            for alpha in prior_penalties:
                correction = (
                    Ridge(alpha=alpha, solver="lsqr", tol=1e-6)
                    .fit(X_stints, residual, sample_weight=weights)
                    .coef_
                )
                beta = prior + correction
                result = (box_rating.box_o + box_rating.box_d).to_dict()
                result.update(zip(players, beta[:n] - beta[n : 2 * n], strict=True))
                variants.setdefault(alpha, {})[str(month)] = result
    return bymonth, box


def main():
    with duckdb.connect(sys.argv[1], read_only=True) as db:
        impacts, box = snapshots(db)
        games = db.execute(
            "select game_id,game_date,home,away,home_pts-away_pts as margin from games "
            "where game_date between '2022-10-01' and ? order by game_date,game_id",
            [END],
        ).df()
    hist = defaultdict(lambda: deque(maxlen=5))
    last_team = {}
    features = []
    contributions = []
    known_names = {}
    actual = {
        (id, t): dict(zip(g.player_id, g.minutes / g.minutes.sum() * 5, strict=True))
        for (id, t), g in box[box.game_date >= "2022-10-01"].groupby(["game_id", "team"])
    }
    names = {
        (id, int(pid)): name
        for id, pid, name in box[["game_id", "player_id", "name"]].itertuples(
            index=False, name=None
        )
    }
    for day, slate in games.groupby("game_date", sort=True):
        if day >= START:
            rating = impacts[day[:7]]
            for g in slate.itertuples():
                strength = []
                for t in (g.home, g.away):
                    denom = num = 0
                    shares = defaultdict(float)
                    for age, roster in enumerate(reversed(hist[t])):
                        for p, share in roster.items():
                            if last_team.get(p) != t:
                                continue
                            weight = share * 0.8**age
                            shares[p] += weight
                            num += weight * rating.get(p, 0)
                            denom += weight
                    for pid, weight in shares.items():
                        contributions.append(
                            (
                                g.game_id,
                                t,
                                pid,
                                known_names.get(pid, ""),
                                5 * weight / denom,
                                rating.get(pid, 0),
                            )
                        )
                    strength.append(5 * num / denom if denom else 0)
                features.append([g.game_id, day, int(g.margin > 0), strength[0] - strength[1]])
        for g in slate.itertuples():
            for t in (g.home, g.away):
                r = actual.get((g.game_id, t), {})
                hist[t].append(r)
                last_team.update(dict.fromkeys(r, t))
                known_names.update({p: names[g.game_id, p] for p in r})
    pd.DataFrame(contributions, columns=["id", "team", "pid", "name", "share", "avpm"]).to_csv(
        "output/rotations.csv.gz", index=False
    )
    d = pd.DataFrame(features, columns=["id", "date", "won", "avpm"])
    d.to_csv("output/avpm-features.csv", index=False)
    from player_forecasts import build

    with duckdb.connect(sys.argv[1], read_only=True) as db:
        d = d.merge(build(db, 365, 5), on=["id", "date", "won"], validate="one_to_one")
    d.to_csv("output/all-features.csv", index=False)
    n = int(len(d) * 0.8)
    tr = d.iloc[:n]
    te = d.iloc[n:].copy()
    best = None
    for fs in [
        ["avpm"],
        ["avpm", "rest"],
        ["avpm", "rest", "form"],
        ["avpm", "rest", "form", "impact"],
    ]:
        errors = []
        for fold in np.array_split(tr.date.unique(), 4)[1:]:
            v = tr[tr.date.isin(fold)]
            p, _ = forecast(tr[tr.date < fold[0]], v, fs)
            errors.extend((p - v.won) ** 2)
        score = np.mean(errors)
        print(fs, score, flush=True)
        if best is None or score < best[0]:
            best = (score, fs)
    te["model"], coefs = forecast(tr, te, best[1])
    print("selected", best, coefs, "test", np.mean((te.model - te.won) ** 2))
    te.to_csv("output/blended-predictions.csv", index=False)


if __name__ == "__main__":
    Path("output").mkdir(exist_ok=True)
    main()
