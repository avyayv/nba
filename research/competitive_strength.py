"""Market-free strength from competitive possessions and the five expected players.

Refit each week, using only completed earlier weeks. A team dummy estimates the
system contribution and player dummies share credit for the observed margin.
Pregame predictions use the existing projected minute shares, not actual minutes.
"""

import argparse
import json
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from creator_availability import EXTRA
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge


def strength(data, games):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as con:
        # One row per five-on-five matchup within a game and clock category.
        rows = con.sql("""select game_id id, game_date, team_home, team_away,
            home_0,home_1,home_2,home_3,home_4,away_0,away_1,away_2,away_3,away_4,
            period<=3 early, garbage_time=0 competitive,
            sum(pts_home-pts_away) margin, sum(poss_home+poss_away)/2 poss
            from events where season>=2021 and period<=4 and season_type='regular'
            group by all""").df()
    # Keep score-only events even when the lineup stint had no estimated possessions.
    rows["poss"] = rows.poss.clip(lower=0.5)
    dates = pd.to_datetime(rows.game_date)
    zero = dates.min()
    day = (dates - zero).dt.days.to_numpy()
    rot = pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str})
    teams = pd.Index(sorted(set(rows.team_home) | set(rows.team_away)))
    cols = [f"{side}_{i}" for side in ["home", "away"] for i in range(5)]
    players = pd.Index(np.unique(np.r_[rows[cols].to_numpy().ravel(), rot.pid]))

    def club(h, a):
        i = np.arange(len(h))
        return csr_matrix(
            (
                np.r_[np.ones(len(h)), -np.ones(len(h))],
                (np.r_[i, i], np.r_[teams.get_indexer(h), teams.get_indexer(a)]),
            ),
            shape=(len(h), len(teams)),
        )

    def player(ii, jj, v, n):
        return csr_matrix((v, (ii, players.get_indexer(jj))), shape=(n, len(players)))

    n = len(rows)
    lineup = player(
        np.repeat(np.arange(n), 10),
        rows[cols].to_numpy().ravel(),
        np.tile([1.0] * 5 + [-1.0] * 5, n),
        n,
    )
    t = club(rows.team_home, rows.team_away)
    meta = (
        rows[["id", "game_date", "team_home", "team_away"]]
        .drop_duplicates()
        .set_index("id")
        .loc[games]
        .reset_index()
    )
    r = rot.merge(meta[["id", "team_home"]], on="id")
    idx = pd.Index(meta.id)
    forecast = player(
        idx.get_indexer(r.id), r.pid, r.share * np.where(r.team == r.team_home, 1, -1), len(meta)
    )
    team = club(meta.team_home, meta.team_away)
    week = (pd.to_datetime(meta.game_date) - zero).dt.days.to_numpy() // 7
    result = meta[["id"]].copy()
    y = 100 * rows.margin.to_numpy() / rows.poss.to_numpy()
    for name, keep, individual in [
        ("first_three", rows.early, False),
        ("competitive_team", rows.competitive, False),
        ("competitive_five", rows.competitive, True),
    ]:
        X = hstack([t, lineup * 0.6]).tocsr() if individual else t
        Z = hstack([team, forecast * 0.6]).tocsr() if individual else team
        pred = np.zeros(len(meta))
        half = 150
        for w in np.unique(week):
            mask = (day < w * 7) & (day >= w * 7 - 5 * half) & keep.to_numpy()
            test = week == w
            weight = rows.poss.to_numpy()[mask] * 2 ** ((day[mask] - w * 7) / half)
            m = Ridge(alpha=1800, solver="lsqr", tol=1e-5).fit(
                X[mask], y[mask], sample_weight=weight
            )
            pred[test] = m.predict(Z[test])
        result[name] = pred
    return result


def panel():
    return pd.read_parquet(live.OUT / "basketball-live-panel.parquet").merge(
        pd.read_parquet(live.OUT / "creator-availability.parquet"),
        on=["id", "epoch"],
        validate="one_to_one",
    )


def main(data):
    x = panel()
    f = strength(data, x.id.unique())
    x = x.merge(f, on="id", validate="many_to_one")
    keys = list(f.columns[1:])
    x[keys] = x[keys].mul(x.home, axis=0)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3]]
    specs = {"creators": base, **{k: base + [k] for k in keys}}
    evaluate(x, specs, "competitive-strength")


def evaluate(x, specs, label):
    tr = x[x.date < live.SPLIT]
    folds = np.array_split(np.sort(tr.date.unique()), 4)[1:]
    scores = {}
    for name, cols in specs.items():
        losses = []
        for days in folds:
            v = tr[tr.date.isin(days)]
            p, _ = live.predict(tr[tr.date < days[0]], v, cols)
            losses.extend(((p - v.won) ** 2).groupby(v.id).mean())
        scores[name] = float(np.mean(losses))
    best = min(scores, key=scores.get)
    v = x[x.date >= live.SPLIT].copy()
    v["candidate"], coef = live.predict(tr, v, specs[best])
    print("Earlier folds:", scores, "selected", best, flush=True)
    market = pd.read_csv(live.OUT / "before-final-five.csv.gz", dtype={"id": str})
    v = v.merge(
        market[["id", "epoch", "kalshi", "polymarket"]], on=["id", "epoch"], validate="one_to_one"
    )
    assert len(v) == len(market)
    losses = v[["candidate", "kalshi", "polymarket"]].sub(v.won, axis=0).pow(2).groupby(v.id).mean()
    delta = losses.candidate - losses.kalshi
    result = dict(
        selected=best,
        training=scores,
        coefficients=coef,
        training_before=live.SPLIT,
        games=len(losses),
        ticks=len(v),
        brier=losses.mean().to_dict(),
        paired_ci=np.quantile(
            np.random.default_rng(42).choice(delta, (4000, len(delta))).mean(1), [0.025, 0.975]
        ).tolist(),
    )
    print(json.dumps(result, indent=2))
    (live.OUT / f"{label}-result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)
