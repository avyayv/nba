"""Fit and backtest first-report injury return curves using cached regular-season data."""

import json
import sys
from bisect import bisect_right
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nba.algorithms.injury_groups import classify
from nba.algorithms.injury_return_curve import HORIZON, ReturnCurve

OUT = Path("research/medical-group-results")


def cohort(db):
    reports = pd.read_csv("output/box-injury-dnps.csv", keep_default_na=False)
    starts = pd.read_csv("output/medical-groups/spells.csv")[
        ["pid", "team", "season", "first_report"]
    ]
    d = starts.merge(
        reports,
        left_on=["pid", "team", "first_report"],
        right_on=["pid", "team", "day"],
        validate="one_to_one",
    )
    d[["region", "pathology", "procedure", "subtype"]] = [classify(t) for t in d.description]
    with duckdb.connect(str(db), read_only=True) as c:
        games = c.sql(
            "select distinct team,season,game_date from box where minutes>0 "
            "and starts_with(game_id,'002') order by game_date"
        ).df()
        played = c.sql(
            "select distinct player_id,team,season,game_date from box where minutes>0 "
            "and starts_with(game_id,'002') order by game_date"
        ).df()
    schedule = games.groupby(["team", "season"]).game_date.agg(list).to_dict()
    appearances = played.groupby(["player_id", "team", "season"]).game_date.agg(list).to_dict()

    events = []
    remaining = []
    for r in d.itertuples():
        dates = schedule[r.team, r.season]
        i = bisect_right(dates, r.day)
        assert dates[i - 1] == r.day
        log = appearances.get((r.pid, r.team, r.season), [])
        j = bisect_right(log, r.day)
        events.append(bisect_right(dates, log[j]) - i if j < len(log) else np.inf)
        remaining.append(len(dates) - i)
    d["event"] = events
    d["remaining"] = remaining
    d["followup"] = np.minimum(np.minimum(d.event, d.remaining), HORIZON).astype(int)
    assert (d.event > 0).all()
    return d


def evaluate(d):
    forecasts = []
    for season in [2024, 2025, 2026, 2027]:
        train = d[d.season < season]
        test = d[d.season == season]
        curves = {
            k: ReturnCurve(k).fit(train).predict(test) for k in ["pooled", "legacy", "medical"]
        }
        for horizon in [1, 5, 10, 20]:
            # Require complete schedule runway regardless of the player's outcome.
            eligible = test.remaining >= horizon
            t = test.loc[eligible, ["season", "pid", "subtype", "pathology"]].copy()
            t["horizon"] = horizon
            t["returned"] = (test[eligible].event <= horizon).astype(int)
            for k, p in curves.items():
                t[k] = p[eligible, horizon - 1]
            forecasts.append(t)
    predictions = pd.concat(forecasts)
    metrics = []
    bands = []
    for (season, h), t in pd.concat([predictions, predictions.assign(season="all")]).groupby(
        ["season", "horizon"], sort=False
    ):
        row = {"season": season, "games": h, "spells": len(t), "observed": t.returned.mean()}
        for k in ["pooled", "legacy", "medical"]:
            row[k + "_brier"] = ((t[k] - t.returned) ** 2).mean()
        delta = (t.medical - t.returned) ** 2 - (t.pooled - t.returned) ** 2
        clusters = delta.groupby(t.pid).agg(["sum", "count"]).to_numpy()
        rng = np.random.default_rng(250)
        bs = clusters[rng.integers(len(clusters), size=(2000, len(clusters)))].sum(axis=1)
        row["delta_ci_lo"], row["delta_ci_hi"] = np.quantile(bs[:, 0] / bs[:, 1], [0.025, 0.975])
        metrics.append(row)
        if season == "all":
            for band, g in t.groupby(
                pd.cut(t.medical, [0, 0.2, 0.4, 0.6, 0.8, 1], include_lowest=True), observed=True
            ):
                bands.append((h, str(band), len(g), g.medical.mean(), g.returned.mean()))
    pd.DataFrame(bands, columns=["games", "band", "n", "forecast", "observed"]).to_csv(
        OUT / "return-calibration.csv", index=False
    )
    metrics = pd.DataFrame(metrics).round(5)
    metrics.to_csv(OUT / "return-backtest.csv", index=False)
    print(metrics[metrics.season == "all"].to_string(index=False))


def examples(d):
    model = ReturnCurve("medical").fit(d)
    terms = model.encoder.get_feature_names_out().tolist()
    artifact = {
        "endpoint": "first same-team regular-season appearance",
        "max_games": HORIZON,
        "training_through": str(d.day.max()),
        "intercept": float(model.model.intercept_[0]),
        "log_odds_terms": dict(zip(terms, model.model.coef_[0].tolist(), strict=True)),
    }
    (OUT / "return-model.json").write_text(json.dumps(artifact, indent=2) + "\n")
    rows = []
    for text in [
        "Right Ankle; Sprain",
        "Left Knee; Torn ACL",
        "Right Achilles; Rupture",
        "Right Achilles; Soreness",
        "Right Hamstring; Strain",
        "Right Foot; Fracture",
    ]:
        region, pathology, procedure, subtype = classify(text)
        x = pd.DataFrame(
            [dict(region=region, pathology=pathology, procedure=procedure, subtype=subtype)]
        )
        curve = model.predict(x)[0]
        match = (d[list(x)] == x.iloc[0]).all(axis=1)
        # Public tear/operation labels do not identify when the injury occurred.
        withheld = "tear or operation" in subtype
        eligible = match & (d.remaining >= 5)
        rows.append(
            [
                text,
                int(match.sum()),
                int(eligible.sum()),
                int((eligible & (d.event <= 5)).sum()),
                "withheld: injury onset unknown" if withheld else "first-report forecast",
                *(None if withheld else curve[h - 1] for h in [1, 5, 10, 20]),
            ]
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "first_report",
            "matching_spells",
            "observed_5_game_spells",
            "returned_by_5",
            "status",
            "game1",
            "game5",
            "game10",
            "game20",
        ],
    ).round(4)
    table.to_csv(OUT / "return-examples.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    d = cohort(Path(sys.argv[1]))
    evaluate(d)
    examples(d)
