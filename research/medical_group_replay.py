"""IOC-inspired grouping of *every* available regular-season injury-coded NBA DNP.
Run in worktree with path to the read-only NBA DuckDB. No network or live writes.
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nba.algorithms.injury_groups import classify
from nba.algorithms.profile_curves import expected_error
from nba.algorithms.return_calibration import INTERCEPT, WEIGHTS

OUT = Path("output/medical-groups")
OUT.mkdir(exist_ok=True)
FALLBACK = {"procedure only", "management only", "unspecified/other", "symptom only"}


def summary_label(values):
    labels = set(y for x in values for y in x.split(" + ") if y)
    specific = labels - FALLBACK
    if specific:
        return next(iter(specific)) if len(specific) == 1 else "multiple reported groups"
    return next(
        (s for s in ("procedure only", "symptom only", "management only") if s in labels),
        "unspecified/other",
    )


def build(db):
    reports = pd.read_csv("output/box-injury-dnps.csv", keep_default_na=False, parse_dates=["day"])
    assert not reports.duplicated(["pid", "game_id"]).any()
    lookup = (
        reports.description.value_counts()
        .rename_axis("description")
        .reset_index(name="missed_player_games")
    )
    lookup[["region", "pathology", "procedure", "subtype"]] = [
        classify(x) for x in lookup.description
    ]
    lookup.to_csv(OUT / "all-descriptions.csv", index=False)
    reports = reports.merge(lookup.drop(columns="missed_player_games"), on="description")
    with duckdb.connect(str(db), read_only=True) as conn:
        played = conn.sql(
            "select player_id,team,season,game_date from box where minutes>0 "
            "order by player_id,game_date"
        ).df()
    players = dict(tuple(played.groupby("player_id")))
    linked = []
    for pid, rows in reports.groupby("pid"):
        h = players.get(pid, played.iloc[:0])
        dates = h.game_date.to_numpy(dtype="datetime64[D]")
        days = rows.day.to_numpy(dtype="datetime64[D]")
        pos = dates.searchsorted(days)
        team = rows.team.to_numpy()
        season = 2001 + rows.game_id.astype(str).str.zfill(10).str[3:5].astype(int).to_numpy()
        found = np.zeros(len(rows), bool)
        returned = np.full(len(rows), np.datetime64("NaT", "D"), dtype="datetime64[D]")
        matches = pos < len(dates)
        found[matches] = (
            (dates[pos[matches]] > days[matches])
            & (h.team.to_numpy()[pos[matches]] == team[matches])
            & (h.season.to_numpy()[pos[matches]] == season[matches])
        )
        returned[found] = dates[pos[found]]
        linked.append(rows.assign(next_pos=pos, season=season, returned=returned))
    reports = pd.concat(linked).sort_values("day")
    spells = []
    for (pid, team, season, _pos), g in reports.groupby(["pid", "team", "season", "next_pos"]):
        ret = g.returned.iloc[-1]
        first = g.day.iloc[0]
        subs = set(s for x in g.subtype for s in x.split(" + ") if s)
        for structure in ("ACL", "Achilles"):
            if structure + " tear or operation" in subs:
                subs -= {structure + " other mention", structure + " mentioned"}
        regions = set(r for x in g.region for r in x.split(" + ")) - {"not specified"}
        spells.append(
            (
                pid,
                team,
                season,
                first,
                ret,
                len(g),
                (ret - first).days,
                summary_label(g.pathology),
                next(iter(regions))
                if len(regions) == 1
                else "multiple regions"
                if regions
                else "not specified",
                " + ".join(sorted(subs)),
                g.procedure.any(),
            )
        )
    spells = pd.DataFrame(
        spells,
        columns=[
            "pid",
            "team",
            "season",
            "first_report",
            "date",
            "misses",
            "return_days",
            "group",
            "region",
            "subtype",
            "procedure",
        ],
    )
    spells.to_csv(OUT / "spells.csv", index=False)
    assert spells.misses.sum() == len(reports)
    reports.groupby(["region", "pathology"]).agg(
        missed_player_games=("pid", "size"), players=("pid", "nunique")
    ).sort_values("missed_player_games", ascending=False).to_csv(OUT / "region-by-pathology.csv")
    return reports, spells


def outcomes(spells):
    f = pd.read_parquet("output/verified-return-panel.parquet")
    f = f[(f.stage == 0) & (f.date >= "2025-10-01")].copy()
    adjust = (f[list(WEIGHTS)].to_numpy() @ np.array(list(WEIGHTS.values())) + INTERCEPT).sum(
        axis=1
    )
    f["error"] = f.yo + f.yd - adjust
    ret = spells.dropna(subset="date")
    assert not ret.duplicated(["pid", "date"]).any()
    f = f.merge(ret, on=["pid", "date"], validate="one_to_one")
    f["phase"] = 0
    return f


def describe(reports, spells, f):
    labels = reports.pathology.map(lambda x: "multiple reported groups" if " + " in x else x)
    for col in ["group", "subtype", "region"]:
        if col == "subtype":
            # A compound spell can contribute to more than one named-subtype row.
            s = spells.assign(subtype=spells.subtype.str.split(" + ", regex=False)).explode(
                "subtype"
            )
            s = s[s.subtype != ""]
            e = f.assign(subtype=f.subtype.str.split(" + ", regex=False)).explode("subtype")
            e = e[e.subtype != ""]
        else:
            s = spells
            e = f
        t = s.groupby(col).agg(
            spells=("pid", "size"),
            unique_players=("pid", "nunique"),
            same_season_returns=("date", "count"),
            median_days_to_observed_return=("return_days", "median"),
            median_coded_misses=("misses", "median"),
        )
        fx = e.groupby(col).agg(
            next5_windows=("pid", "size"),
            next5_players=("pid", "nunique"),
            mean_box_error=("error", "mean"),
        )
        t = t.join(fx)
        t["mean_box_error"] = t.mean_box_error.where(t.next5_players >= 10)
        if col == "group":
            t.insert(0, "missed_player_games", labels.value_counts())
        t.sort_values("spells", ascending=False).round(3).to_csv(OUT / f"{col}-summary.csv")
    evaluation = []
    for start, stop in [("2026-01-01", "2026-10-01"), ("2026-10-01", "2026-12-01")]:
        tr = f[f.end < start].copy()
        te = f[(f.date >= start) & (f.date < stop)].copy()
        for frame in [tr, te]:
            frame["region_group"] = frame.region + " / " + frame.group
        for dim in [None, "group", "region_group"]:
            change = expected_error(tr, te, group=dim)
            loss = (te.error - change) ** 2
            paired = (loss - te.error**2).groupby(te.pid).agg(["sum", "size"]).to_numpy()
            draws = np.random.default_rng(39).integers(len(paired), size=(4000, len(paired)))
            b = paired[draws].sum(axis=1)
            lo, hi = np.quantile(b[:, 0] / b[:, 1], [0.025, 0.975])
            evaluation.append(
                (
                    start,
                    stop,
                    dim or "ungrouped",
                    len(tr),
                    len(te),
                    te.pid.nunique(),
                    np.sqrt((te.error**2).mean()),
                    np.sqrt(loss.mean()),
                    lo,
                    hi,
                )
            )
    metrics = pd.DataFrame(
        evaluation,
        columns=[
            "start",
            "stop_exclusive",
            "correction",
            "training_windows",
            "test_windows",
            "test_players",
            "baseline_rmse",
            "candidate_rmse",
            "paired_mse_delta_lo",
            "paired_mse_delta_hi",
        ],
    )
    metrics.round(5).to_csv(OUT / "forecast-check.csv", index=False)
    print(metrics.to_string(index=False))
    print(
        "rows, players, descriptions, spells, observed returns, score windows:",
        len(reports),
        reports.pid.nunique(),
        reports.description.nunique(),
        len(spells),
        spells.date.notna().sum(),
        len(f),
    )


if __name__ == "__main__":
    reports, spells = build(Path(sys.argv[1]))
    describe(reports, spells, outcomes(spells))
