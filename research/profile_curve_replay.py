"""Compare aging, rookie draft position, diagnosis, and predictive intervals on the live box scale.
Run from the worktree: python research/profile_curve_replay.py /path/to/data/nba.duckdb
Inputs: archived early-live-ratings/live-ratings, live-box-spec, bio-source and box-injury-dnps.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nba.algorithms.avpm import BoxModel
from nba.algorithms.profile_curves import expected_error, score_range
from nba.algorithms.return_calibration import apply_return_calibration
from nba.algorithms.stats import STATS, observations

OUT = Path("output")
CUT = pd.Timestamp("2025-10-01")


def key(s):
    return re.sub(
        "[^a-z0-9]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    )


def panel(path):
    with duckdb.connect(str(path), read_only=True) as db:
        games = db.sql(
            "select * from box where minutes>0 order by player_id,game_date,game_id"
        ).df()
    games["career"] = games.groupby("player_id").cumcount()
    games["season_game"] = games.groupby(["player_id", "season"]).cumcount()
    games["rookie"] = games.season == games.groupby("player_id").season.transform("min")
    bios = pd.DataFrame(json.loads((OUT / "bio-source.json").read_text())["bios"].values())
    bios["key"] = bios.name.map(key)
    ids = games[["player_id", "name"]].drop_duplicates().assign(key=lambda x: x.name.map(key))
    unique = ids.groupby("key").player_id.nunique()
    games["key"] = games.name.map(key).where(lambda s: s.isin(unique[unique == 1].index))
    games = games.merge(
        bios.loc[
            ~bios.key.duplicated(False), ["key", "bornYear", "draftYear", "draftRound", "draftPick"]
        ],
        on="key",
        how="left",
    )
    pre = pd.concat(
        [pd.read_parquet(OUT / f"{prefix}live-ratings.parquet") for prefix in ("early-", "")]
    )
    games = (
        games.merge(pre[["player_id", "game_id"]], how="inner", validate="one_to_one")
        .sort_values(["player_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    cells = (
        games.reset_index(names="row")[["player_id", "game_id", "row"]]
        .merge(pre, on=["player_id", "game_id"], validate="one_to_one")
        .reset_index(drop=True)
    )
    assert np.array_equal(cells.row, np.arange(len(games)))
    spec = json.loads((OUT / "live-box-spec.json").read_text())["box"]
    model = BoxModel.from_dict(spec)
    prior = model.predict(cells).sum(axis=1)
    apply_return_calibration(cells, games, spec, path.parent / "nba" / "boxscore")
    # Aggregate five actual box lines, not five overlapping rolling AvPM estimates.
    group = games.groupby(["player_id", "season"]).ngroup()

    def forward(a):
        return pd.Series(a)[::-1].groupby(group).rolling(5).sum().droplevel(0).reindex(games.index)

    rates = {}
    for stat in STATS:
        num, den = observations(games, stat)
        exposure = forward(den)
        rates[stat.name] = (forward(num) / exposure).where(exposure > 0, cells[stat.name])
    p = games[
        [
            "player_id",
            "season",
            "season_game",
            "career",
            "rookie",
            "bornYear",
            "draftRound",
            "draftPick",
            "draftYear",
        ]
    ].copy()
    p["date"] = cells.date
    p["end"] = cells.date.groupby(group).shift(-4)
    # Exported ratings predate the return layer. Restore its exact blended contribution.
    blended = (
        cells.avpm + (1 - cells.w_o) * cells.return_box_o + (1 - cells.w_d) * cells.return_box_d
    )
    p["rating_error"] = blended.groupby(group).shift(-5) - blended
    p["rating_end"] = cells.date.groupby(group).shift(-5)
    p["stage"] = cells.return_stage
    p["error"] = (
        model.predict(pd.DataFrame(rates)).sum(axis=1)
        - prior
        - cells.return_box_o
        - cells.return_box_d
    )
    p["age"] = pd.cut(
        p.season - 1 - p.bornYear, [0, 23, 29, 33, 99], labels=["<24", "24-29", "30-33", "34+"]
    ).astype("string")
    matched = p.draftYear.le(p.season - 1) & p.draftYear.ge(p.season - 8)
    p["draft"] = np.select(
        [
            p.draftRound.eq(0),
            p.draftRound.eq(1) & p.draftPick.between(1, 5),
            p.draftRound.eq(1) & p.draftPick.between(6, 14),
            p.draftRound.eq(1) & p.draftPick.gt(14),
            p.draftRound.eq(2),
        ],
        ["undrafted", "top5", "6-14", "late1", "round2"],
        default="unknown",
    )
    p.loc[~matched, "draft"] = "unknown"
    misses = pd.read_csv(OUT / "box-injury-dnps.csv", keep_default_na=False)
    mapping = misses[["description", "family"]].drop_duplicates()
    assert mapping.description.is_unique
    p["diagnosis"] = cells.injury_note.map(mapping.set_index("description").family)
    p["role"] = pd.cut(cells.minutes, [-np.inf, 12, 24, 32, np.inf], labels=False)
    p["season_phase"] = pd.cut(p.season_game, [-1, 4, 14, 29, np.inf], labels=False)
    p["context"] = np.select([p.stage >= 0, p.rookie], ["return", "rookie"], default="veteran")
    return p.dropna(subset=["end"])


def interval95(loss):
    clusters = loss.groupby(level=0).agg(["sum", "size"]).to_numpy()
    draws = np.random.default_rng(32).integers(len(clusters), size=(2000, len(clusters)))
    boot = clusters[draws].sum(axis=1)
    return np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).round(4).tolist()


def run(p):
    for event, mask, clock, feature in [
        ("aging", ~p.rookie & p.age.notna(), "season_game", "age"),
        ("rookie", p.rookie & p.draft.ne("unknown"), "season_game", "draft"),
        ("injury", p.stage.ge(0), "stage", "diagnosis"),
    ]:
        f = p[mask & p[clock].isin([0, 5, 10, 15])].copy()
        f["phase"] = f[clock]
        split = pd.Timestamp("2026-10-01") if event == "injury" else CUT
        tr = f[f.end < split]
        te = f[f.date >= split].reset_index(drop=True)
        assert len(tr) and len(te)
        base = te.error**2
        pooled = (te.error - expected_error(tr, te)) ** 2
        detail = (te.error - expected_error(tr, te, group=feature)) ** 2
        print(
            event,
            "windows/players",
            len(te),
            te.player_id.nunique(),
            "RMSE base/pooled/detail",
            np.sqrt([base.mean(), pooled.mean(), detail.mean()]).round(4),
            "detail-pooled MSE 95%:",
            interval95((detail - pooled).set_axis(te.player_id)),
        )
        if event == "injury":
            print(
                "test window/player counts by diagnosis:\n",
                te.groupby(feature).player_id.agg(["size", "nunique"]).to_string(),
            )
        if event == "rookie":
            print(
                "debut RMSE",
                np.sqrt([x[te.phase == 0].mean() for x in [base, pooled, detail]]).round(4),
            )
    # Do not calibrate bands on in-sample predictions from the frozen injury correction.
    f = p[p.season_game.mod(5) == 0]
    split = pd.Timestamp("2026-10-01")
    records = []
    for target, end in [("error", "end"), ("rating_error", "rating_end")]:
        cal = f[(f.date >= CUT) & (f[end] < split)].assign(error=f[target])
        te = f[(f.date >= split) & f[end].notna()].assign(error=f[target])
        for coverage in [0.5, 0.8, 0.95]:
            for groups in [(), ("role", "context"), ("season_phase", "context")]:
                lo, hi = score_range(cal, te, coverage, groups).T
                hit = (te.error >= lo) & (te.error <= hi)
                width = hi - lo
                penalty = width + 2 / (1 - coverage) * (
                    np.maximum(lo - te.error, 0) + np.maximum(te.error - hi, 0)
                )
                for context, mask in [("all", np.ones(len(te), bool))] + [
                    (c, te.context == c) for c in ["veteran", "return", "rookie"]
                ]:
                    records.append(
                        (
                            target,
                            coverage,
                            "+".join(groups) if groups else "global",
                            context,
                            mask.sum(),
                            hit[mask].mean(),
                            width[mask].mean(),
                            penalty[mask].mean(),
                        )
                    )
    results = pd.DataFrame(
        records,
        columns=[
            "target",
            "nominal",
            "method",
            "context",
            "windows",
            "coverage",
            "width",
            "interval_score",
        ],
    )
    print(results.round(3).to_string(index=False))
    results.to_csv(OUT / "profile-interval-results.csv", index=False)


if __name__ == "__main__":
    run(panel(Path(sys.argv[1])))
