"""Check runtime corrections against an independent ridge fit on held-out games."""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from nba.algorithms.return_calibration import WEIGHTS, apply_return_calibration


def replay(dbpath, output):
    with duckdb.connect(str(dbpath), read_only=True) as db:
        box = db.sql("select * from box where minutes > 0 and season >= 2020").df()
    ratings = pd.concat(
        [pd.read_parquet(output / f"{prefix}live-ratings.parquet") for prefix in ("early-", "")],
        ignore_index=True,
    )
    ratings = ratings.merge(
        box.reset_index(names="row")[["player_id", "game_id", "row"]],
        on=["player_id", "game_id"],
        validate="one_to_one",
    ).sort_values(["player_id", "date"])
    spec = json.loads((output / "live-box-spec.json").read_text())["box"]
    apply_return_calibration(ratings, box, spec, dbpath.parent / "nba" / "boxscore")
    panel = pd.read_parquet(output / "verified-return-panel.parquet")
    train = panel[(panel.date >= "2020-10-01") & (panel.end < "2025-10-01")]
    test = panel[panel.date >= "2025-10-01"].merge(
        ratings,
        left_on=["pid", "date"],
        right_on=["player_id", "date"],
        validate="one_to_one",
        suffixes=("", "_live"),
    )
    active = test[test.return_stage >= 0]
    np.testing.assert_array_equal(active.return_stage, active.stage)
    scale = StandardScaler().fit(train[list(WEIGHTS)])
    ridge = Ridge(alpha=30000).fit(scale.transform(train[list(WEIGHTS)]), train[["yo", "yd"]])
    expected = ridge.predict(scale.transform(active[list(WEIGHTS)]))
    actual = active[["return_box_o", "return_box_d"]].to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
    error = active.yo + active.yd
    print(
        "windows:",
        len(active),
        "players:",
        active.pid.nunique(),
        "max delta mismatch:",
        np.abs(actual - expected).max(),
    )
    print(
        "box RMSE (unchanged, corrected):",
        np.mean(error**2) ** 0.5,
        np.mean((error - actual.sum(axis=1)) ** 2) ** 0.5,
    )
    paired = (
        ((error - actual.sum(axis=1)) ** 2 - error**2)
        .groupby(active.pid)
        .agg(["sum", "size"])
        .to_numpy()
    )
    draws = np.random.default_rng(41).integers(len(paired), size=(4000, len(paired)))
    bootstrap = paired[draws].sum(axis=1)
    print(
        "player-cluster paired MSE difference, 95% interval:",
        np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [0.025, 0.975]),
    )


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path("output"))
