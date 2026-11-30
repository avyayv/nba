"""AvPM for every player going into every game he played, plus today.

* Box AvPM comes from the stat projections each player carried into each game: one
  pass of the filters gives every pre-game projection at once.
* On/off AvPM comes from a fading RAPM fit "as of" each game date: one cheap ridge solve
  per date, kept in the database, so the nightly run only adds yesterday's.
* Both are blended with the career possessions the player had *before* that game.

The model (tuned decay rates, blenders, Box AvPM weights) is the current one applied to
the past, so older values are what today's model would have said then, not what an
earlier version of it did say.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nba.algorithms.avpm import BoxModel, blend_avpm, fading_weights
from nba.algorithms.filters import EPOCH, build_panel, stat_data
from nba.algorithms.projections import StatParams, feature_grid
from nba.algorithms.rapm import fit_rapm
from nba.algorithms.return_calibration import apply_return_calibration
from nba.algorithms.stats import STATS
from nba.algorithms.stints import Stints
from nba.data import store

log = logging.getLogger(__name__)

RECOMPUTE_RECENT_DATES = 3  # late games may have been missing when these were cached


def compute_history(
    history, spec: dict, blenders: dict, as_of: pd.Timestamp, db=None, injury_boxes=None
) -> pd.DataFrame:
    """One row per (player, game) plus one per player for ``as_of`` (``game_id`` empty)."""
    box = history.box[pd.to_datetime(history.box["game_date"]) <= as_of].reset_index(drop=True)
    panel = build_panel(box, as_of)
    used = np.isfinite(panel.day)
    pid_grid = np.broadcast_to(panel.player_ids[:, None], panel.shape)

    cells = pd.DataFrame(
        {
            "player_id": pid_grid[used],
            "date": EPOCH + pd.to_timedelta(panel.day[used], unit="D"),
            "row": panel.row[used],
        }
    )
    for stat in STATS:
        params = StatParams(**spec["stats"][stat.name])
        data = stat_data(panel, box, stat, params.priors)
        grid = feature_grid(panel, data, params)
        cells[stat.name] = blenders[stat.name].predict(grid, stat)[used]

    game = cells["row"] >= 0
    rows = cells["row"].where(game, 0).to_numpy()
    # Facts about the game itself; "game_" keeps them apart from the projected stats
    # (the "minutes" column is the projection, "game_minutes" what he actually played).
    for col, name in (
        ("game_id", "game_id"),
        ("season", "season"),
        ("team", "team"),
        ("opp", "opp"),
        ("minutes", "game_minutes"),
        ("off_poss", "game_off_poss"),
        ("def_poss", "game_def_poss"),
    ):
        cells[name] = np.where(game, box[col].to_numpy()[rows], None)
    # Today's row comes after any game played today, and belongs to his latest season and team.
    cells["is_today"] = cells["row"] < 0
    cells = cells.sort_values(["player_id", "date", "is_today", "row"]).reset_index(drop=True)
    for col in ("season", "team"):
        cells[col] = cells.groupby("player_id")[col].ffill()

    # Box AvPM, centred so a minutes-weighted average player is 0 in each season.
    cells["season"] = pd.to_numeric(cells["season"])
    cells[["box_o", "box_d"]] = BoxModel.from_dict(spec["box"]).predict(
        cells[[s.name for s in STATS]]
    )
    minutes = pd.to_numeric(cells["game_minutes"]).fillna(0)
    for side in ("box_o", "box_d"):
        offset = (cells[side] * minutes).groupby(cells["season"]).sum() / minutes.groupby(
            cells["season"]
        ).sum()
        cells[side] -= cells["season"].map(offset)

    # Career possessions before each game.
    for side, col in (("poss_off", "game_off_poss"), ("poss_def", "game_def_poss")):
        played = pd.to_numeric(cells[col]).fillna(0)
        cells[side] = played.groupby(cells["player_id"]).cumsum() - played

    apply_return_calibration(cells, box, spec["box"], injury_boxes)

    onoff = _onoff_snapshots(history, spec, as_of, db)
    cells = pd.merge_asof(
        cells.sort_values("date"),
        onoff.sort_values("date"),
        on="date",
        by="player_id",
        allow_exact_matches=False,  # going into a game: only games before that date
    )
    cells = cells.set_index("player_id", append=True)
    blended = blend_avpm(
        cells[["box_o", "box_d"]],
        cells[["onoff_o", "onoff_d"]],
        cells[["poss_off", "poss_def"]],
    )
    out = cells.drop(columns=["box_o", "box_d", "onoff_o", "onoff_d", "poss_off", "poss_def"]).join(
        blended
    )
    out = (
        out.reset_index(level="player_id")
        .sort_values(["player_id", "date", "is_today", "row"])
        .reset_index(drop=True)
    )
    return out.drop(columns="row")


def _onoff_snapshots(history, spec: dict, as_of: pd.Timestamp, db) -> pd.DataFrame:
    """Fading RAPM as of the end of every game date before ``as_of``, kept in the
    database's ``onoff`` table (when there is one) so each night fits only new dates."""
    alpha, half_life = spec["onoff"]["alpha"], spec["onoff"]["half_life_days"]
    table = history.stints.table
    dates = pd.to_datetime(table["game_date"])
    # Where the data starts is part of the key: every snapshot depends on all games before it.
    key = f"alpha{alpha:.0f}_hl{half_life:.0f}_from{dates.min():%Y%m%d}"
    wanted = sorted(d for d in dates.unique() if d < as_of)

    columns = ["date", "player_id", "onoff_o", "onoff_d"]
    cached = pd.DataFrame(columns=columns)
    if db is not None and store.has_table(db, "onoff"):
        sql = "SELECT date, player_id, onoff_o, onoff_d FROM onoff WHERE key = ?"
        cached = store.read(db, sql, [key])
    cached["date"] = pd.to_datetime(cached["date"])
    keep = set(cached["date"].unique()) - set(wanted[-RECOMPUTE_RECENT_DATES:])
    cached = cached[cached["date"].isin(keep)]
    missing = [d for d in wanted if d not in keep]
    if missing:
        log.info("fitting on/off RAPM for %d date(s)", len(missing))
    fresh = []
    for i, day in enumerate(missing, 1):
        upto = (dates <= day).to_numpy()
        stints = Stints(table[upto].reset_index(drop=True), history.players, 0.0)
        weights = fading_weights(dates[upto], day, half_life)
        ratings = fit_rapm(stints, alpha=alpha, weights=weights).ratings
        fresh.append(
            pd.DataFrame(
                {
                    "date": day,
                    "player_id": ratings.index.to_numpy(),
                    "onoff_o": ratings["o_rapm"].to_numpy(),
                    "onoff_d": ratings["d_rapm"].to_numpy(),
                }
            )
        )
        if i % 250 == 0:
            log.info("on/off RAPM: %d of %d dates", i, len(missing))
    snapshots = pd.concat([cached, *fresh], ignore_index=True)
    if fresh and db is not None:
        store.replace(db, "onoff", snapshots.assign(key=key), "key = ?", [key])
    snapshots["player_id"] = snapshots["player_id"].astype("int64")
    return snapshots
