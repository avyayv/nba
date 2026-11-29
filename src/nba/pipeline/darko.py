"""DARKO end to end: ``fit`` trains the model, ``update`` scores every player for today.

``fit`` (occasionally: offseason, or every few weeks)
  * tunes each stat's decay and Kalman filters and trains its blending GBDT,
    holding out one season to report how much each piece helps;
  * fits Box AvPM against RAPM;
  * picks the ridge penalty for the fading on/off RAPM.
  It saves everything under ``models/darko/``.

``update`` (nightly)
  * pulls any newly finished games from the NBA;
  * projects every box-score stat for every player as of today;
  * turns the projections into Box AvPM, recomputes on/off RAPM, blends them into AvPM;
  * writes ``output/darko/latest.csv`` and a dated copy in ``output/darko/history/``.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nba.algorithms.avpm import ONOFF_HALF_LIFE_DAYS, BoxModel, fading_weights, fit_box_model
from nba.algorithms.filters import (
    EPOCH,
    Panel,
    build_panel,
    decay_filter,
    stat_data,
    weighted_mse,
)
from nba.algorithms.projections import (
    METHODS,
    Blender,
    StatParams,
    estimate_priors,
    feature_grid,
    tune,
)
from nba.algorithms.rapm import fit_rapm
from nba.algorithms.stats import STAT_BY_NAME, STATS, observations
from nba.algorithms.stints import Stints, build_stints
from nba.data.client import NBAClient
from nba.data.seasons import (
    FIRST_SEASON,
    concat_results,
    current_season,
    format_season,
    load_seasons,
)
from nba.pipeline.history import compute_history

log = logging.getLogger(__name__)

BOX_TARGET_MIN_POSS = 300  # player-seasons with fewer possessions don't train Box AvPM
ACTIVE_DAYS = 365  # players listed by `update`: played within this many days


@dataclass
class History:
    box: pd.DataFrame  # every player-game since FIRST_SEASON
    stints: Stints  # every stint since FIRST_SEASON (garbage time excluded)
    # final scores of every game, excluded ones too (seasons parsed since this was kept)
    results: pd.DataFrame = field(default_factory=pd.DataFrame)
    # players' stretches on the floor (seasons parsed since this was kept)
    shifts: pd.DataFrame = field(default_factory=pd.DataFrame)
    # who didn't play in each game, and why (seasons parsed since this was kept)
    dnps: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def players(self) -> pd.DataFrame:
        return self.stints.players


def load_history(client: NBAClient, since: int = FIRST_SEASON) -> History:
    boxes, tables, results, shifts, dnps, dropped = [], [], [], [], [], 0.0
    for season in range(since, current_season() + 1):
        data = load_seasons([season], "regular", client)
        for game_id, errors in data.excluded.items():
            log.debug("excluded %s: %s", game_id, "; ".join(errors))
        stints = build_stints(data.events, data.players)
        boxes.append(data.box)
        tables.append(stints.table)
        results.append(data.results)
        if len(data.shifts):
            shifts.append(data.shifts)
        if len(data.dnps):
            dnps.append(data.dnps)
        dropped += stints.dropped_points
        log.info("%s: %d games", format_season(season), data.n_games)
    box = pd.concat(boxes, ignore_index=True)
    latest = box.sort_values("game_date").groupby("player_id")
    players = pd.DataFrame({"name": latest["name"].last(), "team": latest["team"].last()})
    return History(
        box=box,
        stints=Stints(pd.concat(tables, ignore_index=True), players, dropped),
        results=concat_results(results),
        shifts=pd.concat(shifts, ignore_index=True) if shifts else pd.DataFrame(),
        dnps=pd.concat(dnps, ignore_index=True) if dnps else pd.DataFrame(),
    )


# ---------------------------------------------------------------------------- fit


def fit(
    client: NBAClient,
    model_dir: Path,
    since: int = FIRST_SEASON,
    validation_season: int | None = None,
) -> dict:
    history = load_history(client, since)
    box = history.box
    season_start = (
        box.groupby("season")["game_date"].min().map(lambda d: (pd.Timestamp(d) - EPOCH).days)
    )
    seasons = sorted(season_start.index)
    validation_season = validation_season or max(s for s in seasons if s < current_season())
    burn_in = season_start[seasons[1]]  # the first season only warms the filters up
    if len(seasons) < 3 or validation_season <= seasons[1]:
        raise ValueError(
            "fit needs a warm-up season, at least one training season, and a later "
            "season to validate on; use an earlier --since or a later --validate-on"
        )
    valid_start = season_start[validation_season]
    valid_end = season_start.get(validation_season + 1, np.inf)

    panel = build_panel(box)
    train = (panel.day >= burn_in) & (panel.day < valid_start)
    valid = (panel.day >= valid_start) & (panel.day < valid_end)
    log.info(
        "tuning %d stats on %s to %s, validating on %s",
        len(STATS),
        format_season(seasons[1]),
        format_season(validation_season - 1),
        format_season(validation_season),
    )

    columns = sorted(
        {c for s in STATS for c in (s.made, s.exposure) if c not in ("poss", "game")}
        | {"off_poss", "def_poss"}
    )
    slim = box[columns]
    with ProcessPoolExecutor(max_workers=min(len(STATS), os.cpu_count() or 1)) as pool:
        futures = {
            s.name: pool.submit(_tune_stat, s.name, panel, slim, train, float(burn_in))
            for s in STATS
        }
        params = {name: f.result() for name, f in futures.items()}

    blenders, report = {}, {}
    for stat in STATS:
        p = params[stat.name]
        data = stat_data(panel, box, stat, p.priors)
        grid = feature_grid(panel, data, p)
        scores = {
            "prior only": weighted_mse(
                np.broadcast_to(data.prior[:, None], panel.shape), data, valid
            ),
            "career average": weighted_mse(decay_filter(panel, data, 1e9, p.kappa), data, valid),
        }
        for method in METHODS:
            held_out = Blender.train(method, grid, data, train)
            scores[method] = weighted_mse(held_out.predict(grid, stat), data, valid)
        best = min(METHODS, key=scores.get)
        report[stat.name] = {**scores, "chosen": best}
        blenders[stat.name] = Blender.train(best, grid, data, panel.day >= burn_in)

    box_model, box_report = _fit_box_avpm(history)
    onoff_alpha = _fit_onoff_alpha(history)

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.json").write_text(
        json.dumps(
            {
                "stats": {name: p.to_dict() for name, p in params.items()},
                "box": box_model.to_dict(),
                "onoff": {"alpha": onoff_alpha, "half_life_days": ONOFF_HALF_LIFE_DAYS},
                "validation_season": format_season(validation_season),
                "since": since,
                "fitted": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    with open(model_dir / "blenders.pkl", "wb") as f:
        pickle.dump(blenders, f)
    full_report = {
        "projection_rmse": _rmse(report),
        "box_avpm": box_report,
        "onoff_alpha": onoff_alpha,
    }
    (model_dir / "report.json").write_text(json.dumps(full_report, indent=2))
    return full_report


def _tune_stat(
    name: str, panel: Panel, box: pd.DataFrame, train: np.ndarray, first_season_end: float
) -> StatParams:
    stat = STAT_BY_NAME[name]
    rough = stat_data(panel, box, stat, {"veteran": 0.0, "newcomer": 0.0})
    priors = estimate_priors(panel, rough, first_season_end)
    params = tune(panel, stat_data(panel, box, stat, priors), priors, train)
    logging.getLogger(__name__).info("tuned %s: half-life %.0f days", name, params.half_life)
    return params


def _rmse(report: dict) -> dict:
    return {
        stat: {
            k: v if isinstance(v, str) else round(float(np.sqrt(v)), 5) for k, v in scores.items()
        }
        for stat, scores in report.items()
    }


def season_rates(box: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Actual per-possession rates, percentages and minutes per game, grouped by ``by``."""
    parts = {"poss": (box["off_poss"] + box["def_poss"]).to_numpy(float) / 2}
    for stat in STATS:
        parts[f"{stat.name}:made"], parts[f"{stat.name}:exposure"] = observations(box, stat)
    sums = pd.DataFrame(parts, index=box.index).groupby([box[c] for c in by]).sum()
    rates = pd.DataFrame(index=sums.index)
    for stat in STATS:
        exposure = sums[f"{stat.name}:exposure"]
        rates[stat.name] = sums[f"{stat.name}:made"] / exposure.where(exposure > 0)
    return rates.assign(poss=sums["poss"])


def league_averages(box: pd.DataFrame) -> dict[str, float]:
    sums = box[["fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta"]].sum()
    return {
        "fg2_pct": float(sums["fg2m"] / sums["fg2a"]),
        "fg3_pct": float(sums["fg3m"] / sums["fg3a"]),
        "ft_pct": float(sums["ftm"] / sums["fta"]),
    }


def _fit_box_avpm(history: History) -> tuple[BoxModel, dict]:
    """Box AvPM's target for each player-season is RAPM over that season and its
    neighbours, which is steadier than one season alone."""
    table = history.stints.table
    seasons = sorted(table["season"].unique())
    targets = []
    for season in seasons:
        window = [s for s in (season - 1, season, season + 1) if s in seasons]
        stints = Stints(
            table[table["season"].isin(window)].reset_index(drop=True), history.players, 0.0
        )
        ratings = fit_rapm(stints).ratings[["o_rapm", "d_rapm"]]
        targets.append(
            ratings.assign(season=season).reset_index().set_index(["player_id", "season"])
        )
        log.info(
            "RAPM target for %s (window %s)",
            format_season(season),
            "+".join(map(format_season, window)),
        )
    targets = pd.concat(targets)

    rates = season_rates(history.box, ["player_id", "season"])
    rates = rates[rates["poss"] >= BOX_TARGET_MIN_POSS].join(targets, how="inner").dropna()
    league = league_averages(history.box)
    model = fit_box_model(rates, rates[["o_rapm", "d_rapm"]], rates["poss"], league)

    pred = model.predict(rates)
    w = rates["poss"]
    report = {}
    for side, col in (("box_o", "o_rapm"), ("box_d", "d_rapm")):
        resid = rates[col] - pred[side]
        total = rates[col] - np.average(rates[col], weights=w)
        report[f"{side} weighted R^2"] = float(
            round(1 - np.average(resid**2, weights=w) / np.average(total**2, weights=w), 3)
        )
    report["player-seasons"] = len(rates)
    return model, report


def _fit_onoff_alpha(history: History) -> float:
    table = history.stints.table
    as_of = pd.Timestamp(table["game_date"].max())
    result = fit_rapm(history.stints, weights=fading_weights(table["game_date"], as_of))
    return result.alpha


# ------------------------------------------------------------------------- update


def fitted_on(model_dir: Path) -> str | None:
    """When the saved model was fit (ISO date), or None if there is none. Models saved
    before the date was recorded fall back to model.json's modification time."""
    path = model_dir / "model.json"
    if not path.exists():
        return None
    fitted = json.loads(path.read_text()).get("fitted")
    if fitted:
        return fitted[:10]
    return pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").date().isoformat()


def load_model(model_dir: Path) -> tuple[dict, dict]:
    spec = json.loads((model_dir / "model.json").read_text())
    with open(model_dir / "blenders.pkl", "rb") as f:
        blenders = pickle.load(f)
    return spec, blenders


def update(
    client: NBAClient, model_dir: Path, as_of: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, History]:
    """Score every player as of ``as_of`` (default: today).

    Returns (current ratings, per-game AvPM history, the loaded data)."""
    spec, blenders = load_model(model_dir)
    history = load_history(client, spec["since"])
    as_of = as_of or pd.Timestamp.today().normalize()
    cells = compute_history(
        history, spec, blenders, as_of, getattr(client, "db", None), client.cache_dir / "boxscore"
    )

    now = cells[cells["is_today"]].set_index("player_id")
    games = cells[~cells["is_today"]]
    last = games.groupby("player_id").last()
    season = games["season"].max()
    out = pd.DataFrame(
        {
            "name": history.players["name"].reindex(now.index),
            "team": now["team"],
            "last_game": last["date"].dt.date.astype(str).reindex(now.index),
            "games_this_season": games[games["season"] == season]
            .groupby("player_id")
            .size()
            .reindex(now.index, fill_value=0),
        }
    )
    columns = [
        "avpm",
        "o_avpm",
        "d_avpm",
        "box_o",
        "box_d",
        "onoff_o",
        "onoff_d",
        "w_o",
        "w_d",
        "poss_off",
        "poss_def",
    ]
    out = out.join(now[columns])
    for stat in STATS:
        out[f"proj_{stat.name}"] = now[stat.name] * stat.scale
    active = pd.to_datetime(out["last_game"]) >= as_of - pd.Timedelta(days=ACTIVE_DAYS)
    out = out[active].sort_values("avpm", ascending=False)
    out.insert(0, "as_of", as_of.date().isoformat())
    return out, cells, history
