"""Write the static site: the front end in ``site/`` plus JSON data for it.

data/meta.json         when it was built, coverage, model accuracy
data/players.json      the leaderboard: every active player's current AvPM and pieces
data/players/{id}.json one player's AvPM history, projections, seasons and game log
data/teams.json        every team: rating, record, rotation (see web/teams.py)
data/teams/{abbr}.json one team's page: rotation, lineups, on/off, four factors, games
data/rotations/{abbr}.json who was on the floor when, every game this season
data/rapm.json         season RAPM leaderboards
llms.txt               how agents can use the API and CLI
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba.algorithms.rapm import fit_rapm
from nba.algorithms.stats import STATS
from nba.algorithms.stints import Stints
from nba.api.server import llms_txt
from nba.data.games import season_of
from nba.data.seasons import format_season
from nba.web.teams import build_rotations, build_teams

STATIC_DIR = Path(__file__).resolve().parents[3] / "site"
ROTATION_MINUTES = 12  # projected minutes to count as a rotation player for percentiles
SPARK_GAMES = 40
RAPM_MIN_POSS = 300
RAPM_CACHE_VERSION = 1  # bump to refit cached seasons

BOX_LOG_COLS = [
    "pts",
    "fg2m",
    "fg2a",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
    "plus_minus",
]


def build_site(
    out_dir: Path,
    current: pd.DataFrame,
    cells: pd.DataFrame,
    history,
    report: dict,
    model_fitted: str | None = None,
    rapm_cache: Path | None = None,
) -> None:
    """``rapm_cache``: where finished seasons' RAPM tables are kept, so the nightly
    build only refits the season in progress."""
    tmp = out_dir.with_name(out_dir.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(STATIC_DIR, tmp)
    data = tmp / "data"
    (data / "players").mkdir(parents=True)

    as_of = current["as_of"].iloc[0]
    games = cells[~cells["is_today"]]
    season = int(games["season"].max())
    through = str(pd.Timestamp(games["date"].max()).date())

    rotation = current[
        (current["proj_minutes"] >= ROTATION_MINUTES) & (current["games_this_season"] >= 3)
    ]
    percentiles = {
        s.name: rotation[f"proj_{s.name}"].rank(pct=True).reindex(current.index) for s in STATS
    }
    league = {s.name: round(float(rotation[f"proj_{s.name}"].median()), 3) for s in STATS}

    rapm = _season_rapm(history, season, rapm_cache)
    rapm_by = {
        (label, r["id"]): r for label, table in rapm.items() for r in table["rows"]
    }  # (season label, player id) -> that season's RAPM row
    month_ago = pd.Timestamp(as_of) - pd.Timedelta(days=30)
    by_player = dict(tuple(cells.groupby("player_id", sort=False)))
    box_by_player = dict(tuple(history.box.groupby("player_id", sort=False)))
    players = []
    for pid, row in current.iterrows():
        series = by_player[pid]
        before = series[series["date"] <= month_ago]
        delta = float(row["avpm"] - before["avpm"].iloc[-1]) if len(before) else None
        players.append(
            {
                "id": int(pid),
                "name": row["name"],
                "team": row["team"],
                "avpm": _r(row["avpm"]),
                "o": _r(row["o_avpm"]),
                "d": _r(row["d_avpm"]),
                "box": _r(row["box_o"] + row["box_d"]),
                "onoff": _r(row["onoff_o"] + row["onoff_d"]),
                "wo": _r(row["w_o"], 3),
                "wd": _r(row["w_d"], 3),
                "min": _r(row["proj_minutes"], 1),
                "gp": int(row["games_this_season"]),
                "last": row["last_game"],
                "d30": None if delta is None else _r(delta),
                "spark": [_r(v) for v in series["avpm"].tail(SPARK_GAMES)],
            }
        )
        _write(
            data / "players" / f"{int(pid)}.json",
            _player_page(pid, row, series, box_by_player[pid], percentiles, league, rapm_by),
        )
    players.sort(key=lambda p: -p["avpm"])
    _write(data / "players.json", players)

    this_season = history.box["season"] == season
    stints = history.stints.table
    results = history.results
    if len(results):
        results = results[results["game_id"].map(season_of) == season]
    summary, pages = build_teams(
        current, history.box[this_season], stints[stints["season"] == season], results
    )
    _write(data / "teams.json", summary)
    (data / "teams").mkdir()
    (data / "rotations").mkdir()
    shifts = history.shifts
    if len(shifts):
        shifts = shifts[shifts["game_id"].map(season_of) == season]
    names = history.box.groupby("player_id")["name"].last()
    for team, page in pages.items():
        _write(data / "teams" / f"{team}.json", page)
        if len(shifts) and len(results):
            rotations = build_rotations(shifts, results, names, team)
            _write(data / "rotations" / f"{team}.json", rotations)
    _write(data / "rapm.json", rapm)
    _write(
        data / "meta.json",
        {
            "built": datetime.now(UTC).isoformat(timespec="seconds"),
            "as_of": as_of,
            "through": through,
            "season": format_season(season),
            "games": int(games.loc[games["season"] == season, "game_id"].nunique()),
            "players": len(players),
            "league": league,
            "stats": [
                {"name": s.name, "label": s.label, "pct": s.is_pct, "per100": s.scale == 100}
                for s in STATS
            ],
            "report": report,
            "model_fitted": model_fitted,
        },
    )
    (tmp / "llms.txt").write_text(llms_txt())

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def _player_page(
    pid,
    row,
    series: pd.DataFrame,
    box: pd.DataFrame,
    percentiles: dict,
    league: dict,
    rapm_by: dict,
) -> dict:
    played = series[~series["is_today"]]
    log = box.sort_values("game_date")
    after = played.set_index("game_id")["avpm"]
    return {
        "id": int(pid),
        "name": row["name"],
        "team": row["team"],
        "now": {
            "avpm": _r(row["avpm"]),
            "o": _r(row["o_avpm"]),
            "d": _r(row["d_avpm"]),
            "box_o": _r(row["box_o"]),
            "box_d": _r(row["box_d"]),
            "onoff_o": _r(row["onoff_o"]),
            "onoff_d": _r(row["onoff_d"]),
            "wo": _r(row["w_o"], 3),
            "wd": _r(row["w_d"], 3),
            "poss": int(row["poss_off"] + row["poss_def"]),
            "gp": int(row["games_this_season"]),
        },
        "series": {
            "date": [str(d.date()) for d in series["date"]],
            "season": [int(s) for s in series["season"]],
            "team": list(series["team"]),
            "avpm": [_r(v) for v in series["avpm"]],
            "o": [_r(v) for v in series["o_avpm"]],
            "d": [_r(v) for v in series["d_avpm"]],
            "box": [_r(a + b) for a, b in zip(series["box_o"], series["box_d"], strict=True)],
            "onoff": [_r(a + b) for a, b in zip(series["onoff_o"], series["onoff_d"], strict=True)],
        },
        "proj": {
            s.name: {
                "now": _r(row[f"proj_{s.name}"], 3),
                "pctile": None
                if pd.isna(percentiles[s.name].get(pid))
                else _r(percentiles[s.name][pid] * 100, 0),
                "league": league[s.name],
                "hist": [_r(v * s.scale, 3) for v in series[s.name]],
            }
            for s in STATS
        },
        "seasons": _seasons(box, played, rapm_by),
        "games": [
            {
                "date": g.game_date,
                "season": int(g.season),
                "opp": g.opp,
                "home": bool(g.home),
                "min": _r(g.minutes, 1),
                **{c: int(getattr(g, c)) for c in BOX_LOG_COLS},
                "avpm": _r(after.get(g.game_id)) if g.game_id in after.index else None,
            }
            for g in log.itertuples()
        ][::-1],
    }


def _seasons(box: pd.DataFrame, played: pd.DataFrame, rapm_by: dict) -> list[dict]:
    """One row per season: per-game box score, shooting, AvPM at season's end, and that
    season's RAPM (when the player made its leaderboard)."""
    end = played.groupby("season").last()
    rows = []
    for season, g in box.sort_values("game_date").groupby("season"):
        n = len(g)
        t = g[["minutes", "pts", "fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
               "ast", "stl", "blk", "tov", "plus_minus"]].sum()  # fmt: skip
        fga = t["fg2a"] + t["fg3a"]
        label = format_season(int(season))
        rapm = rapm_by.get((label, int(g["player_id"].iloc[0])), {})
        avpm = end.loc[season] if season in end.index else None
        rows.append(
            {
                "season": label,
                "team": "/".join(dict.fromkeys(g["team"])),
                "gp": n,
                "gs": int(g["starter"].sum()),
                "min": _r(t["minutes"] / n, 1),
                **{k: _r(t[k] / n, 1) for k in ("pts", "ast", "stl", "blk", "tov")},
                "reb": _r((t["oreb"] + t["dreb"]) / n, 1),
                "fg_pct": _r((t["fg2m"] + t["fg3m"]) / fga, 3) if fga else None,
                "fg3_pct": _r(t["fg3m"] / t["fg3a"], 3) if t["fg3a"] else None,
                "ft_pct": _r(t["ftm"] / t["fta"], 3) if t["fta"] else None,
                "ts_pct": _r(t["pts"] / (2 * (fga + 0.44 * t["fta"])), 3) if fga else None,
                "pm": _r(t["plus_minus"] / n, 1),
                "avpm": None if avpm is None else _r(avpm["avpm"]),
                "o": None if avpm is None else _r(avpm["o_avpm"]),
                "d": None if avpm is None else _r(avpm["d_avpm"]),
                "rapm": rapm.get("rapm"),
                "rapm_poss": rapm.get("poss"),
            }
        )
    return rows[::-1]


def _season_rapm(history, season: int, cache: Path | None) -> dict:
    """Single-season RAPM for every season, newest first. Finished seasons never change,
    so they are fit once and read back from ``cache``."""
    table = history.stints.table
    last_team = (  # each player's team at the end of each season
        history.box.sort_values("game_date").groupby(["season", "player_id"])["team"].last()
    )
    out = {}
    for s in sorted(table["season"].unique(), reverse=True):
        path = cache / f"{s}_v{RAPM_CACHE_VERSION}.json" if cache else None
        if s < season and path and path.exists():
            out[format_season(s)] = json.loads(path.read_text())
            continue
        stints = Stints(table[table["season"] == s].reset_index(drop=True), history.players, 0.0)
        result = fit_rapm(stints)
        r = result.ratings
        r = r[(r["poss_off"] + r["poss_def"]) >= RAPM_MIN_POSS]
        out[format_season(s)] = {
            "alpha": _r(result.alpha, 0),
            "rows": [
                {
                    "id": int(pid),
                    "name": x["name"],
                    "team": last_team.get((s, pid), x["team"]),
                    "poss": int(x["poss_off"] + x["poss_def"]),
                    "o": _r(x["o_rapm"]),
                    "d": _r(x["d_rapm"]),
                    "rapm": _r(x["rapm"]),
                }
                for pid, x in r.iterrows()
            ],
        }
        if s < season and path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out[format_season(s)]))
    return out


def _r(value, digits: int = 2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), digits)


def _write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
