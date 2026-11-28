"""Write the static site: the front end in ``site/`` plus JSON data for it.

data/meta.json         when it was built, coverage, model accuracy
data/players.json      the leaderboard: every active player's current AvPM and pieces
data/players/{id}.json one player's AvPM history, projections and recent games
data/teams.json        team ratings from roster AvPM and projected minutes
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
from nba.data.seasons import format_season

STATIC_DIR = Path(__file__).resolve().parents[3] / "site"
WINS_PER_POINT = 2.7  # DARKO: each point of team rating is worth about 2.7 wins
TEAM_MINUTES = 240
ROTATION_MINUTES = 12  # projected minutes to count as a rotation player for percentiles
SPARK_GAMES = 40
GAME_LOG = 25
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
            _player_page(pid, row, series, box_by_player[pid], percentiles, league),
        )
    players.sort(key=lambda p: -p["avpm"])
    _write(data / "players.json", players)

    _write(data / "teams.json", _teams(current))
    _write(data / "rapm.json", _season_rapm(history, season, rapm_cache))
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
    pid, row, series: pd.DataFrame, box: pd.DataFrame, percentiles: dict, league: dict
) -> dict:
    played = series[~series["is_today"]]
    log = box.sort_values("game_date").tail(GAME_LOG)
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
        "games": [
            {
                "date": g.game_date,
                "opp": g.opp,
                "home": bool(g.home),
                "min": _r(g.minutes, 1),
                **{c: int(getattr(g, c)) for c in BOX_LOG_COLS},
                "avpm": _r(after.get(g.game_id)) if g.game_id in after.index else None,
            }
            for g in log.itertuples()
        ][::-1],
    }


def _teams(current: pd.DataFrame) -> list[dict]:
    roster = current[current["games_this_season"] > 0]
    teams = []
    for team, group in roster.groupby("team"):
        group = group.sort_values("proj_minutes", ascending=False)
        minutes = group["proj_minutes"].clip(lower=0)
        share = minutes * (TEAM_MINUTES / minutes.sum())
        o = float((group["o_avpm"] * share / 48).sum())
        d = float((group["d_avpm"] * share / 48).sum())
        teams.append(
            {
                "team": team,
                "o": _r(o),
                "d": _r(d),
                "net": _r(o + d),
                "wins": _r(min(max(41 + WINS_PER_POINT * (o + d), 0), 82), 1),
                "roster": [
                    {
                        "id": int(pid),
                        "name": r["name"],
                        "min": _r(m, 1),
                        "avpm": _r(r["avpm"]),
                        "impact": _r(r["avpm"] * m / 48),
                    }
                    for (pid, r), m in zip(group.iterrows(), share, strict=True)
                ],
            }
        )
    # Rotation players are better than the minutes-weighted average player, so raw sums
    # run positive; the league as a whole is zero-sum, so centre on the average team.
    mean_o = np.mean([t["o"] for t in teams])
    mean_d = np.mean([t["d"] for t in teams])
    for t in teams:
        t["o"] = _r(t["o"] - mean_o)
        t["d"] = _r(t["d"] - mean_d)
        t["net"] = _r(t["o"] + t["d"])
        t["wins"] = _r(min(max(41 + WINS_PER_POINT * t["net"], 0), 82), 1)
    return sorted(teams, key=lambda t: -t["net"])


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
