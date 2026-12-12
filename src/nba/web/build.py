"""Build the site: pages and published tables into the database, the front end to disk.

Pages (the database's ``pages`` table, served at /data/<path>):
meta.json              when it was built, coverage, model accuracy
players.json           the leaderboard: every active player's current AvPM and pieces
players/{id}.json      one player's AvPM history, projections, seasons and game log
teams.json             every team: rating, record, rotation (see web/teams.py)
teams/{abbr}.json      one team's page: rotation, lineups, on/off, four factors, games
teams/{season}.json    every team in a past season (e.g. teams/2015-16.json), as teams.json
teams/{season}/{abbr}.json  one team's page in a past season
rotations/{abbr}.json  who was on the floor when, every game this season
rapm.json              season RAPM leaderboards
on/{date}/...          any of the above (but rapm) as of a past night, built when asked
                       (web/as_of.py)

On disk: ``site/`` (the app) plus llms.txt, how agents can use the API and CLI.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba.algorithms.fair_value import fair_values
from nba.algorithms.rapm import fit_rapm
from nba.algorithms.stats import STATS
from nba.algorithms.stints import Stints
from nba.data import store
from nba.data.games import season_of
from nba.data.injuries import injury_absences, return_windows
from nba.data.seasons import format_season
from nba.web.teams import build_rotations, build_teams

STATIC_DIR = Path(__file__).resolve().parents[3] / "site"
ROTATION_MINUTES = 12  # projected minutes to count as a rotation player for percentiles
SPARK_GAMES = 40
ACTIVE_DAYS = 365  # players listed (and given pages): played within this many days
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


def _salaries(db, season, as_of):
    if not store.has_table(db, "contracts"):
        return pd.Series(dtype=float)
    return db.execute(
        "SELECT player_id, max(salary) AS salary FROM contracts "
        "WHERE season = ? AND as_of <= ? AND player_id IS NOT NULL AND salary > 0 "
        "GROUP BY player_id",
        [season, str(as_of)],
    ).df().set_index("player_id").salary


def build_site(
    out_dir: Path,
    db,
    current: pd.DataFrame,
    cells: pd.DataFrame,
    history,
    report: dict,
    model_fitted: str | None = None,
    injury_boxes: Path | None = None,
) -> None:
    """Write the site's pages and the published tables to the database ``db`` (a writer
    connection), and the front end to ``out_dir``. Finished seasons' RAPM is kept in the
    database, so the nightly build only refits the season in progress."""
    tmp = out_dir.with_name(out_dir.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(STATIC_DIR, tmp)
    pages: dict[str, object] = {}
    seasons_rows = []

    as_of = current["as_of"].iloc[0]
    games = cells[~cells["is_today"]]
    season = int(games["season"].max())
    through = str(pd.Timestamp(games["date"].max()).date())

    salaries = _salaries(db, season, as_of).astype("Int64")
    values, calibration = fair_values(current, salaries)
    current = current.assign(salary=salaries, fmv=values)

    rotation = current[
        (current["proj_minutes"] >= ROTATION_MINUTES) & (current["games_this_season"] >= 3)
    ]
    percentiles = {
        s.name: rotation[f"proj_{s.name}"].rank(pct=True).reindex(current.index) for s in STATS
    }
    league = {s.name: round(float(rotation[f"proj_{s.name}"].median()), 3) for s in STATS}

    rapm = _season_rapm(history, season, db)
    rapm_by = {
        (label, r["id"]): r for label, table in rapm.items() for r in table["rows"]
    }  # (season label, player id) -> that season's RAPM row
    month_ago = pd.Timestamp(as_of) - pd.Timedelta(days=30)
    by_player = dict(tuple(cells.groupby("player_id", sort=False)))
    box_by_player = dict(tuple(history.box.groupby("player_id", sort=False)))
    reports = {}
    if injury_boxes is not None:
        game_days = games.groupby("game_id")["date"].first()
        reports = injury_absences(injury_boxes, game_days.to_dict())
    players = []
    for pid, row in current.iterrows():
        series = by_player[pid]
        before = series[series["date"] <= month_ago]
        delta = float(row["avpm"] - before["avpm"].iloc[-1]) if len(before) else None
        fmv = None if pd.isna(row["fmv"]) else int(row["fmv"])
        players.append(
            {
                "id": int(pid),
                "name": row["name"],
                "team": row["team"],
                "avpm": _r(row["avpm"]),
                "salary": None if pd.isna(row["salary"]) else int(row["salary"]),
                "fmv": fmv,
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
        page = _player_page(pid, row, series, box_by_player[pid], percentiles, league, rapm_by)
        page["now"]["fmv"] = fmv
        if pid in reports:
            page["now"].update(_return_context(series, reports[pid]))
        pages[f"players/{int(pid)}.json"] = page
        seasons_rows += [{"player_id": int(pid), **x} for x in page["seasons"]]
    players.sort(key=lambda p: -p["avpm"])
    pages["players.json"] = players

    this_season = history.box["season"] == season
    stints = history.stints.table
    results = history.results
    if len(results):
        results = results[results["game_id"].map(season_of) == season]
    dnps = history.dnps
    if len(dnps):
        dnps = dnps[dnps["game_id"].map(season_of) == season]
    summary, team_pages = build_teams(
        current, history.box[this_season], stints[stints["season"] == season], results,
        dnps,
    )  # fmt: skip
    pages["teams.json"] = summary
    shifts = history.shifts
    if len(shifts):
        shifts = shifts[shifts["game_id"].map(season_of) == season]
    names = history.box.groupby("player_id")["name"].last()
    for team, page in team_pages.items():
        pages[f"teams/{team}.json"] = page
        if len(shifts) and len(results):
            pages[f"rotations/{team}.json"] = build_rotations(shifts, results, names, team)
    pages.update(_past_teams(cells, history, season))
    pages["rapm.json"] = rapm
    meta = {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of": as_of,
        "through": through,
        "season": format_season(season),
        "team_seasons": [format_season(s) for s in sorted(history.box["season"].unique())][::-1],
        "games": int(games.loc[games["season"] == season, "game_id"].nunique()),
        "players": len(players),
        "league": league,
        "stats": [
            {"name": s.name, "label": s.label, "pct": s.is_pct, "per100": s.scale == 100}
            for s in STATS
        ],
        "report": report,
        "fmv_calibration": calibration,
        "model_fitted": model_fitted,
    }
    pages["meta.json"] = meta
    from nba.api.server import llms_txt  # the server reads pages built here

    (tmp / "llms.txt").write_text(llms_txt())

    store.write_pages(db, pages)
    store.write_meta(db, {k: v for k, v in meta.items() if k not in ("stats", "report")})
    _write_tables(db, current, cells, history, summary, team_pages, seasons_rows)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def _return_context(series, reports):
    games = series[~series.is_today & (pd.to_numeric(series.game_minutes) > 0)]
    windows = return_windows(games, series[series.is_today], reports)
    if len(games) not in windows:
        return {}
    stage, reason = windows[len(games)]
    return {
        "injury_return": {
            "status": "awaiting_return" if stage == -2 else "returned",
            "appearances_since": None if stage == -2 else stage,
            "last_reported_reason": reason or None,
        }
    }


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


def _past_teams(cells: pd.DataFrame, history, season: int) -> dict[str, object]:
    """Team pages for every finished season: each player's AvPM after the season's last
    game, weighted by his minutes that season (``build_teams(whole_season=True)``)."""
    played = cells[~cells["is_today"]]  # in date order for each player
    end = played.groupby(["season", "player_id"])[["avpm", "o_avpm", "d_avpm"]].last()
    box, stints, results = history.box, history.stints.table, history.results
    result_season = results["game_id"].map(season_of) if len(results) else None
    pages: dict[str, object] = {}
    for s in sorted(box["season"].unique()):
        if s >= season:
            continue
        b = box[box["season"] == s]
        roster = (
            b.groupby(["player_id", "team"])
            .agg(name=("name", "last"), games_this_season=("game_id", "nunique"))
            .reset_index("team")
        )
        roster = roster.join(end.loc[s], how="inner")
        r = results[result_season == s] if len(results) else results
        summary, team_pages = build_teams(
            roster, b, stints[stints["season"] == s], r, whole_season=True
        )
        label = format_season(s)
        pages[f"teams/{label}.json"] = summary
        for team, page in team_pages.items():
            pages[f"teams/{label}/{team}.json"] = {**page, "season": label}
    return pages


def _season_rapm(history, season: int, db) -> dict:
    """Single-season RAPM for every season, newest first. Finished seasons never change,
    so they are fit once and read back from the database's ``rapm`` table."""
    table = history.stints.table
    last_team = (  # each player's team at the end of each season
        history.box.sort_values("game_date").groupby(["season", "player_id"])["team"].last()
    )
    kept = pd.DataFrame()
    if store.has_table(db, "rapm"):
        kept = store.read(db, "SELECT * FROM rapm WHERE version = ?", [RAPM_CACHE_VERSION])
    out = {}
    for s in sorted(table["season"].unique(), reverse=True):
        old = kept[kept["season"] == s] if len(kept) else kept
        if s < season and len(old):
            rows = old.sort_values("rank")
            out[format_season(s)] = {
                "alpha": _r(rows["alpha"].iloc[0], 0),
                "rows": rows[["id", "name", "team", "poss", "o", "d", "rapm"]].to_dict("records"),
            }
            continue
        stints = Stints(table[table["season"] == s].reset_index(drop=True), history.players, 0.0)
        result = fit_rapm(stints)
        r = result.ratings
        r = r[(r["poss_off"] + r["poss_def"]) >= RAPM_MIN_POSS]
        rows = [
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
        ]
        out[format_season(s)] = {"alpha": _r(result.alpha, 0), "rows": rows}
        frame = pd.DataFrame(rows).assign(
            season=int(s), rank=range(1, len(rows) + 1), alpha=_r(result.alpha, 0),
            version=RAPM_CACHE_VERSION,
        )  # fmt: skip
        store.replace(db, "rapm", frame, "season = ?", [int(s)])
    return out


def _write_tables(db, current, cells, history, summary, team_pages, seasons_rows) -> None:
    """The published tables: what the pages show, in a shape SQL can query."""
    store.replace(db, "players", current.reset_index())
    store.replace(db, "ratings", cells.drop(columns=["row"], errors="ignore"))
    store.replace(db, "player_seasons", pd.DataFrame(seasons_rows))
    store.replace(db, "stints", history.stints.table)
    teams = [
        {**{k: v for k, v in t.items() if k not in ("roster", "proj")},
         "proj_w": t["proj"]["w"], "proj_l": t["proj"]["l"]}
        for t in summary
    ]  # fmt: skip
    store.replace(db, "teams", pd.DataFrame(teams))
    rotation = [
        {"team": team, **{k: v for k, v in r.items() if k != "last"}}
        for team, page in team_pages.items()
        for r in page["rotation"]
    ]
    store.replace(db, "team_rotation", pd.DataFrame(rotation))
    lineups = [
        {"team": team, **{f"p{i + 1}": pid for i, pid in enumerate(u["ids"])},
         "players": " · ".join(u["names"]), **{k: u[k] for k in ("poss", "ortg", "drtg", "net")}}
        for team, page in team_pages.items()
        for u in page["lineups"]
    ]  # fmt: skip
    store.replace(db, "lineups", pd.DataFrame(lineups))


def _r(value, digits: int = 2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), digits)
