"""Load whole seasons of lineup-tagged events from the NBA's data.

Two sources, one parser:
  * 2020-21 onward: the live data CDN (``client.game``), the feed behind nba.com's
    game pages.
  * 2003-04 to 2019-20: stats.nba.com (``client.stats_game``), rebuilt into the live
    feed's shape by ``legacy.py``. stats.nba.com drops connections from most cloud
    servers, so these seasons are downloaded once from a home connection with
    ``avpm backfill`` and copied over; they never change.

Game discovery:
  * the current season comes from the NBA's schedule (finished games only);
  * past live-CDN seasons are enumerated from the NBA's game-id scheme, since the
    schedule endpoint only covers the current season. Regular season ids run
    002YY00001 up to 002YY01230; playoff ids are 004YY00{round}{series}{game}. Ids that
    were never played don't exist on the CDN and are skipped. The resolved list is
    saved so the enumeration happens once per finished season;
  * stats.nba.com seasons come from its league game log.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba.data import store
from nba.data.client import GAME_FINAL, NBAClient
from nba.data.games import DNP_COLUMNS, SHIFT_COLUMNS, SHOT_COLUMNS, ParsedGame, parse_game
from nba.data.legacy import to_live

log = logging.getLogger(__name__)

FIRST_SEASON = 2004  # 2003-04: LeBron James's rookie season
LIVE_FIRST_SEASON = 2021  # 2020-21: the live CDN has 2019-20 too, but only 2/3 of its games
SEASON_TYPE_CODES = {"regular": "2", "playoffs": "4"}
MAX_REGULAR_SEASON_GAMES = 1230
PARSER_VERSION = 2  # bump when parsing changes, to rebuild cached seasons
LEGACY_PARSER_VERSION = 3  # the same, for seasons rebuilt from stats.nba.com (legacy.py)
# In stats.nba.com's game log but never played: Celtics-Pacers, 2013-04-16, called off
# after the Boston Marathon bombing.
NEVER_PLAYED = {"0021201214"}


# home_team_tov/away_team_tov: turnovers charged to the team, not a player (missing for
# seasons parsed before they were kept, and for stats.nba.com seasons).
RESULT_COLUMNS = [
    "game_id", "game_date", "home", "away", "home_pts", "away_pts", "home_team_tov",
    "away_team_tov",
]  # fmt: skip


@dataclass
class SeasonData:
    events: pd.DataFrame  # one row per action: lineups, points, possession credit
    box: pd.DataFrame  # one row per player-game: box score line + on-court possessions
    players: pd.DataFrame  # player_id -> name, team (most recent), games
    excluded: dict[str, list[str]] = field(default_factory=dict)  # game_id -> errors
    warnings: dict[str, list[str]] = field(default_factory=dict)  # game_id -> warnings
    # Every game's final score, excluded games included (RESULT_COLUMNS). Empty for
    # seasons cached before it was kept.
    results: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=RESULT_COLUMNS))
    # Every player's stretches on the floor (games.SHIFT_COLUMNS), usable games only.
    shifts: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=SHIFT_COLUMNS))
    # Who didn't play in each usable game, and why (games.DNP_COLUMNS); empty for
    # seasons parsed before it was kept and for stats.nba.com seasons.
    dnps: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DNP_COLUMNS))
    # Every usable player-game's field goals by zone (games.SHOT_COLUMNS).
    shots: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=SHOT_COLUMNS))

    @property
    def n_games(self) -> int:
        return self.events["game_id"].nunique()


def parse_season(value: str | int) -> int:
    """Accept '2025-26', '2025-2026' or 2026 and return the end year (2026)."""
    text = str(value).strip()
    if m := re.fullmatch(r"(\d{4})-(\d{2}|\d{4})", text):
        start, end = int(m[1]), m[2]
        end_year = int(end) if len(end) == 4 else (start // 100) * 100 + int(end)
        if end_year != start + 1:
            raise ValueError(f"not a valid season: {value!r}")
        return end_year
    if re.fullmatch(r"\d{4}", text):
        return int(text)
    raise ValueError(f"not a valid season: {value!r} (use e.g. 2025-26 or 2026)")


def format_season(season: int) -> str:
    return f"{season - 1}-{season % 100:02d}"


def current_season(today: dt.date | None = None) -> int:
    """End year of the season in progress (or most recently finished)."""
    today = today or dt.date.today()
    return today.year + 1 if today.month >= 8 else today.year


def load_seasons(seasons: Iterable[int], season_type: str, client: NBAClient) -> SeasonData:
    seasons = sorted(set(seasons))
    if seasons[0] < FIRST_SEASON:
        raise ValueError(f"play-by-play is loaded from {format_season(FIRST_SEASON)} onward")
    if seasons[0] < LIVE_FIRST_SEASON and season_type != "regular":
        raise ValueError(
            f"before {format_season(LIVE_FIRST_SEASON)} only regular seasons are loaded"
        )
    parts = [_load_season(s, season_type, client) for s in seasons]
    parts = [p for p in parts if p is not None]
    if not parts:
        raise RuntimeError("no finished games found for the requested seasons")

    box = pd.concat([p.box for p in parts], ignore_index=True)
    return SeasonData(
        events=pd.concat([p.events for p in parts], ignore_index=True),
        box=box,
        players=_player_table(box),
        excluded={k: v for p in parts for k, v in p.excluded.items()},
        warnings={k: v for p in parts for k, v in p.warnings.items()},
        results=concat_results([p.results for p in parts]),
        shifts=_shifts([p.shifts for p in parts]),
        dnps=_dnps([p.dnps for p in parts]),
        shots=_shots([p.shots for p in parts]),
    )


def concat_results(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else _results([])


def parser_version(season: int) -> str:
    """The parser a season's cached tables must have been built with."""
    legacy = "" if season >= LIVE_FIRST_SEASON else f"_legacy{LEGACY_PARSER_VERSION}"
    return f"{PARSER_VERSION}{legacy}"


def _load_season(season: int, season_type: str, client: NBAClient) -> SeasonData | None:
    """Parse one season. With a database (``client.db``), a finished season's parsed
    tables are kept there, so later loads skip both the network and the parsing, and
    every load (the season in progress too) is written there for querying."""
    finished = season < current_season()
    version = parser_version(season)
    db = getattr(client, "db", None)
    if finished and db is not None:
        cached = load_parsed(db, season, season_type, version)
        if cached is not None:
            return cached

    events, box, excluded, warnings, games, shifts, dnps, shots = [], [], {}, {}, [], [], [], []
    complete = True
    for game_id, game in _games(season, season_type, client):
        if game is None:
            complete = False
            continue
        games.append(game)
        if not game.usable:
            excluded[game_id] = game.errors
            continue
        if game.warnings:
            warnings[game_id] = game.warnings
        events.append(game.events)
        box.append(game.box)
        shifts.append(game.shifts)
        dnps.append(game.dnps)
        shots.append(game.shots)
    if not events:
        return None

    data = SeasonData(
        events=pd.concat(events, ignore_index=True),
        box=pd.concat(box, ignore_index=True),
        players=pd.DataFrame(),
        excluded=excluded,
        warnings=warnings,
        results=_results(games),
        shifts=_shifts(shifts),
        dnps=_dnps(dnps),
        shots=_shots(shots),
    )
    if db is not None:
        # An offline or partial load may be missing games, so it never stands in for the
        # full season; it is still written, so the season in progress can be queried.
        save_parsed(
            db,
            season,
            season_type,
            version,
            finished and complete and not client.offline,
            {"excluded": excluded, "warnings": warnings},
            {
                "events": data.events,
                "box": data.box,
                "results": data.results,
                "shifts": data.shifts,
                "dnps": data.dnps,
                "shots": data.shots,
            },  # fmt: skip
        )
    return data


PARSED_TABLES = ("events", "box", "results", "shifts", "dnps", "shots")


def save_parsed(
    conn, season: int, season_type: str, version: str, cached: bool, report: dict, tables: dict
) -> None:
    """Replace one season's parsed tables in the database. ``cached``: complete, so later
    loads may use it instead of parsing again."""
    where, params = "season = ? AND season_type = ?", [season, season_type]
    for name in PARSED_TABLES:
        df = tables.get(name)
        if df is None:
            continue
        store.replace(conn, name, df.assign(season=season, season_type=season_type), where, params)
    registry = pd.DataFrame(
        {"season": [season], "season_type": [season_type], "version": [version],
         "cached": [cached], "excluded": [json.dumps(report["excluded"])],
         "warnings": [json.dumps(report["warnings"])]}
    )  # fmt: skip
    store.replace(conn, "seasons_parsed", registry, where, params)


def load_parsed(conn, season: int, season_type: str, version: str) -> SeasonData | None:
    """A finished season's parsed tables, if the database has them from this parser."""
    if not store.has_table(conn, "seasons_parsed"):
        return None
    row = conn.execute(
        "SELECT version, cached, excluded, warnings FROM seasons_parsed "
        "WHERE season = ? AND season_type = ?",
        [season, season_type],
    ).fetchall()
    row = row[0] if row else None
    if row is None or row[0] != version or not row[1]:
        return None
    where, params = "season = ? AND season_type = ?", [season, season_type]

    def table(name: str, columns: list[str] | None = None) -> pd.DataFrame | None:
        if not store.has_table(conn, name):
            return None
        df = store.read(conn, f"SELECT * EXCLUDE (season_type) FROM {name} WHERE {where}", params)
        return df.reindex(columns=columns) if columns is not None else df

    results, shifts = table("results", RESULT_COLUMNS), table("shifts", SHIFT_COLUMNS)
    dnps, shots = table("dnps", DNP_COLUMNS), table("shots", SHOT_COLUMNS)
    return SeasonData(
        events=table("events"),
        box=table("box"),
        players=pd.DataFrame(),
        excluded=json.loads(row[2]),
        warnings=json.loads(row[3]),
        results=results if results is not None else _results([]),
        shifts=shifts if shifts is not None else _shifts([]),
        dnps=dnps if dnps is not None else _dnps([]),
        shots=shots if shots is not None else _shots([]),
    )


def backfill(client: NBAClient, seasons: Iterable[int], pause: float = 300.0) -> dict[int, dict]:
    """Download and parse regular seasons the live CDN doesn't have, from stats.nba.com.

    Safe to stop and rerun: downloaded games are kept, and a season is parsed and cached
    once all its games are in. When requests start failing (stats.nba.com throttling),
    it waits ``pause`` seconds and carries on, giving up after five waits in a row."""
    summary = {}
    for season in sorted(seasons):
        if season >= LIVE_FIRST_SEASON:
            raise ValueError(f"{format_season(season)} comes from the live CDN")
        games = [g for g in client.season_games(season) if g not in NEVER_PLAYED]
        todo = [g for g in games if not (client.cache_dir / "stats" / f"{g}.json.gz").exists()]
        log.info("%s: %d games, %d to download", format_season(season), len(games), len(todo))
        waits = 0
        while todo:
            failed = []
            with ThreadPoolExecutor(client.max_workers) as pool:
                for game_id, ok in zip(todo, pool.map(_try_download(client), todo), strict=True):
                    if not ok:
                        failed.append(game_id)
            done = len(todo) - len(failed)
            log.info("%s: downloaded %d, %d failed", format_season(season), done, len(failed))
            if failed and not done:
                waits += 1
                if waits > 5:
                    raise RuntimeError(f"stats.nba.com keeps refusing; {len(failed)} games left")
                log.warning("stats.nba.com is refusing requests; waiting %.0fs", pause)
                time.sleep(pause)
            elif failed:
                waits = 0
            todo = failed
        data = _load_season(season, "regular", client)
        summary[season] = {
            "games": data.n_games if data else 0,
            "excluded": len(data.excluded) if data else 0,
        }
        log.info("%s: %s", format_season(season), summary[season])
    return summary


def _results(games: list[ParsedGame]) -> pd.DataFrame:
    rows = [(g.game_id, g.game_date, g.home, g.away, *g.final, *g.team_tov) for g in games]
    return pd.DataFrame(rows, columns=RESULT_COLUMNS).astype(
        {"home_team_tov": "Int64", "away_team_tov": "Int64"}
    )


def _shifts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=SHIFT_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def _dnps(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=DNP_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def _shots(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=SHOT_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def _try_download(client: NBAClient):
    def download(game_id: str) -> bool:
        try:
            client.stats_game(game_id)
            return True
        except Exception as exc:  # throttled, timed out, or a garbled response
            log.debug("%s: %s", game_id, exc)
            return False

    return download


def _games(season: int, season_type: str, client: NBAClient):
    """(game_id, parsed game) for every game of the season; the game is None when it
    should exist but couldn't be loaded."""
    if season >= LIVE_FIRST_SEASON:
        for game_id in client.prefetch(_game_ids(season, season_type, client)):
            raw = client.game(game_id)
            if raw is not None:
                yield game_id, parse_game(*raw)
        return
    for game_id, game_date in client.season_games(season).items():
        if game_id in NEVER_PLAYED:
            continue
        raw = client.stats_game(game_id)
        if raw is None:
            yield game_id, None
            continue
        yield game_id, parse_legacy_game(game_id, game_date, raw)


def parse_legacy_game(game_id: str, game_date: str, raw: dict) -> ParsedGame:
    box, pbp, problems = to_live(game_id, game_date, raw)
    game = parse_game(box, pbp)
    game.errors[:0] = problems
    return game


def _player_table(box: pd.DataFrame) -> pd.DataFrame:
    by_player = box.sort_values("game_date").groupby("player_id")
    return pd.DataFrame(
        {
            "name": by_player["name"].last(),
            "team": by_player["team"].last(),
            "games": by_player.size(),
        }
    )


def _game_ids(season: int, season_type: str, client: NBAClient) -> list[str]:
    code = SEASON_TYPE_CODES[season_type]
    prefix = f"00{code}{(season - 1) % 100:02d}"

    manifest = client.cache_dir / "seasons" / f"{season_type}_{season}.json"
    if client.offline:
        return json.loads(manifest.read_text()) if manifest.exists() else client.cached_ids(prefix)

    if season >= current_season():
        schedule = client.schedule()
        if parse_season(schedule["seasonYear"]) == season:
            return sorted(
                g["gameId"]
                for day in schedule["gameDates"]
                for g in day["games"]
                if g["gameId"].startswith(prefix) and g["gameStatus"] == GAME_FINAL
            )

    if manifest.exists():
        return json.loads(manifest.read_text())

    if season_type == "regular":
        candidates = [f"{prefix}{n:05d}" for n in range(1, MAX_REGULAR_SEASON_GAMES + 1)]
    else:
        candidates = [
            f"{prefix}00{rnd}{series}{game}"
            for rnd in range(1, 5)
            for series in range(2 ** (4 - rnd))
            for game in range(1, 8)
        ]
    log.info("finding %s %s games", format_season(season), season_type)
    found = client.prefetch(candidates)
    _save(manifest, found)
    return found


def _save(path: Path, game_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(game_ids))
