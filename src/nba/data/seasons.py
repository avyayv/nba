"""Load whole seasons of lineup-tagged events straight from the NBA's live data CDN.

Game discovery:
  * the current season comes from the NBA's schedule (finished games only);
  * past seasons are enumerated from the NBA's game-id scheme, since the schedule
    endpoint only covers the current season. Regular season ids run 002YY00001 up to
    002YY01230; playoff ids are 004YY00{round}{series}{game}. Ids that were never
    played don't exist on the CDN and are skipped. The resolved list is saved so the
    enumeration happens once per finished season.

The CDN has play-by-play from 2019-20 onward.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba.data.client import GAME_FINAL, NBAClient
from nba.data.games import parse_game

log = logging.getLogger(__name__)

FIRST_SEASON = 2020  # 2019-20: earliest season the live CDN has play-by-play for
SEASON_TYPE_CODES = {"regular": "2", "playoffs": "4"}
MAX_REGULAR_SEASON_GAMES = 1230
PARSER_VERSION = 1  # bump when parsing changes, to rebuild cached seasons


@dataclass
class SeasonData:
    events: pd.DataFrame  # one row per action: lineups, points, possession credit
    box: pd.DataFrame  # one row per player-game: box score line + on-court possessions
    players: pd.DataFrame  # player_id -> name, team (most recent), games
    excluded: dict[str, list[str]] = field(default_factory=dict)  # game_id -> errors
    warnings: dict[str, list[str]] = field(default_factory=dict)  # game_id -> warnings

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
        raise ValueError(
            f"the NBA's live CDN has play-by-play from {format_season(FIRST_SEASON)} onward"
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
    )


def _load_season(season: int, season_type: str, client: NBAClient) -> SeasonData | None:
    """Parse one season. A finished season's parsed tables are cached, so later loads
    skip both the network and the parsing."""
    finished = season < current_season()
    cache = client.cache_dir / "parsed" / f"{season_type}_{season}_v{PARSER_VERSION}"
    if finished and (cache / "report.json").exists():
        report = json.loads((cache / "report.json").read_text())
        return SeasonData(
            events=pd.read_parquet(cache / "events.parquet"),
            box=pd.read_parquet(cache / "box.parquet"),
            players=pd.DataFrame(),
            excluded=report["excluded"],
            warnings=report["warnings"],
        )

    game_ids = client.prefetch(_game_ids(season, season_type, client))
    events, box, excluded, warnings = [], [], {}, {}
    for game_id in game_ids:
        raw = client.game(game_id)
        if raw is None:
            continue
        game = parse_game(*raw)
        if not game.usable:
            excluded[game_id] = game.errors
            continue
        if game.warnings:
            warnings[game_id] = game.warnings
        events.append(game.events)
        box.append(game.box)
    if not events:
        return None

    data = SeasonData(
        events=pd.concat(events, ignore_index=True),
        box=pd.concat(box, ignore_index=True),
        players=pd.DataFrame(),
        excluded=excluded,
        warnings=warnings,
    )
    # An offline load may be missing games, so it never stands in for the full season.
    if finished and not client.offline:
        cache.mkdir(parents=True, exist_ok=True)
        data.events.to_parquet(cache / "events.parquet")
        data.box.to_parquet(cache / "box.parquet")
        (cache / "report.json").write_text(json.dumps({"excluded": excluded, "warnings": warnings}))
    return data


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
