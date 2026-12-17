"""Client for the NBA's own data: the live CDN, and stats.nba.com for older games.

Live CDN (cdn.nba.com/static/json/...), 2020-21 onward:
    staticData/scheduleLeagueV2.json           the current season's schedule
    liveData/scoreboard/todaysScoreboard_00.json  today's games, live scores and clocks
    liveData/boxscore/boxscore_{game_id}.json  teams, players, starters, minutes
    liveData/playbyplay/playbyplay_{game_id}.json  every action, with possession

stats.nba.com/stats/..., for seasons the CDN doesn't have (see ``legacy.py``):
    leaguegamelog            a season's games and dates
    playbyplayv3             every action, without possession
    boxscoretraditionalv3    players, starters, minutes, box score
    boxscoremiscv3           fouls drawn (tracked from 2005-06)

stats.nba.com drops connections from most cloud servers, so older seasons are
downloaded once from a home connection (``avpm backfill``) and copied to the server.

The CDN sits behind Akamai Bot Manager, which refuses requests that don't carry the
headers Chrome sends from www.nba.com, so this client sends that set. It is the same
approach hoopR and nba_api use; if the NBA tightens detection, requests start failing
with ``BlockedError`` and the header set in ``HEADERS`` needs updating.

Responses for finished games never change, so they are cached on disk forever; games
in progress and the schedule are re-fetched.
"""

from __future__ import annotations

import ast
import gzip
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CDN = "https://cdn.nba.com/static/json"
STATS = "https://stats.nba.com/stats"
FOULS_DRAWN_SINCE = 2006  # 2005-06: first season stats.nba.com tracks fouls drawn

# Chrome 140 on Windows, as sent with nba.com's XHRs. Copy the whole sec-ch-ua value
# from a real Chrome of the User-Agent's major version when updating.
HEADERS = {
    "sec-ch-ua": '"Chromium";v="140", "Not=A?Brand";v="24", "Google Chrome";v="140"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Sec-Fetch-Site": "same-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
}

GAME_FINAL = 3


class BlockedError(RuntimeError):
    """The CDN refused the request as a bot (as opposed to the file not existing)."""


class NBAClient:
    def __init__(
        self,
        cache_dir: Path,
        requests_per_second: float = 2.0,
        max_workers: int = 2,
        timeout: float = 30.0,
        retries: int = 3,
        offline: bool = False,
    ):
        """``offline``: never touch the network; serve only what is already cached."""
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.max_workers = max_workers
        self.timeout = timeout
        self.retries = retries
        self._min_interval = 1.0 / requests_per_second
        self._next_slot = 0.0
        self._lock = threading.Lock()

    # Endpoints ---------------------------------------------------------------------

    def schedule(self) -> dict[str, Any]:
        """The current season's schedule (always fetched fresh)."""
        if self.offline:
            raise RuntimeError("the schedule isn't cached; it needs the network")
        data = self._get(f"{CDN}/staticData/scheduleLeagueV2.json")
        if data is None:
            raise RuntimeError("schedule not available")
        return data["leagueSchedule"]

    def scoreboard(self) -> dict[str, Any]:
        """Today's games (US Eastern) with live scores and clocks (always fetched fresh)."""
        url = f"{CDN}/liveData/scoreboard/todaysScoreboard_00.json"
        data = None if self.offline else self._get(url)
        if data is None:
            raise RuntimeError("scoreboard not available")
        return data["scoreboard"]

    def boxscore(self, game_id: str) -> dict | None:
        """One game's live box score (posted shortly before tip-off, with who's active),
        or None before then. Not cached: rosters change until the game ends."""
        if self.offline:
            return None
        data = self._get(f"{CDN}/liveData/boxscore/boxscore_{game_id}.json")
        return data and data["game"]

    def game(self, game_id: str) -> tuple[dict, dict] | None:
        """(boxscore, play-by-play) for one game, or None if the game doesn't exist or
        hasn't started. Finished games are served from the cache after the first call."""
        box_path = self.cache_dir / "boxscore" / f"{game_id}.json.gz"
        pbp_path = self.cache_dir / "playbyplay" / f"{game_id}.json.gz"
        if box_path.exists() and pbp_path.exists():
            return _read(box_path), _read(pbp_path)
        if self.offline:
            return None

        box = self._get(f"{CDN}/liveData/boxscore/boxscore_{game_id}.json")
        if box is None:
            return None
        pbp = self._get(f"{CDN}/liveData/playbyplay/playbyplay_{game_id}.json")
        if pbp is None:
            return None
        if box["game"]["gameStatus"] == GAME_FINAL:
            _write(box_path, box)
            _write(pbp_path, pbp)
        return box, pbp

    def prefetch(self, game_ids: list[str]) -> list[str]:
        """Download every game not yet cached, concurrently and rate limited, and return
        the ids that exist. Responses aren't kept in memory; read them with ``game``."""
        uncached = [g for g in game_ids if not self._cached(g)]
        if self.offline:
            return [g for g in game_ids if self._cached(g)]
        if uncached:
            log.info(
                "fetching %d games from cdn.nba.com (%d cached)",
                len(uncached),
                len(game_ids) - len(uncached),
            )
        with ThreadPoolExecutor(self.max_workers) as pool:
            exists = dict(
                zip(uncached, pool.map(lambda g: self.game(g) is not None, uncached), strict=True)
            )
        return [g for g in game_ids if exists.get(g, True)]

    def season_games(self, season: int) -> dict[str, str]:
        """{game_id: date} for a finished regular season, from stats.nba.com."""
        path = self.cache_dir / "seasons" / f"stats_regular_{season}.json"
        if path.exists():
            return json.loads(path.read_text())
        if self.offline:
            return {}
        game_log = self._get(
            f"{STATS}/leaguegamelog?Counter=0&Direction=ASC&LeagueID=00&PlayerOrTeam=T"
            f"&Season={season - 1}-{season % 100:02d}&SeasonType=Regular+Season&Sorter=DATE"
        )
        table = game_log["resultSets"][0]
        at = {name: i for i, name in enumerate(table["headers"])}
        games = {row[at["GAME_ID"]]: row[at["GAME_DATE"]][:10] for row in table["rowSet"]}
        games = dict(sorted(games.items()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(games))
        return games

    def video_events(self, game_id: str) -> list[int]:
        """NBA event URLs use actionNumber, not the sequential actionId."""
        if self.offline:
            return []
        data = self._get(f"{STATS}/playbyplayv3?GameID={game_id}&StartPeriod=0&EndPeriod=0")
        game = (data or {}).get("game") or {}
        if game.get("gameId") != game_id or game.get("videoAvailable") != 1:
            return []
        return [
            a["actionNumber"] for a in game["actions"]
            if a.get("videoAvailable") == 1 and a.get("actionNumber", 0) > 0
        ]

    def stats_game(self, game_id: str) -> dict | None:
        """{"pbp", "box", "misc"} from stats.nba.com for one finished game (``misc`` is
        None before fouls drawn were tracked), or None if it isn't available."""
        path = self.cache_dir / "stats" / f"{game_id}.json.gz"
        if path.exists():
            return _read(path)
        if self.offline:
            return None
        whole_game = "StartPeriod=0&EndPeriod=0&StartRange=0&EndRange=0&RangeType=0"
        pbp = self._get(f"{STATS}/playbyplayv3?GameID={game_id}&StartPeriod=0&EndPeriod=0")
        box = self._get(f"{STATS}/boxscoretraditionalv3?GameID={game_id}&{whole_game}")
        if not pbp or not box or not pbp.get("game", {}).get("actions"):
            return None
        misc = None
        if 2000 + int(game_id[3:5]) + 1 >= FOULS_DRAWN_SINCE:
            misc = self._get(f"{STATS}/boxscoremiscv3?GameID={game_id}&{whole_game}")
        raw = {"pbp": pbp["game"], "box": box["boxScoreTraditional"],
               "misc": misc and misc["boxScoreMisc"]}  # fmt: skip
        _write(path, raw)
        return raw

    def cached_ids(self, prefix: str) -> list[str]:
        """Ids of every cached game whose id starts with ``prefix``."""
        return sorted(
            p.name[:10]
            for p in (self.cache_dir / "playbyplay").glob(f"{prefix}*.json.gz")
            if self._cached(p.name[:10])
        )

    def _cached(self, game_id: str) -> bool:
        return (self.cache_dir / "playbyplay" / f"{game_id}.json.gz").exists() and (
            self.cache_dir / "boxscore" / f"{game_id}.json.gz"
        ).exists()

    # HTTP ----------------------------------------------------------------------------

    def _get(self, url: str) -> dict | None:
        """GET a JSON document. Returns None when the file doesn't exist."""
        for attempt in range(self.retries + 1):
            self._wait_for_slot()
            request = urllib.request.Request(url, headers=HEADERS)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    body = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    return _decode(body)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404):
                    if "html" in (exc.headers.get("Content-Type") or ""):
                        raise BlockedError(
                            f"cdn.nba.com refused {url} as a bot. If requests worked "
                            "earlier, this is a temporary block for too many requests: "
                            "wait an hour or so and rerun (or use --offline meanwhile; "
                            "finished games are cached). If it never worked, HEADERS "
                            "needs refreshing from a current Chrome."
                        ) from exc
                    return None  # missing file: S3 answers 403/404 with an XML body
                if exc.code < 500 or attempt == self.retries:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                # Network errors and the occasional garbled or truncated body: retry.
                if attempt == self.retries:
                    raise RuntimeError(f"{url}: {exc}") from exc
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def _wait_for_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._min_interval
        time.sleep(max(0.0, slot - now))


def _decode(body: bytes) -> dict:
    """JSON, except that a few old games are served as a Python dict repr (single quotes,
    None/True/False); ``ast.literal_eval`` reads those safely, as it accepts only literals."""
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        if not body.lstrip().startswith(b"{'"):
            raise
        return ast.literal_eval(body.decode())


def _read(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    with os.fdopen(fd, "wb") as raw, gzip.open(raw, "wt") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path)
