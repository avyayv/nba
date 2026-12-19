"""The public JSON API (and, for local use, the static site) on Python's stdlib server.

``ENDPOINTS`` is the single list of what the API offers. It drives routing, the
``GET /api`` index, the ``nba`` CLI's help, and ``llms.txt``.
"""

from __future__ import annotations

import functools
import gzip
import http.server
import json
import logging
import re
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from nba.api import live as L
from nba.api import queries as Q
from nba.data.clips import KIND_NAMES, ClipCatalog
from nba.data.store import Reader

log = logging.getLogger(__name__)

INT_PARAMS = {"limit", "offset", "games"}
BOOL_PARAMS = {"history"}
SYNC_EVERY_SECS = 30 * 60


@dataclass(frozen=True)
class Endpoint:
    path: str  # with {placeholders}
    summary: str
    fn: Callable
    params: tuple[tuple[str, str], ...] = ()
    max_age: int = 60  # seconds browsers and proxies may reuse a response

    @property
    def pattern(self) -> re.Pattern:
        return re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", self.path) + "$")

    def doc(self) -> dict:
        return {
            "method": "GET",
            "path": self.path,
            "summary": self.summary,
            "params": dict(self.params),
        }


PAGE = (("limit", "rows to return"), ("offset", "rows to skip"))
DATE = ("date", "YYYY-MM-DD: as it stood that night, games that day included (default: latest)")
ENDPOINTS: tuple[Endpoint, ...] = (
    Endpoint("/api", "This index: every endpoint and its parameters.", lambda s: index()),
    Endpoint("/api/health", "Liveness, data freshness and clip count.", lambda s: health(s)),
    Endpoint("/api/meta", "Season, coverage, build time, league-average projections.", Q.meta),
    Endpoint("/api/method", "How AvPM works, with projection accuracy.", Q.method),
    Endpoint(
        "/api/players",
        "AvPM leaderboard. salary: actual, fmv: estimated (annual USD, latest only).",
        Q.players,
        (
            ("q", "part of a name"),
            ("team", "team abbreviation, e.g. SAS"),
            ("scope", "rotation (default: 5+ games, 15+ min) or all"),
            ("sort", "|".join(Q.PLAYER_SORTS)),
            ("order", "desc (default) or asc"),
            *PAGE,
            DATE,
        ),
    ),
    Endpoint(
        "/api/players/{key}",
        "One player: ratings, now.fmv (annual USD estimate, latest only), history, projections, "
        "seasons, game log.",
        Q.player,
        (
            ("history", "include the per-game history (default true)"),
            ("games", "game-log rows (default 25)"),
            ("season", "a whole season's game log instead, e.g. 2008-09"),
            DATE,
        ),
    ),
    Endpoint(
        "/api/players/{key}/profile",
        "Bio and draft, shots by zone each season (with the league's), contract, awards and "
        "transactions.",
        Q.profile,
    ),
    Endpoint("/api/players/{key}/clips", "Video clips of a player.", Q.player_clips, PAGE),
    Endpoint(
        "/api/movers",
        "Biggest 30-day AvPM risers and fallers.",
        Q.movers,
        (("limit", "per side"), DATE),
    ),
    Endpoint("/api/distribution", "Rotation players per point of AvPM.", Q.distribution, (DATE,)),
    Endpoint(
        "/api/teams",
        "Team ratings (roster AvPM weighted by recent minutes), records, projections.",
        Q.teams,
        (
            (
                "season",
                "a past season, e.g. 2015-16: AvPM at season's end, weighted by "
                "minutes over the season (default: this season)",
            ),
            DATE,
        ),
    ),
    Endpoint(
        "/api/teams/{abbr}",
        "One team: rotation and each player's contribution and on/off, top lineups, "
        "four factors with league ranks, game log.",
        Q.team,
        (
            ("minutes", "what-if: player:minutes pairs by id or name, e.g. reaves:34,looney:0"),
            ("season", "a past season, e.g. 2015-16 (default: this season)"),
            DATE,
        ),
    ),
    Endpoint(
        "/api/teams/{abbr}/rotations",
        "Who was on the floor when: one game's stints per player, and each player's "
        "minute-by-minute share of games on the floor this season.",
        Q.team_rotations,
        (("game", "game id or date (YYYY-MM-DD); newest by default"), DATE),
    ),
    Endpoint("/api/teams/{abbr}/clips", "Video clips of a team.", Q.team_clips, PAGE),
    Endpoint(
        "/api/matchup",
        "Win probability playground: two teams' rotations (players out, minutes set), the "
        "pregame win probability and spread before and after, each team's off/def/net "
        "rating, and the model's constants and assumptions.",
        Q.matchup,
        (
            ("home", "home team (or the first team, on a neutral floor), e.g. LAL"),
            ("away", "away team, e.g. BOS"),
            ("venue", "home (default) or neutral: no home-court edge"),
            (
                "fill",
                "auto (default): the rest of the rotation fills freed minutes; "
                "manual: only players you set move, scaled to 240",
            ),
            ("home_out", "players out, by id or name, e.g. doncic,reaves"),
            ("away_out", "players out, by id or name"),
            ("home_minutes", "player:minutes pairs, e.g. reaves:34,knecht:20"),
            ("away_minutes", "player:minutes pairs"),
            DATE,
        ),
    ),
    Endpoint(
        "/api/games",
        "Games on a date: score, clock, win probability (AvPM with tonight's actives), "
        "Kalshi and Polymarket odds.",
        lambda s, **kw: _live(s).games(**kw),
        (("date", "YYYY-MM-DD, US Eastern (default: today)"),),
        max_age=10,
    ),
    Endpoint(
        "/api/games/{game_id}",
        "One game: box score, play-by-play, win probability over the game with Kalshi and "
        "Polymarket odds alongside, and who is out.",
        lambda s, game_id: _live(s).game(game_id),
        max_age=10,
    ),
    Endpoint(
        "/api/games/{game_id}/video",
        "Play numbers with NBA.com video for this game.",
        lambda s, game_id: _live(s).video_events(game_id),
        max_age=300,
    ),
    Endpoint(
        "/api/sql",
        "Run one read-only SQL query (DuckDB) against every table; see /api/schema.",
        Q.sql,
        (
            ("q", "the query, e.g. SELECT name, avpm FROM players ORDER BY avpm DESC LIMIT 5"),
            ("limit", f"max rows (default 1000, at most {Q.SQL_MAX_ROWS})"),
        ),
    ),
    Endpoint("/api/schema", "Every table and view, its columns and row count.", Q.schema),
    Endpoint(
        "/api/rapm",
        "Single-season RAPM leaderboard.",
        Q.rapm,
        (
            ("season", "e.g. 2025-26 (default: latest)"),
            ("q", "part of a name"),
            ("sort", "|".join(Q.RAPM_SORTS)),
            ("order", "desc or asc"),
            *PAGE,
        ),
    ),  # fmt: skip
    Endpoint(
        "/api/clips",
        "Search the Film Room's video clips.",
        Q.clips,
        (
            ("q", "words anywhere in title, teams, players"),
            ("team", "team abbreviation"),
            ("kind", "|".join(KIND_NAMES)),
            ("date", "game date YYYY-MM-DD"),
            ("player", "full player name"),
            ("sort", "newest|oldest|shortest"),
            *PAGE,
        ),
    ),  # fmt: skip
    Endpoint(
        "/api/clips/summary",
        "Clip counts by kind, team and date; last sync.",
        lambda s: s.clips.summary(),
    ),
    Endpoint("/api/clips/{clip_id}", "One clip, with its playable video URL.", Q.clip),
    Endpoint(
        "/api/search",
        "Players, teams and clips matching a query.",
        Q.search,
        (("q", "query"), ("limit", "per kind")),
    ),
)


def index() -> dict:
    return {
        "name": "AvPM API",
        "about": "NBA player impact (AvPM, Avyay Plus-Minus), RAPM, team ratings and video "
        "clips. Read-only JSON, no key needed.",
        "cli": "`nba --help` in the avyayv/nba repo: the same reads from a terminal.",
        "endpoints": [e.doc() for e in ENDPOINTS],
    }


def llms_txt(base: str = "https://nba.avyayv.com") -> str:
    """A plain-text guide for agents, generated from ENDPOINTS so it can't drift."""
    lines = [
        "# AvPM (Avyay Plus-Minus)",
        "",
        "> NBA player impact ratings rebuilt nightly from the NBA's own play-by-play, plus RAPM,",
        "> team ratings and a searchable index of recent ESPN video clips.",
        "",
        "Everything on the site is available as read-only JSON. No key, CORS open.",
        f"Base URL: {base}",
        "",
        "AvPM = points per 100 possessions a player adds vs. average, going into his next game",
        "(offense + defense). Positive defense means better defense. Ratings update at 00:00 PT;",
        "clips refresh every 30 minutes and play from ESPN's CDN (the `video` field).",
        "The model refits once a year on October 1, so a season's past ratings stay put.",
        "",
        "## Endpoints (all GET)",
        "",
    ]
    for e in ENDPOINTS:
        lines.append(f"- {e.path}: {e.summary}")
        lines += [f"    - {k}: {v}" for k, v in e.params]
    lines += [
        "",
        "Players can be addressed by NBA id or by name: /api/players/jokic. An ambiguous name",
        "returns 404 with `matches`. Bad parameters return 400 with `error`.",
        "",
        "## Examples",
        "",
        f"- {base}/api/players?team=SAS&limit=5",
        f"- {base}/api/players/wembanyama?history=false&games=5",
        f"- {base}/api/clips?q=dunk&team=GSW&limit=3",
        f"- {base}/api/search?q=curry",
        "",
        "## CLI",
        "",
        "The `nba` command in https://github.com/avyayv/nba wraps every endpoint:",
        "`nba players --team SAS`, `nba player jokic`, `nba clips curry --kind Dunks`,",
        "`nba teams`, `nba rapm`, `nba search QUERY`, `nba endpoints`, `nba get /api/...`.",
        "Add `--json` for raw JSON. The raw nightly files are under /data/.",
    ]
    return "\n".join(lines) + "\n"


def _live(s: Q.Store) -> L.Live:
    if s.live is None:
        raise Q.NotFound("live games aren't served here (start with nba serve)")
    return s.live  # type: ignore[return-value]


def health(s: Q.Store) -> dict:
    try:
        through = Q.meta(s)["through"]
    except Q.NotFound:
        through = None
    return {"status": "ok", "through": through, "clips": s.clips.summary()["total"]}


def route(path: str) -> Endpoint | None:
    path = path.rstrip("/") or "/"
    return next((e for e in ENDPOINTS if e.pattern.match(path)), None)


def dispatch(store: Q.Store, path: str, query: dict[str, list[str]]):
    """(status, payload) for one API request."""
    path = path.rstrip("/") or "/"
    for endpoint in ENDPOINTS:
        m = endpoint.pattern.match(path)
        if not m:
            continue
        kwargs: dict[str, object] = {k: urllib.parse.unquote(v) for k, v in m.groupdict().items()}
        allowed = {name for name, _ in endpoint.params}
        for name, values in query.items():
            if name not in allowed:
                return 400, {"error": f"unknown parameter {name!r}", "allowed": sorted(allowed)}
            raw = values[-1]
            if name in INT_PARAMS:
                if not re.fullmatch(r"-?\d+", raw):
                    return 400, {"error": f"{name} must be an integer"}
                kwargs[name] = int(raw)
            elif name in BOOL_PARAMS:
                kwargs[name] = raw.lower() not in ("0", "false", "no")
            else:
                kwargs[name] = raw
        try:
            return 200, endpoint.fn(store, **kwargs)
        except Q.NotFound as e:
            return 404, {"error": str(e), "matches": e.matches}
        except L.NotFound as e:
            return 404, {"error": str(e)}
        except L.Unavailable as e:
            return 503, {"error": str(e)}
        except ValueError as e:
            return 400, {"error": str(e)}
    return 404, {"error": f"no endpoint {path}", "see": "/api"}


class Handler(http.server.SimpleHTTPRequestHandler):
    store: Q.Store

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, format, *args):  # noqa: A002 (stdlib's parameter name)
        log.debug(format, *args)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path.startswith("/data/"):
            self._page(urllib.parse.unquote(url.path.removeprefix("/data/")))
            return
        if url.path == "/api" or url.path.startswith("/api/"):
            try:
                status, payload = dispatch(self.store, url.path, urllib.parse.parse_qs(url.query))
            except Exception:
                log.exception("request failed: %s", self.path)
                status, payload = 500, {"error": "internal error"}
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            endpoint = route(url.path)
            max_age = endpoint.max_age if endpoint and status == 200 else 10
            self.send_header("Cache-Control", f"public, max-age={max_age}")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def _page(self, name: str) -> None:
        """A page from the database, as /data/<name> (gzipped when the client takes it)."""
        try:
            body = self.store.page_gz(name)
        except Q.NotFound:
            body = None
        if body is None:
            payload = json.dumps({"error": f"no page {name}"}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        etag = f'"{abs(hash(self.store.db.version))}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        gzipped = "gzip" in self.headers.get("Accept-Encoding", "")
        if not gzipped:
            body = gzip.decompress(body)
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("ETag", etag)
        self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        self.wfile.write(body)


def serve(
    site_dir: Path,
    db: Path,
    clips_db: Path,
    host: str = "0.0.0.0",
    port: int = 8080,
    sync: bool = True,
    raw_dir: Path = Path("data/nba"),
):
    """Serve the API, the pages at /data/ (both from the database ``db``) and the front
    end in ``site_dir``. With ``sync``, refresh the Film Room from ESPN now (if empty)
    and every 30 minutes. Live games read finished games from ``raw_dir`` (the nightly
    build's cache of NBA responses) and fetch the rest from cdn.nba.com."""
    store = Q.Store(Reader(Path(db)), ClipCatalog(Path(clips_db)))
    store.live = L.Live(store, Path(raw_dir))
    store.live.warm()
    if sync:
        threading.Thread(target=_sync_loop, args=(store.clips,), daemon=True).start()
    handler = functools.partial(type("H", (Handler,), {"store": store}), directory=str(site_dir))
    server = http.server.ThreadingHTTPServer((host, port), handler)
    log.info("serving %s and /api on http://%s:%d", site_dir, host, port)
    server.serve_forever()


def _sync_loop(catalog: ClipCatalog) -> None:
    days = 14 if catalog.summary()["total"] == 0 else 7
    while True:
        try:
            catalog.sync(days)
        except Exception:
            log.exception("clip sync failed; keeping the last good index")
        days = 7
        time.sleep(SYNC_EVERY_SECS)
