"""Film Room: a searchable index of recent NBA video clips published by ESPN.

Only metadata is stored (title, players, teams, thumbnail, video URL). The videos stay
on ESPN's CDN and play straight from there. The index lives in one SQLite file and is
refreshed from ESPN's public site API:

    scoreboard?dates=YYYYMMDD   the games on a day
    summary?event=ID            each game's videos and box score (to tag players)
    news                        recaps and features not tied to one game

Clips ESPN marks as not syndicatable, or whose rights have expired, are never listed.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import logging
import re
import sqlite3
import threading
import unicodedata
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_CLIP = "https://content.core.api.espn.com/v1/video/clips/{id}"
PACIFIC = ZoneInfo("America/Los_Angeles")
USER_AGENT = "nba-film-room/1.0"
MAX_LIMIT = 60

# What kind of play a clip shows, from its headline. First match wins.
KINDS = (
    ("Dunks", r"dunk|slam|alley.oop|poster"),
    ("Three-Pointers", r"3-point|three.point|from deep|triple|beyond the arc"),
    ("Blocks", r"block|reject|swat"),
    ("Assists", r"assist|dime|no.look|dish|behind.the.back pass"),
    ("Steals", r"steal|pick.pocket"),
    ("Layups", r"layup|lay-in|floater"),
)
KIND_NAMES = ("Highlights", *(k for k, _ in KINDS))
# Words people type for each kind, folded into the search text.
KIND_ALIASES = {
    "Dunks": "dunk dunks slam slams poster",
    "Three-Pointers": "three threes 3 3s 3pt three-pointer 3-pointer",
    "Assists": "assist assists pass passes dime dimes",
    "Blocks": "block blocks rejection",
    "Steals": "steal steals",
    "Layups": "layup layups lay-in floater",
}
# ESPN team abbreviations that differ from the NBA's.
ESPN_TO_NBA = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "WSH": "WAS", "UTAH": "UTA"}
SORTS = {
    "newest": "published DESC, id DESC",
    "oldest": "published ASC, id ASC",
    "shortest": "CAST(json_extract(payload, '$.duration') AS INTEGER) ASC, published DESC",
}


def fold(text: str) -> str:
    """Lowercase without accents, so "jokic" finds "Jokić"."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c)
    )


def kind_of(title: str) -> str:
    for kind, pattern in KINDS:
        if re.search(pattern, title.lower()):
            return kind
    return "Highlights"


def _fetch(url: str) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=18) as response:
        return json.load(response)


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def clip_from(video: dict, event: dict | None = None) -> dict | None:
    """One ESPN video record as a clip, or None if it can't be shown."""
    links = video.get("links", {})
    source = links.get("source", {}).get("href", "")
    if not source.startswith("https://") or not video.get("id"):
        return None
    if video.get("syndicatable") is False:
        return None
    expires = video.get("timeRestrictions", {}).get("expirationDate", "")
    if expires and expires < _now():
        return None
    published = (
        video.get("originalPublishDate")
        or video.get("published")
        or video.get("lastModified")
        or ""
    )
    categories = video.get("categories", [])
    teams = [
        _team(str(c["teamId"]), c["description"], c.get("team", {}).get("abbreviation", ""))
        for c in categories
        if c.get("type") == "team" and c.get("teamId")
    ]
    players = [
        {"id": str(c["athleteId"]), "name": c["description"]}
        for c in categories
        if c.get("type") == "athlete" and c.get("athleteId")
    ]
    events = [
        c["description"] for c in categories if c.get("type") == "event" and c.get("description")
    ]
    matchup = events[0] if events else ""
    game_date = published[:10]
    if event:
        matchup = event["name"]
        start = dt.datetime.fromisoformat(event["date"].replace("Z", "+00:00"))
        game_date = start.astimezone(PACIFIC).date().isoformat()
        # Some recap clips carry no team tags; take them from the game itself.
        for competitor in event.get("competitions", [{}])[0].get("competitors", []):
            team = competitor.get("team", {})
            if team.get("id") and not any(t["id"] == team["id"] for t in teams):
                teams.append(_team(team["id"], team["displayName"], team["abbreviation"]))
    return {
        "id": str(video["id"]),
        "title": video["headline"],
        "description": video.get("description", ""),
        "published": published,
        "gameDate": game_date,
        "kind": kind_of(video["headline"]),
        "duration": video.get("duration", 0),
        "thumbnail": video.get("thumbnail") or (video.get("images") or [{}])[0].get("url", ""),
        "video": source,
        "sourceUrl": links.get("web", {}).get("href")
        or f"https://www.espn.com/video/clip/_/id/{video['id']}",
        "source": "ESPN",
        "teams": teams,
        "players": players,
        "matchup": matchup,
        "expires": expires,
    }


def _team(espn_id: str, name: str, abbr: str) -> dict:
    return {"id": espn_id, "name": name, "abbr": ESPN_TO_NBA.get(abbr, abbr)}


class ClipCatalog:
    """The clip index in one SQLite file. Safe to share between threads."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._sync_lock = threading.Lock()
        with self._connect():
            pass

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS clips (id TEXT PRIMARY KEY, published TEXT, "
            "game_date TEXT, kind TEXT, teams TEXT, search TEXT, payload TEXT)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS clips_published ON clips(published DESC)")
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
        return db

    # ------------------------------------------------------------------ writing

    def store(self, clips: list[dict | None]) -> int:
        stored = 0
        with self._connect() as db:
            for clip in clips:
                if not clip:
                    continue
                words = [
                    clip["title"],
                    clip["description"],
                    clip["kind"],
                    clip["matchup"],
                    KIND_ALIASES.get(clip["kind"], ""),
                    *(f"{t['name']} {t['abbr']}" for t in clip["teams"]),
                    *(p["name"] for p in clip["players"]),
                ]
                db.execute(
                    "INSERT OR REPLACE INTO clips VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        clip["id"],
                        clip["published"],
                        clip["gameDate"],
                        clip["kind"],
                        json.dumps([t["abbr"] for t in clip["teams"]]),
                        fold(" ".join(words)),
                        json.dumps(clip),
                    ),
                )
                stored += 1
        return stored

    def sync(self, days: int = 7) -> int:
        """Pull the last ``days`` days of clips from ESPN. Returns clips stored; a sync
        already running elsewhere makes this a no-op."""
        if not self._sync_lock.acquire(blocking=False):
            return 0
        try:
            return self._sync(days)
        finally:
            self._sync_lock.release()

    def _sync(self, days: int) -> int:
        today = dt.datetime.now(PACIFIC).date()
        errors, stored = 0, 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            events = []
            dates = [today - dt.timedelta(days=i) for i in range(days)]
            for future in [
                pool.submit(_fetch, f"{ESPN}/scoreboard?dates={d:%Y%m%d}") for d in dates
            ]:
                try:
                    events.extend(future.result().get("events", []))
                except Exception:
                    errors += 1
            for future in [pool.submit(_game_clips, e) for e in events]:
                try:
                    stored += self.store(future.result())
                except Exception:
                    errors += 1
            try:
                with self._connect() as db:
                    known = {row[0] for row in db.execute("SELECT id FROM clips")}
                articles = _fetch(f"{ESPN}/news?limit=100").get("articles", [])
                ids = [
                    str(a["id"])
                    for a in articles
                    if a.get("type") == "Media" and str(a["id"]) not in known
                ]
                for future in [pool.submit(_news_clip, i) for i in ids]:
                    try:
                        stored += self.store([future.result()])
                    except Exception:
                        errors += 1
            except Exception:
                errors += 1
        with self._connect() as db:
            if stored:
                db.execute("INSERT OR REPLACE INTO metadata VALUES ('lastSync', ?)", (_now(),))
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('syncErrors', ?)", (str(errors),))
        log.info("film room: stored %d clips, %d sources unavailable", stored, errors)
        return stored

    # ------------------------------------------------------------------ reading

    def search(
        self,
        q: str = "",
        team: str = "",
        kind: str = "",
        date: str = "",
        player: str = "",
        sort: str = "newest",
        limit: int = 24,
        offset: int = 0,
    ) -> dict:
        """Clips matching every filter. ``q`` matches each word anywhere in the title,
        description, teams and players; ``player`` must appear as a full name."""
        if sort not in SORTS:
            raise ValueError(f"sort must be one of {', '.join(SORTS)}")
        if kind and kind not in KIND_NAMES:
            raise ValueError(f"kind must be one of {', '.join(KIND_NAMES)}")
        if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise ValueError("date must be YYYY-MM-DD")
        limit = max(1, min(MAX_LIMIT, int(limit)))
        offset = max(0, min(100_000, int(offset)))

        clauses = [
            "(json_extract(payload, '$.expires') = '' OR json_extract(payload, '$.expires') > ?)"
        ]
        values: list = [_now()]
        for word in [*fold(q[:200]).split(), *([fold(player)] if player else [])]:
            clauses.append("search LIKE ? ESCAPE '\\'")
            values.append(
                "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            )
        if team:
            clauses.append("EXISTS (SELECT 1 FROM json_each(clips.teams) WHERE value = ?)")
            values.append(team.upper())
        if kind:
            clauses.append("kind = ?")
            values.append(kind)
        if date:
            clauses.append("game_date = ?")
            values.append(date)
        where = " WHERE " + " AND ".join(clauses)
        with self._connect() as db:
            total = db.execute("SELECT COUNT(*) FROM clips" + where, values).fetchone()[0]
            rows = db.execute(
                f"SELECT payload FROM clips{where} ORDER BY {SORTS[sort]} LIMIT ? OFFSET ?",
                [*values, limit, offset],
            )
            clips = [json.loads(r[0]) for r in rows]
        return {
            "clips": clips,
            "total": total,
            "offset": offset,
            "hasMore": offset + len(clips) < total,
        }

    def get(self, clip_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM clips WHERE id = ?", (clip_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def summary(self) -> dict:
        with self._connect() as db:
            rows = db.execute(
                "SELECT game_date, kind, teams FROM clips WHERE "
                "json_extract(payload, '$.expires') = '' OR json_extract(payload, '$.expires') > ?",
                (_now(),),
            ).fetchall()
            meta = dict(db.execute("SELECT key, value FROM metadata"))
        kinds = {k: 0 for k in KIND_NAMES}
        teams: dict[str, int] = {}
        for _, kind, team_json in rows:
            kinds[kind] = kinds.get(kind, 0) + 1
            for t in json.loads(team_json):
                teams[t] = teams.get(t, 0) + 1
        return {
            "total": len(rows),
            "kinds": kinds,
            "teams": dict(sorted(teams.items())),
            "dates": sorted({r[0] for r in rows}, reverse=True),
            "lastSync": meta.get("lastSync"),
            "syncErrors": int(meta.get("syncErrors", "0")),
            "syncing": self._sync_lock.locked(),
            "source": "ESPN",
        }


def _game_clips(event: dict) -> list[dict | None]:
    """A game's clips, each tagged with every box-score player its text names."""
    summary = _fetch(f"{ESPN}/summary?event={event['id']}")
    roster = {}
    for team in summary.get("boxscore", {}).get("players", []):
        for stats in team.get("statistics", []):
            for row in stats.get("athletes", []):
                athlete = row.get("athlete", {})
                if athlete.get("id") and athlete.get("displayName"):
                    roster[athlete["id"]] = {"id": athlete["id"], "name": athlete["displayName"]}
    surnames = [_surname(p["name"]) for p in roster.values()]
    clips = [clip_from(v, event) for v in summary.get("videos", [])]
    for clip in filter(None, clips):
        text = fold(clip["title"] + " " + clip["description"])
        for player in roster.values():
            name, surname = fold(player["name"]), _surname(player["name"])
            unique = surnames.count(surname) == 1
            named = name in text or (
                unique and re.search(r"(?<!\w)" + re.escape(surname) + r"(?!\w)", text)
            )
            if named and not any(p["id"] == player["id"] for p in clip["players"]):
                clip["players"].append(player)
    return clips


def _news_clip(clip_id: str) -> dict | None:
    videos = _fetch(ESPN_CLIP.format(id=clip_id)).get("videos", [])
    return clip_from(videos[0]) if videos else None


def _surname(name: str) -> str:
    parts = [p for p in fold(name).split() if p not in ("jr.", "jr", "sr.", "ii", "iii", "iv")]
    return parts[-1] if parts else ""
