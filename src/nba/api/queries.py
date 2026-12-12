"""Every read the site offers, as plain functions returning JSON-ready dicts.

The HTTP API (``server.py``) and therefore the ``nba`` CLI are thin wrappers over this
module. Ratings come from the JSON the nightly publish writes (``<site>/data``); clips
come from the Film Room index (``nba.data.clips``).
"""

from __future__ import annotations

import datetime as dt
import decimal
import gzip
import json
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import duckdb

from nba.data import store
from nba.data.clips import ClipCatalog, fold
from nba.data.seasons import parse_season
from nba.web import matchup as M
from nba.web.as_of import Snapshot, parse_date
from nba.web.teams import what_if

TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}  # fmt: skip
# Abbreviations from past seasons, and names a franchise used to go by (until that season).
OLD_TEAM_NAMES = {
    "NJN": "New Jersey Nets",
    "NOH": "New Orleans Hornets",
    "NOK": "New Orleans/Oklahoma City Hornets",
    "SEA": "Seattle SuperSonics",
}
NAMED_UNTIL = {"CHA": ("2013-14", "Charlotte Bobcats")}
ROTATION_GAMES, ROTATION_MINUTES = 5, 15  # the site's "rotation player" cut
PLAYER_SORTS = (
    "avpm", "salary", "fmv", "o", "d", "box", "onoff", "min", "gp", "d30", "name", "team"
)
RAPM_SORTS = ("rapm", "o", "d", "poss", "name", "team")
MAX_ROWS = 1000
SNAPSHOTS = 4  # past dates whose pages are kept


class NotFound(LookupError):
    """The thing asked for doesn't exist. ``matches`` lists close candidates."""

    def __init__(self, message: str, matches: list | None = None):
        super().__init__(message)
        self.matches = matches or []


@dataclass
class Store:
    """Reads the published pages and tables from the database, re-reading a page only
    after the nightly build swaps in a new one."""

    db: store.Reader
    clips: ClipCatalog
    live: object = None  # nba.api.live.Live, when serving live games
    _cache: dict = field(default_factory=dict)
    _snapshots: OrderedDict = field(default_factory=OrderedDict)
    _snapshot_lock: threading.Lock = field(default_factory=threading.Lock)

    def on(self, date: str) -> str:
        """Where the pages for the night of ``date`` live: "" for the latest build (also
        for any later date), else "on/<date>/". "" for no date."""
        if not date:
            return ""
        date = parse_date(date)
        try:
            through = self.load("meta.json").get("through")
        except NotFound:
            through = None
        return "" if through and date >= through else f"on/{date}/"

    def snapshot(self, date: str) -> Snapshot:
        """The pages as of the night of ``date`` (see ``nba.web.as_of``)."""
        key = (parse_date(date), self.db.version)
        with self._snapshot_lock:
            if key in self._snapshots:
                self._snapshots.move_to_end(key)
                return self._snapshots[key]
            try:
                snap = Snapshot(self.db.cursor(), key[0])
            except LookupError as e:
                raise NotFound(str(e)) from None
            self._snapshots[key] = snap
            while len(self._snapshots) > SNAPSHOTS:
                self._snapshots.popitem(last=False)
            return snap

    def _dated(self, name: str):
        """A page under on/<date>/ (None if it isn't one): today's if the date is the
        latest night or later, else built from the database."""
        m = re.fullmatch(r"on/([^/]+)/(.+)", name)
        if not m:
            return None
        try:
            prefix = self.on(m[1])
        except ValueError as e:
            raise NotFound(str(e)) from None
        if not prefix:
            return ("latest", m[2])
        value = self.snapshot(m[1]).page(m[2])
        if value is None:
            raise NotFound(f"{m[2]} isn't available as of {m[1]}")
        return ("value", value)

    def page_gz(self, name: str) -> bytes:
        """One page, gzipped JSON."""
        dated = self._dated(name)
        if dated:
            kind, value = dated
            if kind == "latest":
                return self.page_gz(value)
            return gzip.compress(json.dumps(value, ensure_ascii=False).encode(), 6)
        try:
            body = store.page_bytes(self.db.cursor(), name)
        except (LookupError, duckdb.CatalogException):
            body = None
        if body is None:
            raise NotFound(f"{name} has not been published yet")
        return body

    def load(self, name: str):
        dated = self._dated(name)
        if dated:  # kept by its snapshot, not here
            kind, value = dated
            return self.load(value) if kind == "latest" else value
        key = (name, self.db.version)
        hit = self._cache.get(name)
        if hit and hit[0] == key:
            return hit[1]
        value = json.loads(gzip.decompress(self.page_gz(name)))
        self._cache[name] = ((name, self.db.version), value)
        return value


def _page(rows: list, limit: int, offset: int) -> dict:
    limit = max(1, min(MAX_ROWS, int(limit)))
    offset = max(0, int(offset))
    return {"total": len(rows), "offset": offset, "rows": rows[offset : offset + limit]}


def _sort(rows: list, key: str, order: str, allowed: tuple) -> list:
    if key not in allowed:
        raise ValueError(f"sort must be one of {', '.join(allowed)}")
    if order not in ("asc", "desc"):
        raise ValueError("order must be asc or desc")
    present = [r for r in rows if r.get(key) is not None]
    missing = [r for r in rows if r.get(key) is None]
    present.sort(key=lambda r: r[key] if key not in ("name", "team") else fold(r[key]))
    if order == "desc":
        present.reverse()
    return present + missing


def _rotation(p: dict) -> bool:
    return p["gp"] >= ROTATION_GAMES and p["min"] >= ROTATION_MINUTES


def _ranks(players: list) -> dict[int, int]:
    pool = sorted((p for p in players if _rotation(p)), key=lambda p: -p["avpm"])
    return {p["id"]: i + 1 for i, p in enumerate(pool)}


# ------------------------------------------------------------------ ratings


def meta(s: Store) -> dict:
    m = s.load("meta.json")
    keys = ("built", "as_of", "through", "season", "games", "players", "league", "stats")
    return {**{k: m[k] for k in keys}, "model_fitted": m.get("model_fitted")}


def method(s: Store) -> dict:
    return {
        "avpm": "Avyay Plus-Minus: points per 100 possessions a player adds vs. an average "
        "player, going into his next game. Offense + defense.",
        "fmv": "Estimated annual fair market salary in USD, not actual pay. Latest only. "
        "x = max(AvPM + 2, 0) * projected minutes / 48. Salary = floor + multiplier * "
        "x² / (x + k), with zero impact worth the floor. On 300+ current-season matches, "
        "floor is the 10th percentile and multiplier preserves total payroll. Fit k (0–10) "
        "by minimizing squared log salary errors at equal ranks. No salary ceiling.",
        "fmv_calibration": s.load("meta.json").get("fmv_calibration"),
        "box": "Box AvPM: the projected box score turned into points with weights fit to "
        "three-season RAPM.",
        "onoff": "On/Off AvPM: RAPM from play-by-play, a rating per season tied to the "
        "player's other seasons.",
        "blend": "AvPM = w * on/off + (1 - w) * box on each side, with on/off weight "
        "w = 0.8 * P/(P+2500) on offense and 0.8 * P/(P+250) on defense, "
        "P = career possessions on that side.",
        "projections": "Each of 16 box-score rates: an exponential-decay average and a Kalman "
        "filter, tuned on next-game error and blended by whichever wins on a held-out season.",
        "data": "NBA play-by-play and box scores since 2003-04 (regular season): the live "
        "feed from 2020-21, stats.nba.com before that. Rebuilt nightly at 00:00 PT.",
        "teams": "Team rating: player AvPM weighted by each player's minutes over his last 5 "
        "games available (injuries and rest skipped, coach's-decision DNPs count 0; out if "
        "he missed the latest game), fitted to 240 a game, centred on the average team. "
        "About 2.7 wins per point over a season.",
        "winprob": "In-game win probability: Phi((margin + drift * r) / (20.3 * sqrt(r))), "
        "r = share of 48 minutes left, drift = 3.73 + 2.14 * (home rating - away rating) with "
        "tonight's inactive players given no minutes. Fitted on 2015-16 to 2024-25; Brier "
        "0.144 on 2025-26.",
        "refit": "The model is refit once a year, on October 1. Within a season, past ratings "
        "don't change; a refit can shift the whole history once.",
        "model_fitted": s.load("meta.json").get("model_fitted"),
        "report": s.load("meta.json").get("report", {}),
    }


def players(
    s: Store,
    q: str = "",
    team: str = "",
    scope: str = "rotation",
    sort: str = "avpm",
    order: str = "desc",
    limit: int = 50,
    offset: int = 0,
    date: str = "",
) -> dict:
    """The leaderboard. ``scope`` is rotation (5+ games, 15+ projected minutes) or all.
    ``date``: as of that night."""
    if scope not in ("rotation", "all"):
        raise ValueError("scope must be rotation or all")
    everyone = s.load(f"{s.on(date)}players.json")
    rank = _ranks(everyone)
    rows = [
        {"rank": rank.get(p["id"]), **{k: v for k, v in p.items() if k != "spark"}}
        for p in everyone
        if (scope == "all" or p["id"] in rank)
        and (not team or p["team"] == team.upper())
        and (not q or fold(q) in fold(p["name"]))
    ]
    # A date at or after the last game aliases today's pages, but contracts may be newer.
    if date:
        for row in rows:
            row.pop("salary", None)
            row.pop("fmv", None)
    return _page(_sort(rows, sort, order, PLAYER_SORTS), limit, offset)


def resolve_player(s: Store, key: str, date: str = "") -> int:
    """A player id from an id or (part of) a name (among players active then)."""
    if str(key).isdigit():
        return int(key)
    want = fold(str(key).replace("-", " ").strip())
    everyone = s.load(f"{s.on(date)}players.json")
    exact = [p for p in everyone if fold(p["name"]) == want]
    hits = exact or [p for p in everyone if want in fold(p["name"])]
    if len(hits) == 1:
        return hits[0]["id"]
    matches = [{"id": p["id"], "name": p["name"], "team": p["team"]} for p in hits[:10]]
    raise NotFound(f"no single player matches {key!r}", matches)


def player(
    s: Store, key: str, history: bool = True, games: int = 25, season: str = "", date: str = ""
) -> dict:
    """``games`` most recent games, or with ``season`` ("2008-09") that whole season's.
    ``date``: as of that night (any player who had played by then)."""
    on = s.on(date)
    pid = resolve_player(s, key, date)
    try:
        p = s.load(f"{on}players/{pid}.json")
    except NotFound:
        raise NotFound(
            f"no player {pid} by {date}" if on
            else f"no player {pid}; only players active in the last year have pages"
        ) from None  # fmt: skip
    everyone = s.load(f"{on}players.json")
    row = next((x for x in everyone if x["id"] == pid), {})
    out = {
        **{k: p[k] for k in ("id", "name", "team")},
        "rank": _ranks(everyone).get(pid),
        "now": {k: v for k, v in p["now"].items() if not date or k != "fmv"},
        "d30": row.get("d30"),
        "last": row.get("last"),
        "projections": p["proj"],
        "seasons": p.get("seasons", []),
        "games": _games(p["games"], games, season),
    }
    if history:
        out["history"] = p["series"]
    return out


ZONES = ("rim", "close", "mid", "fg3")


def profile(s: Store, key: str) -> dict:
    """Who a player is: bio and draft, shots by zone each season (with the league's),
    contract, awards and transactions. A part whose table isn't built yet is empty."""
    pid = resolve_player(s, key)
    try:
        cur = s.db.cursor()
    except LookupError as e:
        raise NotFound(str(e)) from None

    def rows(table: str, query: str, params: list) -> list[dict]:
        if not store.has_table(cur, table):
            return []
        result = cur.execute(query, params)
        names = [d[0] for d in result.description]
        return [{k: _plain(v) for k, v in zip(names, r, strict=True)} for r in result.fetchall()]

    bio = rows("bios", "SELECT * EXCLUDE (player_id) FROM bios WHERE player_id = ?", [pid])
    sums = ", ".join(
        f"sum({z}m)::INT AS {z}m, sum({z}a)::INT AS {z}a" if z == "fg3"
        else f"sum({z}_fgm)::INT AS {z}m, sum({z}_fga)::INT AS {z}a"
        for z in ZONES
    ) + ", sum(fg2m_ast)::INT AS fg2m_ast, sum(fg3m_ast)::INT AS fg3m_ast"  # fmt: skip
    shots = rows(
        "shots",
        f"""WITH s AS (SELECT g.season, sh.* FROM shots sh JOIN games g USING (game_id)),
            me AS (SELECT season, count(*)::INT AS games, {sums} FROM s
                   WHERE player_id = ? GROUP BY season),
            lg AS (SELECT season, {sums} FROM s WHERE season IN (SELECT season FROM me)
                   GROUP BY season)
            SELECT 'player' AS who, * FROM me UNION ALL BY NAME SELECT 'league' AS who, * FROM lg
            ORDER BY season DESC""",
        [pid],
    )
    return {
        "id": pid,
        "bio": bio[0] if bio else None,
        "shots": [_zones(r) for r in shots if r["who"] == "player"],
        "league_shots": [_zones(r) for r in shots if r["who"] == "league"],
        "contract": rows(
            "contracts",
            "SELECT season, team, salary, option, guaranteed, as_of FROM contracts "
            "WHERE player_id = ? ORDER BY season, team",
            [pid],
        ),
        "awards": rows(
            "awards",
            "SELECT season, award, team_number, conference, month, week, team, kind FROM awards "
            "WHERE player_id = ? ORDER BY season DESC, award",
            [pid],
        ),
        "transactions": rows(
            "transactions",
            "SELECT date, kind, team, description FROM transactions "
            "WHERE player_id = ? ORDER BY date DESC",
            [pid],
        ),
    }


def _zones(r: dict) -> dict:
    """One season's shots: per zone attempts, makes, share of attempts and percentage."""
    fga = sum(r[f"{z}a"] or 0 for z in ZONES)
    fg2m = sum(r[f"{z}m"] or 0 for z in ZONES[:3])
    out = {"season": r["season"], "fga": fga}
    if "games" in r and r["games"] is not None:
        out["games"] = r["games"]
    for z in ZONES:
        made, att = r[f"{z}m"] or 0, r[f"{z}a"] or 0
        out[z] = {"made": made, "att": att, "share": att / fga if fga else None,
                  "pct": made / att if att else None}  # fmt: skip
    out["ast2"] = r["fg2m_ast"] / fg2m if fg2m else None
    out["ast3"] = r["fg3m_ast"] / r["fg3m"] if r["fg3m"] else None
    return out


def _games(log: list[dict], games: int, season: str) -> list[dict]:
    if not season:
        return log[: max(0, int(games))]
    end_year = parse_season(season)
    return [g for g in log if g.get("season") == end_year]


def movers(s: Store, limit: int = 10, date: str = "") -> dict:
    """Biggest 30-day AvPM changes among rotation players (``date``: the 30 days to then)."""
    everyone = s.load(f"{s.on(date)}players.json")
    rank = _ranks(everyone)
    pool = [p for p in everyone if p["id"] in rank and p.get("d30") is not None]
    pool.sort(key=lambda p: -p["d30"])
    pick = lambda xs: [{k: p[k] for k in ("id", "name", "team", "avpm", "d30")} for p in xs]  # noqa: E731
    n = max(1, min(50, int(limit)))
    return {"up": pick(pool[:n]), "down": pick(pool[::-1][:n])}


def distribution(s: Store, date: str = "") -> dict:
    """Rotation players per whole point of AvPM (≤−5 and ≥+9 are open-ended)."""
    everyone = s.load(f"{s.on(date)}players.json")
    rank = _ranks(everyone)
    bins: dict[int, int] = {b: 0 for b in range(-5, 10)}
    for p in everyone:
        if p["id"] in rank:
            bins[max(-5, min(9, int(p["avpm"] // 1)))] += 1
    return {"players": len(rank), "bins": [{"from": b, "count": c} for b, c in bins.items()]}


TEAM_FIELDS = ("net", "o", "d", "wins", "proj", "w", "l", "last10", "streak", "actual_net")


def team_name(abbr: str, season: str = "") -> str:
    until = NAMED_UNTIL.get(abbr)
    if until and season and season <= until[0]:
        return until[1]
    return TEAM_NAMES.get(abbr) or OLD_TEAM_NAMES.get(abbr, abbr)


def _team_season(s: Store, season: str, date: str = "") -> tuple[str, list[str], str]:
    """(the season, every season with team ratings, the path its team pages sit under).
    Past seasons' teams are rated as they played over the whole season; a ``date``'s as
    they stood that night."""
    try:
        meta = s.load("meta.json")
    except NotFound:
        meta = {}
    current = meta.get("season", "")
    known = meta.get("team_seasons") or [current]
    if date and season:
        raise ValueError("give a season or a date, not both")
    if on := s.on(date):
        return s.snapshot(date).label, known, f"{on}teams"
    if not season or season == current:
        return current, known, "teams"
    if season not in known:
        raise NotFound(f"no team ratings for {season!r}", known)
    return season, known, f"teams/{season}"


def teams(s: Store, season: str = "", date: str = "") -> dict:
    label, known, base = _team_season(s, season, date)
    rows = [
        {"rank": i + 1, "team": t["team"], "name": team_name(t["team"], label),
         **{k: t.get(k) for k in TEAM_FIELDS}}
        for i, t in enumerate(s.load(f"{base}.json"))
    ]  # fmt: skip
    return {"season": label, **({"date": date} if date else {}), "seasons": known, "rows": rows}


def team(s: Store, abbr: str, minutes: str = "", season: str = "", date: str = "") -> dict:
    """The team's full page (rotation, lineups, on/off, four factors, games), or for a
    site built before team pages existed, its summary row. ``season``: a past season
    (e.g. 2015-16), its players weighted by their minutes over the whole season.
    ``date``: as the team stood that night.

    ``minutes`` ("reaves:34,looney:0", players by id or name) adds ``what_if``: the
    rating with those minutes set and the rest of the rotation rescaled to 240."""
    abbr = abbr.upper()
    label, _, base = _team_season(s, season, date)
    all_teams = s.load(f"{base}.json")
    for i, t in enumerate(all_teams):
        if t["team"] == abbr:
            try:
                page = s.load(f"{base}/{abbr}.json")
            except NotFound:
                page = t
            out = {**page, "rank": i + 1, "name": team_name(abbr, label), "season": label}
            if minutes:
                if "rotation" not in page:
                    raise ValueError("this build has no rotation to edit")
                others = [x["net"] for x in all_teams if x["team"] != abbr]
                out["what_if"] = what_if(page, _parse_minutes(page["rotation"], minutes), others)
            return out
    raise NotFound(f"no team {abbr!r}", sorted(t["team"] for t in all_teams))


def team_rotations(s: Store, abbr: str, game: str = "", date: str = "") -> dict:
    """``usage`` (each player's share of games on the floor, minute by minute) and one
    game's rotation chart: ``game`` is a game id or date (YYYY-MM-DD), newest by default.
    ``date``: only the games through that night."""
    abbr = abbr.upper()
    try:
        data = s.load(f"{s.on(date)}rotations/{abbr}.json")
    except NotFound:
        raise NotFound(f"no rotations for {abbr!r}", sorted(TEAM_NAMES)) from None
    games = data["games"]
    if not games:
        return {"team": abbr, "usage": [], "games": [], "game": None}
    pick = games[0]
    if game:
        hits = [g for g in games if game in (g["game_id"], g["date"])]
        if not hits:
            raise NotFound(f"no {abbr} game {game!r}", [g["date"] for g in games])
        pick = hits[0]
    keys = ("game_id", "date", "opp", "home", "result", "pts", "opp_pts")
    return {
        "team": abbr,
        "name": TEAM_NAMES.get(abbr, abbr),
        "usage": data["usage"],
        "games": [{k: g[k] for k in keys} for g in games],
        "game": pick,
    }


def matchup(
    s: Store,
    home: str = "",
    away: str = "",
    venue: str = "home",
    fill: str = "auto",
    home_out: str = "",
    away_out: str = "",
    home_minutes: str = "",
    away_minutes: str = "",
    date: str = "",
) -> dict:
    """The Win Probability Playground (``nba.web.matchup``): two teams' rotations, with
    players ruled out (``home_out``: "doncic,reaves") or given minutes (``home_minutes``:
    "reaves:30"), and the game's win probability and spread before and after."""
    if not home or not away:
        raise ValueError("give two teams: home=LAL&away=BOS")
    home, away = home.upper(), away.upper()
    if home == away:
        raise ValueError("pick two different teams")
    if venue not in M.VENUES:
        raise ValueError(f"venue is {' or '.join(M.VENUES)}, not {venue!r}")
    label, _, base = _team_season(s, "", date)
    all_teams = s.load(f"{base}.json")
    nets = {t["team"]: t["net"] for t in all_teams}
    sides = {}
    for key, abbr, out, minutes in (
        ("home", home, home_out, home_minutes),
        ("away", away, away_out, away_minutes),
    ):
        if abbr not in nets:
            raise NotFound(f"no team {abbr!r}", sorted(nets))
        page = s.load(f"{base}/{abbr}.json")
        if "rotation" not in page:
            raise ValueError("this build has no rotations to edit")
        page = {**page, "team": abbr, "rank": 1 + sum(n > page["net"] for n in nets.values())}
        rot = page["rotation"]
        outs = ",".join(f"{k}:0" for k in filter(None, (x.strip() for x in out.split(","))))
        set_minutes = _parse_minutes(rot, minutes) | _parse_minutes(rot, outs)
        others = [n for t, n in nets.items() if t != abbr]
        sides[key] = {**M.rotation(page, set_minutes, fill, others), "name": team_name(abbr, label)}
    result = M.matchup(sides["home"], sides["away"], venue)
    return {"season": label, **({"date": date} if date else {}), "fill": fill, **result}


def _parse_minutes(rotation: list[dict], spec: str) -> dict[int, float]:
    out = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        key, sep, value = part.rpartition(":")
        try:
            minutes = float(value)
        except ValueError:
            minutes = None
        if not sep or minutes is None:
            raise ValueError(f"minutes takes player:minutes pairs, e.g. reaves:34 (got {part!r})")
        hits = [r for r in rotation if str(r["id"]) == key.strip()] or [
            r for r in rotation if fold(key.strip()) in fold(r["name"])
        ]
        if len(hits) != 1:
            names = [r["name"] for r in hits] or [r["name"] for r in rotation]
            raise ValueError(f"{key!r} matches {len(hits)} players on this roster: {names}")
        out[hits[0]["id"]] = minutes
    return out


def rapm(
    s: Store,
    season: str = "",
    q: str = "",
    sort: str = "rapm",
    order: str = "desc",
    limit: int = 50,
    offset: int = 0,
) -> dict:
    """Single-season RAPM (300+ possessions)."""
    data = s.load("rapm.json")
    season = season or next(iter(data))
    if season not in data:
        raise NotFound(f"no RAPM for {season!r}", list(data))
    ranked = sorted(data[season]["rows"], key=lambda r: -r["rapm"])
    rows = [
        {"rank": i + 1, **r} for i, r in enumerate(ranked) if not q or fold(q) in fold(r["name"])
    ]
    page = _page(_sort(rows, sort, order, RAPM_SORTS), limit, offset)
    return {"season": season, "seasons": list(data), "alpha": data[season]["alpha"], **page}


# ------------------------------------------------------------------ film room


def clips(s: Store, **params) -> dict:
    return s.clips.search(**params)


def clip(s: Store, clip_id: str) -> dict:
    found = s.clips.get(clip_id)
    if not found:
        raise NotFound(f"no clip {clip_id!r}")
    return found


def player_clips(s: Store, key: str, limit: int = 12, offset: int = 0) -> dict:
    pid = resolve_player(s, key)
    name = next((p["name"] for p in s.load("players.json") if p["id"] == pid), None)
    if not name:
        raise NotFound(f"no player {pid}")
    return {"player": name, **s.clips.search(player=name, limit=limit, offset=offset)}


def team_clips(s: Store, abbr: str, limit: int = 12, offset: int = 0) -> dict:
    return s.clips.search(team=abbr.upper(), limit=limit, offset=offset)


# ------------------------------------------------------------------ everything


def search(s: Store, q: str, limit: int = 8) -> dict:
    """Players, teams and clips matching ``q`` at once."""
    want = fold(q.strip())
    if not want:
        raise ValueError("q is required")
    n = max(1, min(50, int(limit)))
    everyone = sorted(s.load("players.json"), key=lambda p: -p["avpm"])
    hits = [p for p in everyone if want in fold(p["name"])][:n]
    team_hits = [
        {"team": a, "name": name}
        for a, name in TEAM_NAMES.items()
        if want == fold(a) or want in fold(name)
    ][:n]
    return {
        "players": [{k: p[k] for k in ("id", "name", "team", "avpm")} for p in hits],
        "teams": team_hits,
        "clips": s.clips.search(q=q, limit=n)["clips"],
    }


# ------------------------------------------------------------------------------ SQL

SQL_MAX_ROWS = 10_000
SQL_TIMEOUT_SECS = 10
_READ_ONLY = re.compile(r"(?is)^\s*(select|with|from|describe|show|summarize|values|table)\b")


def sql(s: Store, q: str = "", limit: int = 1000) -> dict:
    """Run one read-only query against the database. The connection is read-only and
    sandboxed (no files, no network); queries stop after ``SQL_TIMEOUT_SECS``."""
    text = q.strip().rstrip(";").strip()
    if not text:
        raise ValueError("q is required, e.g. q=SELECT name, avpm FROM players LIMIT 5")
    if ";" in text:
        raise ValueError("one statement at a time")
    if not _READ_ONLY.match(text):
        raise ValueError("only reads: SELECT, WITH, FROM, DESCRIBE, SHOW, SUMMARIZE")
    limit = max(1, min(SQL_MAX_ROWS, int(limit)))
    try:
        cur = s.db.cursor()
    except LookupError as e:
        raise NotFound(str(e)) from None
    timer = threading.Timer(SQL_TIMEOUT_SECS, cur.interrupt)
    timer.start()
    try:
        result = cur.execute(text)
        columns = [d[0] for d in result.description]
        types = [str(d[1]) for d in result.description]
        rows = result.fetchmany(limit + 1)
    except duckdb.InterruptException:
        raise ValueError(f"the query ran past {SQL_TIMEOUT_SECS}s") from None
    except duckdb.Error as e:
        raise ValueError(str(e).splitlines()[0]) from None
    finally:
        timer.cancel()
    return {
        "columns": columns,
        "types": types,
        "rows": [[_plain(v) for v in r] for r in rows[:limit]],
        "truncated": len(rows) > limit,
    }


def schema(s: Store) -> dict:
    """Every table and view, with its columns and row count."""
    try:
        cur = s.db.cursor()
    except LookupError as e:
        raise NotFound(str(e)) from None
    columns = cur.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "ORDER BY table_name, ordinal_position"
    ).fetchall()
    kinds = dict(
        cur.execute("SELECT table_name, table_type FROM information_schema.tables").fetchall()
    )
    tables: dict[str, dict] = {}
    for table, column, kind in columns:
        t = tables.setdefault(
            table, {"name": table, "view": kinds.get(table) == "VIEW", "columns": []}
        )
        t["columns"].append({"name": column, "type": kind})
    for t in tables.values():
        t["rows"] = cur.execute(f'SELECT count(*) FROM "{t["name"]}"').fetchall()[0][0]
    return {"tables": list(tables.values())}


def _plain(v):
    """A JSON-safe version of one value from DuckDB."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime, dt.time, dt.timedelta)):
        return str(v)
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(v))} bytes>"
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return str(v)
