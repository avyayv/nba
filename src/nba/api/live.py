"""Live games: the schedule, scores, box scores, play-by-play, win probability and market
odds, fetched when someone asks and shared by everyone who asks within a few seconds.

Nothing here is polled in the background: a request for a game in progress refetches it
from cdn.nba.com at most every ``LIVE_TTL`` seconds, so traffic to the NBA stays at a
couple of requests a game per quarter-minute however many people are watching, and drops
to nothing when no one is. Finished games are read from the raw-response cache the
nightly build keeps.

Win probability (``nba.algorithms.winprob``) uses the score, the clock and the two teams'
ratings with tonight's actives: the team-page rating (AvPM by recent minutes) with any
rotation player who is out given no minutes. For games already in the database, the
ratings going into that game are used instead, the way the model was fitted.
"""

from __future__ import annotations

import bisect
import contextlib
import datetime as dt
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

from nba.algorithms import rotation_live
from nba.algorithms import winprob as wp
from nba.data import markets
from nba.data.client import BlockedError, NBAClient
from nba.web.teams import what_if

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
LIVE_TTL = 15  # seconds a live game, box score or scoreboard is reused
SCHEDULE_TTL = 30 * 60
PREGAME_TTL = 5 * 60  # rosters before tip-off
MARKET_TTL = 20
FINAL_TTL = 6 * 3600
MAX_STALE = 5 * 60  # past its TTL, a value is still served (and refreshed) this long
MARKET_DAYS = 2  # list odds for today and this many days ahead
PREGAME_LINE_SECS = 30 * 60  # market history starts this long before tip-off
SCHEDULED, LIVE, FINAL = 1, 2, 3


class NotFound(LookupError):
    pass


class Unavailable(RuntimeError):
    """The NBA's feed couldn't be reached and nothing is cached."""


def _clock(text: str | None) -> float:
    """'PT05M13.00S' -> 313.0"""
    m = re.fullmatch(r"PT(\d+)M([\d.]+)S", text or "")
    return int(m[1]) * 60 + float(m[2]) if m else 0.0


def _epoch(iso: str | None) -> float | None:
    if not iso:
        return None
    return dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _r(v, d=3):
    return None if v is None else round(float(v), d)


class Live:
    def __init__(
        self,
        store,
        raw_dir: Path,
        client: NBAClient | None = None,
        odds: bool = True,
        now: Callable[[], float] = time.time,
    ):
        """``store``: the API's ``Store`` (team pages and the database)."""
        self.rotation_path = Path(raw_dir).parent / "live-rotation.json" if raw_dir else None
        self.store = store
        self.client = client or NBAClient(
            Path(raw_dir), requests_per_second=10, timeout=10, retries=1
        )
        self.odds = odds
        self.now = now
        self._cache: dict = {}
        self._locks: dict = {}
        self._guard = threading.Lock()
        self._background = ThreadPoolExecutor(4, thread_name_prefix="live-refresh")
        self._work = ThreadPoolExecutor(8, thread_name_prefix="live-fetch")
        # Leaf fetches only (never waits on another pool task), so it can't deadlock.
        self._odds_pool = ThreadPoolExecutor(16, thread_name_prefix="live-leaf")

    # ------------------------------------------------------------------ caching

    def _cached(self, key, ttl: Callable[[object], float] | float, fetch: Callable):
        """``fetch()``, reused until its TTL passes, then served stale for up to
        ``MAX_STALE`` seconds while one background refresh runs, so a request never waits
        on the NBA or a market for data it already has. Only the first request for a key
        (or one after a long quiet spell) waits. If a refresh fails, the last good value
        stays."""
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
            hit = self._cache.get(key)
        now = self.now()
        if hit and hit[0] > now:
            return hit[1]
        if hit and now - hit[0] < MAX_STALE:
            if lock.acquire(blocking=False):  # one refresh at a time; it releases the lock
                self._background.submit(self._refresh, key, ttl, fetch, lock, hit)
            return hit[1]
        with lock:
            with self._guard:
                hit = self._cache.get(key)
            if hit and hit[0] > self.now():
                return hit[1]  # another request fetched it while this one waited
            return self._fetch(key, ttl, fetch, hit)

    def _warm(self, game_id: str) -> None:
        try:
            self.game(game_id)
        except Exception:
            log.info("warming game %s failed", game_id, exc_info=True)

    def _refresh(self, key, ttl, fetch, lock, hit) -> None:
        try:
            self._fetch(key, ttl, fetch, hit)
        except Unavailable:
            pass
        except Exception:
            log.exception("background refresh of %s failed", key)
        finally:
            lock.release()

    def _fetch(self, key, ttl, fetch, hit):
        try:
            value = fetch()
        except (BlockedError, RuntimeError, OSError) as exc:
            if hit:
                log.warning("refetch of %s failed (%s); serving the last copy", key, exc)
                return hit[1]
            raise Unavailable(f"the NBA's live feed isn't answering: {exc}") from exc
        life = ttl(value) if callable(ttl) else ttl
        with self._guard:
            if len(self._cache) > 2000:
                keep = self.now() - MAX_STALE
                self._cache = {k: v for k, v in self._cache.items() if v[0] > keep}
            self._cache[key] = (self.now() + life, value)
        return value

    def _schedule(self) -> dict[str, list[dict]]:
        """{date: [schedule game, ...]} for the whole season (dates are US Eastern)."""

        def fetch():
            out: dict[str, list[dict]] = {}
            for d in self.client.schedule()["gameDates"]:
                for g in d["games"]:
                    if g["gameId"].startswith(("001", "002", "004", "006")):
                        out.setdefault(g["gameDateEst"][:10], []).append(g)
            return out

        return self._cached("schedule", SCHEDULE_TTL, fetch)

    def _scoreboard(self) -> dict:
        return self._cached("scoreboard", LIVE_TTL, self.client.scoreboard)

    def _box(self, game_id: str) -> dict | None:
        """The live box score (rosters with who's active), or None before it's posted."""

        def ttl(box):
            if box is None:
                return PREGAME_TTL
            return FINAL_TTL if box["gameStatus"] == FINAL else LIVE_TTL

        return self._cached(("box", game_id), ttl, lambda: self.client.boxscore(game_id))

    def _game(self, game_id: str) -> tuple[dict, dict] | None:
        def ttl(raw):
            if raw is None:
                return PREGAME_TTL
            return FINAL_TTL if raw[0]["game"]["gameStatus"] == FINAL else LIVE_TTL

        return self._cached(("game", game_id), ttl, lambda: self.client.game(game_id))

    def warm(self) -> None:
        """Load today's games in the background, so the first visitor doesn't wait."""

        def run():
            try:
                self.games()
            except Exception:
                log.info("warming today's games failed", exc_info=True)

        self._background.submit(run)

    # ---------------------------------------------------------------- strength

    def _rated(self, game_id: str) -> dict[str, float]:
        """Each team's rating going into a game already in the database (players who
        played, by projected minutes), or {} for games it doesn't have yet."""

        def fetch():
            try:
                rows = (
                    self.store.db.cursor()
                    .execute(
                        """SELECT team, sum(avpm * minutes) / sum(minutes) * 5 FROM ratings
                       WHERE game_id = ? AND game_minutes > 0 AND minutes > 0 GROUP BY team""",
                        [game_id],
                    )
                    .fetchall()
                )
            except Exception:  # no database, or a build without ratings
                return {}
            return {team: float(s) for team, s in rows}

        return self._cached(("rated", game_id, self.store.db.version), FINAL_TTL, fetch)

    def _strength(self, team: str, active: set[int] | None) -> dict:
        """The team-page rating with rotation players who aren't active given no minutes,
        and players back from a long absence given their usual minutes. ``active`` None:
        no roster yet, so the team-page rotation as it is."""
        try:
            page = self.store.load(f"teams/{team}.json")
        except LookupError:
            return {"rating": 0.0, "full": None, "out": [], "back": [], "rotation": []}
        out = [r for r in page["rotation"] if r["min"] > 0 and active is not None
               and r["id"] not in active]  # fmt: skip
        back = [r for r in page["rotation"] if not r["min"] and r.get("base")
                and active is not None and r["id"] in active]  # fmt: skip
        rating, rotation = page["net"], page["rotation"]
        if out or back:
            set_minutes = {r["id"]: 0 for r in out} | {r["id"]: r["base"] for r in back}
            changed = what_if(page, set_minutes, [])
            rating, rotation = changed["net"], changed["rotation"]
        by_id = {r["id"]: r for r in page["rotation"]}
        return {
            "rating": rating,
            "full": page["net"],
            "out": [
                {"id": r["id"], "name": r["name"], "avpm": r["avpm"], "min": r["min"]} for r in out
            ],  # fmt: skip
            "back": [{"id": r["id"], "name": r["name"], "min": r["base"]} for r in back],
            "rotation": [
                {"id": r["id"], "name": r["name"], "min": r["min"], "avpm": by_id[r["id"]]["avpm"]}
                for r in rotation
                if r["min"] > 0
            ],  # fmt: skip
        }

    def _avpm(self) -> dict[int, float]:
        def fetch():
            return {p["id"]: p["avpm"] for p in self.store.load("players.json")}

        try:
            return self._cached(("avpm", self.store.db.version), FINAL_TTL, fetch)
        except LookupError:
            return {}

    # ----------------------------------------------------------------- schedule

    def games(self, date: str = "") -> dict:
        """Every game on a date (US Eastern; today by default)."""
        if date:
            try:
                dt.date.fromisoformat(date)
            except ValueError:
                raise ValueError("date must be YYYY-MM-DD") from None
        # The schedule, today's scoreboard and Kalshi's open markets, all at once.
        sched_f = self._odds_pool.submit(self._schedule)
        board_f = self._odds_pool.submit(self._scoreboard)
        kalshi_f = self._odds_pool.submit(self._kalshi_prices) if self.odds else None
        try:
            board_data = board_f.result()
            today = board_data["gameDate"]
        except Unavailable:
            board_data, today = {"games": []}, dt.datetime.now(EASTERN).date().isoformat()
        date = date or today
        schedule = sched_f.result()
        dates = sorted(schedule)
        i = bisect.bisect_left(dates, date)
        board = {g["gameId"]: g for g in board_data["games"]} if date == today else {}
        with_odds = self.odds and today <= date <= _shift(today, MARKET_DAYS)
        kalshi = {}
        if with_odds and kalshi_f:
            with contextlib.suppress(Unavailable):
                kalshi = kalshi_f.result()
        rows = list(self._work.map(  # each game's box score and odds, side by side
            lambda g: self._row(g, board.get(g["gameId"]), date, kalshi, with_odds),
            schedule.get(date, []),
        ))  # fmt: skip
        rows.sort(key=lambda r: (r["start"] or "", r["id"]))
        for r in rows:  # warm the pages a click away, so opening a live game is instant
            if date == today and r["status"] != SCHEDULED and ("game", r["id"]) not in self._cache:
                self._background.submit(self._warm, r["id"])
        return {
            "date": date,
            "today": today,
            "prev": dates[i - 1] if i > 0 else None,
            "next": next((d for d in dates[i:] if d > date), None),
            "games": rows,
        }

    def _kalshi_prices(self) -> dict:
        return self._cached("kalshi-open", MARKET_TTL, markets.kalshi_prices)

    def _row(self, g: dict, live: dict | None, date: str, kalshi: dict, with_odds: bool):
        src = live or g
        status = src["gameStatus"]
        h, a = src["homeTeam"]["teamTricode"], src["awayTeam"]["teamTricode"]
        rated = self._rated(g["gameId"]) if status == FINAL else {}
        poly = None
        if with_odds and status != FINAL:  # Polymarket while the box score loads
            name = src["homeTeam"]["teamName"]
            poly = self._odds_pool.submit(
                self._cached, ("poly-price", g["gameId"]), MARKET_TTL * 3,
                lambda: markets.polymarket_price(a, h, date, name),
            )  # fmt: skip
        box = None if h in rated and a in rated else self._row_box(g, status)
        if box and box["gameStatus"] >= status:
            # The scoreboard can trail the box score by minutes: take the fresher one.
            src = {**src, **{k: box[k] for k in ("gameStatus", "gameStatusText", "period",
                                                  "gameClock") if k in box}}  # fmt: skip
            for key in ("homeTeam", "awayTeam"):
                src[key] = {**src[key], "score": box[key]["score"], "periods": box[key]["periods"]}
            status = src["gameStatus"]
        home, away = src["homeTeam"], src["awayTeam"]
        if h in rated and a in rated:
            diff, actives = rated[h] - rated[a], True
        elif box is None and status == FINAL:
            diff, actives = None, False
        else:
            active_h = _active(box["homeTeam"]) if box else None
            active_a = _active(box["awayTeam"]) if box else None
            diff = self._strength(h, active_h)["rating"] - self._strength(a, active_a)["rating"]
            actives = active_h is not None
        margin = (home.get("score") or 0) - (away.get("score") or 0)
        period = src.get("period") or 0
        clock = _clock(src.get("gameClock"))
        if status == SCHEDULED:
            now_wp = wp.pregame(diff) if diff is not None else None
        elif status == LIVE:
            now_wp = wp.win_prob(margin, wp.seconds_left(period, clock), diff or 0.0)
        else:
            now_wp = 1.0 if margin > 0 else 0.0
        rotation = (
            self._rotation(box, None, date)
            if status == LIVE and box and box["gameStatus"] >= src["gameStatus"]
            else None
        )
        if rotation is not None:
            now_wp = rotation
        odds = {}
        if poly is not None:
            odds["kalshi"] = kalshi.get(markets.kalshi_event(a, h, date))
            with contextlib.suppress(Unavailable):
                odds["polymarket"] = poly.result()
        national = [b["broadcasterDisplay"] for b in
                    g.get("broadcasters", {}).get("nationalBroadcasters", [])]  # fmt: skip
        return {
            "id": g["gameId"],
            "status": status,
            "status_text": (src.get("gameStatusText") or "").strip(),
            "start": g.get("gameDateTimeUTC") or src.get("gameTimeUTC"),
            "period": period,
            "clock": clock,
            "home": _side(home),
            "away": _side(away),
            "pregame": _r(wp.pregame(diff)) if diff is not None else None,
            "expected_margin": _r(wp.expected_margin(diff), 1) if diff is not None else None,
            "wp": _r(now_wp),
            "wp_model": "rotation-turnover" if rotation is not None else "score-clock",
            "actives": actives,
            "odds": odds,
            "tv": national,
        }

    def _rotation(self, box, actions, day):
        if not self.rotation_path or not box or not box["gameId"].startswith("002"):
            return None
        period = box.get("period") or 0
        left = wp.seconds_left(period, _clock(box.get("gameClock")))
        if box["gameStatus"] != LIVE or not 1 <= period <= 4 or not 300 < left < 2880:
            return None
        try:
            version = self.rotation_path.stat().st_mtime_ns
            snapshot = self._cached(
                ("rotation-inputs", version),
                FINAL_TTL,
                lambda: json.loads(self.rotation_path.read_text()),
            )
            inputs = rotation_live.matchup(snapshot, box, day)
            if inputs is None:
                return None
            if actions is None:
                raw = self._game(box["gameId"])
                if not raw:
                    return None
                actions = raw[1]["game"]["actions"]
            scores = box["homeTeam"]["score"], box["awayTeam"]["score"]
            return rotation_live.forecast(inputs, actions, self.now(), scores, period, left)
        except FileNotFoundError:
            return None
        except (OSError, Unavailable, KeyError, TypeError, ValueError, IndexError):
            log.warning("rotation forecast unavailable for %s", box["gameId"], exc_info=True)
            return None

    def _row_box(self, g: dict, status: int) -> dict | None:
        """The box score, for games where it's worth a request: on now, starting within
        three hours (rosters), or finished in the last two days and not in the database."""
        start = _epoch(g.get("gameDateTimeUTC"))
        if status == SCHEDULED and not (start and start - self.now() < 3 * 3600):
            return None
        if status == FINAL and not (start and self.now() - start < 2 * 86400):
            return None
        return self._box(g["gameId"])

    # --------------------------------------------------------------------- game

    def video_events(self, game_id: str) -> dict:
        if not any(g["gameId"] == game_id for games in self._schedule().values() for g in games):
            raise NotFound(f"no game {game_id}")
        events = self._cached(("video", game_id), 900, lambda: self.client.video_events(game_id))
        return {"events": events}

    def game(self, game_id: str) -> dict:
        """One game: teams, box score, play-by-play, win probability, odds."""
        if not re.fullmatch(r"\d{10}", game_id):
            raise ValueError("game id is 10 digits, e.g. 0022600301")
        sched = next((g for games in self._schedule().values() for g in games
                      if g["gameId"] == game_id), None)  # fmt: skip
        raw = self._game(game_id)
        if raw is None and sched is None:
            raise NotFound(f"no game {game_id}")
        if raw is None:
            return self._upcoming(sched)  # type: ignore[arg-type]  (checked above)
        box, pbp = raw[0]["game"], raw[1]["game"]
        return self._played(box, pbp["actions"], sched)

    def _upcoming(self, g: dict) -> dict:
        h, a = g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"]
        box = self._box(g["gameId"])
        active_h = _active(box["homeTeam"]) if box else None
        active_a = _active(box["awayTeam"]) if box else None
        sh, sa = self._strength(h, active_h), self._strength(a, active_a)
        diff = sh["rating"] - sa["rating"]
        date = g["gameDateEst"][:10]
        out = {
            "id": g["gameId"],
            "status": SCHEDULED,
            "status_text": g["gameStatusText"].strip(),
            "start": g["gameDateTimeUTC"],
            "date": date,
            "arena": g.get("arenaName"),
            "period": 0,
            "clock": 0,
            "actives": box is not None,
            "home": {**_side(g["homeTeam"]), "strength": sh, "players": []},
            "away": {**_side(g["awayTeam"]), "strength": sa, "players": []},
            "wp": self._wp_block(diff, []),
            "plays": [],
            "odds": self._odds(g, date, None, []),
        }
        if box:
            for side, key in ((out["home"], "homeTeam"), (out["away"], "awayTeam")):
                side["players"] = _players(box[key], self._avpm())
        return out

    def _played(self, box: dict, actions: list[dict], sched: dict | None) -> dict:
        h, a = box["homeTeam"]["teamTricode"], box["awayTeam"]["teamTricode"]
        status = box["gameStatus"]
        rated = self._rated(box["gameId"]) if status == FINAL else {}
        sh = self._strength(h, _active(box["homeTeam"]))
        sa = self._strength(a, _active(box["awayTeam"]))
        if h in rated and a in rated:
            diff = rated[h] - rated[a]
            sh["going_in"], sa["going_in"] = _r(rated[h], 2), _r(rated[a], 2)
        else:
            diff = sh["rating"] - sa["rating"]
        series, plays = _timeline(actions, diff, status == FINAL)
        period, clock = box.get("period") or 0, _clock(box.get("gameClock"))
        margin = box["homeTeam"]["score"] - box["awayTeam"]["score"]
        if status == FINAL:
            now_wp = 1.0 if margin > 0 else 0.0
        else:
            now_wp = wp.win_prob(margin, wp.seconds_left(period, clock), diff)
        date = (sched or {}).get("gameDateEst", box.get("gameEt", ""))[:10]
        rotation = self._rotation(box, actions, date) if status == LIVE else None
        if rotation is not None:
            now_wp = rotation
        avpm = self._avpm()
        for key in ("homeTeam", "awayTeam"):  # the box score carries no records
            for k in ("wins", "losses"):
                box[key].setdefault(k, (sched or {}).get(key, {}).get(k))
        return {
            "id": box["gameId"],
            "status": status,
            "status_text": box["gameStatusText"].strip(),
            "start": box.get("gameTimeUTC"),
            "date": date,
            "arena": box.get("arena", {}).get("arenaName"),
            "period": period,
            "clock": clock,
            "actives": True,
            "home": {
                **_side(box["homeTeam"]),
                "strength": sh,
                "players": _players(box["homeTeam"], avpm),
                "stats": _team_stats(box["homeTeam"]),
            },  # fmt: skip
            "away": {
                **_side(box["awayTeam"]),
                "strength": sa,
                "players": _players(box["awayTeam"], avpm),
                "stats": _team_stats(box["awayTeam"]),
            },  # fmt: skip
            "wp": {
                **self._wp_block(diff, series),
                "now": _r(now_wp),
                "model": "rotation-turnover" if rotation is not None else "score-clock",
            },
            "plays": plays,
            "odds": self._odds(sched or box, date, status, actions),
        }

    def _wp_block(self, diff: float, series: list) -> dict:
        return {
            "now": _r(wp.pregame(diff)),
            "pregame": _r(wp.pregame(diff)),
            "diff": _r(diff, 2),
            "expected_margin": _r(wp.expected_margin(diff), 1),
            "series": series,
        }

    # --------------------------------------------------------------------- odds

    def _odds(self, g: dict, date: str, status: int | None, actions: list[dict]) -> dict:
        """Each market's home price now and its history on the game clock."""
        if not self.odds or not date:
            return {}
        h, a = g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"]
        name = g["homeTeam"]["teamName"]
        tip = _epoch(g.get("gameDateTimeUTC") or g.get("gameTimeUTC")) or self.now()
        times = [(e, t) for e, t in _action_times(actions)]
        end = times[-1][0] + 300 if status == FINAL and times else self.now()
        span = (int(tip - PREGAME_LINE_SECS), int(min(end, self.now())))
        ttl = FINAL_TTL if status == FINAL else MARKET_TTL
        out = {}
        sources = {
            "kalshi": lambda: markets.kalshi(a, h, date, *span),
            "polymarket": lambda: markets.polymarket(a, h, date, name, *span),
        }
        futures = {
            source: self._odds_pool.submit(self._cached, (source, g["gameId"], status), ttl, fetch)
            for source, fetch in sources.items()
        }  # both markets at once
        for source, future in futures.items():
            got = future.result()
            if got:
                history = _on_clock(got["history"], times)
                if status == LIVE and times and got["price"] is not None:
                    # Price histories trail the order book by minutes; end on the live price.
                    history = [x for x in history if x[0] < times[-1][1]]
                    history.append([round(times[-1][1], 1), round(got["price"], 4)])
                out[source] = {**got, "history": history}
        return out


# ----------------------------------------------------------------------- helpers


def _shift(date: str, days: int) -> str:
    return (dt.date.fromisoformat(date) + dt.timedelta(days=days)).isoformat()


def _side(t: dict) -> dict:
    return {
        "team": t["teamTricode"],
        "city": t.get("teamCity"),
        "name": t.get("teamName"),
        "score": t.get("score"),
        "wins": t.get("wins"),
        "losses": t.get("losses"),
        "periods": [p["score"] for p in t.get("periods", [])],
        "timeouts": t.get("timeoutsRemaining"),
        "bonus": t.get("inBonus") == "1",
    }


def _active(team: dict) -> set[int]:
    return {p["personId"] for p in team.get("players", []) if p.get("status") == "ACTIVE"}


def _players(team: dict, avpm: dict[int, float]) -> list[dict]:
    rows = []
    for p in team.get("players", []):
        s = p.get("statistics", {})
        rows.append(
            {
                "id": p["personId"],
                "name": p["name"],
                "pos": p.get("position", ""),
                "starter": p.get("starter") == "1",
                "on": p.get("oncourt") == "1",
                "played": p.get("played") == "1",
                "status": p.get("status"),
                "reason": _reason(p),
                "avpm": avpm.get(p["personId"]),
                "min": round(_clock(s.get("minutes")) / 60, 1),
                "pts": s.get("points", 0),
                "reb": s.get("reboundsTotal", 0),
                "oreb": s.get("reboundsOffensive", 0),
                "ast": s.get("assists", 0),
                "stl": s.get("steals", 0),
                "blk": s.get("blocks", 0),
                "tov": s.get("turnovers", 0),
                "pf": s.get("foulsPersonal", 0),
                "fgm": s.get("fieldGoalsMade", 0),
                "fga": s.get("fieldGoalsAttempted", 0),
                "fg3m": s.get("threePointersMade", 0),
                "fg3a": s.get("threePointersAttempted", 0),
                "ftm": s.get("freeThrowsMade", 0),
                "fta": s.get("freeThrowsAttempted", 0),
                "pm": s.get("plusMinusPoints", 0),
            }
        )
    return rows


def _reason(p: dict) -> str | None:
    if p.get("status") == "ACTIVE":
        return None
    text = p.get("notPlayingDescription") or p.get("notPlayingReason") or "Out"
    return text.replace("INACTIVE_", "").replace("_", " ").title()


TEAM_STATS = {
    "fgm": "fieldGoalsMade", "fga": "fieldGoalsAttempted", "fg3m": "threePointersMade",
    "fg3a": "threePointersAttempted", "ftm": "freeThrowsMade", "fta": "freeThrowsAttempted",
    "reb": "reboundsPersonal", "oreb": "reboundsOffensive", "ast": "assists", "stl": "steals",
    "blk": "blocks", "tov": "turnoversTotal", "pf": "foulsPersonal", "paint": "pointsInThePaint",
    "fast": "pointsFastBreak", "second": "pointsSecondChance", "off_tov": "pointsFromTurnovers",
    "bench": "benchPoints", "lead": "biggestLead", "run": "biggestScoringRun",
    "lead_changes": "leadChanges", "ties": "timesTied",
}  # fmt: skip


def _team_stats(team: dict) -> dict:
    s = team.get("statistics", {})
    return {k: s.get(v) for k, v in TEAM_STATS.items()}


def _timeline(actions: list[dict], diff: float, final: bool) -> tuple[list, list]:
    """(win probability series [[seconds, P(home), home pts, away pts], ...], plays).

    The series has a point wherever the score or period changes; each play carries the
    probability after it and how much it moved it."""
    series: list[list] = []
    plays: list[dict] = []
    prev_p, prev_score = wp.pregame(diff), (0, 0)
    series.append([0, _r(prev_p), 0, 0])
    for act in actions:
        period = act.get("period") or 1
        clock = _clock(act.get("clock"))
        t = round(wp.elapsed(period, clock), 1)
        sh, sa = int(act.get("scoreHome") or 0), int(act.get("scoreAway") or 0)
        p = wp.win_prob(sh - sa, wp.seconds_left(period, clock), diff)
        last = series[-1]
        if (sh, sa) != (last[2], last[3]) or act.get("actionType") == "period":
            series.append([t, _r(p), sh, sa])
        if act.get("description"):
            plays.append({
                "n": act.get("actionNumber"),
                "t": t,
                "period": period,
                "clock": clock,
                "team": act.get("teamTricode"),
                "type": act.get("actionType"),
                "desc": act["description"],
                "sh": sh,
                "sa": sa,
                "score": (sh, sa) != prev_score,
                "wp": _r(p),
                "swing": _r(p - prev_p),
            })  # fmt: skip
        prev_p, prev_score = p, (sh, sa)
    if final and series:
        last = series[-1]
        series.append([last[0], 1.0 if last[2] > last[3] else 0.0, last[2], last[3]])
    return series, plays


def _action_times(actions: list[dict]) -> list[tuple[float, float]]:
    """(epoch seconds, game seconds) for each action with a wall-clock time, in order."""
    out = []
    for act in actions:
        e = _epoch(act.get("timeActual"))
        if e is None:
            continue
        t = wp.elapsed(act.get("period") or 1, _clock(act.get("clock")))
        if out and e < out[-1][0]:
            continue  # out-of-order stamps (replay reviews): keep the clock moving forward
        out.append((e, t))
    return out


def _on_clock(history: list, times: list[tuple[float, float]]) -> list:
    """Market history [[epoch, price], ...] moved onto the game clock: before tip-off it
    is the last pregame price at 0; during the game, the clock at that moment."""
    if not history:
        return []
    if not times:
        return [[0, history[-1][1]]]
    epochs = [e for e, _ in times]
    out: list[list] = []
    pre = [p for e, p in history if e < epochs[0]]
    if pre:
        out.append([0, pre[-1]])
    for e, p in history:
        if e < epochs[0] or e > epochs[-1] + 120:
            continue
        t = times[bisect.bisect_right(epochs, e) - 1][1]
        if out and out[-1][1] == p:
            continue
        out.append([round(t, 1), p])
    return out
