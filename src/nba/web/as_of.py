"""The site's pages as they would have looked on the night of any past date.

The nightly build publishes today's pages (see ``build.py``). ``Snapshot`` builds the
same pages for an earlier date D from the database, on request: games played on D count,
later games don't.

* A player's rating as of D is the one he carried into his first game after D, or
  today's if he hasn't played since: AvPM is "going into his next game", and that is the
  first rating to have seen every game through D. (Its on/off half can also have seen
  other teams' games between D and that game, when he sat for a while.) So as of the
  latest night, every number matches the published pages.
* Teams are rated as ``build_teams`` rates this season, on the season D falls in, cut
  off at D: each player's minutes over his last five games available before then.
* A player page is his published page cut off at D: history, game log and seasons up to
  then (that season's line from the games so far, without its RAPM, which is fit on the
  whole season), and projections as of D.
"""

from __future__ import annotations

import re
import threading

import pandas as pd

from nba.algorithms.stats import STATS
from nba.data import store
from nba.data.seasons import format_season
from nba.web.build import (
    ACTIVE_DAYS,
    RAPM_CACHE_VERSION,
    ROTATION_MINUTES,
    SPARK_GAMES,
    _player_page,
    _r,
)
from nba.web.teams import _results_from_box, build_rotations, build_teams

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
RATING_COLS = (
    "avpm", "o_avpm", "d_avpm", "box_o", "box_d", "onoff_o", "onoff_d",
    "w_o", "w_d", "poss_off", "poss_def",
)  # fmt: skip


def parse_date(date: str) -> str:
    """``date`` as YYYY-MM-DD, or ValueError."""
    if not DATE.fullmatch(date or ""):
        raise ValueError("date must be YYYY-MM-DD")
    try:
        return str(pd.Timestamp(date).date())
    except ValueError:
        raise ValueError(f"no such date {date!r}") from None


class Snapshot:
    """Pages as of the night of ``date``: ``page("players.json")``, ``teams.json``,
    ``teams/{abbr}.json``, ``rotations/{abbr}.json``, ``players/{id}.json``. Each is
    built on first use and kept."""

    def __init__(self, conn, date: str):
        self.conn = conn
        self.date = parse_date(date)
        through, season = conn.execute(
            "SELECT max(game_date), arg_max(season, game_date) FROM box WHERE game_date <= ?",
            [self.date],
        ).fetchone()
        if through is None:
            raise LookupError(f"no games on or before {self.date}")
        self.through, self.season = through, int(season)
        self.label = format_season(self.season)
        self._pages: dict[str, object] = {}
        self._team_pages: tuple[list[dict], dict[str, dict]] | None = None
        self._lock = threading.Lock()
        self.current = self._current()

    # ----------------------------------------------------------------- reading
    def _read(self, sql: str, params: list | None = None) -> pd.DataFrame:
        return store.read(self.conn, sql, params)

    def _now_rows(self, where: str, params: list) -> pd.DataFrame:
        """Each player's rating going into his first game after D (or today's)."""
        return (
            self._read(
                f"""SELECT * FROM ratings WHERE date > ?::DATE AND {where}
                QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY date, is_today) = 1""",
                [self.date, *params],
            )
            .set_index("player_id")
            .drop(columns="team")
        )  # his team is the one he last played for

    def _current(self) -> pd.DataFrame:
        """Like ``players`` in the database: everyone who played in the year before D,
        with his rating, projections and team as of D."""
        since = str((pd.Timestamp(self.date) - pd.Timedelta(days=ACTIVE_DAYS)).date())
        active = self._read(
            """SELECT player_id, arg_max(name, game_date) AS name, arg_max(team, game_date) AS team,
                      max(game_date) AS last_game,
                      count(*) FILTER (WHERE season = ?) AS games_this_season
               FROM box WHERE game_date > ? AND game_date <= ? GROUP BY player_id""",
            [self.season, since, self.date],
        ).set_index("player_id")
        now = self._now_rows(
            "player_id IN (SELECT player_id FROM box WHERE game_date > ? AND game_date <= ?)",
            [since, self.date],
        )
        return self._as_current(active.join(now, how="inner"))

    def _as_current(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = rows[["name", "team", "last_game", "games_this_season", *RATING_COLS]].copy()
        for s in STATS:
            out[f"proj_{s.name}"] = rows[s.name]
        out["proj_minutes"] = rows["minutes"]
        out["games_this_season"] = out["games_this_season"].astype(int)
        out["as_of"] = self.date
        return out

    def page(self, name: str):
        """A page, or None if there is no such page as of D."""
        with self._lock:
            if name not in self._pages:
                self._pages[name] = self._build(name)
            return self._pages[name]

    def _build(self, name: str):
        if name == "players.json":
            return self._players()
        if name == "teams.json" or re.fullmatch(r"teams/[A-Z]{3}\.json", name):
            summary, pages = self._teams()
            return summary if name == "teams.json" else pages.get(name[6:9])
        if m := re.fullmatch(r"rotations/([A-Z]{3})\.json", name):
            return self._rotations(m[1])
        if m := re.fullmatch(r"players/(\d+)\.json", name):
            return self._player(int(m[1]))
        return None

    # ----------------------------------------------------------------- players
    def _rotation_pool(self) -> pd.DataFrame:
        c = self.current
        return c[(c["proj_minutes"] >= ROTATION_MINUTES) & (c["games_this_season"] >= 3)]

    def _players(self) -> list[dict]:
        c = self.current
        since = str((pd.Timestamp(self.date) - pd.Timedelta(days=ACTIVE_DAYS)).date())
        past = self._read(
            """SELECT player_id, date, avpm FROM ratings
               WHERE NOT is_today AND date > ?::DATE AND date <= ?::DATE
               ORDER BY player_id, date""",
            [since, self.date],
        )
        by_player = dict(tuple(past.groupby("player_id", sort=False)))
        month_ago = pd.Timestamp(self.date) - pd.Timedelta(days=30)
        rows = []
        for pid, row in c.iterrows():
            series = by_player.get(pid)
            avpms = [] if series is None else list(series["avpm"])
            # As of a month ago: the rating going into his first game after then.
            delta = None
            if series is not None and (series["date"] <= month_ago).any():
                later = series[series["date"] > month_ago]["avpm"]
                delta = float(row["avpm"] - (later.iloc[0] if len(later) else row["avpm"]))
            rows.append(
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
                    "spark": [_r(v) for v in [*avpms, row["avpm"]][-SPARK_GAMES:]],
                }
            )
        rows.sort(key=lambda p: -p["avpm"])
        return rows

    def _player(self, pid: int) -> dict | None:
        box = self._read(
            "SELECT * FROM box WHERE player_id = ? AND game_date <= ? ORDER BY game_date",
            [pid, self.date],
        )
        if box.empty:
            return None
        if pid in self.current.index:
            row = self.current.loc[pid]
        else:  # not active in the year before D: build his row the same way
            now = self._now_rows("player_id = ?", [pid])
            last = box.iloc[-1]
            info = pd.DataFrame(
                {"name": [last["name"]], "team": [last["team"]], "last_game": [last["game_date"]],
                 "games_this_season": [int((box["season"] == self.season).sum())]},
                index=pd.Index([pid], name="player_id"),
            )  # fmt: skip
            row = self._as_current(info.join(now, how="inner")).iloc[0]
        series = self._read(
            "SELECT * FROM ratings WHERE player_id = ? AND NOT is_today AND date <= ?::DATE "
            "ORDER BY date",
            [pid, self.date],
        )
        today = {c: row.get(c) for c in RATING_COLS} | {
            s.name: row[f"proj_{s.name}"] for s in STATS
        }
        today |= {"date": pd.Timestamp(self.date), "is_today": True, "team": row["team"]}
        today["return_stage"] = -1  # injury returns are shown for today only
        today["season"] = self.season
        series = pd.concat([series, pd.DataFrame([today])], ignore_index=True)
        pool = self._rotation_pool()
        percentiles = {s.name: pool[f"proj_{s.name}"].rank(pct=True).reindex([pid]) for s in STATS}
        league = {s.name: round(float(pool[f"proj_{s.name}"].median()), 3) for s in STATS}
        # A season's RAPM is fit on all of it, so only seasons over by D get theirs.
        over = self.season if self._season_over() else self.season - 1
        rapm = self._read(
            "SELECT season, rapm, poss FROM rapm WHERE id = ? AND version = ? AND season <= ?",
            [pid, RAPM_CACHE_VERSION, over],
        ) if store.has_table(self.conn, "rapm") else pd.DataFrame(columns=["season"])  # fmt: skip
        rapm_by = {
            (format_season(int(r.season)), pid): {"rapm": r.rapm, "poss": r.poss}
            for r in rapm.itertuples()
        }
        page = _player_page(pid, row, series, box, percentiles, league, rapm_by)
        return {**page, "date": self.date}

    def _season_over(self) -> bool:
        """Whether D's season had played its last game by D."""
        (left, after) = self.conn.execute(
            "SELECT count(*) FILTER (WHERE season = ? AND game_date > ?), "
            "count(*) FILTER (WHERE season > ?) FROM box",
            [self.season, self.date, self.season],
        ).fetchone()
        return left == 0 and after > 0

    # ------------------------------------------------------------------- teams
    def _season(self, table: str, cols: str = "*") -> pd.DataFrame:
        """One of this season's tables through D (read when needed, not kept)."""
        return self._read(
            f"SELECT {cols} FROM {table} WHERE season = ? AND game_date <= ?",
            [self.season, self.date],
        )

    def _results(self) -> pd.DataFrame:
        """Final scores through D, or none (build_teams then sums the box scores)."""
        if not store.has_table(self.conn, "results"):
            return pd.DataFrame()
        return self._season("results").drop(columns=["season", "season_type"], errors="ignore")

    def _teams(self) -> tuple[list[dict], dict[str, dict]]:
        if self._team_pages is None:
            box, stints = self._season("box"), self._season("stints")
            dnps = None
            if store.has_table(self.conn, "dnps"):
                dnps = self._read("SELECT * FROM dnps WHERE season = ?", [self.season])
                dnps = dnps[dnps["game_id"].isin(set(box["game_id"]))]
            roster = self.current[self.current.index.isin(box["player_id"])]
            summary, pages = build_teams(roster, box, stints, self._results(), dnps)
            extra = {"season": self.label, "date": self.date, "rotations": self._has_shifts()}
            self._team_pages = summary, {t: {**p, **extra} for t, p in pages.items()}
        return self._team_pages

    def _has_shifts(self) -> bool:
        if not store.has_table(self.conn, "shifts"):
            return False
        (n,) = self.conn.execute(
            "SELECT count(*) FROM shifts WHERE season = ?", [self.season]
        ).fetchone()
        return n > 0

    def _rotations(self, team: str) -> dict | None:
        if not self._has_shifts():
            return None
        box = self._season("box", "game_id, game_date, player_id, name, team, home, pts")
        shifts = self._read(
            "SELECT * FROM shifts WHERE season = ? AND team = ?", [self.season, team]
        )
        shifts = shifts[shifts["game_id"].isin(set(box["game_id"]))]
        names = box.groupby("player_id")["name"].last()
        results = self._results()
        if results.empty:
            results = _results_from_box(box)
        return build_rotations(shifts, results, names, team)
