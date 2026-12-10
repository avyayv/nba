"""The database: one DuckDB file with everything derived from the NBA's data.

Raw NBA responses stay as files (``data/nba/``): they are the untouched record of what
the NBA sent, downloaded once. Everything built from them lives here:

    seasons_parsed  which seasons are parsed, with which parser, and the games excluded
    events          every play with both lineups, points and possession credit
    box             every player-game box score line, with on-court possessions
    results         every game's final score and team turnovers (from 2026-27 on; see the
                    ``games`` view)
    shifts          every stretch a player spent on the floor (from 2026-27 on)
    dnps            who didn't play in each game, and why (from 2026-27 on)
    shots           every player-game's field goals by zone (rim, 4-9 ft, 10 ft to the arc,
                    three), made and attempted, and his assisted makes
    onoff           on/off RAPM as of each game date
    bios            every player since 2003-04: height, weight, birth date, draft
    draft           every pick of every draft, with the team that made it
    awards          every award a player won
    transactions    every signing, trade, waiver and release the NBA has logged
    rapm            each season's RAPM leaderboard
    -- written by each publish:
    players         today's ratings and projected box score for every active player
    ratings         every player's AvPM and projections going into every game
    player_seasons  per-season averages, AvPM and RAPM
    teams           team ratings, records and projections
    team_rotation   each team's rotation: minutes, contribution, on/off
    lineups         each team's most-used five-man units
    stints          lineup-vs-lineup possessions and points, every game
    pages           the JSON documents the website and API serve
    meta            when it was built and what it covers
    games (view)    every game's final score, from ``results`` or summed from ``box``

Only one process writes, once a night (and once a year for the refit). A writer works on
a copy and swaps it in when it's done, so readers never see a half-written database and
a failed run leaves the last good one in place.
"""

from __future__ import annotations

import fcntl
import gzip
import json
import logging
import os
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_PATH = Path("data/nba.duckdb")
# Readers get a sandbox: read-only, no files, no network, bounded memory. The file is
# attached first, so external access is cut and the configuration locked after.
READ_CONFIG = {"memory_limit": "256MB", "threads": 2}
READ_SANDBOX = ("SET enable_external_access = false", "SET lock_configuration = true")
READ_CATALOG = "nba"


@contextmanager
def writer(path: Path = DEFAULT_PATH) -> Iterator[duckdb.DuckDBPyConnection]:
    """A read-write connection to a copy of the database, swapped in on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    building = path.with_name(path.name + ".building")
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one writer at a time
        for leftover in (building, building.with_name(building.name + ".wal")):
            leftover.unlink(missing_ok=True)
        conn = duckdb.connect(str(building), config={"memory_limit": "2GB"})
        try:
            if path.exists():
                # Copying table by table (not the file) also drops space freed by deletes.
                conn.execute(f"ATTACH '{path}' AS previous (READ_ONLY)").fetchall()
                conn.execute(f"COPY FROM DATABASE previous TO {_catalog(building)}").fetchall()
                conn.execute("DETACH previous").fetchall()
            _create_views(conn)
            yield conn
            _create_views(conn)
            conn.execute("CHECKPOINT")
            conn.close()
            os.replace(building, path)
        except BaseException:
            conn.close()
            building.unlink(missing_ok=True)
            raise


def _catalog(path: Path) -> str:
    """DuckDB names a database file's catalog after the file, minus its extension."""
    return '"' + path.name.split(".")[0] + '"'


class Reader:
    """Read-only access for the API. Reopens when a writer swaps in a new file."""

    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)
        self._db = None
        self._stamp = None
        self._lock = threading.Lock()

    def cursor(self) -> duckdb.DuckDBPyConnection:
        """A connection for one request (safe to use from its own thread)."""
        with self._lock:
            try:
                st = self.path.stat()
            except FileNotFoundError:
                raise LookupError(f"no database at {self.path} yet") from None
            stamp = (st.st_ino, st.st_mtime_ns)
            if stamp != self._stamp:
                # The old connection is dropped, not closed: requests in flight finish on it.
                self._db = _open_read_only(self.path)
                self._stamp = stamp
            cur = self._db.cursor()
            cur.execute(f"USE {READ_CATALOG}")
            return cur

    @property
    def version(self) -> tuple | None:
        return self._stamp


def _open_read_only(path: Path) -> duckdb.DuckDBPyConnection:
    """A new in-memory database with ``path`` attached read-only. Not
    ``duckdb.connect(path)``: that hands back the instance this process already has open
    for the path, still reading the file the writer has since replaced, so the API kept
    serving the old build until it restarted."""
    db = duckdb.connect(":memory:", config=READ_CONFIG)
    db.execute(f"ATTACH '{path}' AS {READ_CATALOG} (READ_ONLY)")
    for statement in READ_SANDBOX:
        db.execute(statement)
    return db


# ------------------------------------------------------------------------- tables


def has_table(conn, name: str) -> bool:
    return bool(
        conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchall()[0][0]  # fetchall, not fetchone: DuckDB wants every result finished
    )


def replace(conn, table: str, df: pd.DataFrame, where: str = "", params: list | None = None):
    """Replace the rows matching ``where`` (all rows when empty) with ``df``."""
    if has_table(conn, table):
        conn.execute(f"DELETE FROM {table}" + (f" WHERE {where}" if where else ""), params or [])
    append(conn, table, df)


def append(conn, table: str, df: pd.DataFrame) -> None:
    """Insert by column name, creating the table or adding new columns as needed."""
    if df is None or not len(df.columns):
        return
    conn.register("_incoming", df)
    try:
        if not has_table(conn, table):
            conn.execute(f"CREATE TABLE {table} AS SELECT * FROM _incoming")
            return
        have = {r[0] for r in conn.execute(f"DESCRIBE {table}").fetchall()}
        kinds = {r[0]: r[1] for r in conn.execute("DESCRIBE _incoming").fetchall()}
        for col in df.columns:
            if col not in have:
                conn.execute(f'ALTER TABLE {table} ADD COLUMN "{col}" {kinds[col]}')
        if len(df):
            conn.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _incoming")
    finally:
        conn.unregister("_incoming")


def read(conn, sql: str, params: list | None = None) -> pd.DataFrame:
    return conn.execute(sql, params or []).df()


# -------------------------------------------------------------------------- pages


def write_pages(conn, pages: dict[str, object]) -> None:
    """Replace every page: path -> JSON-able value, stored gzipped."""
    rows = [(path, gzip.compress(_dumps(value), 6)) for path, value in pages.items()]
    conn.execute("CREATE OR REPLACE TABLE pages (path VARCHAR PRIMARY KEY, body BLOB)")
    conn.executemany("INSERT INTO pages VALUES (?, ?)", rows)


def _dumps(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def page_bytes(conn, path: str) -> bytes | None:
    """One page, gzipped."""
    rows = conn.execute("SELECT body FROM pages WHERE path = ?", [path]).fetchall()
    return bytes(rows[0][0]) if rows else None


def write_meta(conn, meta: dict) -> None:
    conn.execute("CREATE OR REPLACE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
    conn.executemany(
        "INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()]
    )


# -------------------------------------------------------------------------- views


def _create_views(conn) -> None:
    """``games``: final scores from ``results``, or summed from ``box`` for seasons
    parsed before results were kept."""
    if not has_table(conn, "box"):
        return
    need = {"game_id", "season", "game_date", "team", "home", "pts"}
    if not need <= {r[0] for r in conn.execute("DESCRIBE box").fetchall()}:
        return
    from_results = (
        """SELECT game_id, season, game_date, home, away, home_pts, away_pts FROM results
           UNION ALL """
        if has_table(conn, "results")
        else ""
    )
    skip = "WHERE game_id NOT IN (SELECT game_id FROM results)" if from_results else ""
    conn.execute(
        f"""CREATE OR REPLACE VIEW games AS
        {from_results}
        SELECT game_id, any_value(season) AS season, any_value(game_date) AS game_date,
               max(CASE WHEN home THEN team END) AS home,
               max(CASE WHEN NOT home THEN team END) AS away,
               sum(CASE WHEN home THEN pts ELSE 0 END) AS home_pts,
               sum(CASE WHEN NOT home THEN pts ELSE 0 END) AS away_pts
        FROM box {skip} GROUP BY game_id"""
    )


# ---------------------------------------------------------------- one-time import


def import_file_caches(conn, cache_dir: Path, versions: dict[int, str]) -> None:
    """Bring in the Parquet/JSON caches kept before the database, so nothing is re-parsed
    or refit. ``versions``: season -> the parser version its cache must have."""
    from nba.data.seasons import save_parsed  # avoids an import cycle

    parsed = Path(cache_dir) / "parsed"
    for d in sorted(parsed.glob("*_v*")) if parsed.exists() else []:
        m = re.fullmatch(r"(\w+?)_(\d{4})_v(.+)", d.name)
        if not m or not (d / "report.json").exists():
            continue
        season_type, season, version = m[1], int(m[2]), m[3]
        if versions.get(season) != version:
            continue
        report = json.loads((d / "report.json").read_text())
        tables = {
            name: pd.read_parquet(d / f"{name}.parquet")
            for name in ("events", "box", "results", "shifts")
            if (d / f"{name}.parquet").exists()
        }
        save_parsed(conn, season, season_type, version, True, report, tables)
        log.info("imported parsed %s %s", season_type, season)

    onoff = Path(cache_dir) / "onoff"
    for f in sorted(onoff.glob("onoff_*_from*.parquet")) if onoff.exists() else []:
        df = pd.read_parquet(f).assign(key=f.stem.removeprefix("onoff_"))
        append(conn, "onoff", df)
        log.info("imported on/off snapshots %s", f.stem)

    rapm = Path(cache_dir) / "rapm"
    for f in sorted(rapm.glob("*_v*.json")) if rapm.exists() else []:
        season, version = (int(x) for x in re.fullmatch(r"(\d{4})_v(\d+)", f.stem).groups())
        table = json.loads(f.read_text())
        rows = pd.DataFrame(table["rows"]).assign(
            season=season, rank=range(1, len(table["rows"]) + 1), alpha=table["alpha"],
            version=version,
        )  # fmt: skip
        replace(conn, "rapm", rows, "season = ?", [season])
        log.info("imported RAPM %s", season)
