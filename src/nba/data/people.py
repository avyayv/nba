"""Who the players are: bios, the draft, awards and transactions, from the NBA's own records.

Four stats.nba.com documents, cached under ``data/nba/people/`` like the games:

    playerindex       every player in NBA history: height, weight, position, college,
                      country, jersey, team, draft year/round/pick, first and last season
    commonplayerinfo  one player's birth date (one request each, fetched once)
    drafthistory      every pick of every draft, with the team that made it
    playerawards      one player's awards: MVP, All-NBA, All-Defensive, All-Star, monthly
                      and weekly honors (one request each)
    NBA_Player_Movement  every signing, trade, waiver and release the NBA has logged

stats.nba.com's API drops connections from cloud servers, as it does for the old games,
so ``avpm people`` runs from a home connection and the cache is copied to the server.
Every publish refreshes the transactions (``fetch_movement``: a static file the server
can reach) and rebuilds the tables from whatever is cached (``build_tables``).

Tables (``write_tables``):

    bios          one row per player since 2003-04: height (inches), weight (lb), birth
                  date, position, college, country, draft year/round/pick/team
    draft         every pick since 1947: year, round, pick, overall, team, player, school
    awards        one row per award a player won
    transactions  one row per logged move: date, type, team, player, the NBA's description
    contracts     salaries, from Basketball-Reference (see ``contracts.py``)
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from nba.data import store
from nba.data.client import STATS, NBAClient, _read, _write
from nba.data.contracts import contract_table

log = logging.getLogger(__name__)

FIRST_SEASON_YEAR = 2003  # players whose careers reach 2003-04, the site's first season
MOVEMENT_URL = "https://stats.nba.com/js/data/playermovement/NBA_Player_Movement.json"

BIO_COLUMNS = [
    "player_id", "name", "birth_date", "height_in", "weight_lb", "position", "college",
    "country", "jersey", "team", "from_year", "to_year", "draft_year", "draft_round",
    "draft_pick", "draft_team",
]  # fmt: skip
DRAFT_COLUMNS = [
    "year", "round", "round_pick", "overall", "team", "player_id", "name", "organization",
    "organization_type",
]  # fmt: skip
AWARD_COLUMNS = [
    "player_id", "season", "award", "team_number", "conference", "month", "week", "team",
    "kind",
]  # fmt: skip
TRANSACTION_COLUMNS = ["date", "kind", "team_id", "team", "player_id", "description"]


def _dir(cache_dir: Path) -> Path:
    return Path(cache_dir) / "people"


def _rows(doc: dict, index: int = 0) -> pd.DataFrame:
    """A stats.nba.com result set as a table."""
    rs = doc["resultSets"][index]
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


# ---------------------------------------------------------------------------- fetching


def fetch(client: NBAClient, refresh_awards: bool = True) -> dict[str, int]:
    """Download everything that's missing (and the league-wide documents, which change).

    Birth dates are fetched once per player. Awards are fetched once per player, and
    again for players still active when ``refresh_awards`` (they can win more)."""
    if client.offline:
        raise RuntimeError("people: fetching needs the network (stats.nba.com)")
    root = _dir(client.cache_dir)
    league = {
        "playerindex": f"{STATS}/playerindex?LeagueID=00&Season={_current_season_label()}"
        "&Historical=1",
        "drafthistory": f"{STATS}/drafthistory?LeagueID=00",
        "movement": MOVEMENT_URL,
    }
    for name, url in league.items():
        doc = client._get(url)
        if doc is None:
            raise RuntimeError(f"people: {url} answered nothing")
        _write(root / f"{name}.json.gz", doc)
    index = _read(root / "playerindex.json.gz")

    players = _rows(index)
    players = players[pd.to_numeric(players["TO_YEAR"], errors="coerce") >= FIRST_SEASON_YEAR]
    active = set(players.loc[players["ROSTER_STATUS"] == 1, "PERSON_ID"])
    counts = {"players": len(players), "info": 0, "awards": 0}
    for pid in players["PERSON_ID"]:
        info = root / "info" / f"{pid}.json.gz"
        if not info.exists():
            doc = client._get(f"{STATS}/commonplayerinfo?PlayerID={pid}")
            if doc is not None:
                _write(info, doc)
                counts["info"] += 1
        awards = root / "awards" / f"{pid}.json.gz"
        if not awards.exists() or (refresh_awards and pid in active):
            doc = client._get(f"{STATS}/playerawards?PlayerID={pid}")
            if doc is not None:
                _write(awards, doc)
                counts["awards"] += 1
    log.info("people: %s", counts)
    return counts


def fetch_movement(client: NBAClient) -> bool:
    """Tonight's transactions. The player-movement log is a static file that, unlike the
    stats API, answers servers, so every publish refreshes it; a failure keeps the last."""
    try:
        doc = client._get(MOVEMENT_URL)
        if not doc or "NBA_Player_Movement" not in doc:
            raise ValueError("no player-movement rows")
    except Exception as exc:  # noqa: BLE001 - any failure keeps the last copy
        log.warning("people: %s: %s; keeping the last copy", MOVEMENT_URL, exc)
        return False
    _write(_dir(client.cache_dir) / "movement.json.gz", doc)
    return True


def _current_season_label() -> str:
    from nba.data.seasons import current_season, format_season

    return format_season(current_season())


# ---------------------------------------------------------------------------- building


def build_tables(cache_dir: Path) -> dict[str, pd.DataFrame]:
    """The tables from the cache; a table whose documents aren't cached is left out."""
    root = _dir(cache_dir)
    out: dict[str, pd.DataFrame] = {}
    draft = None
    if (root / "drafthistory.json.gz").exists():
        draft = draft_table(_read(root / "drafthistory.json.gz"))
        out["draft"] = draft
    if (root / "playerindex.json.gz").exists():
        births = {
            int(f.name.split(".")[0]): _birth_date(_read(f))
            for f in (root / "info").glob("*.json.gz")
        }  # fmt: skip
        out["bios"] = bio_table(_read(root / "playerindex.json.gz"), births, draft)
    award_files = sorted((root / "awards").glob("*.json.gz"))
    if award_files:
        out["awards"] = award_table(_read(f) for f in award_files)
    contracts = contract_table(cache_dir, out.get("bios"))
    if contracts is not None:
        out["contracts"] = contracts
    if (root / "movement.json.gz").exists():
        teams = {}
        if (root / "playerindex.json.gz").exists():
            idx = _rows(_read(root / "playerindex.json.gz"))
            teams = dict(zip(idx["TEAM_ID"], idx["TEAM_ABBREVIATION"], strict=True))
        out["transactions"] = transaction_table(_read(root / "movement.json.gz"), teams)
    return out


def write_tables(conn, cache_dir: Path) -> list[str]:
    """Replace the people tables with what the cache holds. Returns the tables written."""
    tables = build_tables(cache_dir)
    for name, df in tables.items():
        store.replace(conn, name, df)
    return list(tables)


def height_inches(text: str | None) -> int | None:
    """'7-1' -> 85."""
    if not text or "-" not in str(text):
        return None
    feet, _, inches = str(text).partition("-")
    try:
        return int(feet) * 12 + int(inches)
    except ValueError:
        return None


def _num(value) -> float | None:
    v = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(v) else v


def _birth_date(doc: dict) -> str | None:
    info = _rows(doc)
    if info.empty or not info.iloc[0].get("BIRTHDATE"):
        return None
    return str(info.iloc[0]["BIRTHDATE"])[:10]


def bio_table(
    index: dict, births: dict[int, str | None], draft: pd.DataFrame | None
) -> pd.DataFrame:
    p = _rows(index)
    p = p[pd.to_numeric(p["TO_YEAR"], errors="coerce") >= FIRST_SEASON_YEAR]
    # The team that made the pick (the index only gives the year, round and number).
    picked = (
        draft.drop_duplicates("player_id").set_index("player_id")["team"]
        if draft is not None and len(draft)
        else pd.Series(dtype=object)
    )
    rows = []
    for r in p.itertuples(index=False):
        pid = int(r.PERSON_ID)
        drafted = _num(r.DRAFT_YEAR) is not None
        rows.append(
            {
                "player_id": pid,
                "name": f"{r.PLAYER_FIRST_NAME} {r.PLAYER_LAST_NAME}".strip(),
                "birth_date": births.get(pid),
                "height_in": height_inches(r.HEIGHT),
                "weight_lb": _num(r.WEIGHT),
                "position": r.POSITION or None,
                "college": r.COLLEGE or None,
                "country": r.COUNTRY or None,
                "jersey": r.JERSEY_NUMBER or None,
                "team": r.TEAM_ABBREVIATION or None,
                "from_year": _num(r.FROM_YEAR),
                "to_year": _num(r.TO_YEAR),
                "draft_year": _num(r.DRAFT_YEAR),
                "draft_round": _num(r.DRAFT_ROUND) if drafted else None,
                "draft_pick": _num(r.DRAFT_NUMBER) if drafted else None,
                "draft_team": picked.get(pid) if drafted else None,
            }
        )
    return pd.DataFrame(rows, columns=BIO_COLUMNS).astype(
        {c: "Int64" for c in ("weight_lb", "height_in", "from_year", "to_year", "draft_year",
                              "draft_round", "draft_pick")}
    )  # fmt: skip


def draft_table(doc: dict) -> pd.DataFrame:
    d = _rows(doc)
    d = d[d["DRAFT_TYPE"] == "Draft"]
    return pd.DataFrame(
        {
            "year": pd.to_numeric(d["SEASON"]).astype("Int64"),
            "round": d["ROUND_NUMBER"].astype("Int64"),
            "round_pick": d["ROUND_PICK"].astype("Int64"),
            "overall": d["OVERALL_PICK"].astype("Int64"),
            "team": d["TEAM_ABBREVIATION"],
            "player_id": d["PERSON_ID"].astype("Int64"),
            "name": d["PLAYER_NAME"],
            "organization": d["ORGANIZATION"],
            "organization_type": d["ORGANIZATION_TYPE"],
        },
        columns=DRAFT_COLUMNS,
    ).reset_index(drop=True)


def award_table(docs: Iterable[dict]) -> pd.DataFrame:
    parts = [_rows(doc) for doc in docs]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=AWARD_COLUMNS)
    a = pd.concat(parts, ignore_index=True)
    return pd.DataFrame(
        {
            "player_id": a["PERSON_ID"].astype("Int64"),
            "season": a["SEASON"],
            "award": a["DESCRIPTION"],
            "team_number": pd.to_numeric(a["ALL_NBA_TEAM_NUMBER"], errors="coerce").astype("Int64"),
            "conference": a["CONFERENCE"].replace("", None),
            "month": a["MONTH"],
            "week": a["WEEK"],
            "team": a["TEAM"],
            "kind": a["TYPE"],
        },
        columns=AWARD_COLUMNS,
    )


def transaction_table(doc: dict, teams: dict | None = None) -> pd.DataFrame:
    """``teams``: team id -> abbreviation (the feed gives only the team's id and slug)."""
    t = pd.DataFrame(doc["NBA_Player_Movement"]["rows"])
    team_id = pd.to_numeric(t["TEAM_ID"], errors="coerce").astype("Int64")
    return pd.DataFrame(
        {
            "date": t["TRANSACTION_DATE"].str[:10],
            "kind": t["Transaction_Type"],
            "team_id": team_id,
            "team": team_id.map(lambda i: (teams or {}).get(i) if pd.notna(i) else None),
            "player_id": pd.to_numeric(t["PLAYER_ID"], errors="coerce").astype("Int64"),
            "description": t["TRANSACTION_DESCRIPTION"],
        },
        columns=TRANSACTION_COLUMNS,
    ).sort_values(["date", "team"], ignore_index=True)
