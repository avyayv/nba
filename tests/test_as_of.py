"""The site as of a past night: only games through that night count."""

import pandas as pd
import pytest
from test_teams import DATES, season

from nba.algorithms.stats import STATS
from nba.api.queries import Store
from nba.api.server import dispatch
from nba.data import store as store_db
from nba.data.clips import ClipCatalog
from nba.web.as_of import RATING_COLS
from nba.web.build import BOX_LOG_COLS

TODAY = "2026-11-08"


@pytest.fixture
def store(tmp_path):
    """test_teams' six AAA-BBB games (11-01 to 11-06) in a database. Each player's rating
    going into his nth game is n, and today's is 10."""
    _, box, stints, results = season()
    box = box.assign(
        season=2027, season_type="regular", opp=box["team"].map({"AAA": "BBB", "BBB": "AAA"})
    )
    for col in [*BOX_LOG_COLS, "def_poss", "pfd"]:
        if col not in box:
            box[col] = 0
    stints = stints.assign(
        game_id=[f"g{i % 3 + 1}" for i in range(len(stints))],
        game_date=[DATES[i % 3] for i in range(len(stints))],
    )
    rows = []
    for pid, games in box.sort_values("game_date").groupby("player_id"):
        for n, g in enumerate(games.itertuples(), start=1):
            rows.append({"player_id": pid, "date": g.game_date, "is_today": False, "avpm": float(n),
                         "game_id": g.game_id, "team": g.team})  # fmt: skip
        rows.append({"player_id": pid, "date": TODAY, "is_today": True, "avpm": 10.0,
                     "game_id": None, "team": games["team"].iloc[-1]})  # fmt: skip
    ratings = pd.DataFrame(rows).assign(date=lambda d: pd.to_datetime(d["date"]), season=2027)
    for col in RATING_COLS[1:]:
        ratings[col] = ratings["avpm"] / 2
    for s in STATS:
        ratings[s.name] = 30.0 if s.name == "minutes" else 1.0
    db = tmp_path / "nba.duckdb"
    with store_db.writer(db) as conn:
        store_db.replace(conn, "box", box)
        store_db.replace(conn, "stints", stints)
        store_db.replace(conn, "results", results.assign(season=2027, season_type="regular"))
        store_db.replace(conn, "ratings", ratings)
        store_db.write_pages(conn, {
            "meta.json": {"season": "2026-27", "through": "2026-11-06", "team_seasons": ["2026-27"]},
            "players.json": [], "teams.json": [{"team": "AAA", "net": 1.0}],
        })  # fmt: skip
    return Store(store_db.Reader(db), ClipCatalog(tmp_path / "clips.sqlite3"))


def get(store, path, **params):
    return dispatch(store, path, {k: [str(v)] for k, v in params.items()})


def test_pages_as_of_a_night(store):
    status, teams = get(store, "/api/teams", date="2026-11-03")
    assert status == 200 and teams["season"] == "2026-27"
    aaa = get(store, "/api/teams/AAA", date="2026-11-03")[1]
    assert (aaa["record"]["w"], aaa["record"]["l"]) == (3, 0) and len(aaa["games"]) == 3
    assert 4 not in {r["id"] for r in aaa["rotation"]}  # traded in before game 5
    # Player 1 played games 1-3 by then; his rating is the one he took into game 4.
    players = {
        p["id"]: p for p in get(store, "/api/players", scope="all", date="2026-11-03")[1]["rows"]
    }
    assert (
        players[1]["avpm"] == 4.0 and players[1]["gp"] == 3 and players[1]["last"] == "2026-11-03"
    )
    page = get(store, "/api/players/1", date="2026-11-03")[1]
    assert page["now"]["avpm"] == 4.0 and len(page["games"]) == 3
    assert page["history"]["date"][-1] == "2026-11-03"
    assert page["seasons"][0]["gp"] == 3 and page["seasons"][0]["rapm"] is None
    # After his last game, it's today's.
    assert get(store, "/api/players/1", date="2026-11-05")[1]["now"]["avpm"] == 6.0


def test_the_latest_night_or_later_is_the_published_build(store):
    for date in ("2026-11-06", "2027-01-01"):
        assert get(store, "/api/teams", date=date)[1]["rows"] == [
            {"rank": 1, "team": "AAA", "name": "AAA", "net": 1.0,
             **dict.fromkeys(("o", "d", "wins", "proj", "w", "l", "last10", "streak", "actual_net"))}
        ]  # fmt: skip
    assert store.load("on/2026-11-03/players/1.json")["date"] == "2026-11-03"


def test_bad_dates(store):
    assert get(store, "/api/teams", date="yesterday")[0] == 400
    assert get(store, "/api/teams", date="2026-02-30")[0] == 400
    assert get(store, "/api/teams", date="2025-01-01")[0] == 404  # before any game
    assert get(store, "/api/teams", date="2026-11-03", season="2026-27")[0] == 400
    assert get(store, "/api/players/4", date="2026-11-03")[0] == 404  # hadn't played yet
