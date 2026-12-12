"""The read API's contract: what agents and the CLI can rely on."""

import json

import pandas as pd
import pytest
from test_teams import season

from nba.api.queries import Store
from nba.api.server import ENDPOINTS, dispatch
from nba.cli.nba import main as nba_cli
from nba.data import store as store_db
from nba.data.clips import ClipCatalog
from nba.web.teams import build_rotations, build_teams


def _player(pid, name, team, avpm, gp=10, minutes=30.0):
    return {"id": pid, "name": name, "team": team, "avpm": avpm, "o": avpm / 2, "d": avpm / 2,
            "box": 1.0, "onoff": 2.0, "wo": 0.5, "wd": 0.5, "min": minutes, "gp": gp,
            "last": "2026-11-20", "d30": 0.5, "spark": [avpm - 1, avpm]}  # fmt: skip


def _page(p):
    now = {"avpm": p["avpm"], "o": p["o"], "d": p["d"], "box_o": 1, "box_d": 1, "onoff_o": 1,
           "onoff_d": 1, "wo": 0.5, "wd": 0.5, "poss": 5000, "gp": p["gp"]}  # fmt: skip
    now["fmv"] = p["fmv"]
    game = {"date": "2026-11-20", "season": 2027, "opp": "BOS", "home": True, "min": 30, "pts": 20, "fg2m": 5,
            "fg2a": 9, "fg3m": 2, "fg3a": 5, "ftm": 4, "fta": 4, "oreb": 1, "dreb": 6, "ast": 3,
            "stl": 1, "blk": 1, "tov": 2, "pf": 2, "plus_minus": 5, "avpm": p["avpm"]}  # fmt: skip
    return {"id": p["id"], "name": p["name"], "team": p["team"], "now": now,
            "series": {"date": ["2026-11-20"], "season": [2027], "team": [p["team"]],
                       "avpm": [p["avpm"]], "o": [p["o"]], "d": [p["d"]], "box": [1], "onoff": [2]},
            "proj": {"pts": {"now": 0.25, "pctile": 80.0, "league": 0.21, "hist": []}},
            "games": [game] * 3}  # fmt: skip


def _clip(cid, title, date, kind, team, player, seconds, expires=""):
    return {"id": cid, "title": title, "description": title, "published": f"{date}T20:00:00Z",
            "gameDate": date, "kind": kind, "duration": seconds, "expires": expires,
            "teams": [{"id": "1", "name": team, "abbr": team}], "players": [{"id": "9", "name": player}],
            "matchup": "GSW at LAL", "video": "https://example.org/v.mp4",
            "thumbnail": "https://example.org/t.jpg", "sourceUrl": "https://example.org", "source": "ESPN"}  # fmt: skip


@pytest.fixture
def store(tmp_path):
    players = [
        _player(1, "Nikola Jokić", "DEN", 7.5),
        _player(2, "Jalen Williams", "OKC", 3.0),
        _player(3, "Jaylin Williams", "OKC", -1.0),
        _player(4, "Deep Bench", "DEN", 9.0, gp=2, minutes=4.0),  # not a rotation player
    ]
    for p in players:
        p["salary"] = {1: 40_000_000, 3: 2_000_000}.get(p["id"])
        p["fmv"] = p["id"] * 1_000_000
    data = tmp_path / "site" / "data"
    (data / "players").mkdir(parents=True)
    (data / "players.json").write_text(json.dumps(players))
    for p in players:
        (data / "players" / f"{p['id']}.json").write_text(json.dumps(_page(p)))
    roster = [{"id": 1, "name": "Nikola Jokić", "min": 34, "avpm": 7.5, "impact": 1.1}]
    (data / "teams.json").write_text(json.dumps([
        {"team": "DEN", "o": 2.0, "d": 1.0, "net": 3.0, "wins": 49.0, "roster": roster},
        {"team": "OKC", "o": 1.0, "d": 1.0, "net": 2.0, "wins": 46.0, "roster": []},
    ]))  # fmt: skip
    (data / "teams").mkdir()
    pages = build_teams(*season())[1]
    (data / "teams" / "DEN.json").write_text(json.dumps(pages["AAA"]))
    (data / "teams" / "OKC.json").write_text(json.dumps(pages["BBB"]))
    # A past season, rated over the whole season.
    past_summary, past_pages = build_teams(*season(), whole_season=True)
    (data / "teams" / "2005-06.json").write_text(
        json.dumps([{**t, "team": {"AAA": "SEA", "BBB": "NJN"}[t["team"]]} for t in past_summary])
    )
    (data / "teams" / "2005-06").mkdir()
    (data / "teams" / "2005-06" / "SEA.json").write_text(
        json.dumps({**past_pages["AAA"], "team": "SEA"})
    )
    shifts = pd.DataFrame(
        [("g1", "DEN", 1, 0.0, 600.0, 4), ("g1", "DEN", 1, 900.0, 2880.0, -1)],
        columns=["game_id", "team", "player_id", "start", "end", "pm"],
    )
    results = pd.DataFrame([("g1", "2026-11-20", "DEN", "BOS", 110, 107)],
                           columns=["game_id", "game_date", "home", "away", "home_pts", "away_pts"])  # fmt: skip
    (data / "rotations").mkdir()
    rotations = build_rotations(shifts, results, pd.Series({1: "Nikola Jokić"}), "DEN")
    (data / "rotations" / "DEN.json").write_text(json.dumps(rotations))
    rows = [
        {"id": 2, "name": "Jalen Williams", "team": "OKC", "poss": 900, "o": 1, "d": 1, "rapm": 2}
    ]
    (data / "rapm.json").write_text(json.dumps({"2026-27": {"alpha": 2000, "rows": rows}}))
    (data / "meta.json").write_text(json.dumps({
        "built": "2026-11-26T08:00:00+00:00", "as_of": "2026-11-26", "through": "2026-11-25",
        "season": "2026-27", "team_seasons": ["2026-27", "2005-06"], "games": 200, "players": 4, "league": {}, "stats": [],
        "report": {"projection_rmse": {}, "box_avpm": {}, "onoff_alpha": 1000}}))  # fmt: skip

    clips = ClipCatalog(tmp_path / "clips.sqlite3")
    clips.store([
        _clip("1", "Nikola Jokic throws down", "2026-11-11", "Dunks", "DEN", "Nikola Jokic", 30),
        _clip("2", "Jokic makes a three", "2026-11-12", "Three-Pointers", "DEN", "Nikola Jokic", 20),
        _clip("3", "Jalen Williams fires from deep", "2026-11-12", "Three-Pointers", "OKC", "Jalen Williams", 15),
        _clip("4", "Expired Jokic clip", "2026-11-12", "Dunks", "DEN", "Nikola Jokic", 10,
              expires="2001-01-01T00:00:00Z"),
    ])  # fmt: skip
    # Publish those pages into a database, as `avpm publish` does, plus one table for SQL.
    db_path = tmp_path / "nba.duckdb"
    with store_db.writer(db_path) as conn:
        store_db.write_pages(conn, {
            str(f.relative_to(data)): json.loads(f.read_text()) for f in data.rglob("*.json")
        })  # fmt: skip
        store_db.replace(conn, "players", pd.DataFrame(players))
    return Store(store_db.Reader(db_path), clips)


def get(store, path, **params):
    return dispatch(store, path, {k: [str(v)] for k, v in params.items()})


def test_clip_search_filters_intersect_page_and_hide_expired(store):
    assert get(store, "/api/clips", q="jokic", team="DEN", kind="Dunks")[1]["total"] == 1
    assert get(store, "/api/clips", q="jokic", team="OKC")[1]["total"] == 0
    assert get(store, "/api/clips", q="williams threes")[1]["clips"][0]["id"] == "3"
    assert get(store, "/api/clips", date="2026-11-12", kind="Three-Pointers")[1]["total"] == 2
    first = get(store, "/api/clips", limit=1, sort="oldest")[1]
    assert first["clips"][0]["id"] == "1" and first["hasMore"]
    assert get(store, "/api/clips", limit=1, offset=1, sort="oldest")[1]["clips"][0]["id"] == "2"
    assert get(store, "/api/clips", sort="shortest")[1]["clips"][0]["id"] == "3"
    assert get(store, "/api/clips")[1]["total"] == 3  # the expired clip never shows
    assert [c["id"] for c in get(store, "/api/players/jokic/clips")[1]["clips"]] == ["2", "1"]


def test_untrusted_input_is_literal_and_bad_requests_are_client_errors(store):
    for q in ["' OR 1=1 --", "%", "_"]:
        assert get(store, "/api/clips", q=q)[1]["total"] == 0
    for path, params in [
        ("/api/clips", {"offset": "abc"}),
        ("/api/clips", {"date": "yesterday"}),
        ("/api/clips", {"kind": "Haymakers"}),
        ("/api/players", {"sort": "height"}),
        ("/api/players", {"color": "blue"}),  # unknown parameter
    ]:
        assert get(store, path, **params)[0] == 400
    assert get(store, "/api/clips/nope")[0] == 404
    assert get(store, "/api/teams/XYZ")[0] == 404
    assert get(store, "/api/teams/DEN", minutes="reaves")[0] == 400  # no minutes given
    assert get(store, "/api/teams/DEN", minutes="nobody:30")[0] == 400
    assert get(store, "/api/nothing")[0] == 404


def test_players_by_id_or_name_and_ambiguous_names_list_candidates(store):
    status, p = get(store, "/api/players/jokic", history="false", games=2)
    assert status == 200 and p["id"] == 1 and p["rank"] == 1 and len(p["games"]) == 2
    assert "history" not in p
    assert get(store, "/api/players/2")[1]["name"] == "Jalen Williams"
    assert len(get(store, "/api/players/1", season="2026-27")[1]["games"]) == 3  # whole season
    assert get(store, "/api/players/1", season="2025-26")[1]["games"] == []
    assert get(store, "/api/players/1", season="last year")[0] == 400
    status, err = get(store, "/api/players/williams")
    assert status == 404 and {m["id"] for m in err["matches"]} == {2, 3}


def test_team_what_if_finds_players_by_name(store):
    status, page = get(store, "/api/teams/DEN", minutes="player 3:30")
    assert status == 200 and page["what_if"]["change"] > 0
    assert {r["id"]: r["min"] for r in page["what_if"]["rotation"]}[3] == 30


def test_teams_of_a_past_season(store):
    assert get(store, "/api/teams")[1]["rows"][0]["team"] == "DEN"
    status, d = get(store, "/api/teams", season="2005-06")
    assert status == 200 and d["season"] == "2005-06" and d["seasons"] == ["2026-27", "2005-06"]
    assert [(r["team"], r["name"]) for r in d["rows"]] == [
        ("SEA", "Seattle SuperSonics"), ("NJN", "New Jersey Nets")]  # fmt: skip
    status, page = get(store, "/api/teams/SEA", season="2005-06", minutes="player 1:30")
    assert status == 200 and page["season"] == "2005-06" and page["what_if"]["change"] < 0
    assert get(store, "/api/teams/DEN", season="2005-06")[0] == 404
    status, err = get(store, "/api/teams", season="1999-00")
    assert status == 404 and err["matches"] == ["2026-27", "2005-06"]


def test_rotations_pick_a_game_by_date(store):
    status, d = get(store, "/api/teams/DEN/rotations", game="2026-11-20")
    stints = d["game"]["players"][0]["stints"]
    assert status == 200 and stints == [[0.0, 600.0, 4], [900.0, 2880.0, -1]]
    assert d["usage"][0]["share"][:10] == [1.0] * 10 and d["usage"][0]["share"][12] == 0
    assert get(store, "/api/teams/DEN/rotations", game="2026-01-01")[0] == 404


def test_leaderboard_scope_filters_and_sorting(store):
    for order, ids in [("desc", [1, 3, 2]), ("asc", [3, 1, 2])]:
        actual = get(store, "/api/players", sort="salary", order=order)[1]["rows"]
        assert [r["id"] for r in actual] == ids
    assert "salary" not in get(store, "/api/players", date="2026-11-25")[1]["rows"][0]
    priced = get(store, "/api/players", sort="fmv")[1]["rows"]
    assert [r["id"] for r in priced] == [3, 2, 1]
    assert get(store, "/api/players/3")[1]["now"]["fmv"] == priced[0]["fmv"]
    assert "fmv" not in get(store, "/api/players", date="2026-11-25")[1]["rows"][0]
    assert "fmv" not in get(store, "/api/players/3", date="2026-11-25")[1]["now"]
    rotation = get(store, "/api/players")[1]
    assert [r["id"] for r in rotation["rows"]] == [1, 2, 3]  # Deep Bench is not rotation
    everyone = get(store, "/api/players", scope="all")[1]
    assert everyone["rows"][0]["id"] == 4 and everyone["rows"][0]["rank"] is None
    okc = get(store, "/api/players", team="okc", sort="avpm", order="asc")[1]
    assert [r["id"] for r in okc["rows"]] == [3, 2]


def test_every_endpoint_answers_and_every_cli_command_renders(store, capsys):
    from test_live import GAME, live

    store.live = live(store)
    for e in ENDPOINTS:
        path = e.path.format(key="jokic", abbr="DEN", clip_id="1", game_id=GAME)
        params = {"q": "jok"} if e.path == "/api/search" else {}
        params = {"q": "SELECT 1"} if e.path == "/api/sql" else params
        params = {"home": "DEN", "away": "OKC"} if e.path == "/api/matchup" else params
        assert get(store, path, **params)[0] == 200, e.path
    local = ["--db", str(store.db.path), "--clips-db", str(store.clips.path)]
    commands = [["players"], ["player", "jokic"], ["movers"], ["distribution"], ["teams"],
                ["team", "den"], ["team", "den", "--minutes", "3:30"], ["rotation", "den"],
                ["rotation", "den", "--usage"], ["matchup", "okc", "den", "--home-out", "player 1"],
                ["matchup", "okc", "den", "--neutral", "--manual", "--away-minutes", "10:30"], ["sql", "SELECT name FROM players"], ["schema"], ["rapm"], ["clips", "jokic"], ["clip", "1"], ["search", "jok"],
                ["meta"], ["method"], ["endpoints"], ["get", "/api/teams/DEN"]]  # fmt: skip
    for command in commands:
        assert nba_cli([*local, *command]) == 0, command
    assert nba_cli([*local, "player", "nobody-at-all"]) == 1
    assert "Nikola Jokić" in capsys.readouterr().out


def test_sql_reads_tables_and_refuses_anything_else(store, tmp_path):
    rows = get(store, "/api/sql", q="SELECT name FROM players WHERE avpm > 5 ORDER BY avpm DESC")[1]
    assert rows["columns"] == ["name"] and rows["rows"] == [["Deep Bench"], ["Nikola Jokić"]]
    assert get(store, "/api/sql", q="SELECT * FROM players", limit=1)[1]["truncated"]
    secret = tmp_path / "secret.csv"
    secret.write_text("x\n1\n")
    for q in ["DROP TABLE players", "SELECT 1; DROP TABLE players",
              "INSERT INTO players (id) VALUES (9)", f"SELECT * FROM read_csv('{secret}')",
              "COPY players TO 'out.csv'", "SET enable_external_access = true"]:  # fmt: skip
        assert get(store, "/api/sql", q=q)[0] == 400, q
    assert get(store, "/api/sql", q="SELECT count(*) FROM players")[1]["rows"] == [[4]]
    tables = {t["name"]: t for t in get(store, "/api/schema")[1]["tables"]}
    assert tables["players"]["rows"] == 4 and "pages" in tables


def test_a_players_profile_has_his_bio_shots_by_zone_contract_awards_and_moves(store, tmp_path):
    shot = dict.fromkeys(["rim_fgm", "rim_fga", "close_fgm", "close_fga", "mid_fgm", "mid_fga",
                          "fg3m", "fg3a", "fg2m_ast", "fg3m_ast"], 0)  # fmt: skip
    with store_db.writer(tmp_path / "nba.duckdb") as conn:
        store_db.replace(
            conn, "games", pd.DataFrame({"game_id": ["g1", "g2"], "season": [2027, 2026]})
        )
        store_db.replace(conn, "shots", pd.DataFrame([
            {**shot, "game_id": "g1", "team": "DEN", "player_id": 1, "rim_fgm": 6, "rim_fga": 8,
             "fg3m": 1, "fg3a": 2, "fg2m_ast": 3, "fg3m_ast": 1},
            {**shot, "game_id": "g1", "team": "BOS", "player_id": 7, "mid_fgm": 2, "mid_fga": 10},
            {**shot, "game_id": "g2", "team": "DEN", "player_id": 1, "rim_fgm": 1, "rim_fga": 1},
        ]))  # fmt: skip
        store_db.replace(
            conn, "bios", pd.DataFrame([{"player_id": 1, "height_in": 83, "draft_pick": 41}])
        )
        store_db.replace(conn, "contracts", pd.DataFrame([
            {"player_id": 1, "season": 2028, "team": "DEN", "salary": 59_000_000, "option": "player",
             "guaranteed": 1, "as_of": "2026-12-09"},
            {"player_id": 1, "season": 2027, "team": "DEN", "salary": 55_000_000, "option": None,
             "guaranteed": 1, "as_of": "2026-12-09"},
        ]))  # fmt: skip
    status, p = get(store, "/api/players/jokic/profile")
    assert status == 200 and p["bio"] == {"height_in": 83, "draft_pick": 41}
    this = p["shots"][0]
    assert (this["season"], this["games"], this["fga"]) == (2027, 1, 10)
    assert this["rim"] == {"made": 6, "att": 8, "share": 0.8, "pct": 0.75}
    assert (this["ast2"], this["ast3"]) == (0.5, 1.0)
    assert [s["season"] for s in p["shots"]] == [2027, 2026]
    league = p["league_shots"][0]
    assert league["season"] == 2027 and league["fga"] == 20 and league["mid"]["share"] == 0.5
    assert [c["season"] for c in p["contract"]] == [2027, 2028]
    assert (
        p["awards"] == [] and p["transactions"] == []
    )  # tables not built yet: empty, not an error


def test_matchup_rules_players_out_and_moves_the_game(store):
    status, base = get(store, "/api/matchup", home="DEN", away="OKC")
    assert status == 200 and base["delta"] == {"wp": 0, "margin": 0}
    assert base["baseline"] == base["scenario"] and base["home"]["assigned"] == 240

    status, hurt = get(store, "/api/matchup", home="DEN", away="OKC", home_out="player 1")
    assert status == 200
    star = next(p for p in hurt["home"]["players"] if p["id"] == 1)
    assert star["out"] and star["min"] == 0 and star["set"]
    assert sum(p["min"] for p in hurt["home"]["players"]) == pytest.approx(240, abs=0.3)
    assert hurt["scenario"]["wp"] < hurt["baseline"]["wp"] and hurt["delta"]["wp"] < 0
    assert hurt["delta"]["margin"] < 0 and hurt["home"]["change"] < 0
    # The same game by id, and on a neutral floor (no home edge for DEN).
    by_id = get(store, "/api/matchup", home="DEN", away="OKC", home_minutes="1:0")[1]
    assert by_id["scenario"] == hurt["scenario"]
    neutral = get(store, "/api/matchup", home="DEN", away="OKC", home_out="1", venue="neutral")[1]
    assert neutral["scenario"]["wp"] < hurt["scenario"]["wp"] and neutral["model"]["hca"] == 0


def test_matchup_refuses_bad_requests(store):
    assert get(store, "/api/matchup", home="DEN")[0] == 400
    assert get(store, "/api/matchup", home="DEN", away="den")[0] == 400
    assert get(store, "/api/matchup", home="DEN", away="OKC", venue="moon")[0] == 400
    assert get(store, "/api/matchup", home="DEN", away="OKC", fill="magic")[0] == 400
    assert get(store, "/api/matchup", home="DEN", away="OKC", home_out="nobody")[0] == 400
    assert get(store, "/api/matchup", home="DEN", away="XYZ")[0] == 404
