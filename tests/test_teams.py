"""Team pages: minutes follow the current rotation, records count every game."""

import pandas as pd
import pytest

from nba.web.teams import build_teams, what_if

DATES = [f"2026-11-0{d}" for d in range(1, 7)]


def _line(game, team, pid, minutes, starter=False):
    return {"game_id": f"g{game}", "game_date": DATES[game - 1], "team": team, "player_id": pid,
            "name": f"Player {pid}", "minutes": minutes, "starter": starter,
            "home": team == "AAA", "pts": 20, "off_poss": 20.0, "fg2m": 6, "fg2a": 12, "fg3m": 2,
            "fg3a": 6, "ftm": 2, "tov": 2, "oreb": 2, "dreb": 6}  # fmt: skip


AAA_BENCH = (2, 7, 8, 9, 20)
BBB_BENCH = (11, 12, 13, 14)


def season():
    """AAA and BBB play six times. AAA's 1 plays 40 a night. 3 started the first game,
    then got hurt. 4 arrived in a trade before game 5 and has played 20 in both games
    since. Five bench players (2 first) share the rest: 33.2, then 40, then 36 a game.
    BBB: 10 and four others, 48 each."""
    box = []
    for g in range(1, 7):
        box.append(_line(g, "AAA", 1, 40.0, starter=True))
        rest = 200.0 - (34.0 if g == 1 else 20.0 if g >= 5 else 0.0)
        box += [_line(g, "AAA", pid, rest / len(AAA_BENCH)) for pid in AAA_BENCH]
        if g == 1:
            box.append(_line(g, "AAA", 3, 34.0, starter=True))
        if g >= 5:
            box.append(_line(g, "AAA", 4, 20.0))
        box.append(_line(g, "BBB", 10, 48.0, starter=True))
        box += [_line(g, "BBB", pid, 48.0) for pid in BBB_BENCH]
    box = pd.DataFrame(box)
    # AAA won every game; a seventh (g7) was played but its play-by-play was excluded.
    # AAA was charged one team turnover (say, a shot-clock violation) a game.
    results = pd.DataFrame(
        [(f"g{g}", DATES[g - 1], "AAA", "BBB", 110, 100, 1, 0) for g in range(1, 7)]
        + [("g7", "2026-11-07", "BBB", "AAA", 120, 90, 0, 1)],
        columns=["game_id", "game_date", "home", "away", "home_pts", "away_pts",
                 "home_team_tov", "away_team_tov"],
    )  # fmt: skip
    # One stint each way per game: AAA's 1-2-4 unit vs BBB.
    lineup = {f"off_{i}": pid for i, pid in enumerate([1, 2, 4, 5, 6])}
    other = {f"def_{i}": pid for i, pid in enumerate([10, 11, 12, 13, 14])}
    flip = {k.replace("off", "def"): v for k, v in lineup.items()}
    flip |= {k.replace("def", "off"): v for k, v in other.items()}
    stints = pd.DataFrame(
        [{"season": 2027, "off_team": "AAA", "def_team": "BBB", "poss": 10.0, "pts": 12,
          **lineup, **other}] * 3
        + [{"season": 2027, "off_team": "BBB", "def_team": "AAA", "poss": 10.0, "pts": 9,
            **flip}] * 3
    )  # fmt: skip
    ids = [1, 3, 4, *AAA_BENCH, 10, *BBB_BENCH]
    bench = len(AAA_BENCH) + 1 + len(BBB_BENCH)
    current = pd.DataFrame(
        {"name": [f"Player {p}" for p in ids],
         "team": ["AAA"] * (3 + len(AAA_BENCH)) + ["BBB"] * (1 + len(BBB_BENCH)),
         "avpm": [5.0, 3.0, 1.0] + [0.0] * bench, "o_avpm": [3.0, 2.0, 0.5] + [0.0] * bench,
         "d_avpm": [2.0, 1.0, 0.5] + [0.0] * bench,
         "games_this_season": [6, 1, 2] + [6] * bench},
        index=pd.Index(ids, name="player_id"),
    )  # fmt: skip
    return current, box, stints, results


def test_minutes_come_from_the_last_five_games():
    summary, pages = build_teams(*season())
    rotation = {r["id"]: r for r in pages["AAA"]["rotation"]}
    # Last five team games are g2..g6. 1: 40 a night. 3: hurt, so none. 4: arrived for
    # g5, so 20 a night over the two games since, not 8 over five. The bench: 38.4.
    assert (rotation[1]["base"], rotation[4]["base"], rotation[2]["base"]) == (40, 20, 38.4)
    assert rotation[3]["min"] == 0
    # Those add to 252; the 12 too many come off everyone, least off 1 (closest to 48).
    assert sum(r["min"] for r in rotation.values()) == pytest.approx(240, abs=0.2)
    assert 0 < 40 - rotation[1]["min"] < 38.4 - rotation[2]["min"] < 20 - rotation[4]["min"]
    assert rotation[4]["last"] == [None, None, None, 20.0, 20.0]
    assert rotation[3]["mpg"] == 34.0 and rotation[3]["gp"] == 1

    # The healthy, better roster rates higher; ratings are centred on the average team.
    assert [t["team"] for t in summary] == ["AAA", "BBB"]
    assert summary[0]["net"] == -summary[1]["net"] > 0


def test_record_counts_games_whose_play_by_play_was_excluded():
    _, pages = build_teams(*season())
    record = pages["AAA"]["record"]
    assert (record["w"], record["l"], record["streak"]) == (6, 1, "L1")
    assert (record["home"], record["away"]) == ("6-0", "0-1")
    assert pages["AAA"]["games"][0] == {"id": "g7", "date": "2026-11-07", "opp": "BBB", "home": False,
                                        "pts": 90, "opp_pts": 120, "result": "L"}  # fmt: skip


def test_minutes_skip_games_a_player_was_unavailable_for():
    current, box, stints, results = season()
    # Player 5 plays 36 in g1, is hurt for g2-g5 and plays 40 in g6. Player 6 plays 30 in
    # g1-g5, then is a coach's-decision DNP in g6. Player 3 has been hurt since g1.
    extra = [_line(1, "AAA", 5, 36.0), _line(6, "AAA", 5, 40.0)]
    extra += [_line(g, "AAA", 6, 30.0) for g in range(1, 6)]
    box = pd.concat([box, pd.DataFrame(extra)], ignore_index=True)
    # Player 3 isn't listed for g2 at all (not with the team), which counts as missed.
    dnps = pd.DataFrame(
        [(f"g{g}", "AAA", 5, "INACTIVE_INJURY") for g in range(2, 6)]
        + [(f"g{g}", "AAA", 3, "INACTIVE_INJURY") for g in range(3, 7)]
        + [("g6", "AAA", 6, "COACH")],
        columns=["game_id", "team", "player_id", "reason"],
    )
    current = pd.concat([current, pd.DataFrame(
        {"name": ["Player 5", "Player 6"], "team": ["AAA", "AAA"], "avpm": [4.0, 0.0],
         "o_avpm": [2.0, 0.0], "d_avpm": [2.0, 0.0], "games_this_season": [2, 5]},
        index=pd.Index([5, 6], name="player_id"))])  # fmt: skip
    _, pages = build_teams(current, box, stints, results, dnps)
    rotation = {r["id"]: r for r in pages["AAA"]["rotation"]}
    assert rotation[5]["base"] == 38.0  # g1 and g6, not 76 / 5
    assert rotation[6]["base"] == 24.0  # g2-g6, the DNP counting zero
    assert rotation[3]["base"] == 34.0 and rotation[3]["min"] == 0  # still out
    # Shares are the baselines of everyone available for the latest game, fitted to 240.
    assert sum(r["min"] for r in rotation.values()) == pytest.approx(240, abs=0.2)
    assert rotation[5]["min"] > 30


def test_a_past_season_weights_players_by_their_minutes_over_it():
    current, box, stints, results = season()
    # 4 also played 12 a game for BBB in g1-g4 before the trade: a row for each team.
    box = pd.concat([box, pd.DataFrame([_line(g, "BBB", 4, 12.0) for g in range(1, 5)])])
    traded = current.loc[[4]].assign(team="BBB", games_this_season=4)
    current = pd.concat([current, traded])
    summary, pages = build_teams(current, box, stints, results, whole_season=True)
    aaa = {r["id"]: r for r in pages["AAA"]["rotation"]}
    bbb = {r["id"]: r for r in pages["BBB"]["rotation"]}
    # Minutes per team game: 3's one game still counts (34 / 6), unlike a forecast that
    # drops a player who is out now. AAA's minutes already add to 240 a game.
    assert (aaa[1]["min"], aaa[3]["min"], aaa[4]["min"]) == (40.0, 5.7, 6.7)
    # BBB played 288 minutes a game with 4 in g1-g4, scaled to 240: 4's 8 a game is 6.7.
    assert bbb[4]["min"] == pytest.approx(8 * 240 / 248, abs=0.05)
    for page in pages.values():
        assert sum(r["min"] for r in page["rotation"]) == pytest.approx(240, abs=0.2)
    assert summary[0]["proj"] == {"w": 6, "l": 1}  # the season is over: the record stands


def test_turnover_rate_counts_turnovers_charged_to_the_team():
    _, pages = build_teams(*season())
    # AAA: 39 player lines with 2 turnovers each, plus 6 team turnovers (g7 has no box
    # score, so its one doesn't count), over 39 * 20 / 5 = 156 possessions: 84 / 156.
    # BBB: 30 lines, 60 turnovers over 120.
    assert pages["AAA"]["actual"]["tov"] == 0.538
    assert pages["AAA"]["actual"]["opp_tov"] == 0.5
    assert pages["BBB"]["actual"]["opp_tov"] == 0.538


def test_lineups_and_on_off_from_stints():
    _, pages = build_teams(*season())
    unit = pages["AAA"]["lineups"][0]
    # 36 points on 30 possessions for, 27 on 30 against.
    assert unit["ids"] == [1, 2, 4, 5, 6]
    assert (unit["poss"], unit["ortg"], unit["drtg"], unit["net"]) == (30, 120.0, 90.0, 30.0)
    on = {r["id"]: r for r in pages["AAA"]["rotation"]}
    assert on[1]["on"] == 30.0 and on[1]["off"] is None  # never off the floor
    assert on[3]["on"] is None and on[3]["off"] == 30.0


def test_what_if_keeps_set_minutes_and_rescales_the_rest():
    summary, pages = build_teams(*season())
    page = pages["AAA"]
    base = {r["id"]: r["min"] for r in page["rotation"]}
    # 3 (hurt, AvPM +3) comes back for 30: everyone else gives up some of theirs.
    back = what_if(page, {3: 30}, [summary[1]["net"]])
    mins = {r["id"]: r["min"] for r in back["rotation"]}
    assert mins[3] == 30
    assert sum(mins.values()) == pytest.approx(240, abs=0.2)
    assert all(mins[i] < base[i] for i in base if base[i] > 0)
    gained = sum(r["avpm"] * (mins[r["id"]] - base[r["id"]]) / 48 for r in page["rotation"])
    assert back["change"] == pytest.approx(gained, abs=0.02) and back["change"] > 0
    assert back["rank"] == 1 and back["proj"]["w"] >= page["proj"]["w"]
