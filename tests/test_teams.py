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


def season():
    """AAA and BBB play six times. AAA's 1 plays 40 a night. 3 started the first game,
    then got hurt. 4 arrived in a trade before game 5 and has played 20 in both games
    since. 2 plays the rest, 0 sits out game 6."""
    box = []
    for g in range(1, 7):
        box.append(_line(g, "AAA", 1, 40.0, starter=True))
        box.append(_line(g, "AAA", 2, 200.0 - (34.0 if g == 1 else 20.0 if g >= 5 else 0.0)))
        if g == 1:
            box.append(_line(g, "AAA", 3, 34.0, starter=True))
        if g >= 5:
            box.append(_line(g, "AAA", 4, 20.0))
        box += [_line(g, "BBB", 10, 48.0, starter=True), _line(g, "BBB", 11, 192.0)]
    box = pd.DataFrame(box)
    # AAA won every game; a seventh (g7) was played but its play-by-play was excluded.
    results = pd.DataFrame(
        [(f"g{g}", DATES[g - 1], "AAA", "BBB", 110, 100) for g in range(1, 7)]
        + [("g7", "2026-11-07", "BBB", "AAA", 120, 90)],
        columns=["game_id", "game_date", "home", "away", "home_pts", "away_pts"],
    )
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
    current = pd.DataFrame(
        {"name": [f"Player {p}" for p in (1, 2, 3, 4, 10, 11)],
         "team": ["AAA"] * 4 + ["BBB"] * 2, "avpm": [5.0, 0.0, 3.0, 1.0, 0.0, 0.0],
         "o_avpm": [3.0, 0.0, 2.0, 0.5, 0.0, 0.0], "d_avpm": [2.0, 0.0, 1.0, 0.5, 0.0, 0.0],
         "games_this_season": [6, 6, 1, 2, 6, 6]},
        index=pd.Index([1, 2, 3, 4, 10, 11], name="player_id"),
    )  # fmt: skip
    return current, box, stints, results


def test_minutes_come_from_the_last_five_games():
    summary, pages = build_teams(*season())
    rotation = {r["id"]: r for r in pages["AAA"]["rotation"]}
    # Last five team games are g2..g6. 1: 40 a night. 3: hurt, so none. 4: arrived for
    # g5, so 20 a night over the two games since, not 8 over five. 2: the rest.
    assert rotation[1]["min"] == pytest.approx(40 * 240 / 252, abs=0.1)
    assert rotation[3]["min"] == 0
    assert rotation[4]["min"] == pytest.approx(20 * 240 / 252, abs=0.1)
    assert sum(r["min"] for r in rotation.values()) == pytest.approx(240, abs=0.2)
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
    # 3 (hurt, AvPM +3) comes back for 30: 1, 2 and 4 share the other 210 as before.
    back = what_if(page, {3: 30}, [summary[1]["net"]])
    mins = {r["id"]: r["min"] for r in back["rotation"]}
    assert mins[3] == 30
    assert mins[1] == pytest.approx(base[1] * 210 / 240, abs=0.1)
    gained = sum(r["avpm"] * (mins[r["id"]] - base[r["id"]]) / 48 for r in page["rotation"])
    assert back["change"] == pytest.approx(gained, abs=0.02) and back["change"] > 0
    assert back["rank"] == 1 and back["proj"]["w"] >= page["proj"]["w"]
