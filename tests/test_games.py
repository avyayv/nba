"""Raw NBA box score + play-by-play -> stints, on a hand-built one-period game.

Home starters 1-5, away starters 11-15. Player 5 is subbed for 6 between two free
throws, so one possession is split across two home lineups.
"""

import copy

import pytest

from nba.algorithms.stints import build_stints
from nba.data.games import parse_game

HOME_ID, AWAY_ID = 100, 200


def _player(pid, starter, minutes):
    return {
        "personId": pid,
        "name": f"Player {pid}",
        "starter": "1" if starter else "0",
        "played": "1",
        "statistics": {"minutes": minutes},
    }


BOX = {
    "game": {
        "gameId": "0022600001",
        "gameEt": "2026-10-20T19:30:00-04:00",
        "gameStatus": 3,
        "homeTeam": {
            "teamId": HOME_ID,
            "teamTricode": "HOM",
            "score": 4,
            "players": [_player(p, True, "PT12M00.00S") for p in (1, 2, 3, 4)]
            + [_player(5, True, "PT01M00.00S"), _player(6, False, "PT11M00.00S")],
        },
        "awayTeam": {
            "teamId": AWAY_ID,
            "teamTricode": "AWY",
            "score": 2,
            "players": [_player(p, True, "PT12M00.00S") for p in (11, 12, 13, 14, 15)],
        },
    }
}


def _action(n, clock, kind, sub="", pid=0, poss=0, score=(0, 0), **extra):
    return {
        "actionNumber": n,
        "orderNumber": n * 10,
        "period": 1,
        "clock": clock,
        "actionType": kind,
        "subType": sub,
        "personId": pid,
        "possession": poss,
        "scoreHome": str(score[0]),
        "scoreAway": str(score[1]),
        "qualifiers": [],
        **extra,
    }


PBP = {
    "game": {
        "actions": [
            _action(1, "PT12M00.00S", "period", "start"),
            _action(2, "PT11M40.00S", "2pt", pid=1, poss=HOME_ID, score=(2, 0)),
            _action(3, "PT11M20.00S", "3pt", pid=11, poss=AWAY_ID, score=(2, 0)),
            _action(4, "PT11M18.00S", "rebound", "defensive", pid=2, poss=HOME_ID, score=(2, 0)),
            _action(5, "PT11M00.00S", "foul", "personal", pid=12, poss=HOME_ID, score=(2, 0)),
            _action(6, "PT11M00.00S", "freethrow", "1 of 2", pid=3, poss=HOME_ID, score=(3, 0)),
            _action(7, "PT11M00.00S", "substitution", "out", pid=5, poss=HOME_ID, score=(3, 0)),
            _action(8, "PT11M00.00S", "substitution", "in", pid=6, poss=HOME_ID, score=(3, 0)),
            _action(9, "PT11M00.00S", "freethrow", "2 of 2", pid=3, poss=HOME_ID, score=(4, 0)),
            _action(10, "PT10M40.00S", "2pt", pid=11, poss=AWAY_ID, score=(4, 2)),
            _action(11, "PT00M00.00S", "period", "end", poss=HOME_ID, score=(4, 2)),
        ]
    }
}


def _stint(table, off_home, lineup_has):
    col = "off" if off_home else "def"
    has = (table[[f"{col}_{i}" for i in range(5)]] == lineup_has).any(axis=1)
    rows = table[(table["off_home"] == off_home) & has]
    assert len(rows) == 1
    return rows.iloc[0]


def test_lineups_points_and_possessions_from_raw_feed():
    game = parse_game(BOX, PBP)
    assert game.usable, game.errors
    assert game.warnings == []

    table = build_stints(game.events, game.players).table
    assert table["pts"].sum() == 6

    # Home's second possession scored one free throw with each lineup, so each lineup
    # keeps its point and half the possession.
    with_5 = _stint(table, True, 5)
    with_6 = _stint(table, True, 6)
    assert (with_5["poss"], with_5["pts"]) == (1.5, 3)  # made two + first free throw
    assert (with_6["poss"], with_6["pts"]) == (1.5, 1)  # second free throw + end of period
    assert list(with_6[[f"def_{i}" for i in range(5)]]) == [11, 12, 13, 14, 15]
    assert (with_6["off_team"], with_6["def_team"]) == ("HOM", "AWY")

    away_vs_5 = _stint(table, False, 5)
    away_vs_6 = _stint(table, False, 6)
    assert (away_vs_5["poss"], away_vs_5["pts"]) == (1, 0)
    assert (away_vs_6["poss"], away_vs_6["pts"]) == (1, 2)


def _sub_in_without_sub_out(pbp):
    pbp["game"]["actions"] = [a for a in pbp["game"]["actions"] if a["actionNumber"] != 7]


def _wrong_final_score(box):
    box["game"]["homeTeam"]["score"] = 6


def _wrong_minutes(box):
    box["game"]["homeTeam"]["players"][4]["statistics"]["minutes"] = "PT05M00.00S"


@pytest.mark.parametrize(
    "corrupt_box, corrupt_pbp, error",
    [
        (None, _sub_in_without_sub_out, "lineup sizes"),
        (_wrong_final_score, None, "final score"),
        (_wrong_minutes, None, "Player 5: rebuilt 1.0 min vs official 5.0"),
    ],
)
def test_games_that_disagree_with_the_box_score_are_unusable(corrupt_box, corrupt_pbp, error):
    box, pbp = copy.deepcopy(BOX), copy.deepcopy(PBP)
    if corrupt_box:
        corrupt_box(box)
    if corrupt_pbp:
        corrupt_pbp(pbp)
    game = parse_game(box, pbp)
    assert not game.usable
    assert any(error in e for e in game.errors), game.errors
