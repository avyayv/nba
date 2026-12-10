"""Shot zones from the play-by-play, for the live feed and stats.nba.com's."""

import copy

from test_games import BOX, HOME_ID, PBP, _action

from nba.data.games import parse_game, shot_zone


def test_zones_are_basketball_references_by_distance():
    def zone(kind, feet):
        return shot_zone({"actionType": kind, "shotDistance": feet})

    assert [zone("2pt", d) for d in (0, 2, 2.9, 3, 9.9, 10, 22)] == [
        "rim", "rim", "rim", "close", "close", "mid", "mid",
    ]  # fmt: skip
    assert zone("3pt", 2) == "three"  # the type decides a three, not the distance


def test_each_players_shots_by_zone_with_assisted_makes():
    pbp = copy.deepcopy(PBP)
    actions = pbp["game"]["actions"]
    # The fixture's made two by player 1 is a 2-footer assisted by player 2; player 11's
    # three misses and his two from 15 feet goes in unassisted.
    actions[1].update(shotDistance=2.1, shotResult="Made", assistPersonId=2)
    actions[2].update(shotDistance=25.0, shotResult="Missed")
    actions[9].update(shotDistance=15.2, shotResult="Made")
    actions.insert(2, _action(2, "PT11M30.00S", "2pt", pid=4, poss=HOME_ID, score=(2, 0),
                              shotDistance=6.0, shotResult="Missed"))  # fmt: skip
    game = parse_game(BOX, pbp)
    assert game.usable, game.errors
    shots = game.shots.set_index("player_id")
    assert shots.loc[1, ["rim_fgm", "rim_fga", "fg2m_ast"]].tolist() == [1, 1, 1]
    assert shots.loc[4, ["close_fgm", "close_fga"]].tolist() == [0, 1]
    assert shots.loc[11, ["mid_fgm", "mid_fga", "fg3m", "fg3a", "fg2m_ast"]].tolist() == [
        1,
        1,
        0,
        1,
        0,
    ]
    assert set(shots["team"]) == {"HOM", "AWY"}


def test_a_box_score_that_disagrees_with_the_logged_shots_is_a_warning_not_an_error():
    box = copy.deepcopy(BOX)
    for p in box["game"]["homeTeam"]["players"]:
        p["statistics"].update(twoPointersAttempted=0, threePointersAttempted=0)
    box["game"]["homeTeam"]["players"][0]["statistics"]["twoPointersAttempted"] = 3
    game = parse_game(box, PBP)
    assert game.usable
    assert any("play-by-play shots 1+0 vs box 3+0" in w for w in game.warnings)


def test_old_games_zone_their_shots_and_read_assists_from_the_text():
    from test_legacy import _raw

    from nba.data.seasons import parse_legacy_game

    raw = _raw()
    made = next(a for a in raw["pbp"]["actions"] if a["description"].startswith("Abel 2'"))
    made["description"] += " (Bell 1 AST)"
    game = parse_legacy_game("0020300001", "2003-10-28", raw)
    assert game.usable, game.errors
    assert not [w for w in game.warnings if "play-by-play shots" in w]
    shots = game.shots.set_index("player_id")
    assert shots.loc[11, ["rim_fgm", "rim_fga", "fg2m_ast"]].tolist() == [1, 1, 1]  # Abel 2' layup
    assert shots.loc[15, ["mid_fgm", "mid_fga"]].tolist() == [0, 1]  # Kanter 10' miss
    assert shots.loc[22, ["fg3m", "fg3a", "fg3m_ast"]].tolist() == [1, 1, 0]  # Away1's three
