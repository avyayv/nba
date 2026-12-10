"""Old games (stats.nba.com feeds) rebuilt into lineups, possessions and minutes."""

import math
import re

import pandas as pd

from nba.data.seasons import parse_legacy_game
from nba.pipeline.avpm import season_rates

HOME, AWAY = 1610612701, 1610612702


def _player(pid, first, last, minutes, points=0, starter=False):
    stats = {"minutes": minutes, "points": points, "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
             "threePointersMade": 0, "threePointersAttempted": 0, "freeThrowsMade": 0,
             "freeThrowsAttempted": 0, "reboundsOffensive": 0, "reboundsDefensive": 0,
             "assists": 0, "steals": 0, "blocks": 0, "turnovers": 0, "foulsPersonal": 0,
             "plusMinusPoints": 0}  # fmt: skip
    return {"personId": pid, "firstName": first, "familyName": last,
            "nameI": f"{first[0]}. {last}", "position": "F" if starter else "",
            "statistics": stats}  # fmt: skip


def _act(period, clock, team, pid, kind, sub="", text="", score=("", "")):
    return {"period": period, "clock": clock, "teamId": team, "personId": pid,
            "actionType": kind, "subType": sub, "description": text, "shotValue": 0,
            "scoreHome": score[0], "scoreAway": score[1], "actionNumber": 0}  # fmt: skip


def _raw():
    """Two 12-minute periods. Home subs Al Freedom (called "Kanter" in the play-by-play,
    his name then) in for Jones in period 1; between periods, unlogged, Jones comes back
    for him. In period 2 Gee never shows up, so who started there is a choice between
    Gee and Freedom that only the box score's minutes settle."""
    home = [
        _player(11, "Ann", "Abel", "24:00", 2, True),
        _player(12, "Bea", "Bell", "24:00", 0, True),
        _player(13, "Cy", "Jones", "14:00", 2, True),
        _player(14, "Di", "Dane", "24:00", 0, True),
        _player(16, "Ed", "Gee", "24:00", 0, True),
        _player(15, "Al", "Freedom", "10:00"),
        _player(17, "Bo", "Idle", ""),  # did not play
    ]
    away = [
        _player(21 + i, "X", f"Away{i}", "24:00", p, True) for i, p in enumerate([3, 3, 0, 0, 0])
    ]
    pbp = [
        _act(1, "PT12M00.00S", 0, 0, "period", "start"),
        _act(1, "PT11M30.00S", HOME, 11, "Made Shot", text="Abel 2' Layup (2 PTS)", score=("2", "0")),
        _act(1, "PT11M00.00S", AWAY, 21, "Made Shot", text="Away0 Layup (2 PTS)", score=("2", "2")),
        # A team play: the team's id sits in personId, teamId is 0.
        _act(1, "PT10M30.00S", 0, HOME, "Turnover", "Shot Clock Turnover", "Home Turnover: Shot Clock"),
        _act(1, "PT10M00.00S", HOME, 13, "Substitution", text="SUB: Kanter FOR Jones"),
        _act(1, "PT09M00.00S", AWAY, 22, "Made Shot", text="Away1 3PT Jump Shot (3 PTS)", score=("2", "5")),
        # Older feeds score every non-scoring play 0-0.
        _act(1, "PT08M40.00S", HOME, 15, "Missed Shot", text="MISS Kanter 10' Jump Shot",
             score=("0", "0")),
        _act(1, "PT08M38.00S", AWAY, 23, "Rebound", text="Away2 REBOUND"),
        _act(1, "PT00M00.00S", 0, 0, "period", "end"),
        _act(2, "PT12M00.00S", 0, 0, "period", "start"),
        _act(2, "PT11M40.00S", HOME, 13, "Made Shot", text="Jones 2' Layup (2 PTS)", score=("4", "5")),
        _act(2, "PT11M00.00S", AWAY, 22, "Missed Shot", text="MISS Away1 Jump Shot"),
        _act(2, "PT10M58.00S", HOME, 11, "Rebound", text="Abel REBOUND", score=("0", "0")),
        _act(2, "PT10M50.00S", HOME, 12, "Missed Shot", text="MISS Bell Jump Shot"),
        _act(2, "PT10M49.00S", HOME, 14, "Rebound", text="Dane REBOUND"),
        # The other team's technical free throw doesn't end home's possession.
        _act(2, "PT10M45.00S", AWAY, 21, "Free Throw", "Free Throw Technical",
             "Away0 Free Throw Technical (3 PTS)", ("4", "6")),
        _act(2, "PT10M40.00S", HOME, 14, "Turnover", "Bad Pass", "Dane Bad Pass Turnover"),
        _act(2, "PT10M30.00S", AWAY, 24, "Missed Shot", text="MISS Away3 Jump Shot"),
        _act(2, "PT10M29.00S", AWAY, 25, "Rebound", text="Away4 REBOUND"),
        _act(2, "PT00M00.00S", 0, 0, "period", "end"),
    ]  # fmt: skip
    away[0]["statistics"]["points"] = 3  # 2 + the technical
    # Shots carry their distance and result, and the box score counts them, as the feed's do.
    stats = {p["personId"]: p["statistics"] for p in home + away}
    for a in pbp:
        if a["actionType"] not in ("Made Shot", "Missed Shot"):
            continue
        made, feet = a["actionType"] == "Made Shot", re.search(r"(\d+)'", a["description"])
        a.update(shotResult="Made" if made else "Missed", shotDistance=int(feet[1]) if feet else 0,
                 shotValue=3 if "3PT" in a["description"] else 2, isFieldGoal=1)  # fmt: skip
        s = stats[a["personId"]]
        s["fieldGoalsAttempted"] += 1
        s["fieldGoalsMade"] += made
        if a["shotValue"] == 3:
            s["threePointersAttempted"] += 1
            s["threePointersMade"] += made
    box = {"homeTeam": {"teamId": HOME, "teamTricode": "HOM", "players": home},
           "awayTeam": {"teamId": AWAY, "teamTricode": "AWY", "players": away}}  # fmt: skip
    return {"pbp": {"actions": pbp}, "box": box, "misc": None}


def test_old_game_rebuilds_lineups_possessions_and_minutes():
    game = parse_legacy_game("0020300001", "2003-10-28", _raw())
    assert game.usable, game.errors
    assert game.warnings == []  # every rebuilt minute matches the box score
    events = game.events
    assert (events["poss_home"].sum(), events["poss_away"].sum()) == (5, 5)
    assert (events["pts_home"].sum(), events["pts_away"].sum()) == (4, 6)
    assert (events[["pts_home", "pts_away"]] >= 0).all().all()  # 0-0 isn't a score

    home_lineups = events[[f"home_{i}" for i in range(5)]]
    period_one = home_lineups[events["period"] == 1].to_numpy()
    period_two = home_lineups[events["period"] == 2].to_numpy()
    assert (period_one == 15).any()  # "Kanter" is Al Freedom
    # Gee, never seen in period 2, started it; reading Freedom there misses his minutes.
    assert (period_two == 16).any(axis=1).all()
    assert not (period_two == 15).any()

    # Shifts: every minute played, and each team's margin counted once per player on.
    shifts = game.shifts.assign(secs=lambda d: d["end"] - d["start"])
    played = shifts.groupby("player_id")["secs"].sum() / 60
    assert played.to_dict() == {11: 24, 12: 24, 13: 14, 14: 24, 15: 10, 16: 24} | {
        21 + i: 24 for i in range(5)
    }
    margins = shifts.groupby("team")["pm"].sum()
    assert (margins["HOM"], margins["AWY"]) == (5 * -2, 5 * 2)
    freedom = shifts[shifts["player_id"] == 15][["start", "end", "pm"]].values.tolist()
    assert freedom == [[120.0, 720.0, -3]]  # in at 10:00 of the 1st, out at the break

    box = game.box.set_index("player_id")
    assert 17 not in box.index  # never played
    assert box.loc[15, "minutes"] == 10
    # Fouls drawn weren't tracked before 2005-06: missing, not zero.
    assert box["pfd"].isna().all()


def test_untracked_fouls_drawn_are_left_out_of_season_rates():
    box = pd.DataFrame(
        {"player_id": [1, 1, 1], "season": [2005, 2007, 2007], "off_poss": 50.0,
         "def_poss": 50.0, "minutes": 30.0, "pfd": [math.nan, 2.0, 4.0], "fg2m": 3,
         "fg2a": 6, "fg3m": 1, "fg3a": 3, "ftm": 2, "fta": 2, "pts": 11, "oreb": 1,
         "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 2, "pf": 2}
    )  # fmt: skip
    rates = season_rates(box, ["player_id", "season"])
    assert math.isnan(rates.loc[(1, 2005), "pfd"])
    assert rates.loc[(1, 2007), "pfd"] == 6 / 100
