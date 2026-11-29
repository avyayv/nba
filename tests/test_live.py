"""Live games: win probability follows tonight's actives, the score and the clock; market
prices line up with the game clock and the home side."""

import copy

from test_api import store  # noqa: F401  (the fixture)

from nba.algorithms import winprob as wp
from nba.api import live as L
from nba.data import markets

GAME = "0022600001"
TIP = "2026-11-28T01:00:00Z"
TIP_EPOCH = 1795914000  # TIP as epoch seconds


def _player(pid, name, status="ACTIVE", minutes="PT30M00.00S", pts=10):
    return {"personId": pid, "name": name, "position": "C", "starter": "1", "status": status,
            "oncourt": "0", "played": "1" if status == "ACTIVE" else "0",
            "notPlayingReason": None if status == "ACTIVE" else "INACTIVE_INJURY",
            "statistics": {"minutes": minutes, "points": pts}}  # fmt: skip


def _team(code, name, score, players):
    return {"teamTricode": code, "teamCity": code, "teamName": name, "score": score,
            "periods": [], "players": players, "statistics": {}}  # fmt: skip


def _action(n, period, clock, home, away, desc, wall):
    return {"actionNumber": n, "period": period, "clock": clock, "scoreHome": str(home),
            "scoreAway": str(away), "description": desc, "actionType": "2pt",
            "timeActual": wall, "teamTricode": "DEN"}  # fmt: skip


class FakeNBA:
    """The NBA's feed for one game: DEN (home, the team page from test_teams) against
    OKC, which has no team page. Player 1 (AvPM +5, 40 minutes a night) may sit out;
    player 3 (AvPM +3, hurt since the first game) may be back."""

    def __init__(self, status=L.LIVE, star="ACTIVE", back=False):
        players = [_player(1, "Player 1", star), _player(2, "Player 2"), _player(4, "Player 4")]
        players += [_player(pid, f"Player {pid}") for pid in (7, 8, 9, 20)]  # the bench
        players += [_player(3, "Player 3")] if back else []
        box = {"gameId": GAME, "gameStatus": status, "gameStatusText": "Q2 6:00",
               "gameTimeUTC": TIP, "gameEt": "2026-11-27T20:00:00Z", "period": 2,
               "gameClock": "PT06M00.00S",
               "homeTeam": _team("DEN", "Nuggets", 30, players),
               "awayTeam": _team("OKC", "Thunder", 26, [_player(10, "Player 10")])}  # fmt: skip
        actions = [
            _action(1, 1, "PT11M40.00S", 2, 0, "Player 1 Layup", "2026-11-28T01:10:00Z"),
            _action(2, 1, "PT08M00.00S", 2, 3, "Player 10 3PT", "2026-11-28T01:20:00Z"),
            _action(3, 2, "PT06M00.00S", 30, 26, "Player 2 Jumper", "2026-11-28T02:00:00Z"),
        ]
        self.raw = ({"game": box}, {"game": {"actions": actions}})

    def schedule(self):
        game = {"gameId": GAME, "gameDateEst": "2026-11-27T00:00:00Z", "gameStatus": 1,
                "gameStatusText": "8:00 pm ET", "gameDateTimeUTC": TIP,
                "homeTeam": {"teamTricode": "DEN", "teamName": "Nuggets", "wins": 10, "losses": 5},
                "awayTeam": {"teamTricode": "OKC", "teamName": "Thunder", "wins": 12, "losses": 3}}  # fmt: skip
        return {"gameDates": [{"games": [game]}]}

    def scoreboard(self):
        return {"gameDate": "2026-11-27", "games": []}

    def boxscore(self, game_id):
        return self.raw[0]["game"]

    def game(self, game_id):
        return copy.deepcopy(self.raw)


def live(api_store, **kw):
    return L.Live(api_store, raw_dir=None, client=FakeNBA(**kw), odds=False, now=lambda: TIP_EPOCH)


def test_an_inactive_star_lowers_the_teams_chances(store):  # noqa: F811
    healthy, hurt = live(store).game(GAME), live(store, star="INACTIVE").game(GAME)
    assert hurt["home"]["strength"]["out"][0]["id"] == 1
    assert hurt["home"]["strength"]["rating"] < healthy["home"]["strength"]["rating"]
    assert hurt["wp"]["pregame"] < healthy["wp"]["pregame"]
    assert hurt["wp"]["now"] < healthy["wp"]["now"]
    # The series starts at the pregame number and moves with the score.
    series = healthy["wp"]["series"]
    assert series[0][1] == healthy["wp"]["pregame"] and series[-1][2:] == [30, 26]
    assert healthy["plays"][1]["swing"] < 0  # the away team's three


def test_a_player_back_from_injury_gets_his_usual_minutes(store):  # noqa: F811
    without, back = live(store).game(GAME), live(store, back=True).game(GAME)
    minutes = {r["id"]: r["min"] for r in back["home"]["strength"]["rotation"]}
    assert minutes[3] == 34.0  # what he played before he got hurt, not zero
    assert 3 not in {r["id"] for r in without["home"]["strength"]["rotation"]}
    assert back["home"]["strength"]["rating"] > without["home"]["strength"]["rating"]


def test_a_finished_game_ends_at_certainty(store):  # noqa: F811
    done = live(store, status=L.FINAL).game(GAME)
    assert done["wp"]["now"] == 1.0 and done["wp"]["series"][-1][1] == 1.0
    assert (done["home"]["wins"], done["away"]["losses"]) == (10, 3)  # from the schedule


def test_probability_follows_the_score_and_the_clock():
    assert wp.win_prob(5, 60, 0) > wp.win_prob(5, 1440, 0) > wp.win_prob(0, 1440, 0)
    assert 0.5 < wp.win_prob(0, 0, 1.0) < 0.6  # tied at the buzzer: overtime, near a coin flip
    assert wp.win_prob(-1, 0, 5.0) == 0.0 and wp.win_prob(3, 0, -5.0) == 1.0
    assert wp.pregame(0) > 0.5  # home court


def test_market_prices_move_onto_the_game_clock():
    times = [(1000.0, 0.0), (1600.0, 720.0), (3000.0, 2880.0)]
    history = [[400, 0.40], [900, 0.45], [1700, 0.60], [2000, 0.60], [3500, 1.0]]
    # The last pregame price sits at tip-off; repeats are dropped; after the end, nothing.
    assert L._on_clock(history, times) == [[0, 0.45], [720.0, 0.60]]


def test_polymarket_prices_the_home_team(monkeypatch):
    event = [{"markets": [{"slug": "nba-okc-den-2026-11-27", "outcomes": '["Thunder", "Nuggets"]',
                           "outcomePrices": '["0.3", "0.7"]', "clobTokenIds": '["t-okc", "t-den"]'}]}]  # fmt: skip
    asked = []

    def fake_get(url):
        asked.append(url)
        return event if "gamma" in url else {"mid": "0.68"}

    monkeypatch.setattr(markets, "_get", fake_get)
    assert markets.polymarket_price("OKC", "DEN", "2026-11-27", "Nuggets") == 0.68
    assert asked[-1].endswith("token_id=t-den")


def test_expired_data_is_served_at_once_and_refreshed_behind_the_scenes(store):  # noqa: F811
    clock = [0.0]
    feed = L.Live(store, raw_dir=None, client=FakeNBA(), odds=False, now=lambda: clock[0])
    versions = iter(["first", "second"])
    fetch = lambda: next(versions)  # noqa: E731
    assert feed._cached("k", 10, fetch) == "first"
    clock[0] = 11  # past its TTL, within MAX_STALE
    assert feed._cached("k", 10, fetch) == "first"  # no waiting on the refetch
    feed._background.shutdown(wait=True)
    assert feed._cached("k", 10, fetch) == "second"
