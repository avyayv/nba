"""A return is measured in actual appearances, never inferred from a calendar gap."""

import numpy as np
import pandas as pd

from nba.data.injuries import return_windows
from nba.web.build import _return_context


def test_absence_becomes_a_return_only_after_play_and_restarts_on_new_injury():
    dates = pd.to_datetime(["2026-01-01", "2026-01-08", "2026-01-12", "2026-01-16"])
    games = pd.DataFrame({"date": dates, "team": ["OKC"] * 3 + ["BOS"], "season": 2025})
    reports = [
        (np.datetime64(day), "OKC", reason)
        for day, reason in [
            ("2026-01-07", "ankle"),
            ("2026-01-08", "same-day report"),
            ("2026-01-10", "wrist"),
        ]
    ]
    today = pd.DataFrame({"date": [pd.Timestamp("2026-01-10")]})
    assert return_windows(games.iloc[:2], today, reports) == {1: (0, "ankle"), 2: (-2, "wrist")}
    assert return_windows(games, today.iloc[:0], reports) == {1: (0, "ankle"), 2: (0, "wrist")}
    assert not return_windows(games, today.iloc[:0], [])


def test_window_expires_after_twenty_appearances_and_is_not_an_offseason_forecast():
    games = pd.DataFrame(
        {"date": pd.date_range("2026-01-01", periods=24, freq="2D"), "team": "OKC", "season": 2025}
    )
    reports = [(np.datetime64("2026-01-02"), "OKC", "ankle")]
    today = pd.DataFrame({"date": [pd.Timestamp("2026-08-01")]})
    windows = return_windows(games, today, reports)
    assert list(windows) == list(range(1, 21))
    assert windows[20] == (19, "ankle")
    assert 2 not in return_windows(games.iloc[:2], today, reports)


def test_confirmed_return_is_context_only():
    cells = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-08", "2026-01-09"]),
            "player_id": 1,
            "team": "OKC",
            "season": 2026,
            "is_today": [False, False, True],
            "game_minutes": [32, 30, None],
            "box_o": 3.0,
            "box_d": -0.5,
            "onoff_o": 1.0,
            "onoff_d": 2.0,
        }
    )
    original = cells.copy()
    reports = [(np.datetime64("2026-01-06"), "OKC", "ankle")]
    assert _return_context(cells, reports) == {
        "injury_return": {
            "status": "returned",
            "appearances_since": 1,
            "last_reported_reason": "ankle",
        }
    }
    pd.testing.assert_frame_equal(cells, original)


def test_player_page_shows_pending_injury_but_not_rest(tmp_path):
    import gzip
    import json

    from nba.data.injuries import injury_absences

    game = {
        "gameId": "0020000001",
        "homeTeam": {
            "teamTricode": "OKC",
            "players": [
                {
                    "personId": 1,
                    "played": "0",
                    "notPlayingReason": "INACTIVE_INJURY",
                    "notPlayingDescription": "ankle",
                },
                {"personId": 2, "played": "0", "notPlayingReason": "DND_REST"},
            ],
        },
        "awayTeam": {"teamTricode": "BOS", "players": []},
    }
    with gzip.open(tmp_path / "0020000001.json.gz", "wt") as f:
        json.dump({"game": game}, f)
    reports = injury_absences(tmp_path, {game["gameId"]: pd.Timestamp("2026-01-06")})
    assert set(reports) == {1}
    cells = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-07"]),
            "team": "OKC",
            "season": 2026,
            "is_today": [False, True],
            "game_minutes": [32, None],
        }
    )
    assert _return_context(cells, reports[1])["injury_return"] == {
        "status": "awaiting_return",
        "appearances_since": None,
        "last_reported_reason": "ankle",
    }
