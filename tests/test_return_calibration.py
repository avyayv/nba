"""A return is measured in actual appearances, never inferred from a calendar gap."""

import numpy as np
import pandas as pd

from nba.algorithms.return_calibration import _return_windows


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
    assert _return_windows(games.iloc[:2], today, reports) == {1: (0, "ankle"), 2: (-2, "wrist")}
    assert _return_windows(games, today.iloc[:0], reports) == {1: (0, "ankle"), 2: (0, "wrist")}
    assert not _return_windows(games, today.iloc[:0], [])


def test_window_expires_after_twenty_appearances_and_is_not_an_offseason_forecast():
    games = pd.DataFrame(
        {"date": pd.date_range("2026-01-01", periods=24, freq="2D"), "team": "OKC", "season": 2025}
    )
    reports = [(np.datetime64("2026-01-02"), "OKC", "ankle")]
    today = pd.DataFrame({"date": [pd.Timestamp("2026-08-01")]})
    windows = _return_windows(games, today, reports)
    assert list(windows) == list(range(1, 21))
    assert windows[20] == (19, "ankle")
    assert 2 not in _return_windows(games.iloc[:2], today, reports)
