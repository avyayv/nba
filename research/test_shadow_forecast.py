"""Leakage and clock-boundary regressions for an unfinished live game."""

from datetime import UTC, datetime

from shadow_forecast import forecast


def event(epoch, clock, lead=2, period=1):
    at = datetime.fromtimestamp(epoch, UTC).isoformat()
    return dict(
        timeActual=at,
        edited=at,
        clock=clock,
        scoreHome=str(lead),
        scoreAway="0",
        period=period,
        teamTricode="A",
        personId=1,
        actionType="2pt",
        shotResult="Made",
    )


def test_received_unfinished_game_scores_only_fresh_eligible_snapshots():
    g = dict(home="A", away="B", prior={}, sides={"A": {}, "B": {}})
    played = event(100, "PT11M30.00S")
    weights = {"lead": 0.1}
    row = forecast(g, [played], 110, weights)
    assert row is not None and 0.54 < row["probability"] < 0.56
    assert forecast(g, [played, event(120, "PT11M20.00S", 4)], 110, weights) == row
    assert (
        forecast(
            g, [dict(played, edited=datetime.fromtimestamp(111, UTC).isoformat())], 110, weights
        )
        is None
    )
    assert forecast(g, [played], 131, weights) is None
    assert forecast(g, [played, event(200, "PT05M00.00S", 3, 4)], 200, weights) is None
