"""The playground's math: rotations to team ratings, ratings to win probability."""

import math

import numpy as np
import pytest
from test_teams import season

from nba.algorithms import winprob as wp
from nba.web import matchup as M
from nba.web.teams import build_teams


@pytest.fixture
def page():
    """AAA: 1 (AvPM +5) plays 40, 4 (+1) plays 20, five bench players at 0 share the
    rest; 3 (+3) is hurt, so not in the rotation."""
    summary, pages = build_teams(*season())
    return {**pages["AAA"], "rank": 1}


def _mins(side):
    return {p["id"]: p["min"] for p in side["players"]}


def test_an_untouched_rotation_is_the_team_page(page):
    side = M.rotation(page, {})
    assert (side["o"], side["d"], side["net"]) == (page["o"], page["d"], page["net"])
    assert side["change"] == 0 and side["assigned"] == 240 and side["rank"] == 1
    assert _mins(side) == {r["id"]: r["min"] for r in page["rotation"]}
    assert not any(p["set"] or p["out"] for p in side["players"])


def test_ruling_a_player_out_gives_his_minutes_to_the_rest(page):
    side = M.rotation(page, {1: 0}, other_nets=[0.0])
    mins, base = _mins(side), {r["id"]: r["min"] for r in page["rotation"]}
    star = next(p for p in side["players"] if p["id"] == 1)
    assert (
        star["out"] and star["set"] and star["change"] == pytest.approx(-5 * base[1] / 48, abs=0.01)
    )
    assert sum(mins.values()) == pytest.approx(240, abs=0.3)
    assert all(mins[i] > base[i] for i in base if base[i] > 0 and i != 1)
    assert mins[3] == 0 and not next(p for p in side["players"] if p["id"] == 3)["out"]
    # The rating moves by exactly the players' changes: his loss, 4's gain.
    assert side["change"] == pytest.approx(sum(p["change"] for p in side["players"]), abs=0.02)
    assert side["change"] == pytest.approx(side["net"] - page["net"], abs=0.01)
    assert side["o"] + side["d"] == pytest.approx(side["net"], abs=0.01) and side["rank"] == 2


def test_auto_fill_bends_the_bench_more_than_a_starter(page):
    side = M.rotation(page, {4: 0})  # 4's 20 go to 1 (at 40) and the bench (at ~36)
    mins, base = _mins(side), {r["id"]: r["min"] for r in page["rotation"]}
    assert mins[1] - base[1] < mins[2] - base[2]


def test_bringing_a_player_back_takes_minutes_from_everyone(page):
    side = M.rotation(page, {3: 30})
    mins = _mins(side)
    assert mins[3] == 30 and sum(mins.values()) == pytest.approx(240, abs=0.3)
    assert side["change"] > 0 and next(p for p in side["players"] if p["id"] == 3)["set"]


def test_manual_fill_moves_only_what_you_set_then_scales_to_240(page):
    side = M.rotation(page, {1: 0}, fill="manual")
    mins, base = _mins(side), {r["id"]: r["min"] for r in page["rotation"]}
    assert side["assigned"] == pytest.approx(240 - base[1], abs=0.2)  # 240 less his minutes
    # Nobody was redistributed to: everyone left scales by the same 240 / 200.
    ratios = {round(mins[i] / base[i], 2) for i in base if base[i] > 0 and i != 1}
    assert ratios == {round(240 / (240 - base[1]), 2)}
    # Filled back to 240 by hand, nothing is scaled.
    back = M.rotation(page, {1: 0, 4: 60, 2: base[2] + 5}, fill="manual")
    assert back["assigned"] == pytest.approx(240 - base[1] - base[4] + 48 + 5, abs=0.2)  # 48 cap
    with pytest.raises(ValueError):
        M.rotation(page, {}, fill="sideways")
    with pytest.raises(ValueError):
        M.rotation(page, {999: 10})


def test_win_probability_and_spread_follow_the_rating_difference():
    assert M.game(0, 0, "neutral") == {"diff": 0, "wp": 0.5, "margin": 0, "range": [-16.9, 16.9]}
    home = M.game(0, 0, "home")
    assert home["wp"] == round(wp.pregame(0), 3) > 0.5 and home["margin"] == pytest.approx(
        wp.MARGIN_HCA, abs=0.05
    )
    # The home number is the Games page's pregame number (the live model at tip-off).
    assert wp.pregame(3.0) == wp.win_prob(0, wp.REGULATION, 3.0)
    for d in (-6.0, -1.5, 2.0, 7.0):  # a neutral floor is symmetric
        assert wp.pregame(d, home_court=False) + wp.pregame(-d, home_court=False) == pytest.approx(
            1
        )
        assert wp.expected_margin(d, False) == pytest.approx(-wp.expected_margin(-d, False))
    better = [M.game(n, 0, "home")["wp"] for n in (-4, -2, 0, 2, 4)]
    assert better == sorted(better)
    # Each point of rating difference is worth SLOPE points of drift.
    z = (wp.HCA + wp.SLOPE * 2.0) / wp.SIGMA
    assert M.game(3.0, 1.0)["wp"] == pytest.approx(0.5 * (1 + math.erf(z / np.sqrt(2))), abs=1e-3)
    with pytest.raises(ValueError):
        M.game(0, 0, "moon")


def test_a_matchup_reports_the_change_from_the_baseline(page):
    away = M.rotation({**page, "team": "BBB"}, {})
    hurt = M.matchup(M.rotation(page, {1: 0}), away, "home")
    assert hurt["baseline"]["diff"] == 0 and hurt["scenario"]["diff"] < 0
    assert hurt["delta"]["wp"] == pytest.approx(hurt["scenario"]["wp"] - hurt["baseline"]["wp"])
    assert hurt["delta"]["margin"] < 0 and hurt["model"]["hca"] == wp.HCA
    assert hurt["home"]["chart"] is None and len(hurt["model"]["assumptions"]) >= 5


def test_the_expected_rotation_chart_has_five_on_the_floor_and_each_players_minutes():
    usage = [
        {"id": 1, "share": [1.0] * 36 + [0.0] * 12},  # a starter
        {"id": 2, "share": [0.0] * 12 + [1.0] * 24 + [0.5] * 12},
        {"id": 3, "share": [0.9] * 48},
        {"id": 4, "share": [0.6] * 48},
        {"id": 5, "share": [0.5] * 24 + [0.8] * 24},
        {"id": 6, "share": [0.0] * 6 + [0.4] * 42},
        {"id": 7, "share": [1.0] * 48},  # out tonight
    ]
    minutes = {1: 34.0, 2: 30.0, 3: 40.0, 4: 30.0, 5: 36.0, 6: 30.0, 7: 0.0, 8: 40.0}  # 8: new
    chart = M.expected_chart(usage, minutes)
    grid = np.array([r["share"] for r in chart])
    assert {r["id"] for r in chart} == set(minutes) - {7}
    assert grid.min() >= 0 and grid.max() <= 1
    assert grid.sum(axis=0) == pytest.approx(np.full(48, 5.0), abs=0.05)
    rows = {r["id"]: sum(r["share"]) for r in chart}
    assert rows == pytest.approx({k: v for k, v in minutes.items() if v}, abs=0.6)
    # The starter keeps his shape: on early, off at the end.
    starter = next(r["share"] for r in chart if r["id"] == 1)
    assert np.mean(starter[:12]) > np.mean(starter[-12:])
    assert M.expected_chart(None, minutes) is None and M.expected_chart(usage, {7: 0}) == []
