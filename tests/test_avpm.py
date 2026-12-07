import numpy as np
import pandas as pd
import pytest

from nba.algorithms.avpm import FEATURE_NAMES, SCALE, blend_avpm, box_features, fit_box_model
from nba.algorithms.filters import build_panel, decay_filter, kalman_filter, stat_data
from nba.algorithms.stats import STAT_BY_NAME, STATS

PTS = STAT_BY_NAME["pts"]
PRIORS = {"veteran": 0.2, "newcomer": 0.2}


def _box(points: list[float], days: list[int], poss: float = 50.0) -> pd.DataFrame:
    n = len(points)
    return pd.DataFrame(
        {
            "game_id": [f"g{i}" for i in range(n)],
            "game_date": [
                str((pd.Timestamp("2025-10-21") + pd.Timedelta(days=d)).date()) for d in days
            ],
            "player_id": 7,
            "team": "AAA",
            "pts": points,
            "off_poss": poss,
            "def_poss": poss,
        }
    )


def test_projections_only_use_games_before_the_one_being_predicted():
    days = [0, 2, 5, 9]
    base = _box([10, 14, 8, 20], days)
    changed = _box([10, 14, 30, 20], days)  # only game 3 differs

    def projections(box):
        panel = build_panel(box)
        data = stat_data(panel, box, PTS, PRIORS)
        decay = decay_filter(panel, data, half_life=30, kappa=25)
        kalman, _ = kalman_filter(panel, data, tau2=0.01, q=1e-5, c=0.05, q_move=0)
        return decay[0], kalman[0]

    for before, after in zip(projections(base), projections(changed), strict=True):
        np.testing.assert_allclose(before[:3], after[:3])  # going into games 1-3: unchanged
        assert after[3] > before[3]  # going into game 4: has seen the bigger game 3


def test_decay_filter_is_a_faded_average_shrunk_to_the_prior():
    points, days, half_life, kappa = [10, 14, 8], [0, 3, 10], 7.0, 25.0
    box = _box(points, days)
    as_of = pd.Timestamp("2025-10-21") + pd.Timedelta(days=12)
    panel = build_panel(box, as_of)
    projection = decay_filter(panel, stat_data(panel, box, PTS, PRIORS), half_life, kappa)[0, -1]

    weights = 0.5 ** ((12 - np.array(days)) / half_life)
    expected = (weights @ points + kappa * PRIORS["veteran"]) / (weights.sum() * 50 + kappa)
    assert projection == pytest.approx(expected)


def test_kalman_with_a_flat_prior_and_no_drift_is_the_exposure_weighted_average():
    box = _box([10, 14, 8, 20], [0, 2, 5, 9]).assign(
        off_poss=[40, 60, 50, 30], def_poss=[40, 60, 50, 30]
    )
    panel = build_panel(box, pd.Timestamp("2025-11-30"))
    mean, _ = kalman_filter(
        panel, stat_data(panel, box, PTS, PRIORS), tau2=1e9, q=0, c=0.05, q_move=0
    )
    assert mean[0, -1] == pytest.approx(52 / 180)


def test_box_model_recovers_a_linear_target():
    rng = np.random.default_rng(0)
    n = 400
    rates = pd.DataFrame({s.name: rng.uniform(0.01, 0.2, n) for s in STATS})
    rates["fg2_pct"], rates["fg3_pct"], rates["ft_pct"] = rng.uniform(0.4, 0.6, (3, n))
    rates["minutes"] = rng.uniform(5, 38, n)
    league = {"fg2_pct": 0.5, "fg3_pct": 0.36, "ft_pct": 0.78}

    true = dict(zip(FEATURE_NAMES, rng.normal(0, 0.3, len(FEATURE_NAMES)), strict=True))

    feats = box_features(rates, league)
    target = pd.DataFrame(
        {"o_rapm": 1.5 + feats @ pd.Series(true), "d_rapm": -0.5 - feats @ pd.Series(true)}
    )
    model = fit_box_model(rates, target, pd.Series(np.full(n, 1000.0)), league, ridge=1e-8)
    pred = model.predict(rates)
    np.testing.assert_allclose(pred["box_o"], target["o_rapm"], atol=1e-6)
    np.testing.assert_allclose(pred["box_d"], target["d_rapm"], atol=1e-6)


def test_avpm_gives_on_off_a_capped_share_as_career_possessions_grow():
    ids = pd.Index([1, 2, 3], name="player_id")
    box = pd.DataFrame({"box_o": [1.0, 1.0, 1.0], "box_d": [-1.0, -1.0, -1.0]}, index=ids)
    onoff = pd.DataFrame({"onoff_o": [4.0, 4.0], "onoff_d": [2.0, 2.0]}, index=ids[:2])
    career = pd.DataFrame({"poss_off": [5000.0, 1e9], "poss_def": [5000.0, 1e9]}, index=ids[:2])
    avpm = blend_avpm(box, onoff, career)

    # 5,000 career possessions: most of the way to the 30% / 40% caps.
    assert avpm.loc[1, "w_o"] == pytest.approx(0.3 * 5000 / 5250)
    assert avpm.loc[1, "w_d"] == pytest.approx(0.4 * 5000 / 5250)
    # A long career stops at the cap: 30% on/off, 70% box, then scaled.
    assert avpm.loc[2, "o_avpm"] == pytest.approx(SCALE * (0.3 * 4.0 + 0.7 * 1.0), abs=1e-4)
    assert avpm.loc[3, "o_avpm"] == pytest.approx(SCALE * 1.0)  # no on/off yet: box only
    assert avpm.loc[3, "d_avpm"] == pytest.approx(SCALE * -1.0)
