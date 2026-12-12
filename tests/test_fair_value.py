import duckdb
import pandas as pd
import pytest

from nba.algorithms.fair_value import fair_values
from nba.web.build import _salaries


def test_payroll_is_redistributed_by_projected_role_even_for_unmatched_players():
    current = pd.DataFrame({"avpm": [0.0] * 304, "proj_minutes": [24.0] * 304})
    current.loc[300:] = [[2, 24], [2, 3], [8, 0], [-3, 40]]
    pay = pd.Series([2_000_000, 18_000_000] * 150)
    values, fit = fair_values(current, pay)
    assert fit == {"floor": 2_000_000, "k": 0.0, "multiplier": 8_000_000, "matches": 300}
    assert values[:300].sum() == pay.sum()
    assert list(values[300:]) == [18_000_000, 4_000_000, 2_000_000, 2_000_000]
    assert fair_values(current, pay[:299])[0].isna().all()
    assert fair_values(current.assign(avpm=-4), pay)[0].isna().all()


def test_fit_recovers_one_curve_from_salary_ranks_not_individual_contracts():
    # Impact 0, 1, 2, 4 with k=2, a $2M base and a $12M multiplier.
    current = pd.DataFrame({"avpm": [-2, 0, 2, 6] * 75, "proj_minutes": 24})
    pay = pd.Series([34, 14, 6, 2] * 75) * 1_000_000  # reverse player order
    values, fit = fair_values(current, pay)
    assert fit["k"] == pytest.approx(2, abs=1e-4)
    assert fit["multiplier"] == pytest.approx(12_000_000, rel=1e-5)
    assert abs(values.sum() - pay.sum()) <= len(pay) / 2  # rounded to dollars
    assert list(values[:4]) == pytest.approx([2e6, 6e6, 14e6, 34e6], abs=10)

    # Contract limits don't impose a ceiling, even for a player in the fit.
    current.loc[3, "avpm"] = 10
    values, _ = fair_values(current, pay)
    assert values[3] > pay.max()
    assert abs(values.sum() - pay.sum()) <= len(pay) / 2


def test_calibration_ignores_future_contracts_and_duplicate_ids():
    with duckdb.connect() as db:
        assert _salaries(db, 2027, "2026-12-01").empty
        db.execute("""CREATE TABLE contracts AS SELECT * FROM (VALUES
            (1, 2027, '2026-11-30', 200), (1, 2027, '2026-11-30', 100),
            (2, 2027, '2026-12-02', 300), (3, 2028, '2026-11-30', 400)
        ) t(player_id, season, as_of, salary)""")
        assert _salaries(db, 2027, "2026-12-01").to_dict() == {1: 200}
