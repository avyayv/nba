import duckdb
import pandas as pd

from nba.algorithms.fair_value import fair_values
from nba.web.build import _salaries


def test_payroll_is_redistributed_by_projected_role_even_for_unmatched_players():
    current = pd.DataFrame({"avpm": [0.0] * 304, "proj_minutes": [24.0] * 304})
    current.loc[300:] = [[2, 24], [2, 3], [8, 0], [-3, 40]]
    pay = pd.Series([2_000_000, 18_000_000] * 150)
    values, fit = fair_values(current, pay)
    assert fit == {"floor": 2_000_000, "per_point": 8_000_000, "matches": 300}
    assert values[:300].sum() == pay.sum()
    assert list(values[300:]) == [18_000_000, 4_000_000, 2_000_000, 2_000_000]
    assert fair_values(current, pay[:299])[0].isna().all()
    assert fair_values(current.assign(avpm=-4), pay)[0].isna().all()


def test_calibration_ignores_future_contracts_and_duplicate_ids():
    with duckdb.connect() as db:
        assert _salaries(db, 2027, "2026-12-01").empty
        db.execute("""CREATE TABLE contracts AS SELECT * FROM (VALUES
            (1, 2027, '2026-11-30', 200), (1, 2027, '2026-11-30', 100),
            (2, 2027, '2026-12-02', 300), (3, 2028, '2026-11-30', 400)
        ) t(player_id, season, as_of, salary)""")
        assert _salaries(db, 2027, "2026-12-01").to_dict() == {1: 200}
