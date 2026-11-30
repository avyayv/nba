"""Research-only regressions for forecast cutoffs."""

import gzip
import json

import duckdb
import numpy as np
from player_forecasts import build
from pregame_quotes import halftime, latest


def test_target_box_and_outcome_cannot_change_pregame_features():
    db = duckdb.connect()
    db.execute(
        "create table games(game_id varchar, game_date varchar,home varchar,away varchar,"
        "home_pts int,away_pts int)"
    )
    db.execute(
        "create table box(game_id varchar,game_date varchar,team varchar,"
        "player_id int,minutes double,off_poss int,def_poss int)"
    )
    for n, (day, score) in enumerate(
        [("2023-11-25", 105), ("2023-11-27", 114), ("2023-11-29", 110)]
    ):
        db.execute("insert into games values (?,?,?,?,?,?)", [str(n), day, "A", "B", score, 100])
        db.executemany(
            "insert into box values (?,?,?,?,?,?,?)",
            [(str(n), day, t, p + n % 2, 48, 98, 98) for t, p in [("A", 10), ("B", 20)]],
        )
    before = build(db, 365, 5)
    db.execute("update games set home_pts=80 where game_id='2'")
    db.execute("update box set player_id=999,minutes=2 where game_id='2'")
    after = build(db, 365, 5)
    assert before.won.iloc[0] != after.won.iloc[0]
    np.testing.assert_allclose(
        before[["impact", "rest", "form"]], after[["impact", "rest", "form"]]
    )
    db.close()


def test_cutoff_rejects_settlement_stale_and_late_edits(tmp_path):
    assert latest([(100, 0.3), (185, 0.4), (201, 0.99)], 200, 30) == (185, 0.4)
    assert latest([(100, 0.3), (201, 0.99)], 200, 30) == (None, None)
    path = tmp_path / "nba/playbyplay/x.json.gz"
    path.parent.mkdir(parents=True)
    action = dict(
        period=2,
        actionType="period",
        subType="end",
        timeActual="2026-01-01T00:00:00Z",
        edited="2026-01-01T00:00:01Z",
        scoreHome="63",
        scoreAway="60",
    )

    def save():
        path.write_bytes(gzip.compress(json.dumps({"game": {"actions": [action]}}).encode()))

    save()
    assert halftime(tmp_path, "x")[1] == 3
    action["edited"] = "2026-01-01T00:03:00Z"
    save()
    assert halftime(tmp_path, "x") is None


def test_quarter_minutes_do_not_credit_bench_player_before_substitution():
    from half_minutes import quarter

    def action(pid, clock, kind, sub=""):
        return dict(
            period=1, teamTricode="BOS", personId=pid, clock=clock, actionType=kind, subType=sub
        )

    starters = [action(p, "PT11M00.00S", "2pt") for p in range(1, 6)]
    out = action(2, "PT03M30.00S", "substitution", "out")
    entered = action(6, "PT03M30.00S", "substitution", "in")
    assert quarter([*starters, out, entered], "BOS", 1) == {
        1: 720,
        2: 510,
        3: 720,
        4: 720,
        5: 720,
        6: 210,
    }
    assert quarter([*starters, entered], "BOS", 1) is None


def test_report_diagnosis_belongs_to_the_out_player_and_matchup():
    from conditional_curves import reasons

    text = """01/02/2025   BOS@NYK   Example, A   Out   Injury/Illness - Right Ankle; Sprain
                         Other, B     Out   Personal Reasons
                         Third, C     Out
                                            Injury/Illness - Left Knee; Surgery
                 LAL@DEN   Fourth, D   Available   Injury/Illness - Back; Soreness"""
    assert reasons(text) == {("2025-01-02", "BOS@NYK", "aexample"): "ankle_foot/sprain"}


def test_ligament_report_keeps_wrapped_grade_and_does_not_infer_tissue():
    from ligament_returns import parse_ligament

    text = """01/15/2024  BOS@LAL                            Injury/Illness - Right ACL; 3rd Degree
                         First, One        Out
                                                       Sprain

                         Second, Two       Out         Injury/Illness - Left Ankle; Sprain

                         Third, Three      Out         Injury/Illness - Left Knee; Sprain

                         Fourth, Four      Out         Injury/Illness - Right ACL; Repair"""
    diagnoses = {p: label for _, _, p, label, _ in parse_ligament(text)}
    assert diagnoses == {
        "onefirst": "acl/tear_or_grade3",
        "twosecond": "ankle/sprain_not_specified_high",
        "fourfourth": "acl/operative",
    }
