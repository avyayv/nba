"""The database: writes land all at once or not at all; parsed seasons come back intact."""

import duckdb
import pandas as pd
import pytest

from nba.data import store
from nba.data.seasons import load_parsed, save_parsed


def test_a_failed_write_leaves_the_last_good_database(tmp_path):
    path = tmp_path / "nba.duckdb"
    with store.writer(path) as db:
        store.replace(db, "players", pd.DataFrame({"id": [1], "name": ["Jokić"]}))
    with pytest.raises(RuntimeError), store.writer(path) as db:
        store.replace(db, "players", pd.DataFrame({"id": [2], "name": ["Half-written"]}))
        raise RuntimeError("the night's run fell over")
    reader = store.Reader(path).cursor()
    assert reader.execute("SELECT name FROM players").fetchall() == [("Jokić",)]
    assert not (tmp_path / "nba.duckdb.building").exists()


def test_parsed_seasons_round_trip_and_only_a_complete_matching_parse_is_reused(tmp_path):
    events = pd.DataFrame({"game_id": ["g1", "g1"], "season": [2010, 2010], "pts_home": [2, 0]})
    box = pd.DataFrame(
        {"game_id": ["g1"], "season": [2010], "player_id": [7], "pfd": [float("nan")]}
    )
    report = {"excluded": {"g2": ["lineup sizes"]}, "warnings": {}}
    with store.writer(tmp_path / "nba.duckdb") as db:
        save_parsed(db, 2010, "regular", "1_legacy2", True, report, {"events": events, "box": box})
        save_parsed(db, 2011, "regular", "1_legacy2", False, report, {"events": events, "box": box})
        back = load_parsed(db, 2010, "regular", "1_legacy2")
        pd.testing.assert_frame_equal(back.events, events, check_dtype=False)
        assert back.box["pfd"].isna().all()  # untracked stays missing, not zero
        assert back.excluded == report["excluded"]
        assert load_parsed(db, 2010, "regular", "1_legacy3") is None  # parser changed
        assert load_parsed(db, 2011, "regular", "1_legacy2") is None  # incomplete load


def test_a_running_reader_serves_each_new_build(tmp_path):
    path = tmp_path / "nba.duckdb"
    reader = store.Reader(path)
    for name in ("Jokić", "Reaves"):
        with store.writer(path) as db:
            store.replace(db, "players", pd.DataFrame({"id": [1], "name": [name]}))
        assert reader.cursor().execute("SELECT name FROM players").fetchall() == [(name,)]


def test_the_reader_is_read_only_and_sandboxed(tmp_path):
    path = tmp_path / "nba.duckdb"
    with store.writer(path) as db:
        store.replace(db, "players", pd.DataFrame({"id": [1], "name": ["Jokić"]}))
    (tmp_path / "secret.csv").write_text("a\n1\n")
    cur = store.Reader(path).cursor()
    for q in [
        "INSERT INTO players VALUES (2, 'x')",
        f"SELECT * FROM read_csv('{tmp_path / 'secret.csv'}')",
        f"ATTACH '{tmp_path / 'other.duckdb'}' AS other",
        "SET enable_external_access = true",
    ]:
        with pytest.raises(duckdb.Error):
            cur.execute(q).fetchall()
