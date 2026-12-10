"""Bios, the draft, awards and transactions, built from cached stats.nba.com documents."""

import pandas as pd

from nba.data import people, store
from nba.data.client import _write


def _rs(headers, rows):
    return {"resultSets": [{"headers": headers, "rowSet": rows}]}


INDEX_HEADERS = [
    "PERSON_ID", "PLAYER_LAST_NAME", "PLAYER_FIRST_NAME", "TEAM_ID", "TEAM_ABBREVIATION",
    "JERSEY_NUMBER", "POSITION", "HEIGHT", "WEIGHT", "COLLEGE", "COUNTRY", "DRAFT_YEAR",
    "DRAFT_ROUND", "DRAFT_NUMBER", "ROSTER_STATUS", "FROM_YEAR", "TO_YEAR",
]  # fmt: skip
INDEX = _rs(
    INDEX_HEADERS,
    [
        [
            1631117,
            "Kessler",
            "Walker",
            1610612747,
            "LAL",
            "14",
            "C",
            "7-1",
            "245",
            "Auburn",
            "USA",
            2022,
            1,
            22,
            1.0,
            "2022",
            "2026",
        ],
        [
            203497,
            "Gobert",
            "Rudy",
            1610612750,
            "MIN",
            "27",
            "C",
            "7-1",
            "258",
            "Cholet",
            "France",
            2013,
            1,
            27,
            1.0,
            "2013",
            "2026",
        ],
        [
            1628386,
            "Undrafted",
            "Ure",
            1610612750,
            "MIN",
            "5",
            "G",
            "6-2",
            "190",
            "",
            "USA",
            None,
            None,
            None,
            None,
            "2017",
            "2019",
        ],
        [
            76001,
            "Abdelnaby",
            "Alaa",
            0,
            "",
            "",
            "F",
            "6-10",
            "240",
            "Duke",
            "USA",
            1990,
            1,
            25,
            None,
            "1990",
            "1994",
        ],
    ],
)
DRAFT = _rs(
    ["PERSON_ID", "PLAYER_NAME", "SEASON", "ROUND_NUMBER", "ROUND_PICK", "OVERALL_PICK", "DRAFT_TYPE",
     "TEAM_ABBREVIATION", "ORGANIZATION", "ORGANIZATION_TYPE"],
    [
        [1631117, "Walker Kessler", "2022", 1, 22, 22, "Draft", "MEM", "Auburn", "College/University"],
        [203497, "Rudy Gobert", "2013", 1, 27, 27, "Draft", "DEN", "Cholet", "Other Team/Club"],
        [99, "Territorial", "1950", 0, 0, 0, "Territorial", "PHI", "", ""],
    ],
)  # fmt: skip
AWARD_HEADERS = ["PERSON_ID", "FIRST_NAME", "LAST_NAME", "TEAM", "DESCRIPTION", "ALL_NBA_TEAM_NUMBER",
                 "SEASON", "MONTH", "WEEK", "CONFERENCE", "TYPE", "SUBTYPE1", "SUBTYPE2", "SUBTYPE3"]  # fmt: skip
GOBERT_AWARDS = _rs(
    AWARD_HEADERS,
    [
        [203497, "Rudy", "Gobert", "Utah Jazz", "NBA Defensive Player of the Year", "", "2017-18", None, None, "", "Award", "", "", ""],
        [203497, "Rudy", "Gobert", "Utah Jazz", "All-NBA", "1", "2021-22", None, None, "", "Award", "", "", ""],
    ],
)  # fmt: skip
MOVEMENT = {
    "NBA_Player_Movement": {
        "rows": [
            {"Transaction_Type": "Trade", "TRANSACTION_DATE": "2026-07-06T00:00:00",
             "TRANSACTION_DESCRIPTION": "In a trade with Utah, Los Angeles Lakers acquired Walker Kessler.",
             "TEAM_ID": 1610612747.0, "TEAM_SLUG": "lakers", "PLAYER_ID": 1631117.0},
            {"Transaction_Type": "Signing", "TRANSACTION_DATE": "2025-07-01T00:00:00",
             "TRANSACTION_DESCRIPTION": "Minnesota re-signed Rudy Gobert.",
             "TEAM_ID": 1610612750.0, "TEAM_SLUG": "timberwolves", "PLAYER_ID": 203497.0},
        ]
    }
}  # fmt: skip


def _cache(tmp_path):
    root = tmp_path / "people"
    _write(root / "playerindex.json.gz", INDEX)
    _write(root / "drafthistory.json.gz", DRAFT)
    _write(root / "movement.json.gz", MOVEMENT)
    _write(
        root / "info" / "1631117.json.gz",
        _rs(["PERSON_ID", "BIRTHDATE"], [[1631117, "2001-07-26T00:00:00"]]),
    )
    _write(root / "awards" / "203497.json.gz", GOBERT_AWARDS)
    _write(root / "awards" / "1631117.json.gz", _rs(AWARD_HEADERS, []))
    return tmp_path


def test_heights_read_feet_and_inches():
    assert [people.height_inches(h) for h in ("7-1", "6-10", "", None, "6")] == [
        85,
        82,
        None,
        None,
        None,
    ]


def test_bios_for_players_since_2003_04_with_birth_dates_and_who_drafted_them(tmp_path):
    t = people.build_tables(_cache(tmp_path))
    bios = t["bios"].set_index("player_id")
    assert set(bios.index) == {1631117, 203497, 1628386}  # Abdelnaby retired in 1994
    k = bios.loc[1631117]
    assert (k["height_in"], k["weight_lb"], k["birth_date"], k["team"]) == (
        85,
        245,
        "2001-07-26",
        "LAL",
    )
    assert (k["draft_year"], k["draft_round"], k["draft_pick"], k["draft_team"]) == (
        2022,
        1,
        22,
        "MEM",
    )
    assert bios.loc[203497, "draft_team"] == "DEN"
    assert pd.isna(bios.loc[203497, "birth_date"])  # not fetched yet: missing, never guessed
    undrafted = bios.loc[1628386]
    assert pd.isna(undrafted["draft_year"]) and pd.isna(undrafted["draft_team"])


def test_draft_awards_and_transactions(tmp_path):
    t = people.build_tables(_cache(tmp_path))
    assert t["draft"]["name"].tolist() == [
        "Walker Kessler",
        "Rudy Gobert",
    ]  # territorial picks left out
    awards = t["awards"]
    assert awards["season"].tolist() == ["2017-18", "2021-22"]
    assert awards["award"].tolist() == ["NBA Defensive Player of the Year", "All-NBA"]
    assert pd.isna(awards["team_number"].iloc[0]) and awards["team_number"].iloc[1] == 1
    moves = t["transactions"]
    assert moves["date"].tolist() == ["2025-07-01", "2026-07-06"]
    assert moves["team"].tolist() == ["MIN", "LAL"]
    assert moves["player_id"].tolist() == [203497, 1631117]


def test_tables_land_in_the_database_and_nothing_cached_writes_nothing(tmp_path):
    with store.writer(tmp_path / "nba.duckdb") as db:
        assert people.write_tables(db, tmp_path / "empty") == []
        assert sorted(people.write_tables(db, _cache(tmp_path))) == [
            "awards",
            "bios",
            "draft",
            "transactions",
        ]
        assert db.execute("SELECT height_in FROM bios WHERE player_id = 1631117").fetchone() == (
            85,
        )
