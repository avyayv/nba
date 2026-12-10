"""Contracts from Basketball-Reference's page, matched to NBA ids."""

import gzip

import pandas as pd

from nba.data import contracts

PAGE = """<html><table id="player-contracts"><thead><tr>
<th data-stat="y1" class="center">2026-27</th></tr></thead><tbody>
<tr><th data-stat="ranker">1</th><td data-append-csv="kesslwa01" data-stat="player"><a>Walker Kessler</a></td>
<td data-stat="team_id"><a>LAL</a></td><td class="right " data-stat="y1" csk="30232558">$30,232,558</td>
<td class="right salary-pl" data-stat="y2" csk="31744186">$31,744,186</td><td class="right iz" data-stat="y3"></td>
<td data-stat="remain_gtd" csk="30232558">$30,232,558</td></tr>
<tr class="thead"><th data-stat="ranker">Rk</th><td data-stat="player">Player</td></tr>
<tr><th data-stat="ranker">2</th><td data-append-csv="hollaro01" data-stat="player"><a>Ron Holland</a></td>
<td data-stat="team_id"><a>DET</a></td><td class="right salary-tm" data-stat="y1" csk="8000000">$8,000,000</td>
<td data-stat="remain_gtd"></td></tr>
<tr><th data-stat="ranker">3</th><td data-append-csv="jokicni01" data-stat="player"><a>Nikola Joki&#263;</a></td>
<td data-stat="team_id"><a>DEN</a></td><td class="right " data-stat="y1" csk="55224526">$55,224,526</td>
<td data-stat="remain_gtd" csk="55224526"></td></tr>
<tr><th data-stat="ranker">4</th><td data-append-csv="smithja01" data-stat="player"><a>Jalen Smith</a></td>
<td data-stat="team_id"><a>BRK</a></td><td class="right " data-stat="y1" csk="1000000">$1,000,000</td></tr>
</tbody></table></html>"""
BIOS = pd.DataFrame(
    {
        "player_id": [1631117, 1641842, 203999, 1, 2],
        "name": [
            "Walker Kessler",
            "Ronald Holland II",
            "Nikola Jokic",
            "Jalen Smith",
            "Jalen Smith",
        ],
        "team": ["LAL", "DET", "DEN", "BKN", "CHI"],
    }
)


def test_each_contract_season_with_options_and_guarantees():
    rows, first = contracts.parse(PAGE)
    assert first == 2027
    k = rows[rows.bbref_id == "kesslwa01"]
    assert k["season"].tolist() == [2027, 2028] and k["salary"].tolist() == [30232558, 31744186]
    assert pd.isna(k["option"].iloc[0]) and k["option"].iloc[1] == "player"
    assert set(k["guaranteed"]) == {30232558}
    holland = rows[rows.bbref_id == "hollaro01"].iloc[0]
    assert holland["option"] == "team" and pd.isna(holland["guaranteed"])
    assert rows[rows.bbref_id == "jokicni01"].iloc[0]["name"] == "Nikola Jokić"


def test_ids_match_by_name_then_team_then_initial():
    rows, _ = contracts.parse(PAGE)
    ids = dict(zip(rows["bbref_id"], contracts.match_ids(rows, BIOS), strict=True))
    assert ids == {"kesslwa01": 1631117, "hollaro01": 1641842, "jokicni01": 203999, "smithja01": 1}


def test_a_missing_or_reshaped_page_gives_no_table(tmp_path):
    assert contracts.contract_table(tmp_path, BIOS) is None
    path = tmp_path / "contracts" / "players.html.gz"
    path.parent.mkdir()
    path.write_bytes(gzip.compress(b"<html>maintenance</html>"))
    assert contracts.contract_table(tmp_path, BIOS) is None
    path.write_bytes(gzip.compress(PAGE.encode()))
    table = contracts.contract_table(tmp_path, BIOS)
    assert list(table.columns) == contracts.COLUMNS and table["player_id"].notna().all()
