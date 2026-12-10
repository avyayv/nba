"""Player contracts and salaries, from Basketball-Reference's contracts page.

The NBA publishes no salaries, so this is the one table the site takes from elsewhere:
``https://www.basketball-reference.com/contracts/players.html`` lists every player under
contract with his salary for this season and up to five more, which seasons are team or
player options, and how much is still guaranteed. One request a night (``fetch``); a
failed fetch keeps the last copy. The page is untrusted text: parsed with regular
expressions over its one table, never executed.

Basketball-Reference has its own player ids, so each row is matched to an NBA id by name
(accents, punctuation and suffixes ignored) and, when two players share a name, by team
(``match_ids``). A player it can't match keeps his row with ``player_id`` missing.

Table ``contracts``, one row per player per contract season:

    player_id, bbref_id, name, team   team as Basketball-Reference abbreviates it
    season          the season's end year, as everywhere on the site (2027 = 2026-27)
    salary          dollars
    option          'team', 'player' or missing
    guaranteed      the player's remaining guaranteed money from this season on (the same
                    on each of his rows)
    as_of           the day the page was fetched
"""

from __future__ import annotations

import gzip
import html as htmllib
import logging
import re
import unicodedata
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

URL = "https://www.basketball-reference.com/contracts/players.html"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
COLUMNS = [
    "player_id", "bbref_id", "name", "team", "season", "salary", "option", "guaranteed",
    "as_of",
]  # fmt: skip
# Basketball-Reference's abbreviations that differ from the NBA's.
TEAM_TO_NBA = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}


def _path(cache_dir: Path) -> Path:
    return Path(cache_dir) / "contracts" / "players.html.gz"


def fetch(cache_dir: Path, timeout: float = 30.0) -> bool:
    """Download today's page into the cache. Returns False (keeping the last copy) if the
    page can't be fetched or doesn't hold the contracts table."""
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = resp.read()
        if b'id="player-contracts"' not in body:
            raise ValueError("no player-contracts table")
    except Exception as exc:  # noqa: BLE001 - any failure keeps yesterday's contracts
        log.warning("contracts: %s: %s; keeping the last copy", URL, exc)
        return False
    path = _path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(gzip.compress(body))
    part.replace(path)
    return True


def _text(cell: str) -> str:
    return htmllib.unescape(re.sub(r"<[^>]*>", "", cell)).strip()


def parse(page: str) -> tuple[pd.DataFrame, int]:
    """The page's rows (one per player per season) and the first season's end year."""
    start = page.find('id="player-contracts"')
    end = page.find("</table>", start)
    if start < 0 or end < 0:
        raise ValueError("player-contracts table not found")
    table = page[start:end]
    head = re.search(r'data-stat="y1"[^>]*>(\d{4})-\d{2}<', table)
    if not head:
        raise ValueError("no first-season header")
    first = int(head.group(1)) + 1  # "2026-27" -> 2027
    rows = []
    for tr in re.split(r"<tr[\s>]", table[table.find("<tbody") :])[1:]:
        cells = {
            m.group(2): (m.group(1) + " " + m.group(3), m.group(4))
            for m in re.finditer(r'<t[hd]([^>]*)data-stat="([^"]+)"([^>]*)>(.*?)</t[hd]>', tr, re.S)
        }
        attrs, body = cells.get("player", ("", ""))
        bbref = re.search(r'data-append-csv="([^"]+)"', attrs)
        if not bbref:
            continue  # the header rows repeated through the table
        gtd = re.search(r'csk="(\d+)"', cells.get("remain_gtd", ("", ""))[0])
        for k in range(1, 7):
            attrs_k = cells.get(f"y{k}", ("", ""))[0]
            amount = re.search(r'csk="(\d+)"', attrs_k)
            if not amount:
                continue
            cls = re.search(r'class="([^"]*)"', attrs_k)
            cls = cls.group(1) if cls else ""
            option = "team" if "salary-tm" in cls else "player" if "salary-pl" in cls else None
            rows.append(
                {
                    "bbref_id": bbref.group(1),
                    "name": _text(body),
                    "team": _text(cells.get("team_id", ("", ""))[1]) or None,
                    "season": first + k - 1,
                    "salary": int(amount.group(1)),
                    "option": option,
                    "guaranteed": int(gtd.group(1)) if gtd else None,
                }
            )
    return pd.DataFrame(rows), first


def name_key(name: str) -> str:
    """'Nikola Jokić' and 'Nikola Jokic', 'Jaren Jackson Jr.' and 'Jaren Jackson' agree."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = re.sub(r"[^a-z ]", "", plain.replace("-", " ")).split()
    return " ".join(w for w in words if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _initial_last(key: str) -> str:
    words = key.split()
    return f"{words[0][0]} {words[-1]}" if words else ""


def match_ids(rows: pd.DataFrame, bios: pd.DataFrame) -> pd.Series:
    """Each row's NBA id: by name, then by team when the name isn't unique."""
    by_name: dict[str, list[tuple[int, str | None]]] = {}
    by_initial: dict[tuple[str, str | None], list[int]] = {}
    for b in bios.itertuples(index=False):
        key = name_key(b.name)
        by_name.setdefault(key, []).append((int(b.player_id), b.team))
        by_initial.setdefault((_initial_last(key), b.team), []).append(int(b.player_id))

    def one(name: str, team: str | None):
        team = TEAM_TO_NBA.get(team or "", team)
        key = name_key(name)
        found = by_name.get(key, [])
        if len(found) > 1:
            found = [f for f in found if f[1] == team] or found
        if len(found) == 1:
            return found[0][0]
        # "Ron Holland" is "Ronald Holland II" to the NBA: first initial, last name and team.
        same = by_initial.get((_initial_last(key), team), []) if not found else []
        return same[0] if len(same) == 1 else pd.NA

    return pd.Series([one(n, t) for n, t in zip(rows["name"], rows["team"], strict=True)],
                     index=rows.index, dtype="Int64")  # fmt: skip


def contract_table(cache_dir: Path, bios: pd.DataFrame | None) -> pd.DataFrame | None:
    """The contracts table from the cached page, or None if there's no page yet."""
    path = _path(cache_dir)
    if not path.exists():
        return None
    try:
        rows, _ = parse(gzip.decompress(path.read_bytes()).decode("utf-8", "replace"))
    except ValueError as exc:  # the page changed shape: publish without contracts
        log.warning("contracts: %s", exc)
        return None
    if rows.empty:
        return pd.DataFrame(columns=COLUMNS)
    if bios is not None and len(bios):
        rows["player_id"] = match_ids(rows, bios)
    else:
        rows["player_id"] = pd.Series(pd.NA, index=rows.index, dtype="Int64")
    missing = rows.loc[rows["player_id"].isna(), "name"].unique()
    if len(missing):
        log.warning("contracts: %d players not matched to an NBA id: %s", len(missing),
                    ", ".join(missing[:10]))  # fmt: skip
    rows["as_of"] = datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()
    rows["guaranteed"] = rows["guaranteed"].astype("Int64")
    return rows[COLUMNS]
