"""Cache the official evening injury report; use the timestamp printed inside, not the URL."""

import datetime as dt
import gzip
import re
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

CACHE = Path("output/injuries")
ROOT = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"


def fetch(day):
    path = CACHE / (day + ".txt.gz")
    if path.exists():
        return True
    for suffix in ("05PM", "05_30PM") if day < "2025-10" else ("05_30PM", "05PM"):
        try:
            with urllib.request.urlopen(f"{ROOT}{day}_{suffix}.pdf", timeout=12) as r:
                pdf = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                continue
            raise
        text = subprocess.run(
            ["pdftotext", "-layout", "-", "-"], input=pdf, stdout=subprocess.PIPE, check=True
        ).stdout
        stamp, _ = parse(text.decode())
        assert stamp.date().isoformat() == day
        path.write_bytes(gzip.compress(text))
        return True
    return False


def statuses(text):
    m = re.search(r"Injury Report:\s*(\d+/\d+/\d+\s+\d+:\d+\s+[AP]M)", text)
    stamp = dt.datetime.strptime(m[1], "%m/%d/%y %I:%M %p").replace(
        tzinfo=ZoneInfo("America/New_York")
    )
    day = match = None
    listed = {}
    for line in text.splitlines():
        d = re.match(r"\s*(\d\d/\d\d/\d{4})\b", line)
        if d:
            day = dt.datetime.strptime(d[1], "%m/%d/%Y").date().isoformat()
            match = None
        game = re.search(r"\b([A-Z]{2,3}@[A-Z]{2,3})\b", line)
        if game:
            match = game[1]
            listed.setdefault((day, match), {})
        if not match:
            continue
        columns = re.split(r"\s{2,}", line.strip())
        for i, status in enumerate(columns[1:], 1):
            if status not in {"Out", "Available", "Probable", "Questionable", "Doubtful"}:
                continue
            name = columns[i - 1]
            parts = name.split(", ")
            if len(parts) == 2:
                listed[day, match][parts[1] + " " + parts[0]] = status
            break
    return stamp, listed


def parse(text):
    stamp, groups = statuses(text)
    return stamp, {
        game: {n for n, s in status.items() if s == "Out"} for game, status in groups.items()
    }


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(sys.argv[1], read_only=True) as db:
        days = [
            r[0]
            for r in db.sql(
                "select distinct game_date from games "
                "where game_date between '2023-11-29' and '2026-11-27' order by 1"
            ).fetchall()
        ]
    with ThreadPoolExecutor(3) as pool:
        print("reports", sum(pool.map(fetch, days)), "dates", len(days))
