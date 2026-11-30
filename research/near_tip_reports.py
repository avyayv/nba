"""Resolve the freshest verified official injury report in a bounded pre-tip lookup."""

import datetime as dt
import gzip
import json
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
from availability_forecasts import adjustment, norm
from injury_reports import CACHE, ROOT, parse

ARCHIVE = Path("output/timed-injuries")
ET = ZoneInfo("America/New_York")


def load(key):
    path = ARCHIVE / (key + ".txt.gz")
    miss = ARCHIVE / (key + ".not-found")
    # A legacy .missing receipt conflates HTTP 403 and 404; preserve it as unknown.
    if (ARCHIVE / (key + ".missing")).exists():
        return
    if path.exists() or miss.exists():
        return
    try:
        with urllib.request.urlopen(f"{ROOT}{key}.pdf", timeout=12) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            miss.touch()
            return
        raise
    text = subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=raw, stdout=subprocess.PIPE, check=True
    ).stdout
    stamp, _ = parse(text.decode())
    assert stamp.date().isoformat() == key[:10]
    path.write_bytes(gzip.compress(text))


def candidates(end):
    t = end.astimezone(ET)
    t = t.replace(minute=t.minute // 15 * 15, second=0, microsecond=0)
    keys = []
    for i in range(5):
        d = t - dt.timedelta(minutes=15 * i)
        if d.date() != t.date():
            continue
        if t.date() < dt.date(2025, 10, 1):
            if d.minute == 30:
                keys.append(d.strftime("%Y-%m-%d_%I%p"))
        else:
            keys.append(d.strftime("%Y-%m-%d_%I_%M%p"))
    return keys


@lru_cache(maxsize=24)
def read(path):
    return parse(gzip.decompress(path.read_bytes()).decode())


def main(data):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        games = db.sql(
            "select game_id,game_date,home,away from games "
            "where game_date between '2023-11-29' and '2026-11-27' order by game_date,game_id"
        ).fetchall()
    slates = []
    keys = set()
    for gid, day, h, a in games:
        with gzip.open(data / "nba/boxscore" / f"{gid}.json.gz") as f:
            tip = dt.datetime.fromisoformat(json.load(f)["game"]["gameTimeUTC"])
        end = tip - dt.timedelta(minutes=5)
        ks = candidates(end)
        keys.update(ks)
        slates.append((gid, day, h, a, end, ks))
    with ThreadPoolExecutor(3) as pool:
        for i, _ in enumerate(pool.map(load, sorted(keys)), 1):
            if i % 300 == 0:
                print("lookups", i, "/", len(keys), flush=True)
    rosters = pd.read_csv("output/rotations.csv.gz", dtype={"id": str}).groupby(["id", "team"])
    rows = []
    for gid, day, h, a, end, ks in slates:
        baseline = CACHE / (day + ".txt.gz")
        chosen = None
        match = (day, f"{a}@{h}")
        for path in [baseline, *[ARCHIVE / (k + ".txt.gz") for k in ks]]:
            if not path.exists():
                continue
            stamp, groups = read(path)
            if stamp <= end and match in groups and (chosen is None or stamp > chosen[0]):
                chosen = (stamp, groups[match], path != baseline)
        delta = 0
        if chosen:
            out = {norm(n) for n in chosen[1]}
            delta = adjustment(rosters.get_group((gid, h)), out) - adjustment(
                rosters.get_group((gid, a)), out
            )
        rows.append(
            (gid, delta, chosen[0].isoformat() if chosen else None, chosen[2] if chosen else False)
        )
    pd.DataFrame(rows, columns=["id", "near_delta", "report_stamp", "improved_report"]).to_csv(
        "output/near-tip-adjustments.csv", index=False
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
