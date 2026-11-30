"""Recheck the closest pre-tip official NBA injury report, never trust legacy 403 misses.

Choose the closest scheduled publication (not more than one network request per
unique date/slot). Prefer the newest verified, matching sheet across that file,
older cached near-tip reports, and the standard daily sheet. A coverage failure
is not evidence that a player was healthy. No post-tip reports or target boxes.
"""

import gzip
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from availability_forecasts import adjustment, norm
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from injury_reports import CACHE, ROOT, statuses
from near_tip_reports import ARCHIVE, candidates
from standings_incentive import standings

FRESH = live.OUT / "rechecked-reports"


@lru_cache(maxsize=32)
def parsed(p):
    return statuses(gzip.decompress(p.read_bytes()).decode())


def resolve(k):
    p = FRESH / (k + ".txt.gz")
    old = ARCHIVE / (k + ".txt.gz")
    if old.exists() or p.exists() or (FRESH / (k + ".404")).exists():
        return "cached"
    try:
        response = subprocess.run(
            ["curl", "-sSL", "--max-time", "10", "-w", "\n%{http_code}", ROOT + k + ".pdf"],
            capture_output=True,
            check=True,
        ).stdout
        raw, status = response.rsplit(b"\n", 1)
        if status == b"404":
            (FRESH / (k + ".404")).touch()
        if status != b"200":
            return "http_" + status.decode()
        if not raw.startswith(b"%PDF"):
            return "not_pdf"
        txt = subprocess.run(
            ["pdftotext", "-layout", "-", "-"], input=raw, capture_output=True, check=True
        ).stdout
        stamp, _ = statuses(txt.decode())
        assert stamp.date().isoformat() == k[:10]
        p.write_bytes(gzip.compress(txt))
        return "retrieved"
    except (OSError, ValueError, subprocess.CalledProcessError):
        return "unavailable"


def features(data, ids, *, offline=False):
    FRESH.mkdir(exist_ok=True)
    todo = []
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        games = (
            db.sql("select game_id id,game_date,home,away from games").df().set_index("id").loc[ids]
        )
        b = db.sql("""select game_id,game_date,team,player_id,name,minutes from box
           where minutes>0 and season>=2021 order by game_date,game_id""").df()
    for r in games.itertuples():
        with gzip.open(data / "nba/boxscore" / f"{r.Index}.json.gz") as f:
            end = datetime.fromisoformat(json.load(f)["game"]["gameTimeUTC"]) - timedelta(minutes=5)
        ks = candidates(end)
        todo.append((r.Index, r.game_date, r.home, r.away, end, ks))
    keys = sorted({v[-1][0] for v in todo if v[-1]})
    from collections import Counter

    with ThreadPoolExecutor(3) as pool:
        if not offline:
            print("downloads", dict(Counter(pool.map(resolve, keys))), flush=True)
    roster = dict(
        tuple(pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str}).groupby(["id", "team"]))
    )
    reports = {}
    timing = {}
    for gid, day, h, a, end, ks in todo:
        match = (day, f"{a}@{h}")
        best = None
        flags = {}
        for path in [
            CACHE / (day + ".txt.gz"),
            *[root / (k + ".txt.gz") for k in ks for root in (ARCHIVE, FRESH)],
        ]:
            if not path.exists():
                continue
            stamp, groups = parsed(path)
            if (best is None or stamp > best) and stamp <= end and groups.get(match):
                best = stamp
                flags = {norm(n): s for n, s in groups[match].items()}
        reports[gid] = flags
        timing[gid] = best.isoformat() if best else None
    prior = {}
    rating = {}
    rows = []
    byday = dict(tuple(games.groupby("game_date")))
    for day, slate in b.groupby("game_date", sort=True):
        pending = {}
        if day in byday:
            for g in byday[day].itertuples():
                gid = g.Index
                flag = reports[gid]
                out = {n for n, s in flag.items() if s == "Out"}
                delta = ret = missing = 0.0
                for t, sign in [(g.home, 1), (g.away, -1)]:
                    r = roster[gid, t]
                    delta += sign * adjustment(r, out)
                    weights = dict(zip(r.pid, r.share, strict=True))
                    values = dict(zip(r.pid, r.avpm, strict=True))
                    pending.update(values)
                    avg = np.average(r.avpm, weights=r.share)
                    for pid, (team, name, role, last) in prior.items():
                        if team != t or name not in flag or (pd.Timestamp(day) - last).days > 180:
                            continue
                        st = flag[name]
                        share = weights.get(pid, 0.0)
                        quality = values.get(pid, rating.get(pid, -2))
                        rel = quality - avg
                        if st == "Available":
                            ret += sign * max(0, role / 48 - share) * rel
                        if st == "Out":
                            missing -= sign * share * max(0, quality - 2)
                rows.append((gid, timing[gid], delta, ret, missing))
        rating.update(pending)
        for p in slate.itertuples():
            last = prior.get(p.player_id)
            role = 0.85 * (last[2] if last else 18) + 0.15 * p.minutes
            prior[p.player_id] = (p.team, norm(p.name), role, pd.Timestamp(day))
    return pd.DataFrame(
        rows, columns=["id", "report_stamp", "fresh_delta", "fresh_return", "missing_star"]
    )


if __name__ == "__main__":
    d = Path(sys.argv[1])
    x = panel()
    n = len(x)
    f = features(d, x.id.unique(), offline="--offline" in sys.argv[2:])
    f.to_csv(live.OUT / "fresh-report-features.csv", index=False)
    x = (
        x.merge(f, on="id", validate="many_to_one")
        .merge(
            pd.read_parquet(live.OUT / "inferred-five-features.parquet"),
            on=["id", "epoch"],
            validate="one_to_one",
        )
        .merge(standings(d), on="id", validate="many_to_one")
    )
    assert len(x) == n
    cols = list(f.columns[2:])
    x[cols] = x[cols].mul(x.home, axis=0)
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    x["fresh_rotation"] = x.progress * (x.avpm + x.fresh_delta)
    base = live.SPECS["rotation"] + [
        EXTRA[2],
        EXTRA[3],
        "season_rotation",
        "expected_starter_premium",
        "starting_surprise",
    ]
    changed = x[(x.fresh_delta - x.injury_delta).abs() > 1e-6]
    print(
        "changed game ratings, train and test",
        changed.groupby(changed.date >= live.SPLIT).id.nunique().to_dict(),
        flush=True,
    )
    fresh = [
        {"injury_delta": "fresh_delta", "season_rotation": "fresh_rotation"}.get(k, k) for k in base
    ]
    evaluate(
        x,
        {
            "locked": base,
            "official_out": fresh,
            "back_or_out": fresh + ["fresh_return", "missing_star"],
        },
        "refreshed-reports",
    )
