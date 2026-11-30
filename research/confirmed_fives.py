"""Archived NBA daily lineup sheets: pre-tip availability and starting five.

Archive replay, not proof of feed arrival. For naive timestamps require eligibility even
in Pacific time, rather than assume that the timestamp is UTC. Reject the
whole team sheet unless every row qualifies and exactly five starters are named.
Unusable or absent sheets leave the baseline unchanged at the feature level.
"""

import gzip
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import live_basketball_replay as live
import numpy as np
import pandas as pd
from competitive_strength import evaluate, panel
from creator_availability import EXTRA
from standings_incentive import standings

CACHE = live.OUT / "confirmed-lineup-sheets"


def sheet(day):
    path = CACHE / f"{day}.json.gz"
    miss = CACHE / f"{day}.not-found"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))["games"]
    if miss.exists():
        return []
    url = "https://stats.nba.com/js/data/leaders/00_daily_lineups_" + day.replace("-", "") + ".json"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=10) as f:
                raw = f.read()
            games = json.loads(raw)["games"]
            path.write_bytes(gzip.compress(raw))
            return games
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss.touch()
                return []
            if e.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(2**attempt)


def eligible(rows, cutoff):
    def valid(p):
        if (
            not p.get("timestamp")
            or p.get("rosterStatus") not in ("Active", "Inactive")
            or p.get("lineupStatus") != "Confirmed"
        ):
            return False
        stamp = datetime.fromisoformat(p["timestamp"])
        stamp = stamp if stamp.tzinfo else stamp.replace(tzinfo=ZoneInfo("America/Los_Angeles"))
        return stamp <= cutoff and not (p.get("position") and p["rosterStatus"] != "Active")

    return (
        rows
        and all(map(valid, rows))
        and sum(bool(p.get("position")) for p in rows) == 5
        and len({p["personId"] for p in rows}) == len(rows)
    )


def features(data, x):
    dates = sorted(x.date.unique())
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        archive = {g["gameId"]: g for slate in pool.map(sheet, dates) for g in slate}
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        boxes = db.sql("""select game_date,player_id,minutes,starter from box where minutes>0
            and season>=2021 and season_type='regular' order by game_date""").df()
        games = db.sql("select game_id id,home,away from games").df().set_index("id")
    rot = pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str})
    rosters = dict(tuple(rot.groupby(["id", "team"])))
    slates = dict(tuple(x[["date", "id"]].drop_duplicates().groupby("date")))
    roles = {}
    ratings = {}
    rows = []
    for day, hist in boxes.groupby("game_date", sort=True):
        pending = {}
        if day in slates:
            for gid in slates[day].id:
                with gzip.open(data / "nba/boxscore" / f"{gid}.json.gz") as f:
                    cutoff = datetime.fromisoformat(
                        json.load(f)["game"]["gameTimeUTC"]
                    ) - timedelta(minutes=5)
                sheetgame = archive.get(gid, {})
                res = np.zeros(3)
                used = 0
                for side, t, sign in zip(
                    ("homeTeam", "awayTeam"), games.loc[gid], (1, -1), strict=True
                ):
                    roster = rosters[gid, t]
                    av = dict(zip(roster.pid, roster.avpm, strict=True))
                    pending.update(av)
                    shares = dict(zip(roster.pid, roster.share, strict=True))
                    team = sheetgame.get(side, {})
                    players = team.get("players", [])
                    if team.get("teamAbbreviation") != t or not eligible(players, cutoff):
                        continue
                    used += 1
                    active = [p for p in players if p["rosterStatus"] == "Active"]
                    ids = [p["personId"] for p in active]
                    values = np.array([av.get(i, ratings.get(i, -2)) for i in ids])
                    usual = np.array([48 * shares.get(i, 0) for i in ids])
                    start = np.array([bool(p["position"]) for p in active])
                    means = []
                    for i, is_start in zip(ids, start, strict=True):
                        mins, apps = roles.get((i, bool(is_start)), (0, 0))
                        means.append((mins + (28 if is_start else 10) * 3) / (apps + 3))
                    original = sum(shares[i] * av[i] for i in shares)
                    minutes = 0.5 * usual + 0.5 * np.array(means)
                    eligible_only = (
                        5 * np.average(values, weights=usual) if usual.sum() else original
                    )
                    five = 5 * np.average(values, weights=minutes)
                    res += sign * np.array(
                        [
                            eligible_only - original,
                            five - original,
                            np.mean(values[start]) - np.average(roster.avpm, weights=roster.share),
                        ]
                    )
                rows.append((gid, used, *res))
        ratings.update(pending)
        for p in hist.itertuples():
            k = (p.player_id, bool(p.starter))
            mins, apps = roles.get(k, (0, 0))
            roles[k] = (0.94 * mins + p.minutes, 0.94 * apps + 1)
    return pd.DataFrame(
        rows, columns=["id", "teams_confirmed", "active_change", "five_change", "starter_strength"]
    )


if __name__ == "__main__":
    data = Path(sys.argv[1])
    x = panel()
    n = len(x)
    feat = features(data, x)
    feat.to_csv(live.OUT / "confirmed-five-features.csv", index=False)
    x = x.merge(feat, on="id", validate="many_to_one").merge(
        standings(data), on="id", validate="many_to_one"
    )
    assert len(x) == n
    print(
        "Team sheets per game, counts by evaluation period:",
        x.drop_duplicates("id")
        .groupby([x.drop_duplicates("id").date >= live.SPLIT, "teams_confirmed"])
        .size()
        .to_dict(),
        flush=True,
    )
    keys = list(feat.columns[2:])
    x[keys] = x[keys].mul(x.home, axis=0)
    x["season_rotation"] = x.progress * (x.avpm + x.injury_delta)
    base = live.SPECS["rotation"] + [EXTRA[2], EXTRA[3], "season_rotation"]
    evaluate(
        x,
        {
            "season_rotation": base,
            "active_only": base + keys[:1],
            "projected_five": base + [keys[1]],
            "five_and_starters": base + keys[1:],
        },
        "confirmed-five",
    )
