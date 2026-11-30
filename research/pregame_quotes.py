"""Read-only historical quotes. Run with uv run python research/pregame_quotes.py DATA_DIR."""

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from nba.api.queries import TEAM_NAMES
from nba.data.markets import HEADERS, KALSHI, POLY_CLOB, POLY_GAMMA, kalshi_event, polymarket_slug

CACHE = Path("output/quote-cache")


def get(url):
    path = CACHE / (hashlib.sha256(url.encode()).hexdigest() + ".gz")
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=HEADERS), timeout=12
            ) as r:
                data = json.load(r)
            path.write_bytes(gzip.compress(json.dumps(data).encode()))
            return data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(2**attempt)


def kal(day, away, home, end, archive, max_age=600):
    ticker = kalshi_event(away, home, day) + "-" + home
    root = "historical/markets" if archive else "series/KXNBAGAME/markets"
    url = (
        f"{KALSHI}/{root}/{ticker}/candlesticks"
        f"?start_ts={end - max_age}&end_ts={end}&period_interval=1"
    )
    candidates = []
    for c in get(url)["candlesticks"]:
        b, a = [c[k].get("close_dollars", c[k].get("close")) for k in ("yes_bid", "yes_ask")]
        if b is not None and a is not None:
            b, a = float(b), float(a)
            if 0 < b <= a < 1 and a - b <= 0.100001:
                candidates.append((int(c["end_period_ts"]), (a + b) / 2))
    return latest(candidates, end, max_age)


def latest(rows, end, max_age=600):
    return max(
        ((t, p) for t, p in rows if end - max_age <= t <= end and 0 < p < 1), default=(None, None)
    )


def nickname(t):
    return "Trail Blazers" if t == "POR" else TEAM_NAMES[t].split()[-1]


def poly(day, away, home, end, max_age=600):
    slug = polymarket_slug(away, home, day)
    events = get(f"{POLY_GAMMA}/events?slug={slug}")
    for event in events:
        for m in event["markets"]:
            if m["slug"] != slug or m.get("sportsMarketType") not in (None, "moneyline"):
                continue
            names = json.loads(m["outcomes"])
            if set(names) != {nickname(t) for t in (home, away)}:
                continue
            token = json.loads(m["clobTokenIds"])[names.index(nickname(home))]
            url = (
                f"{POLY_CLOB}/prices-history?market={token}"
                f"&startTs={end - max_age}&endTs={end}&fidelity=1"
            )
            return latest(((int(x["t"]), float(x["p"])) for x in get(url)["history"]), end, max_age)
    return None, None


def halftime(data, gid):
    path = data / "nba" / "playbyplay" / f"{gid}.json.gz"
    if not path.exists():
        return None
    with gzip.open(path) as f:
        actions = json.load(f)["game"]["actions"]
    ends = [
        a
        for a in actions
        if a["period"] == 2 and a["actionType"] == "period" and a.get("subType") == "end"
    ]
    if len(ends) != 1:
        return None
    a = ends[0]
    if not a.get("timeActual") or not a.get("edited"):
        return None

    def epoch(t):
        return dt.datetime.fromisoformat(t).timestamp()

    end = int(epoch(a["timeActual"])) + 120
    if epoch(a["edited"]) > end:
        return None
    if any(
        x["period"] > 2 and x.get("timeActual") and epoch(x["timeActual"]) <= end for x in actions
    ):
        return None
    return end, int(a["scoreHome"]) - int(a["scoreAway"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--start", default="2026-02-06")
    parser.add_argument("--end", default="2026-11-27")
    parser.add_argument("--halftime", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    cutoff = json.load(urllib.request.urlopen(KALSHI + "/historical/cutoff"))["market_settled_ts"][
        :10
    ]
    with duckdb.connect(str(args.data / "nba.duckdb"), read_only=True) as db:
        games = db.execute(
            "select game_id,game_date,away,home,home_pts>away_pts from games "
            "where game_date between ? and ? order by game_date,game_id",
            [args.start, args.end],
        ).fetchall()

    def worker(game):
        gid, day, away, home, won = game
        row = dict(id=gid, date=day, away=away, home=home, won=int(won))
        path = args.data / "nba" / "boxscore" / f"{gid}.json.gz"
        if not path.exists():
            return row
        with gzip.open(path) as f:
            g = json.load(f)["game"]
        if (g["gameId"], g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"]) != (
            gid,
            home,
            away,
        ):
            return row
        end = int(dt.datetime.fromisoformat(g["gameTimeUTC"]).timestamp()) - 300
        max_age = 600
        if args.halftime:
            marker = halftime(args.data, gid)
            if not marker:
                return row
            end, row["margin"] = marker
            max_age = 90
        row["cutoff"] = end
        for k, fn in [
            ("kalshi", lambda: kal(day, away, home, end, day < cutoff, max_age)),
            ("poly", lambda: poly(day, away, home, end, max_age)),
        ]:
            try:
                row[k + "_ts"], row[k] = fn()
            except (OSError, ValueError, KeyError) as e:
                row[k + "_error"] = str(e)
        return row

    fields = [
        "id",
        "date",
        "away",
        "home",
        "won",
        "margin",
        "cutoff",
        "kalshi_ts",
        "kalshi",
        "kalshi_error",
        "poly_ts",
        "poly",
        "poly_error",
    ]
    with (
        ThreadPoolExecutor(4) as pool,
        open(
            f"output/{'halftime' if args.halftime else 'quotes'}-{args.start}-{args.end}.csv", "w"
        ) as f,
    ):
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, row in enumerate(pool.map(worker, games), 1):
            w.writerow(row)
            f.flush()
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
