"""Game-weighted Brier for the first 43 minutes of regulation, matched across venues."""

import datetime as dt
import gzip
import json
import sys
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pregame_quotes import (
    KALSHI,
    POLY_CLOB,
    POLY_GAMMA,
    get,
    kalshi_event,
    nickname,
    polymarket_slug,
)

from nba.algorithms.winprob import win_prob


def ts(x):
    return dt.datetime.fromisoformat(x).timestamp()


def snapshots(row, data, archive_before):
    with gzip.open(data / "nba" / "playbyplay" / f"{row.id}.json.gz") as f:
        acts = json.load(f)["game"]["actions"]
    actions = []
    for a in acts:
        if (
            not a.get("timeActual")
            or not a.get("edited")
            or a.get("scoreHome") in (None, "")
            or a.get("scoreAway") in (None, "")
        ):
            continue
        m, s = a["clock"][2:-1].split("M")
        left = (4 - a["period"]) * 720 + 60 * int(m) + float(s)
        actions.append(
            (
                ts(a["timeActual"]),
                ts(a["edited"]),
                left,
                int(a["scoreHome"]) - int(a["scoreAway"]),
                a["period"],
            )
        )
    actions.sort(key=lambda a: a[0])
    times = [a[0] for a in actions]
    if not actions or actions[0][4] != 1:
        return []
    finish = next((t for t, _, left, _, q in actions if q >= 4 and left <= 300), None)
    if not finish:
        return []
    start = int(times[0]) - 90
    end = int(finish)
    root = "historical/markets" if row.date < archive_before else "series/KXNBAGAME/markets"
    ticker = kalshi_event(row.away, row.home, row.date) + "-" + row.home
    candles = get(
        f"{KALSHI}/{root}/{ticker}/candlesticks?start_ts={start}&end_ts={end}&period_interval=1"
    )["candlesticks"]
    slug = polymarket_slug(row.away, row.home, row.date)
    events = get(f"{POLY_GAMMA}/events?slug={slug}")
    tokens = []
    for e in events:
        for m in e["markets"]:
            if m["slug"] == slug and m.get("sportsMarketType") in (None, "moneyline"):
                names = json.loads(m["outcomes"])
                if set(names) == {nickname(row.home), nickname(row.away)}:
                    tokens.append(json.loads(m["clobTokenIds"])[names.index(nickname(row.home))])
    if len(tokens) != 1:
        return []
    hist = sorted(
        (int(x["t"]), float(x["p"]))
        for x in get(
            f"{POLY_CLOB}/prices-history?market={tokens[0]}&startTs={start}&endTs={end}&fidelity=1"
        )["history"]
        if 0 < float(x["p"]) < 1
    )
    pts = [x[0] for x in hist]
    result = {}
    for c in sorted(candles, key=lambda x: x["end_period_ts"]):
        t = int(c["end_period_ts"])
        i = bisect_right(times, t) - 1
        j = bisect_right(pts, t) - 1
        if i < 0 or j < 0 or t >= finish or t - pts[j] > 90:
            continue
        at, edited, left, margin, q = actions[i]
        elapsed = 2880 - left
        if not 0 < elapsed < 2580 or t - at > 30 or edited > t:
            continue
        bid, ask = [c[k].get("close_dollars", c[k].get("close")) for k in ("yes_bid", "yes_ask")]
        if bid is None or ask is None:
            continue
        b, a = float(bid), float(ask)
        if not 0 < b <= a < 1 or a - b > 0.100001:
            continue
        bucket = int(elapsed // 60)
        result.setdefault(
            bucket,
            (
                row.id,
                row.date,
                q,
                bucket,
                t,
                int(row.won),
                win_prob(margin, left, row.diff),
                win_prob(margin, left, row.available_avpm),
                (a + b) / 2,
                hist[j][1],
            ),
        )
    return list(result.values())


def main(data):
    d = pd.read_csv("output/quotes-2026-02-06-2026-11-27.csv", dtype={"id": str})
    strength = pd.read_csv("output/available-predictions.csv", dtype={"id": str})
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        rating = c.sql(
            """with s as (
              select game_id, team, 5*sum(avpm*minutes)/sum(minutes) rating
              from ratings where game_minutes>0 and minutes>0 group by all
            ) select g.game_id id,h.rating-a.rating diff from games g
            join s h on h.game_id=g.game_id and h.team=g.home
            join s a on a.game_id=g.game_id and a.team=g.away"""
        ).df()
    d = d.merge(strength[["id", "available_avpm"]], on="id").merge(rating, on="id")
    archive_before = get(KALSHI + "/historical/cutoff")["market_settled_ts"][:10]
    errors = []

    def one(r):
        try:
            return snapshots(r, data, archive_before)
        except (OSError, KeyError, ValueError) as e:
            errors.append((r.id, str(e)))
            return []

    with ThreadPoolExecutor(2) as pool:
        rows = [r for group in pool.map(one, d.itertuples()) for r in group]
    t = pd.DataFrame(
        rows,
        columns=[
            "id",
            "date",
            "q",
            "minute",
            "epoch",
            "win",
            "app",
            "pregame_rotation",
            "kalshi",
            "polymarket",
        ],
    )
    t.to_csv("output/before-final-five.csv.gz", index=False)
    print("universe", len(d), "errors", len(errors), errors[:3], flush=True)
    for name, s in [("overall", t), *t.groupby("q")]:
        cols = ["app", "pregame_rotation", "kalshi", "polymarket"]
        game = (s[cols].sub(s.win, axis=0) ** 2).groupby(s.id).mean()
        print(name, len(s), len(game), game.mean().round(5).to_dict(), flush=True)
        if name == "overall":
            for k in cols[2:]:
                v = (game.app - game[k]).to_numpy()
                print(
                    k,
                    "gap CI",
                    np.quantile(
                        np.random.default_rng(42).choice(v, (4000, len(v))).mean(axis=1),
                        [0.025, 0.975],
                    ),
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
