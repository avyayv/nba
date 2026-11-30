"""Settle a locked shadow slate only after both games are final.

Prices are fetched by this separate scoring process, never the forecaster.
Deduplicate elapsed minutes after requiring eligible quotes at *both* venues.
No matched rows is unknown performance, never a zero Brier score.
"""

import argparse
import gzip
import hashlib
import json
import time
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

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

from nba.data.client import NBAClient


def quotes(team, day, start, end, archive_before):
    h, a = team["home"], team["away"]
    ticker = kalshi_event(a, h, day) + "-" + h
    root = "historical/markets" if day < archive_before else "series/KXNBAGAME/markets"
    book = {}
    for c in get(
        f"{KALSHI}/{root}/{ticker}/candlesticks?start_ts={start}&end_ts={end}&period_interval=1"
    )["candlesticks"]:
        bid, ask = [c[k].get("close_dollars", c[k].get("close")) for k in ("yes_bid", "yes_ask")]
        if bid is None or ask is None:
            continue
        b, s = float(bid), float(ask)
        if 0 < b <= s < 1 and s - b <= 0.100001:
            book[int(c["end_period_ts"])] = (b + s) / 2
    slug = polymarket_slug(a, h, day)
    tokens = []
    for event in get(f"{POLY_GAMMA}/events?slug={slug}"):
        for m in event["markets"]:
            if m["slug"] == slug and m.get("sportsMarketType") in (None, "moneyline"):
                names = json.loads(m["outcomes"])
                if set(names) == {nickname(h), nickname(a)}:
                    tokens.append(json.loads(m["clobTokenIds"])[names.index(nickname(h))])
    if len(tokens) != 1:
        return {}, []
    hist = sorted(
        (int(o["t"]), float(o["p"]))
        for o in get(
            f"{POLY_CLOB}/prices-history?market={tokens[0]}&startTs={start}&endTs={end}&fidelity=1"
        )["history"]
        if 0 < float(o["p"]) < 1
    )
    return book, hist


def score(directory, wait):
    body = (directory / "frozen-slate.json").read_bytes()
    slate = json.loads(body)
    slate_sha = hashlib.sha256(body).hexdigest()
    games = slate["games"]
    tips = [datetime.fromisoformat(g["tip"]).timestamp() for g in games.values()]
    last = max(tips) + 6 * 3600
    if wait:
        time.sleep(max(0, max(tips) + 2.5 * 3600 - time.time()))
    api = NBAClient(directory, retries=0, timeout=8)
    results = {}
    while True:
        for gid in games.keys() - results.keys():
            try:
                game = api.boxscore(gid)
            except (OSError, ValueError, RuntimeError):
                game = None
            if game and game["gameStatus"] == 3:
                h, a = game["homeTeam"]["score"], game["awayTeam"]["score"]
                assert h != a
                results[gid] = int(h > a)
        if len(results) == len(games):
            break
        if not wait or time.time() > last:
            raise SystemExit("Unsettled or unavailable game: no score")
        time.sleep(120)
    path = directory / "forecasts.jsonl"
    if not path.exists():
        raise SystemExit("No emitted forecasts: no score")
    preds = pd.read_json(path, lines=True, dtype={"game_id": str}, convert_dates=False)
    assert not preds.duplicated(["game_id", "epoch"]).any()
    assert (
        preds.slate_sha256.eq(slate_sha).all()
        and (preds.arrived <= preds.emitted).all()
        and (preds.emitted < preds.epoch).all()
    )
    rows = []
    archive_before = get(KALSHI + "/historical/cutoff")["market_settled_ts"][:10]
    used = {}
    for gid, g in games.items():
        pp = preds[preds.game_id == gid].sort_values("epoch")
        used[gid] = 0
        if pp.empty:
            continue
        day = directory.name
        book, hist = quotes(
            g, day, int(pp.epoch.min()) - 120, int(pp.epoch.max()) + 60, archive_before
        )
        times = [t for t, _ in hist]
        buckets = set()
        for p in pp.itertuples():
            j = bisect_right(times, p.epoch) - 1
            if j < 0 or p.epoch - times[j] > 90 or p.epoch not in book or p.minute in buckets:
                continue
            assert (
                hashlib.sha256(
                    gzip.decompress((directory / (p.source_sha256 + ".json.gz")).read_bytes())
                ).hexdigest()
                == p.source_sha256
            )
            buckets.add(p.minute)
            rows.append((gid, p.epoch, results[gid], p.probability, book[p.epoch], hist[j][1]))
        used[gid] = len(buckets)
    if not rows:
        raise SystemExit("No matched quotes: no score")
    t = pd.DataFrame(rows, columns=["id", "epoch", "won", "candidate", "kalshi", "polymarket"])
    t.to_csv(directory / "matched.csv", index=False)
    scores = t[["candidate", "kalshi", "polymarket"]].sub(t.won, axis=0).pow(2).groupby(t.id).mean()
    summary = dict(
        eligible_ticks=used,
        scored_games=len(scores),
        brier=scores.mean().to_dict(),
        status="small-slate diagnostic only",
    )
    (directory / "score.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    score(a.directory, a.wait)
