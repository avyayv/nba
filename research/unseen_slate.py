"""One-shot post-lock replay on the next complete, previously unscored regular slate.

Never write to the prospective ledger: occurrence/edit times are reconstructed,
not receipt timestamps. Generate all probabilities before fetching exchange quotes
or examining final box scores. No optimizing on this additional slate.
"""

import argparse
import json
import math
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import pandas as pd
from freeze_slate import build_inputs
from pregame_quotes import KALSHI, get
from score_shadow import quotes
from shadow_forecast import forecast

from nba.data.client import CDN, NBAClient


def replay(data, day, dest):
    directory = dest / day
    directory.mkdir(parents=True, exist_ok=True)
    api = NBAClient(directory, retries=1)
    ds = datetime.fromisoformat(day).strftime("%m/%d/%Y")
    sched = next(s["games"] for s in api.schedule()["gameDates"] if s["gameDate"].startswith(ds))
    fixtures = [
        dict(
            gameId=g["gameId"],
            homeTeam={"teamTricode": g["homeTeam"]["teamTricode"]},
            awayTeam={"teamTricode": g["awayTeam"]["teamTricode"]},
            gameTimeUTC=g["gameDateTimeUTC"],
        )
        for g in sched
        if g["gameId"].startswith("002")
    ]
    assert fixtures
    inputs = directory / "replay-inputs.json"
    if not inputs.exists():
        build_inputs(data, day, fixtures, directory, replay=True)
    s = json.loads(inputs.read_bytes())
    assert s["mode"] == "retrospective" and s["history_through"] < day
    allpred = []
    for gid, g in s["games"].items():
        payload = api._get(f"{CDN}/liveData/playbyplay/playbyplay_{gid}.json")
        assert payload["game"]["gameId"] == gid
        actions = payload["game"]["actions"]
        epochs = [
            datetime.fromisoformat(a["timeActual"]).timestamp()
            for a in actions
            if a.get("timeActual")
        ]
        for tick in range(math.ceil(min(epochs) / 60) * 60, int(max(epochs)), 60):
            v = forecast(g, actions, tick, s["coefficients"])
            if v:
                allpred.append((gid, tick, v["minute"], v["probability"]))
    pred = pd.DataFrame(allpred, columns=["id", "epoch", "minute", "candidate"])
    pred.to_csv(directory / "replayed.csv", index=False)
    out = []
    archive_before = get(KALSHI + "/historical/cutoff")["market_settled_ts"][:10]
    for gid, g in s["games"].items():
        game = api.boxscore(gid)
        assert game["gameStatus"] == 3
        won = int(game["homeTeam"]["score"] > game["awayTeam"]["score"])
        pp = pred[pred.id == gid].sort_values("epoch")
        if pp.empty:
            continue
        book, hist = quotes(
            g, day, int(pp.epoch.min()) - 120, int(pp.epoch.max()) + 60, archive_before
        )
        times = [t for t, _ in hist]
        used = set()
        for p in pp.itertuples():
            j = bisect_right(times, p.epoch) - 1
            if j < 0 or p.epoch - times[j] > 90 or p.epoch not in book or p.minute in used:
                continue
            used.add(p.minute)
            out.append((gid, p.epoch, won, p.candidate, book[p.epoch], hist[j][1]))
    result = pd.DataFrame(out, columns=["id", "epoch", "won", "candidate", "kalshi", "polymarket"])
    result.to_csv(directory / "matched.csv", index=False)
    print("fixtures", len(fixtures), "matched games", result.id.nunique(), "ticks", len(result))
    if len(result):
        print(
            result[["candidate", "kalshi", "polymarket"]]
            .sub(result.won, axis=0)
            .pow(2)
            .groupby(result.id)
            .mean()
            .to_string()
        )
        print(
            "mean",
            result[["candidate", "kalshi", "polymarket"]]
            .sub(result.won, axis=0)
            .pow(2)
            .groupby(result.id)
            .mean()
            .mean()
            .to_dict(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("day")
    p.add_argument("--dest", type=Path, default=Path("output/unseen-slates"))
    a = p.parse_args()
    replay(a.data, a.day, a.dest)
