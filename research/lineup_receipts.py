"""Append receipt-timed NBA lineup observations and new PBP bodies for a finite slate.

Read-only NBA endpoints. Store original response bytes keyed by SHA + receipt
clock; never expose game outcomes to predictors before the bytes arrive. Stop
when all named games are final or after the requested duration. No trading.
"""

import argparse
import gzip
import hashlib
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from nba.data.client import HEADERS


def collect(day, games, minutes, root):
    directory = root / day
    directory.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + minutes * 60
    lineup = (
        "https://stats.nba.com/js/data/leaders/00_daily_lineups_" + day.replace("-", "") + ".json"
    )
    urls = {
        "lineups": lineup,
        **{
            g: f"https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{g}.json"
            for g in games
        },
    }
    while time.monotonic() < end:
        start = time.monotonic()
        done = set()
        pregame = set()
        for key, url in urls.items():
            if key in pregame or key in done:
                continue
            try:
                request = urllib.request.Request(url, headers=HEADERS if key != "lineups" else {})
                with urllib.request.urlopen(request, timeout=8) as r:
                    raw = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                ts = datetime.now(UTC).isoformat()
                obj = json.loads(raw)
                digest = hashlib.sha256(raw).hexdigest()
                path = directory / (digest + ".json.gz")
                if not path.exists():
                    path.write_bytes(gzip.compress(raw))
                row = dict(received=ts, source=key, sha256=digest)
                if key == "lineups":
                    pregame = {g["gameId"] for g in obj["games"] if g["gameStatus"] == 1}
                    done = {g["gameId"] for g in obj["games"] if g["gameStatus"] == 3}
            except (OSError, ValueError) as e:
                row = dict(received=datetime.now(UTC).isoformat(), source=key, error=str(e))
            with (directory / "receipts.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        if set(games) <= done:
            break
        time.sleep(max(0, 60 - (time.monotonic() - start)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("date")
    p.add_argument("games", nargs="+")
    p.add_argument("--minutes", type=int, default=360)
    p.add_argument("--root", type=Path, default=Path("output/live-receipts"))
    args = p.parse_args()
    collect(args.date, args.games, args.minutes, args.root)
