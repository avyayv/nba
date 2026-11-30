"""Write locked probabilities to an append-only local ledger *before* quote close.

Poll the public play-by-play shortly before a wall-clock minute ends. Hash and
save each usable raw body, record its arrival and refuse a missed write deadline.
No market data for fitting, feature generation, timing selection or prediction.
"""

import argparse
import gzip
import hashlib
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import live_basketball_replay as live
from inferred_five import ACTIONS, roles
from scipy.special import expit

from nba.data.client import HEADERS

SEEN = ACTIONS | {"foul"}


def forecast(g, acts, cutoff, coef):
    seen = set()
    q1 = {g["home"]: [], g["away"]: []}
    roster = []
    for seq, a in enumerate(acts):
        if not a.get("personId") or not a.get("timeActual") or not a.get("edited"):
            continue
        stamp = max(datetime.fromisoformat(a[k]).timestamp() for k in ("timeActual", "edited"))
        if stamp > cutoff:
            continue
        pid = a["personId"]
        kind = a["actionType"]
        team = a.get("teamTricode")
        if kind in SEEN:
            seen.add(pid)
        if a.get("period") == 1 and kind in ACTIONS and team in q1:
            q1[team].append((seq, pid, kind, a.get("subType")))
    for t, sign in [(g["home"], 1), (g["away"], -1)]:
        for key, p in g["sides"][t].items():
            if p["projected"]:
                roster.append((int(key), sign * p["share"] * (p["avpm"] + 2)))
    state = live.states(acts, g["home"], g["away"], roster, [cutoff])
    if not state:
        return None
    f = dict(
        zip(
            ["epoch", "minute", "lead", "home", *live.CLOCK, *live.PROCESS, *live.ROTATION],
            state[0],
            strict=True,
        )
    )
    root = f["home"]
    evidence = min(1, (1 - root**2) * 4)
    f.update({k: v * root for k, v in g["prior"].items()})
    f.update(
        dict(
            available_star=0.0,
            creation_gap=0.0,
            expected_starter_premium=0.0,
            starting_surprise=0.0,
        )
    )
    known = {int(k): p["avpm"] for teamrows in g["sides"].values() for k, p in teamrows.items()}
    for team, sign in [(g["home"], 1), (g["away"], -1)]:
        players = {int(k): p for k, p in g["sides"][team].items()}
        avg = sum(p["avpm"] * p["share"] for p in players.values()) / 5
        for pid, p in players.items():
            prof = p["profile"]
            share = p["share"]
            base = prof[3] / 48
            played = int(pid in seen)
            f["available_star"] += (
                root * sign * max(0, base - share) * max(0, prof[0] - 0.45) * 20 * played
            )
            f["creation_gap"] += (
                root * sign * (played * base - share * evidence) * max(0, prof[1] - 0.10) * 25
            )
        weight = {pid: p["start"] for pid, p in players.items() if p["start"] > 0}
        den = sum(weight.values())
        if not den:
            continue
        expected = sum(known[p] * w for p, w in weight.items()) / den
        f["expected_starter_premium"] += root * sign * (expected - avg)
        starters, bench = roles(q1[team])
        missing = 5 - len(starters)
        remain = {p: w for p, w in weight.items() if p not in starters | bench}
        den = sum(remain.values())
        fill = sum(w * known[p] for p, w in remain.items()) / den if den else avg
        if 0 <= missing <= 5:
            f["starting_surprise"] += (
                root
                * sign
                * ((sum(known.get(p, 0) for p in starters) + missing * fill) / 5 - expected)
            )
    logit = sum(f[k] * w for k, w in coef.items())
    return dict(
        minute=f["minute"], probability=float(expit(logit)), features={k: float(f[k]) for k in coef}
    )


def watch(directory):
    path = directory / "frozen-slate.json"
    raw = path.read_bytes()
    slate = json.loads(raw)
    signature = hashlib.sha256(raw).hexdigest()
    games = slate["games"]
    tips = {gid: datetime.fromisoformat(g["tip"]).timestamp() for gid, g in games.items()}
    ledger = directory / "forecasts.jsonl"
    errors = directory / "forecast-health.jsonl"
    end = max(tips.values()) + 4 * 3600

    def append(path, row):
        with path.open("a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    append(
        errors,
        dict(started=datetime.now(UTC).isoformat(), frozen_sha256=signature, games=list(games)),
    )
    done = set()
    while time.time() < end and len(done) < len(games):
        cutoff = (int(time.time()) // 60 + 1) * 60
        time.sleep(max(0, cutoff - 6 - time.time()))
        for gid, g in games.items():
            if gid in done or time.time() < tips[gid] or time.time() >= cutoff:
                continue
            try:
                url = f"https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{gid}.json"
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers=HEADERS), timeout=2
                ) as resp:
                    body = resp.read()
                    body = (
                        gzip.decompress(body)
                        if resp.headers.get("Content-Encoding") == "gzip"
                        else body
                    )
                arrived = time.time()
                game = json.loads(body)["game"]
                assert game["gameId"] == gid
                acts = game["actions"]
                row = forecast(g, acts, cutoff, slate["coefficients"])
                if not row:
                    if any(
                        a["period"] > 4 or (a["period"] == 4 and int(a["clock"][2:4]) < 5)
                        for a in acts
                    ):
                        done.add(gid)
                    continue
                digest = hashlib.sha256(body).hexdigest()
                p = directory / (digest + ".json.gz")
                if not p.exists():
                    p.write_bytes(gzip.compress(body))
                emitted = time.time()
                if emitted >= cutoff:
                    continue
                append(
                    ledger,
                    dict(
                        game_id=gid,
                        epoch=cutoff,
                        arrived=arrived,
                        emitted=emitted,
                        source_sha256=digest,
                        slate_sha256=signature,
                        **row,
                    ),
                )
            except (OSError, ValueError, KeyError) as e:
                append(errors, dict(epoch=cutoff, game_id=gid, error=str(e)))
        time.sleep(max(0.2, cutoff + 0.1 - time.time()))
    append(errors, dict(ended=datetime.now(UTC).isoformat(), reached_cutoff=sorted(done)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    watch(p.parse_args().directory)
