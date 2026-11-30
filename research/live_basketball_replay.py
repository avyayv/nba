"""Market-free basketball win forecasts. Market prices are read only after selection."""

import gzip
import json
import sys
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

OUT = Path("output")
SPLIT = "2026-02-06"
SCORE = ["lead", "home", "avpm", "injury_delta", "impact", "form", "rest"]
CLOCK = ["lead_late", "home_late", "lead_big"]
PROCESS = ["shot_opportunities", "extra_possessions", "ball", "line", "pace_lead"]
ROTATION = ["missing_rotation", "foul_risk"]


def states(actions, home, away, roster, targets):
    """Replay as available: NBA edits can post minutes after the play occurred."""
    timeline = []
    feed = []
    for seq, a in enumerate(actions):
        if (
            not a.get("timeActual")
            or not a.get("edited")
            or a.get("scoreHome") in (None, "")
            or a.get("scoreAway") in (None, "")
        ):
            continue
        m, s = a["clock"][2:-1].split("M")
        t = datetime.fromisoformat(a["timeActual"]).timestamp()
        edit = datetime.fromisoformat(a["edited"]).timestamp()
        q = a["period"]
        left = (4 - q) * 720 + 60 * int(m) + float(s)
        timeline.append((t, seq, edit, left, int(a["scoreHome"]) - int(a["scoreAway"]), q))
        feed.append((max(t, edit), seq, a))
    if not timeline:
        return []
    timeline.sort()
    feed.sort()
    times = [a[0] for a in timeline]
    first = times[0]
    end = next(
        (a[0] for a in timeline if a[3] <= 300), np.inf if targets is not None else times[-1]
    )
    ticks = targets if targets is not None else range(int(first) // 60 * 60 + 60, int(end) + 1, 60)
    i = 0
    counted = set()
    seen = set()
    fouls = {}
    opps = extra = attempts = 0
    current = None
    lastplay = (-1, -1)
    out = []
    for t in ticks:
        j = bisect_right(times, t) - 1
        if j < 0 or t >= end:
            continue
        at, _, edited, left, margin, q = timeline[j]
        elapsed = 2880 - left
        bucket = int(elapsed // 60)
        if elapsed <= 0 or left <= 300 or t - at > 30 or edited > t or bucket in counted:
            continue
        counted.add(bucket)
        while i < len(feed) and feed[i][0] <= t:
            _, seq, a = feed[i]
            i += 1
            side = a.get("teamTricode")
            sign = 1 if side == home else -1
            pid = a.get("personId")
            kind = a["actionType"]
            sub = a.get("subType", "")
            if side not in (home, away):
                continue
            if pid and kind in (
                "2pt",
                "3pt",
                "rebound",
                "freethrow",
                "jumpball",
                "turnover",
                "substitution",
                "block",
                "steal",
                "foul",
            ):
                seen.add(pid)
            if kind == "foul" and sub in (
                "personal",
                "shooting",
                "loose ball",
                "offensive",
                "offensive charge",
            ):
                fouls[pid] = fouls.get(pid, 0) + 1
            if kind in ("2pt", "3pt", "freethrow"):
                # Expected scoring from shot opportunities, not observed makes.
                value = (
                    0.78
                    if kind == "freethrow"
                    else 1.08
                    if kind == "3pt"
                    else 1.32
                    if a.get("area") == "Restricted Area"
                    else 0.94
                )
                opps += sign * value
                attempts += 1
            extra += sign * (
                int(kind == "rebound" and sub == "offensive") - int(kind == "turnover")
            )
            if seq > lastplay[0]:
                current = (sign, kind, sub, a.get("shotResult"), a.get("description", ""))
                lastplay = (seq, t)
        ball = line = 0
        if current:
            sign, k, sub, result, desc = current
            if k == "rebound":
                ball = sign
            if (k in ("2pt", "3pt") and result == "Made") or k == "turnover":
                ball = -sign
            if k == "freethrow" and ("1 of 2" in desc or "2 of 3" in desc):
                line = sign
        # Valued expected minutes not yet seen, and rotation value in foul trouble.
        missing = risk = 0
        for pid, weight in roster:
            if pid not in seen:
                missing += weight
            if fouls.get(pid, 0) >= min(q + 1, 5):
                risk += weight
        r = left / 2880
        root = np.sqrt(r)
        played = elapsed / 2880
        out.append(
            (
                t,
                bucket,
                margin / root,
                root,
                margin * (1 - r) / root,
                root * (1 - r),
                np.sign(margin) * max(abs(margin) - 12, 0) / root,
                opps * root,
                extra * root,
                ball / root,
                line / root,
                margin / root * (attempts / (20 + 200 * played) - 0.8),
                missing * root * min(1, elapsed / 720),
                risk * root,
            )
        )
    return out


def panel(data):
    pre = pd.read_csv(OUT / "opponent-features.csv", dtype={"id": str})
    rot = pd.read_csv(OUT / "rotations.csv.gz", dtype={"id": str})
    matched = pd.read_csv(
        OUT / "before-final-five.csv.gz", dtype={"id": str}, usecols=["id", "epoch"]
    )
    targets = matched.groupby("id").epoch.agg(list).to_dict()
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as c:
        g = c.sql("select game_id id,home,away from games").df()
    rot = rot.merge(g, on="id")
    rot["weight"] = rot.share * (rot.avpm + 2) * np.where(rot.team == rot.home, 1, -1)
    roster = {k: list(zip(v.pid, v.weight, strict=True)) for k, v in rot.groupby("id")}
    rows = []
    for row in pre.merge(g, on="id").itertuples():
        path = data / "nba" / "playbyplay" / f"{row.id}.json.gz"
        test = row.date >= SPLIT
        if not path.exists() or test and row.id not in targets:
            continue
        with gzip.open(path) as f:
            a = json.load(f)["game"]["actions"]
        for v in states(
            a, row.home, row.away, roster.get(row.id, []), targets[row.id] if test else None
        ):
            rows.append((row.id, row.date, row.won, *v))
    x = pd.DataFrame(
        rows,
        columns=[
            "id",
            "date",
            "won",
            "epoch",
            "minute",
            "lead",
            "home",
            *CLOCK,
            *PROCESS,
            *ROTATION,
        ],
    )
    cols = ["avpm", "injury_delta", "impact", "rest", "opponent_0.12"]
    x = x.merge(
        pre[["id", *cols]].rename(columns={"opponent_0.12": "form"}),
        on="id",
        validate="many_to_one",
    )
    x[cols[:-1] + ["form"]] = x[cols[:-1] + ["form"]].mul(x.home, axis=0)
    return x


SPECS = {
    "score": SCORE,
    "clock": SCORE + CLOCK,
    "process": SCORE + CLOCK + PROCESS,
    "rotation": SCORE + CLOCK + ROTATION,
    "both": SCORE + CLOCK + PROCESS + ROTATION,
}


def predict(tr, te, cols):
    w = 1 / tr.groupby("id").id.transform("size")
    m = LogisticRegression(C=5, fit_intercept=False, max_iter=500, tol=1e-9)
    m.fit(tr[cols], tr.won, sample_weight=w)
    return expit(te[cols].to_numpy() @ m.coef_[0]), dict(
        zip(cols, m.coef_[0].tolist(), strict=True)
    )


def run(x):
    tr = x[x.date < SPLIT]
    te = x[x.date >= SPLIT].copy()
    results = {}
    folds = np.array_split(np.sort(tr.date.unique()), 4)[1:]
    for name, cols in SPECS.items():
        loss = []
        for dates in folds:
            v = tr[tr.date.isin(dates)]
            p, _ = predict(tr[tr.date < dates[0]], v, cols)
            loss.extend(((p - v.won) ** 2).groupby(v.id).mean())
        results[name] = np.mean(loss)
    best = min(results, key=results.get)
    print("training folds", results, "selected", best, flush=True)
    te["candidate"], coef = predict(tr, te, SPECS[best])
    print("coefficients", coef)
    market = pd.read_csv(OUT / "before-final-five.csv.gz", dtype={"id": str})
    te = te.merge(
        market[["id", "epoch", "kalshi", "polymarket", "pregame_rotation"]],
        on=["id", "epoch"],
        validate="one_to_one",
    )
    assert len(te) == len(market)
    game = (
        (te[["candidate", "kalshi", "polymarket", "pregame_rotation"]].sub(te.won, axis=0) ** 2)
        .groupby(te.id)
        .mean()
    )
    print("games, rows", len(game), len(te), game.mean().to_dict())
    v = game.candidate - game.kalshi
    print(
        "delta 95%",
        np.quantile(np.random.default_rng(42).choice(v, (4000, len(v))).mean(1), [0.025, 0.975]),
    )
    te.to_parquet(OUT / "basketball-live-readout.parquet", index=False)


if __name__ == "__main__":
    cache = OUT / "basketball-live-panel.parquet"
    if not cache.exists():
        x = panel(Path(sys.argv[1]))
        x.to_parquet(cache, index=False)
    run(pd.read_parquet(cache))
