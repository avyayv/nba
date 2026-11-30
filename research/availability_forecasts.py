"""Forecast with official, timestamped Out designations; fall back to expected rotation."""

import datetime as dt
import gzip
import json
import re
import sys
import unicodedata
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from injury_reports import CACHE, parse
from player_forecasts import forecast


def norm(name):
    return re.sub(
        "[^a-z0-9]",
        "",
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower(),
    )


def adjustment(roster, out):
    absent = roster.name.map(lambda x: norm(x) in out)
    if not absent.any() or absent.all():
        return 0.0
    available = roster[~absent]
    return 5 * np.average(available.avpm, weights=available.share) - sum(roster.avpm * roster.share)


def main(data):
    d = pd.read_csv("output/all-features.csv", dtype={"id": str})
    rosters = pd.read_csv("output/rotations.csv.gz", dtype={"id": str}).groupby(["id", "team"])
    flags = []
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        games = {i: (h, a) for i, h, a in db.sql("select game_id,home,away from games").fetchall()}
    for day, slate in d.groupby("date"):
        path = CACHE / (day + ".txt.gz")
        stamp, listed = (
            parse(gzip.decompress(path.read_bytes()).decode()) if path.exists() else (None, {})
        )
        for g in slate.itertuples():
            h, a = games[g.id]
            names = listed.get((day, f"{a}@{h}"))
            delta = 0.0
            eligible = False
            if names is not None:
                with gzip.open(data / "nba" / "boxscore" / f"{g.id}.json.gz") as f:
                    tip = dt.datetime.fromisoformat(json.load(f)["game"]["gameTimeUTC"])
                if stamp.timestamp() <= tip.timestamp() - 300:
                    eligible = True
                    out = {norm(n) for n in names}
                    delta = adjustment(rosters.get_group((g.id, h)), out) - adjustment(
                        rosters.get_group((g.id, a)), out
                    )
            flags.append([g.id, eligible, delta])
    d = d.merge(
        pd.DataFrame(flags, columns=["id", "report", "injury_delta"]),
        on="id",
        validate="one_to_one",
    )
    d["available_avpm"] = d.avpm + d.injury_delta
    d.to_csv("output/availability-features.csv", index=False)

    tr = d.iloc[: int(0.8 * len(d))]
    te = d.iloc[len(tr) :].copy()
    best = None
    for fs in [
        ["avpm", "rest", "form", "impact"],
        ["available_avpm", "rest", "form", "impact"],
        ["avpm", "rest", "form", "impact", "injury_delta"],
    ]:
        errors = []
        for fold in np.array_split(tr.date.unique(), 4)[1:]:
            v = tr[tr.date.isin(fold)]
            p, _ = forecast(tr[tr.date < fold[0]], v, fs)
            errors.extend((p - v.won) ** 2)
        score = np.mean(errors)
        print(fs, score, flush=True)
        if best is None or score < best[0]:
            best = (score, fs)
    te["model"], coef = forecast(tr, te, best[1])
    print(
        "selected",
        best,
        coef,
        "train reports",
        tr.report.sum(),
        "test reports",
        te.report.sum(),
        "nonzero adjustments",
        te.injury_delta.ne(0).sum(),
        "test score",
        np.mean((te.model - te.won) ** 2),
    )
    te.to_csv("output/available-predictions.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
