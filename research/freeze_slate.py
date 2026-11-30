"""Freeze pregame player histories & inputs for still-unstarted games, not outcomes.

Use the read-only local database as it exists now. A stale history is explicitly
recorded. Official injury report is optional; absence of a receipt means no adjustment.
Only the fixed team's previous starts, completed boxes, and the current slate schedule
are exported. No market data. This is a research shadow forecast, not the app.
"""

import argparse
import gzip
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import player_forecasts
from availability_forecasts import adjustment, norm
from injury_reports import CACHE, fetch, parse
from opponent_form import history

from nba.data.client import NBAClient


def freeze(data, day, requested, dest):
    now = datetime.now(UTC)
    dest.mkdir(parents=True, exist_ok=True)
    board = NBAClient(dest, retries=0).scoreboard()
    assert board["gameDate"] == day
    future = [
        g
        for g in board["games"]
        if g["gameId"] in requested
        and g["gameStatus"] == 1
        and datetime.fromisoformat(g["gameTimeUTC"]) > now + timedelta(minutes=5)
    ]
    assert set(requested) == {g["gameId"] for g in future}
    return build_inputs(data, day, future, dest, replay=False)


def build_inputs(data, day, future, dest, *, replay):
    now = datetime.now(UTC)
    fixtures = pd.DataFrame(
        [
            (g["gameId"], day, g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"])
            for g in future
        ],
        columns=["id", "date", "home", "away"],
    )
    # Temporary views only; placeholder zero scores are never fitted (no boxes for futures).
    db = duckdb.connect()
    db.execute(
        "ATTACH '"
        + str((data / "nba.duckdb").resolve()).replace("'", "''")
        + "' AS archive (READ_ONLY)"
    )
    latest = db.sql("select max(game_date) from archive.games").fetchall()[0][0]
    assert latest < day
    db.register("fixtures", fixtures)
    db.execute("create temp view box as select * from archive.box")
    db.execute(
        """create temp view games as select game_id,game_date,home,away,home_pts,away_pts
        from archive.games union all select id,date,home,away,0,0 from fixtures"""
    )
    player_forecasts.END = day
    impact = player_forecasts.build(db, 365, 5).set_index("id")
    form = history(
        db.sql(
            "select game_id id,game_date date,home,away,home_pts-away_pts margin from games "
            "order by game_date,game_id"
        ).df(),
        0.12,
    )
    b = db.sql(
        """select game_date,game_id,team,player_id,name,minutes,pts,ast,blk,starter,season
        from box where season>=2020 and minutes>0 order by game_date,game_id"""
    ).df()
    ro = (
        pd.read_csv("output/rotations.csv.gz", dtype={"id": str})
        .merge(
            db.sql("select game_id id,game_date from archive.games").df(),
            on="id",
            validate="many_to_one",
        )
        .sort_values("game_date")
    )
    assert ro.game_date.max() < day and latest[:7] == day[:7] == ro.game_date.max()[:7], (
        "refresh monthly AvPM before crossing a month boundary"
    )
    av = ro.drop_duplicates("pid", keep="last").set_index("pid").avpm.to_dict()
    current = (
        ro[ro.game_date.str[:7] == day[:7]]
        .drop_duplicates("pid", keep="last")
        .set_index("pid")
        .avpm.to_dict()
    )
    last = b.drop_duplicates("player_id", keep="last").set_index("player_id")
    role = {}
    last_day = {}
    since = pd.Timestamp(day).toordinal()
    for date, group in b.groupby("game_date", sort=True):
        n = pd.Timestamp(date).toordinal()
        for p in group.itertuples():
            prev = role.get(p.player_id, np.array([0.43, 0.095, 0.017, 18.0]))
            w = 0.94 ** min(20, max(1, (n - last_day.get(p.player_id, n)) / 3))
            den = 12 * max(8, prev[3]) * w
            role[p.player_id] = np.r_[
                (prev[:3] * den + [p.pts, p.ast, p.blk]) / (den + p.minutes),
                0.85 * prev[3] + 0.15 * p.minutes,
            ]
            last_day[p.player_id] = n
    # Same early-evening report convention as the training features; record the source.
    try:
        exists = fetch(day)
    except OSError:
        exists = False
    report, groups = (
        parse(gzip.decompress((CACHE / (day + ".txt.gz")).read_bytes()).decode())
        if exists
        else (None, {})
    )
    season = int(b.season.max())
    records = {}
    coef = json.loads(Path("research/locked-live-candidate.json").read_text())["coefficients"]
    for g in future:
        gid = g["gameId"]
        tip = datetime.fromisoformat(g["gameTimeUTC"])
        h = g["homeTeam"]["teamTricode"]
        a = g["awayTeam"]["teamTricode"]
        names = (
            {norm(s) for s in groups.get((day, f"{a}@{h}"), [])}
            if report and report <= min(tip - timedelta(minutes=5), now)
            else set()
        )
        per = {}
        diff = inj = 0.0
        gps = []
        for t, sign in [(h, 1), (a, -1)]:
            sub = b[b.team == t]
            gps.append(sub[sub.season == season].game_id.nunique())
            r = Counter()
            start = Counter()
            for age, (_, game) in enumerate(
                reversed(list(sub.groupby("game_date", sort=True))[-10:])
            ):
                for p in game.itertuples():
                    if last.loc[p.player_id, "team"] != t:
                        continue
                    if age < 5:
                        r[p.player_id] += 0.8**age * 5 * p.minutes / game.minutes.sum()
                    if p.starter:
                        start[p.player_id] += 0.75**age
            teamrows = pd.DataFrame(
                [
                    (pid, last.loc[pid, "name"], 5 * w / r.total(), current.get(pid, 0.0))
                    for pid, w in r.items()
                ],
                columns=["pid", "name", "share", "avpm"],
            )
            diff += sign * (teamrows.share * teamrows.avpm).sum()
            inj += sign * adjustment(teamrows, names)
            # Include potential returners even if absent from all five recent rotations.
            per[t] = {
                str(pid): dict(
                    share=5 * r[pid] / r.total(),
                    avpm=current.get(pid, 0.0) if pid in r else av.get(pid, 0.0),
                    start=start[pid] if pid in r else 0.0,
                    projected=pid in r,
                    profile=role[pid].tolist(),
                )
                for pid in role
                if last.loc[pid, "team"] == t and since - last_day[pid] < 180
            }
        records[gid] = dict(
            home=h,
            away=a,
            tip=tip.isoformat(),
            sides=per,
            prior=dict(
                avpm=diff,
                injury_delta=inj,
                impact=float(impact.loc[gid, "impact"]),
                form=form[gid],
                rest=float(impact.loc[gid, "rest"]),
                season_rotation=(np.mean(gps) / 82 - 0.5) * (diff + inj),
            ),
            sheet_report=report.isoformat() if report and names else None,
        )
    receipt = dict(
        mode="retrospective" if replay else "live",
        frozen=datetime.now(UTC).isoformat(),
        history_through=latest,
        coefficients=coef,
        games=records,
    )
    if not replay:
        assert all(datetime.fromisoformat(g["tip"]) > datetime.now(UTC) for g in records.values())
    with (dest / ("replay-inputs.json" if replay else "frozen-slate.json")).open("x") as stream:
        json.dump(receipt, stream, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("day")
    p.add_argument("games", nargs="+")
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    freeze(a.data, a.day, a.games, a.dest)
