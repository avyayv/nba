"""Publish compact completed-game priors off the request path, atomically."""

import json
from collections import Counter, defaultdict, deque
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge


def build(db):
    games = db.sql(
        """select game_id,game_date,season,home,away,home_pts-away_pts from games
           where game_id like '002%' and season>=2020 and home_pts is not null
             and away_pts is not null order by game_date,game_id"""
    ).fetchall()
    boxes = db.sql("""select game_id,team,player_id,minutes,pts,ast,blk,ftm,fta,starter,
        (off_poss+def_poss)/2
        from box where season_type='regular' and season>=2020 and minutes>0""").fetchall()
    av = dict(
        db.execute(
            """select player_id,arg_max(avpm,date) from ratings
                   where not is_today and date <= ? group by player_id""",
            [games[-1][1]],
        ).fetchall()
    )
    grouped = defaultdict(list)
    for gid, t, *b in boxes:
        grouped[gid, t].append(b)
    hist = defaultdict(lambda: deque(maxlen=10))
    past = {}
    form = Counter()
    roles = {}
    last = {}
    last_team = {}
    ft = {}
    teamday = {}
    gp = Counter()
    samples = []
    y = []
    days = []
    for gid, day, season, h, a, margin in games:
        n = date.fromisoformat(day).toordinal()
        diff = Counter()
        poss = 0
        if not all(grouped.get((gid, t)) for t in (h, a)):
            continue
        for t, sign in [(h, 1), (a, -1)]:
            if n - teamday.get(t, n) > 75:
                form[t] *= 0.65
            teamday[t] = n
            gp[season, t] += 1
            b = grouped[gid, t]
            den = sum(p[1] for p in b)
            shares = {p[0]: 5 * p[1] / den for p in b}
            prev = past.get(t, shares)
            past[t] = {
                p: 0.95 * prev.get(p, 0) + 0.05 * shares.get(p, 0)
                for p in prev.keys() | shares.keys()
            }
            hist[t].append((shares, [p[0] for p in b if p[7]]))
            poss += sum(p[8] for p in b) / 10
            for pid, m, pts, ast, blk, fm, fa, _, _ in b:
                prev = roles.get(pid, [0.43, 0.095, 0.017, 18])
                w = 12 * max(8, prev[3]) * 0.94 ** min(20, max(1, (n - last.get(pid, n)) / 3))
                roles[pid] = [
                    (r * w + v) / (w + m) for r, v in zip(prev[:3], (pts, ast, blk), strict=True)
                ] + [0.85 * prev[3] + 0.15 * m]
                last[pid] = n
                last_team[pid] = t
                if fa:
                    u, v = ft.get(pid, (0, 0))
                    ft[pid] = (0.98 * u + fm, 0.98 * v + fa)
                diff[str(pid)] += sign * shares[pid]
        err = np.clip(margin - 2 - form[h] + form[a], -30, 30)
        form[h] += 0.12 * err
        form[a] -= 0.12 * err
        if poss > 0:
            samples.append(dict(diff))
            y.append(100 * margin / poss)
            days.append(n)
    v = DictVectorizer()
    model = Ridge(alpha=15, solver="lsqr", tol=1e-7).fit(
        v.fit_transform(samples), y, sample_weight=np.exp2((np.array(days) - max(days)) / 365)
    )
    impacts = dict(zip(v.get_feature_names_out(), model.coef_, strict=True))
    teams = {}
    for t, rot in hist.items():
        r = Counter()
        starts = Counter()
        for age, (shares, five) in enumerate(reversed(rot)):
            for p in five:
                starts[p] += 0.75**age
            if age < 5:
                for p, w in shares.items():
                    if last_team[p] == t:
                        r[p] += 0.8**age * w
        den = r.total()
        shares = {p: 5 * w / den for p, w in r.items()}
        delta = {p: shares.get(p, 0) - past[t].get(p, 0) for p in shares.keys() | past[t].keys()}
        teams[t] = dict(
            players={
                p: dict(
                    share=shares.get(p, 0),
                    start=starts[p] if p in r else 0,
                    projected=p in r,
                    avpm=av.get(p, 0) or 0,
                    profile=roles[p],
                )
                for p in roles
                if last_team[p] == t and n - last[p] < 180
            },
            form=form[t],
            last=teamday[t],
            gp=gp[games[-1][2], t],
            shift=sum(w * (av.get(p, 0) or 0) for p, w in delta.items()),
            churn=sum(map(abs, delta.values())) / 10,
            impact=sum(w * impacts.get(str(p), 0) for p, w in shares.items()),
            rating=sum(w * (av.get(p, 0) or 0) for p, w in shares.items()),
        )
    return dict(
        through=games[-1][1],
        teams=teams,
        intercept=model.intercept_,
        ft={p: (m + 39) / (n + 50) for p, (m, n) in ft.items()},
    )


def publish(data: Path):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        snapshot = build(db)
    path = data / "live-rotation.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, allow_nan=False))
    tmp.replace(path)
