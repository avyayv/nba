"""Live regulation model promoted from rotation-turnover research (6ea012c)."""

from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy.special import expit

COEF = {
    "corrected_lead": 0.06098410663671545,
    "home": 0.06881599847248011,
    "avpm": 0.01660735864849717,
    "injury_delta": 0.04852057369353606,
    "impact": 0.06685420298583916,
    "form": -0.021667412995465613,
    "rest": 0.1202132153078363,
    "lead_late": 0.034057335045954755,
    "home_late": 0.05559736726802388,
    "lead_big": 0.038365698666435064,
    "missing_rotation": -0.060593044991940785,
    "foul_risk": 0.02809392209356892,
    "available_star": -0.007662303046235666,
    "creation_gap": 0.05614180563926542,
    "season_rotation": 0.09995012894655561,
    "expected_starter_premium": 0.25482770937985066,
    "starting_surprise": 0.2954900460038182,
    "shift": 0.05551797724956631,
    "form_churn": 0.3398598614039271,
}
ACTIONS = {
    "2pt",
    "3pt",
    "rebound",
    "jumpball",
    "turnover",
    "steal",
    "block",
    "freethrow",
    "substitution",
}


def roles(events):
    start = set()
    bench = set()
    subbed = False
    for _, pid, kind, sub in sorted(events):
        if kind == "substitution":
            if sub == "in" and pid not in start:
                bench.add(pid)
            elif sub == "out" and pid not in bench:
                start.add(pid)
            subbed = True
        elif not subbed and pid not in bench:
            start.add(pid)
    return start, bench


def estimate(actions, h, a, ticks, prior):
    feed = []
    team_ids = {}
    loc = defaultdict(list)
    bonus = set()
    rows = []
    last = -1
    i = 0
    src = {}
    for seq, e in enumerate(actions):
        if not e.get("timeActual") or not e.get("edited"):
            continue
        at = datetime.fromisoformat(e["timeActual"]).timestamp()
        posted = max(at, datetime.fromisoformat(e["edited"]).timestamp())
        feed.append((posted, seq, at, e))
    feed.sort(key=lambda r: (r[0], r[1]))
    for tick in ticks:
        while i < len(feed) and feed[i][0] <= tick:
            _, seq, at, e = feed[i]
            i += 1
            key = e["period"], e["clock"]
            src[seq] = (at, e)
            loc[key].append(seq)
            last = max(last, seq)
            if e.get("teamTricode") in (h, a):
                team_ids[e["teamId"]] = 1 if e["teamTricode"] == h else -1
            if e["actionType"] == "foul" and "inpenalty" in e.get("qualifiers", []):
                bonus.add((key[0], e.get("teamTricode")))
        if last < 0:
            rows.append((0, 0, 0))
            continue
        _, e = src[last]
        key = e["period"], e["clock"]
        m, s = e["clock"][2:-1].split("M")
        sec = 60 * int(m) + float(s)
        ball = owed = expected = 0.0
        lastlive = 0.0
        for seq in sorted(loc[key]):
            at, p = src[seq]
            k = p["actionType"]
            sub = p.get("subType", "")
            side = team_ids.get(p.get("teamId"), 0)
            pos = team_ids.get(p.get("possession"), 0)
            if k in ("substitution", "timeout", "instantreplay", "stoppage"):
                continue
            lastlive = at
            if k == "foul":
                award = next(
                    (n for n in (1, 2, 3) if f"{n}freethrow" in p.get("qualifiers", [])), 0
                )
                shooter = p.get("foulDrawnPersonId")
                owed = -side * award
                expected = owed * prior.get(shooter, 0.78)
                ball = pos if not award else 0
            elif k == "freethrow" and " of " in sub:
                j, n = map(int, sub.split(" of "))
                owed = side * (n - j)
                expected = owed * prior.get(p.get("personId"), 0.78)
                ball = -side if not owed and p.get("shotResult") == "Made" else 0
            elif k in ("2pt", "3pt", "rebound", "turnover", "jumpball"):
                if k in ("2pt", "3pt"):
                    ball = -side if p.get("shotResult") == "Made" else 0
                elif k == "turnover":
                    ball = -side
                else:
                    ball = pos
                owed = expected = 0
        # The offense normally gains ~half a possession's points relative to a neutral
        # start. After a trip to the line, the defending team generally gets next ball.
        decay = max(0.0, 1 - (tick - lastlive) / 24)
        next_points = 0.55 * ball * decay
        award_points = (expected - 0.45 * np.sign(owed)) if owed else 0.0
        foul_advantage = (int((key[0], a) in bonus) - int((key[0], h) in bonus)) * sec / 720
        rows.append((next_points, award_points, foul_advantage))
    return np.array(rows)


SEEN = ACTIONS | {"foul"}


def forecast(g, acts, cutoff, scores, period, left):
    if not 300 < left < 2880 or not 1 <= period <= 4:
        return None
    fouls = defaultdict(int)
    visible = []
    seen = set()
    q1 = {g["home"]: [], g["away"]: []}
    roster = []
    for seq, a in enumerate(acts):
        if not a.get("timeActual") or not a.get("edited"):
            continue
        stamp = max(datetime.fromisoformat(a[k]).timestamp() for k in ("timeActual", "edited"))
        if stamp > cutoff:
            continue
        visible.append(a)
        pid = a.get("personId")
        if not pid:
            continue
        kind = a["actionType"]
        team = a.get("teamTricode")
        if kind == "foul" and a.get("subType") in (
            "personal",
            "shooting",
            "loose ball",
            "offensive",
            "offensive charge",
        ):
            fouls[pid] += 1
        if kind in SEEN:
            seen.add(pid)
        if a.get("period") == 1 and kind in ACTIONS and team in q1:
            q1[team].append((seq, pid, kind, a.get("subType")))
    for t, sign in [(g["home"], 1), (g["away"], -1)]:
        for key, p in g["sides"][t].items():
            if p["projected"]:
                roster.append((int(key), sign * p["share"] * (p["avpm"] + 2)))
    if not visible:
        return None
    last = visible[-1]
    if (
        last.get("period") != period
        or last.get("scoreHome") in (None, "")
        or last.get("scoreAway") in (None, "")
        or (int(last["scoreHome"]), int(last["scoreAway"])) != scores
    ):
        return None
    minutes, seconds = last["clock"][2:-1].split("M")
    play_left = (4 - period) * 720 + 60 * int(minutes) + float(seconds)
    if not 0 <= play_left - left <= 24:
        return None
    margin = scores[0] - scores[1]
    root = np.sqrt(left / 2880)
    ball, award, _ = estimate(visible, g["home"], g["away"], [cutoff], g["ft"])[0]
    f = dict(
        home=root,
        corrected_lead=(margin + ball + award) / root,
        lead_late=margin * (1 - root**2) / root,
        home_late=root * (1 - root**2),
        lead_big=np.sign(margin) * max(abs(margin) - 12, 0) / root,
        missing_rotation=sum(w for pid, w in roster if pid not in seen)
        * root
        * min(1, (2880 - left) / 720),
        foul_risk=sum(w for pid, w in roster if fouls[pid] >= min(period + 1, 5)) * root,
    )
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
    return float(expit(sum(f[k] * w for k, w in COEF.items())))


def matchup(snapshot, box, day):
    from datetime import date

    n = date.fromisoformat(day).toordinal()
    if not 1 <= n - date.fromisoformat(snapshot["through"]).toordinal() <= 7:
        return None
    sides = {}
    delta = []
    teams = []
    for key in ("homeTeam", "awayTeam"):
        t = box[key]["teamTricode"]
        team = snapshot["teams"][t]
        teams.append(team)
        sides[t] = team["players"]
        inactive = {
            str(p["personId"]) for p in box[key].get("players", []) if p.get("status") == "INACTIVE"
        }
        avail = [p for pid, p in sides[t].items() if str(pid) not in inactive]
        den = sum(p["share"] for p in avail)
        delta.append(
            5 * sum(p["share"] * p["avpm"] for p in avail) / den - team["rating"] if den else 0
        )
    h, a = teams
    prior = {k: h[k] - a[k] for k in ("form", "shift", "impact")}
    prior["impact"] += snapshot["intercept"]
    prior.update(
        avpm=h["rating"] - a["rating"],
        injury_delta=delta[0] - delta[1],
        rest=min(4, n - h["last"]) - min(4, n - a["last"]),
    )
    prior["form_churn"] = prior["form"] * (h["churn"] + a["churn"]) / 2
    prior["season_rotation"] = ((h["gp"] + a["gp"]) / 164 - 0.5) * (
        prior["avpm"] + prior["injury_delta"]
    )
    return dict(
        home=box["homeTeam"]["teamTricode"],
        away=box["awayTeam"]["teamTricode"],
        sides=sides,
        prior=prior,
        ft={int(p): v for p, v in snapshot["ft"].items()},
    )
