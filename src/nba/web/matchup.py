"""Win Probability Playground: two teams, a rotation for each you can edit, and what the
site's model makes of the game.

Rotations. Each team starts from its team-page rotation: every player's minutes over his
last five games available, fitted to 240 (``teams``). Setting a player's minutes (0 is
out) works as the team page's what-if (``teams.what_if``). With ``fill="auto"`` everyone
not set fills the rest of the 240 (``teams.fill_minutes``: a 36-minute starter moves
less than the bench around him); with ``fill="manual"`` nobody moves but the players
set, and if the minutes assigned don't come to 240 they are scaled to it (``assigned``
says by how much).

Ratings. A team's rating is its players' AvPM times minutes / 48, offense and defense
alike, centred so the average team is zero: the Teams page number.

The game. The difference of the two ratings goes through ``winprob.pregame`` and
``winprob.expected_margin``: the numbers the Games page shows before tip-off. A neutral
floor drops the home edge from both.

Expected rotation chart. Each player's chance of being on the floor in each of the 48
minutes: his minute-by-minute usage this season, rescaled (iterative proportional
fitting) so his row adds up to his minutes and every minute has five players on the
floor. Players without usage start from an even spread.
"""

from __future__ import annotations

import numpy as np

from nba.algorithms import winprob as wp
from nba.web.teams import TEAM_MINUTES, fill_minutes, what_if

FILLS = ("auto", "manual")
VENUES = ("home", "neutral")
ON_FLOOR = 5
CHART_ROUNDS = 200
CHART_FLOOR = 0.02  # every minute is possible for a player in the rotation
Z80 = 1.2816  # half-width of an 80% interval, in standard deviations


def _clamp(m: float) -> float:
    return min(max(float(m), 0.0), 48.0)


def rotation(
    page: dict, minutes: dict[int, float], fill: str = "auto", other_nets: list[float] | None = None
) -> dict:
    """One team with some players' minutes set (``minutes``: id -> minutes, 0 is out).

    Returns the team-page baseline (``base``), the scenario's ``o``, ``d``, ``net`` and
    ``rank``, ``assigned`` (minutes given out before fitting to 240) and every roster
    player with his baseline and scenario minutes."""
    if fill not in FILLS:
        raise ValueError(f"fill is {' or '.join(FILLS)}, not {fill!r}")
    rows = page["rotation"]
    base = {r["id"]: float(r["min"] or 0.0) for r in rows}
    unknown = set(minutes) - set(base)
    if unknown:
        raise ValueError(f"not on the {page['team']} roster: {sorted(unknown)}")
    if fill == "manual":
        locked = {pid: _clamp(minutes.get(pid, m)) for pid, m in base.items()}
        assigned = sum(locked.values())
    else:
        locked = {pid: _clamp(m) for pid, m in minutes.items()}
        free = {pid: m for pid, m in base.items() if pid not in locked and m > 0}
        room = max(TEAM_MINUTES - sum(locked.values()), 0.0)
        assigned = sum(locked.values()) + sum(fill_minutes(free, room).values() if free else [])
    changed = any(abs(m - base[pid]) > 0.05 for pid, m in locked.items()) or (
        abs(assigned - TEAM_MINUTES) > 0.5 and fill == "manual"
    )
    w = what_if(page, locked, list(other_nets or [])) if changed else None
    new = {r["id"]: r["min"] for r in w["rotation"]} if w else base
    rank = w["rank"] if w else page.get("rank")
    players = [
        {
            "id": r["id"],
            "name": r["name"],
            "avpm": r["avpm"],
            "o": r.get("o"),
            "d": r.get("d"),
            "starts": r.get("starts"),
            "base": round(base[r["id"]], 1),
            "min": round(new[r["id"]], 1),
            "set": r["id"] in (minutes if fill == "manual" else locked),
            "out": new[r["id"]] == 0 and base[r["id"]] > 0,
            "impact": round(r["avpm"] * new[r["id"]] / 48, 2) + 0.0,
            "change": round(r["avpm"] * (new[r["id"]] - base[r["id"]]) / 48, 2) + 0.0,
        }
        for r in rows
    ]
    players.sort(key=lambda p: (-p["base"], -p["min"], -p["avpm"]))
    o, d, net = (w["o"], w["d"], w["net"]) if w else (page["o"], page["d"], page["net"])
    return {
        "team": page["team"],
        "base": {"o": page["o"], "d": page["d"], "net": page["net"], "rank": page.get("rank")},
        "o": o,
        "d": d,
        "net": net,
        "change": round(net - page["net"], 2),
        "rank": rank,
        "assigned": round(assigned, 1),
        "players": players,
    }


def game(home_net: float, away_net: float, venue: str = "home") -> dict:
    """Win probability and expected margin for the home team (the first team, on a
    neutral floor), with an 80% range for the margin."""
    if venue not in VENUES:
        raise ValueError(f"venue is {' or '.join(VENUES)}, not {venue!r}")
    home_court = venue == "home"
    diff = home_net - away_net
    margin = wp.expected_margin(diff, home_court)
    spread = Z80 * wp.MARGIN_SD
    return {
        "diff": round(diff, 2),
        "wp": round(wp.pregame(diff, home_court), 3),
        "margin": round(margin, 1),
        "range": [round(margin - spread, 1), round(margin + spread, 1)],
    }


def expected_chart(usage: list[dict] | None, minutes: dict[int, float]) -> list[dict] | None:
    """Each player's chance of being on the floor in each of the 48 minutes (see the
    module docstring), for the players with minutes. None without usage data."""
    if usage is None:
        return None
    on = {pid: float(m) for pid, m in minutes.items() if m > 0}
    if not on:
        return []
    profile = {u["id"]: np.asarray(u["share"], dtype=float) for u in usage}
    grid = np.array(
        [
            (profile[pid] if pid in profile and profile[pid].sum() > 0 else np.full(48, m / 48))
            + CHART_FLOOR
            for pid, m in on.items()
        ]
    )
    target = np.array(list(on.values()))
    for _ in range(CHART_ROUNDS):
        grid *= (target / grid.sum(axis=1))[:, None]
        np.minimum(grid, 1.0, out=grid)
        grid *= (ON_FLOOR / grid.sum(axis=0))[None, :]
        np.minimum(grid, 1.0, out=grid)
    order = sorted(range(len(on)), key=lambda i: (-round(grid[i, 0], 2), -target[i]))
    ids = list(on)
    return [{"id": ids[i], "share": [round(float(x), 2) for x in grid[i]]} for i in order]


def model(venue: str) -> dict:
    """The constants behind the numbers, and what the playground assumes."""
    home_court = venue == "home"
    return {
        "sigma": wp.SIGMA,
        "hca": wp.HCA if home_court else 0.0,
        "slope": wp.SLOPE,
        "margin_hca": wp.MARGIN_HCA if home_court else 0.0,
        "margin_slope": wp.MARGIN_SLOPE,
        "margin_sd": wp.MARGIN_SD,
        "assumptions": [
            "Team rating: each player's AvPM × his minutes / 48, summed over 240 minutes "
            "(five players all game) and centred so the average team is 0. Offense and "
            "defense split the same way. This is the Teams page rating.",
            "Default rotation: each player's minutes over his last 5 games available "
            "(games he missed hurt are skipped), fitted to 240.",
            "Auto fill: a player's lost minutes go to the rest of the rotation in "
            "proportion to m × (48 − m), so starters move less than the bench. Manual: "
            "only the players you set move, and the total is scaled to 240.",
            f"Win probability: Φ((HCA + {wp.SLOPE:.2f} × rating difference) / "
            f"{wp.SIGMA:.2f}), HCA {wp.HCA:.2f} at home and 0 on a neutral floor, fitted "
            "on every 20-second snapshot of 2015-16 to 2024-25 (Brier 0.144 on 2025-26, "
            "which the fit never saw). The Games page's pregame number.",
            f"Spread: {wp.MARGIN_HCA:.2f} (home) + {wp.MARGIN_SLOPE:.2f} × rating "
            f"difference, least squares on final margins of the same seasons; games miss "
            f"it by {wp.MARGIN_SD:.1f} points (one SD), so the 80% range is ±"
            f"{Z80 * wp.MARGIN_SD:.1f}.",
            "A player's AvPM doesn't change with his minutes or his teammates: no "
            "fatigue, fit or lineup effects, and nothing for rest or travel.",
        ],
    }


def matchup(home: dict, away: dict, venue: str = "home", home_usage=None, away_usage=None) -> dict:
    """``home``/``away``: ``rotation()`` results. Adds the game before and after the
    changes, the change, each team's expected rotation chart and the model."""
    base = game(home["base"]["net"], away["base"]["net"], venue)
    now = game(home["net"], away["net"], venue)
    for side, usage in ((home, home_usage), (away, away_usage)):
        side["chart"] = expected_chart(usage, {p["id"]: p["min"] for p in side["players"]})
    return {
        "venue": venue,
        "home": home,
        "away": away,
        "baseline": base,
        "scenario": now,
        "delta": {
            "wp": round(now["wp"] - base["wp"], 3),
            "margin": round(now["margin"] - base["margin"], 1),
        },
        "model": model(venue),
    }
