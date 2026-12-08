"""Team pages: ratings from each roster's AvPM, plus how the team has actually played.

Rating. A team's rating is its players' AvPM weighted by the minutes each is expected to
play, centred so the average team is zero. A player's baseline minutes are his average
over his last ``RECENT_GAMES`` games for the team that he was available for: games he
missed (hurt, resting, in the G League, not with the team) are skipped, while a
coach's-decision DNP counts as zero. So a star back from four games out is at his
usual minutes, not a fifth of them. He is expected to play his baseline if he was
available for the team's latest game, and nothing if not (still out), so the rating
follows the rotation the team is using now; game pages then use who is active that
night. The minutes are then fitted to a 240-minute game (``fill_minutes``). For
seasons without DNP data
(before 2026-27), any game a player didn't play counts as missed.

Past seasons (``whole_season``) describe the team that season as it played: each
player's minutes are his total for the team over its games, scaled to 240, and his
AvPM is his rating after the season's last game.

Everything else is this season as played: record, points per 100 possessions, the four
factors, five-man lineups and each player's on/off, from the box scores and the
lineup-tagged stints (garbage time excluded).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.algorithms.stints import DEF_COLS, OFF_COLS
from nba.data.games import coachs_decision

RECENT_GAMES = 5
TEAM_MINUTES = 240
GAMES_PER_SEASON = 82
WINS_PER_POINT = 2.7  # each point of team rating is worth about 2.7 wins (DARKO's rule of thumb)
LINEUPS = 12
LINEUP_MIN_POSS = 20


def build_teams(
    current: pd.DataFrame,
    box: pd.DataFrame,
    stints: pd.DataFrame,
    results: pd.DataFrame,
    dnps: pd.DataFrame | None = None,
    whole_season: bool = False,
) -> tuple[list[dict], dict[str, dict]]:
    """``current``: players indexed by id (name, team, avpm, o_avpm, d_avpm,
    games_this_season); with ``whole_season`` a player traded mid-season has a row for
    each team. ``box``, ``stints``, ``results`` and ``dnps`` (who didn't play and why,
    games.DNP_COLUMNS): one season only. ``whole_season``: weight players by their
    minutes over the whole season, for a season that's over (see the module docstring).

    Returns (summary of every team, sorted best first; each team's full page)."""
    results = results if len(results) else _results_from_box(box)
    games = _team_games(results)
    names = box.groupby("player_id")["name"].last()
    factors = _factors(box, results)
    sums = _StintSums(stints)

    pages = {}
    for team, roster in current[current["games_this_season"] > 0].groupby("team"):
        rotation = _rotation(team, roster, box, dnps, whole_season)
        o = float((rotation["o_avpm"] * rotation["share"] / 48).sum())
        d = float((rotation["d_avpm"] * rotation["share"] / 48).sum())
        played = games[games["team"] == team]
        pages[team] = {
            "team": team,
            "o": o,
            "d": d,
            "record": _record(played),
            "actual": factors.get(team, {}),
            "rotation": _rotation_rows(rotation, sums, team),
            "lineups": _lineups(sums, team, names),
            "games": [
                {
                    "id": g.game_id,
                    "date": g.game_date,
                    "opp": g.opp,
                    "home": bool(g.home),
                    "pts": int(g.pts),
                    "opp_pts": int(g.opp_pts),
                    "result": "W" if g.pts > g.opp_pts else "L",
                }
                for g in played.itertuples()
            ][::-1],
        }

    # Rotation players are better than the minutes-weighted average player, so raw sums
    # run positive; the league as a whole is zero-sum, so centre on the average team.
    mean_o = np.mean([p["o"] for p in pages.values()])
    mean_d = np.mean([p["d"] for p in pages.values()])
    for p in pages.values():
        p["o"], p["d"] = _r(p["o"] - mean_o), _r(p["d"] - mean_d)
        p["net"] = _r(p["o"] + p["d"])
        p["wins"], p["proj"] = projection(p["net"], p["record"]["w"], p["record"]["l"])
        if whole_season:  # over, however many games it had (66 in 2011-12)
            p["proj"] = {"w": p["record"]["w"], "l": p["record"]["l"]}

    order = sorted(pages, key=lambda t: -pages[t]["net"])
    _rank(pages, order)
    summary = [
        {
            **{k: pages[t][k] for k in ("team", "rank", "o", "d", "net", "wins", "proj")},
            "w": pages[t]["record"]["w"],
            "l": pages[t]["record"]["l"],
            "last10": pages[t]["record"]["last10"],
            "streak": pages[t]["record"]["streak"],
            "actual_net": pages[t]["actual"].get("net"),
            "roster": [
                {k: r[k] for k in ("id", "name", "min", "avpm", "impact")}
                for r in pages[t]["rotation"]
            ],
        }
        for t in order
    ]
    return summary, pages


def projection(net: float, won: int, lost: int) -> tuple[float, dict]:
    """(wins over a full season at this rating, projected final record)."""
    win_pct = min(max(0.5 + WINS_PER_POINT * net / GAMES_PER_SEASON, 0.0), 1.0)
    left = max(GAMES_PER_SEASON - won - lost, 0)
    proj = {"w": _r(won + left * win_pct, 1), "l": _r(lost + left * (1 - win_pct), 1)}
    return _r(win_pct * GAMES_PER_SEASON, 1), proj


def fill_minutes(minutes: dict, room: float = TEAM_MINUTES) -> dict:
    """Stretch or shrink players' minutes to add up to ``room``. Each player takes a
    share of the gap in proportion to m * (48 - m), so a 37-minute star moves less than
    the players around him, and nobody passes 0 or 48. The site's team page does the
    same. (Predicting each game's minutes from the games before, given who was active,
    on 2024-25 and 2025-26: MAE 5.05 minutes, against 5.23 scaling everyone in
    proportion; for 30-minute players 4.57 against 5.07.)"""
    m = {k: min(max(float(v), 0.0), 48.0) for k, v in minutes.items()}
    for _ in range(20):  # a few rounds, as players stop at 0 or 48
        gap = room - sum(m.values())
        weights = {k: v * (48.0 - v) for k, v in m.items()}
        total = sum(weights.values())
        if abs(gap) < 1e-6 or total <= 0:
            break
        m = {k: min(max(v + gap * weights[k] / total, 0.0), 48.0) for k, v in m.items()}
    return m


def what_if(page: dict, minutes: dict[int, float], other_nets: list[float]) -> dict:
    """The team's rating with some players' minutes set by hand.

    Set players keep their minutes; everyone else who is playing fills the rest of the
    240 (``fill_minutes``). (If the set minutes alone pass 240, all are scaled down
    together.) The site's team page does the same in the browser."""
    rows = page["rotation"]
    base = {r["id"]: r["min"] or 0.0 for r in rows}
    locked = {pid: min(max(float(m), 0.0), 48.0) for pid, m in minutes.items()}
    free = {pid: m for pid, m in base.items() if pid not in locked and m > 0}
    room = max(TEAM_MINUTES - sum(locked.values()), 0.0)
    free = fill_minutes(free, room) if free else {}
    new = {pid: locked.get(pid, free.get(pid, 0.0)) for pid in base}
    total = sum(new.values())
    if total > 0:
        new = {pid: m * TEAM_MINUTES / total for pid, m in new.items()}

    def change(side: str) -> float:
        return sum(r[side] * (new[r["id"]] - base[r["id"]]) / 48 for r in rows)

    o, d = page["o"] + change("o"), page["d"] + change("d")
    net = o + d
    wins, proj = projection(net, page["record"]["w"], page["record"]["l"])
    return {
        "o": _r(o),
        "d": _r(d),
        "net": _r(net),
        "change": _r(net - page["net"]),
        "rank": 1 + sum(n > net for n in other_nets),
        "wins": wins,
        "proj": proj,
        "rotation": [
            {
                "id": r["id"],
                "name": r["name"],
                "min": _r(new[r["id"]], 1),
                "impact": _r(r["avpm"] * new[r["id"]] / 48),
            }
            for r in sorted(rows, key=lambda r: -new[r["id"]])
        ],  # fmt: skip
    }


# ---------------------------------------------------------------------------- rotation


def _rotation(
    team: str,
    roster: pd.DataFrame,
    box: pd.DataFrame,
    dnps: pd.DataFrame | None,
    whole_season: bool = False,
) -> pd.DataFrame:
    """Roster with ``base`` (minutes per game over his last few games available, see the
    module docstring), ``recent`` (base, or 0 if he missed the latest game), ``share``
    (recent scaled to 240) and per-game detail. ``whole_season``: base and recent are his
    minutes per team game over the season, and share is them scaled to 240."""
    mine = box[box["team"] == team]
    dates = mine.groupby("game_id")["game_date"].first().sort_values()
    games = list(dates.index)
    date_of = dates.to_dict()
    window = games[-RECENT_GAMES:]
    joined = mine.groupby("player_id")["game_date"].min().to_dict()
    # Plain dicts: this runs for every player and game, and pandas lookups are slow.
    played = mine[mine["minutes"].notna()]
    pg = list(zip(played["player_id"], played["game_id"], strict=True))
    minutes = dict(zip(pg, played["minutes"].astype(float), strict=True))
    keys = zip(mine["player_id"], mine["game_id"], strict=True)
    starts = dict(zip(keys, mine["starter"].fillna(False), strict=True))
    per_game = played.groupby("player_id")["minutes"].agg(["sum", "mean", "count"])
    # Coach's-decision DNPs; without DNP data, every game not played counts as missed.
    benched = set()
    if dnps is not None and len(dnps):
        coach = dnps[dnps["reason"].map(coachs_decision)]
        benched = set(zip(coach["game_id"], coach["player_id"], strict=True))

    rows = []
    for pid in roster.index:
        since = [g for g in games if date_of[g] >= joined.get(pid, "9999")]
        available = [g for g in since if (pid, g) in minutes or (g, pid) in benched]
        last = available[-RECENT_GAMES:]
        base = sum(minutes.get((pid, g), 0.0) for g in last) / len(last) if last else 0.0
        recent = base if available and available[-1] == games[-1] else 0.0
        total, mpg, gp = per_game.loc[pid] if pid in per_game.index else (0.0, 0.0, 0)
        if whole_season:
            base = recent = float(total) / len(games)
        since = [g for g in window if g in since]
        rows.append(
            {
                "player_id": pid,
                "base": base,
                "recent": recent,
                "last_minutes": [minutes.get((pid, g)) for g in window],
                "starts": int(sum(bool(starts.get((pid, g))) for g in since)),
                "season_mpg": float(mpg),
                "season_gp": int(gp),
            }
        )
    out = roster.join(pd.DataFrame(rows).set_index("player_id"))
    playing = out.loc[out["recent"] > 0, "recent"]
    if whole_season:  # as the minutes were shared, overtime aside
        share = (playing * TEAM_MINUTES / playing.sum()).to_dict()
    else:
        share = fill_minutes(playing.to_dict())
    out["share"] = pd.Series(share, dtype=float).reindex(out.index).fillna(0.0)
    return out.sort_values(["share", "avpm"], ascending=False)


def _rotation_rows(rotation: pd.DataFrame, sums: _StintSums, team: str) -> list[dict]:
    onoff = _on_off(sums, team, rotation.index)
    rows = []
    for pid, r in rotation.iterrows():
        on = onoff.get(pid, {})
        rows.append(
            {
                "id": int(pid),
                "name": r["name"],
                "min": _r(r["share"], 1),
                "base": _r(r["base"], 1),
                "last": [None if m is None else _r(m, 1) for m in r["last_minutes"]],
                "starts": r["starts"],
                "mpg": _r(r["season_mpg"], 1),
                "gp": r["season_gp"],
                "avpm": _r(r["avpm"]),
                "o": _r(r["o_avpm"]),
                "d": _r(r["d_avpm"]),
                "impact": _r(r["avpm"] * r["share"] / 48),
                "on_poss": on.get("poss", 0),
                "on": on.get("on"),
                "off": on.get("off"),
            }
        )
    return rows


# ------------------------------------------------------------------- stints: on/off


LINEUP = [f"p{i}" for i in range(5)]


class _StintSums:
    """Every team's stints, summed once for the whole league (not once per team): totals,
    per player on the floor, and per five-man unit, each for offense ("o") and defense
    ("d"), with lineup columns renamed p0..p4."""

    def __init__(self, stints: pd.DataFrame):
        self.total, self.player, self.unit = {}, {}, {}
        for side, team_col, lineup in (("o", "off_team", OFF_COLS), ("d", "def_team", DEF_COLS)):
            t = stints[[team_col, "poss", "pts", *lineup]]
            t = t.set_axis(["team", "poss", "pts", *LINEUP], axis=1)
            self.total[side] = t.groupby("team")[["poss", "pts"]].sum()
            long = t.melt(id_vars=["team", "poss", "pts"], value_vars=LINEUP, value_name="pid")
            self.player[side] = long.groupby(["team", "pid"])[["poss", "pts"]].sum()
            self.unit[side] = t.groupby(["team", *LINEUP])[["poss", "pts"]].sum()

    def totals(self, side: str, team: str) -> pd.Series:
        t = self.total[side]
        return t.loc[team] if team in t.index else pd.Series({"poss": 0.0, "pts": 0.0})

    @staticmethod
    def of(frame: pd.DataFrame, team: str) -> pd.DataFrame:
        if team in frame.index.get_level_values("team"):
            return frame.xs(team, level="team")
        return frame.iloc[:0].droplevel("team")


def _per100(pts: float, poss: float) -> float | None:
    return _r(100 * pts / poss, 1) if poss > 0 else None


def _on_off(sums: _StintSums, team: str, pids) -> dict[int, dict]:
    """Team net points per 100 possessions with each player on and off the floor."""
    o_tot, d_tot = sums.totals("o", team), sums.totals("d", team)
    o_on, d_on = sums.of(sums.player["o"], team), sums.of(sums.player["d"], team)
    out = {}
    none = pd.Series({"poss": 0.0, "pts": 0.0})
    for pid in pids:
        o = o_on.loc[pid] if pid in o_on.index else none
        d = d_on.loc[pid] if pid in d_on.index else none
        on = _net(o["pts"], o["poss"], d["pts"], d["poss"])
        off = _net(
            o_tot["pts"] - o["pts"],
            o_tot["poss"] - o["poss"],
            d_tot["pts"] - d["pts"],
            d_tot["poss"] - d["poss"],
        )
        out[int(pid)] = {"poss": int(round((o["poss"] + d["poss"]) / 2)), "on": on, "off": off}
    return out


def _net(pts_for: float, poss_for: float, pts_against: float, poss_against: float):
    if poss_for <= 0 or poss_against <= 0:
        return None
    return _r(100 * (pts_for / poss_for - pts_against / poss_against), 1)


def _lineups(sums: _StintSums, team: str, names: pd.Series) -> list[dict]:
    """The most-used five-man units."""
    o, d = sums.of(sums.unit["o"], team), sums.of(sums.unit["d"], team)
    units = pd.merge(
        o, d, left_index=True, right_index=True, how="outer", suffixes=("_o", "_d")
    ).fillna(0.0)
    units["poss"] = (units["poss_o"] + units["poss_d"]) / 2
    units = units[units["poss"] >= LINEUP_MIN_POSS].sort_values("poss", ascending=False)
    rows = []
    for ids, u in units.head(LINEUPS).iterrows():
        rows.append(
            {
                "ids": [int(i) for i in ids],
                "names": [str(names.get(i, i)) for i in ids],
                "poss": int(round(u["poss"])),
                "ortg": _per100(u["pts_o"], u["poss_o"]),
                "drtg": _per100(u["pts_d"], u["poss_d"]),
                "net": _net(u["pts_o"], u["poss_o"], u["pts_d"], u["poss_d"]),
            }
        )
    return rows


# --------------------------------------------------------------- box: team totals


def _factors(box: pd.DataFrame, results: pd.DataFrame) -> dict[str, dict]:
    """Per 100 possessions, pace and the four factors, for and against, with league
    ranks (1 = best: high offense, low defense). Turnovers include those charged to
    the team (shot-clock violations, ...), as NBA.com counts them."""
    sums = ["minutes", "off_poss", "pts", "fg2m", "fg2a", "fg3m", "fg3a", "ftm", "tov", "oreb"]
    games = box.groupby(["game_id", "team"])[[*sums, "dreb"]].sum().reset_index()
    games["tov"] += _team_turnovers(games, results)
    opp = games.rename(columns={"team": "opp"})
    games = games.merge(opp, on="game_id", suffixes=("", "_opp"))
    games = games[games["team"] != games["opp"]]
    t = games.groupby("team").sum(numeric_only=True)

    poss, opp_poss = t["off_poss"] / 5, t["off_poss_opp"] / 5

    def efg(s: str) -> pd.Series:
        made = t[f"fg2m{s}"] + 1.5 * t[f"fg3m{s}"]
        return made / (t[f"fg2a{s}"] + t[f"fg3a{s}"])

    def fga(s: str) -> pd.Series:
        return t[f"fg2a{s}"] + t[f"fg3a{s}"]

    table = pd.DataFrame(
        {
            "ortg": 100 * t["pts"] / poss,
            "drtg": 100 * t["pts_opp"] / opp_poss,
            "pace": 48 * (poss + opp_poss) / 2 / (t["minutes"] / 5),
            "efg": efg(""),
            "tov": t["tov"] / poss,
            "orb": t["oreb"] / (t["oreb"] + t["dreb_opp"]),
            "ftr": t["ftm"] / fga(""),
            "opp_efg": efg("_opp"),
            "opp_tov": t["tov_opp"] / opp_poss,
            "opp_orb": t["oreb_opp"] / (t["oreb_opp"] + t["dreb"]),
            "opp_ftr": t["ftm_opp"] / fga("_opp"),
        }
    )
    table["net"] = table["ortg"] - table["drtg"]
    lower_is_better = {"drtg", "tov", "opp_efg", "opp_orb", "opp_ftr"}
    out = {}
    for team, row in table.iterrows():
        entry = {}
        for k, v in row.items():
            ascending = k in lower_is_better
            entry[k] = _r(v, 1 if k in ("ortg", "drtg", "net", "pace") else 3)
            if k != "pace":
                entry[f"{k}_rank"] = int(table[k].rank(ascending=ascending, method="min")[team])
        out[team] = entry
    return out


def _team_turnovers(games: pd.DataFrame, results: pd.DataFrame) -> pd.Series:
    """Turnovers charged to the team in each (game_id, team) row of ``games``; 0 where
    the results don't record them."""
    if "home_team_tov" not in results:
        return pd.Series(0.0, index=games.index)
    by_team = pd.concat(
        results[["game_id", side, f"{side}_team_tov"]].set_axis(["game_id", "team", "n"], axis=1)
        for side in ("home", "away")
    )
    n = games[["game_id", "team"]].merge(by_team, how="left")["n"]
    return pd.Series(pd.to_numeric(n, errors="coerce").fillna(0).to_numpy(), index=games.index)


# ------------------------------------------------------------------------ results


def _results_from_box(box: pd.DataFrame) -> pd.DataFrame:
    """Final scores summed from the box scores, for data parsed before results were kept
    (missing the few games that were excluded)."""
    pts = box.groupby(["game_id", "game_date", "team", "home"])["pts"].sum().reset_index()
    home, away = pts[pts["home"]], pts[~pts["home"]]
    merged = home.merge(away, on=["game_id", "game_date"], suffixes=("_h", "_a"))
    return pd.DataFrame(
        {
            "game_id": merged["game_id"],
            "game_date": merged["game_date"],
            "home": merged["team_h"],
            "away": merged["team_a"],
            "home_pts": merged["pts_h"],
            "away_pts": merged["pts_a"],
        }
    )


def _team_games(results: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: team, opp, home, pts, opp_pts, in date order."""
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(
            pd.DataFrame(
                {
                    "game_id": results["game_id"],
                    "game_date": results["game_date"],
                    "team": results[side],
                    "opp": results[other],
                    "home": side == "home",
                    "pts": results[f"{side}_pts"].astype(int),
                    "opp_pts": results[f"{other}_pts"].astype(int),
                }
            )
        )
    return pd.concat(sides).sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _record(games: pd.DataFrame) -> dict:
    won = (games["pts"] > games["opp_pts"]).to_numpy()
    home = games["home"].to_numpy()
    run = 0
    for x in won[::-1]:
        if x != won[-1]:
            break
        run += 1
    streak = f"{'W' if won[-1] else 'L'}{run}" if run else ""
    last10 = won[-10:]
    return {
        "w": int(won.sum()),
        "l": int((~won).sum()),
        "home": f"{int(won[home].sum())}-{int((~won[home]).sum())}",
        "away": f"{int(won[~home].sum())}-{int((~won[~home]).sum())}",
        "last10": f"{int(last10.sum())}-{int((~last10).sum())}",
        "streak": streak,
        "margin": _r(float((games["pts"] - games["opp_pts"]).mean()), 1) if len(games) else None,
    }


def _rank(pages: dict[str, dict], order: list[str]) -> None:
    for i, t in enumerate(order):
        pages[t]["rank"] = i + 1


def _r(v, d: int = 2):
    return None if v is None or pd.isna(v) else round(float(v), d)


# ---------------------------------------------------------------------- rotations


def build_rotations(
    shifts: pd.DataFrame, results: pd.DataFrame, names: pd.Series, team: str
) -> dict:
    """Who was on the floor when, for every game this season, plus how often each player
    is on the floor in each minute of regulation across those games.

    ``games``: newest first, each with every player's stints as [start, end, margin]
    (seconds since tip-off). ``usage``: per player, the share of games he was on the
    floor in each of the 48 minutes."""
    mine = shifts[shifts["team"] == team]
    if mine.empty:
        return {"team": team, "games": [], "usage": []}
    played = _team_games(results)
    played = played[(played["team"] == team) & played["game_id"].isin(mine["game_id"])]

    games = []
    for g in played.itertuples():
        stints = mine[mine["game_id"] == g.game_id]
        players = []
        for pid, s in stints.groupby("player_id"):
            players.append(
                {
                    "id": int(pid),
                    "name": str(names.get(pid, pid)),
                    "starter": bool((s["start"] == 0).any()),
                    "min": _r((s["end"] - s["start"]).sum() / 60, 1),
                    "stints": [
                        [_r(a, 1), _r(b, 1), int(m)]
                        for a, b, m in zip(s["start"], s["end"], s["pm"], strict=True)
                    ],
                }
            )
        players.sort(key=lambda p: (not p["starter"], p["stints"][0][0], -p["min"]))
        games.append(
            {
                "game_id": g.game_id,
                "date": g.game_date,
                "opp": g.opp,
                "home": bool(g.home),
                "pts": int(g.pts),
                "opp_pts": int(g.opp_pts),
                "result": "W" if g.pts > g.opp_pts else "L",
                "length": _r(stints["end"].max(), 1),
                "players": players,
            }
        )

    n_games = len(games)
    edges = np.arange(48) * 60.0
    usage = []
    for pid, s in mine.groupby("player_id"):
        start, end = s["start"].to_numpy()[:, None], s["end"].to_numpy()[:, None]
        overlap = np.clip(np.minimum(end, edges + 60) - np.maximum(start, edges), 0, 60)
        share = overlap.sum(axis=0) / (60 * n_games)
        usage.append(
            {
                "id": int(pid),
                "name": str(names.get(pid, pid)),
                "gp": int(s["game_id"].nunique()),
                "mpg": _r((s["end"] - s["start"]).sum() / 60 / s["game_id"].nunique(), 1),
                "share": [_r(x, 2) for x in share],
            }
        )
    usage.sort(key=lambda u: -sum(u["share"]))
    return {"team": team, "games": games[::-1], "usage": usage}
