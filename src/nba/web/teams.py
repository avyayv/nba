"""Team pages: ratings from each roster's AvPM, plus how the team has actually played.

Rating. A team's rating is its players' AvPM weighted by the minutes each is expected to
play, centred so the average team is zero. Expected minutes are each player's average
over the team's last ``RECENT_GAMES`` games, a missed game counting as zero, so the
rating follows the rotation the team is using now (injuries, trades, a new starter).
A player who joined the team inside that window is averaged over the games since he
arrived. The minutes are then scaled to a 240-minute game.

Everything else is this season as played: record, points per 100 possessions, the four
factors, five-man lineups and each player's on/off, from the box scores and the
lineup-tagged stints (garbage time excluded).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.algorithms.stints import DEF_COLS, OFF_COLS

RECENT_GAMES = 5
TEAM_MINUTES = 240
GAMES_PER_SEASON = 82
WINS_PER_POINT = 2.7  # DARKO: each point of team rating is worth about 2.7 wins
LINEUPS = 12
LINEUP_MIN_POSS = 20


def build_teams(
    current: pd.DataFrame, box: pd.DataFrame, stints: pd.DataFrame, results: pd.DataFrame
) -> tuple[list[dict], dict[str, dict]]:
    """``current``: players indexed by id (name, team, avpm, o_avpm, d_avpm,
    games_this_season). ``box``, ``stints`` and ``results``: this season only.

    Returns (summary of every team, sorted best first; each team's full page)."""
    results = results if len(results) else _results_from_box(box)
    games = _team_games(results)
    names = box.groupby("player_id")["name"].last()
    factors = _factors(box)

    pages = {}
    for team, roster in current[current["games_this_season"] > 0].groupby("team"):
        rotation = _rotation(team, roster, box)
        o = float((rotation["o_avpm"] * rotation["share"] / 48).sum())
        d = float((rotation["d_avpm"] * rotation["share"] / 48).sum())
        played = games[games["team"] == team]
        pages[team] = {
            "team": team,
            "o": o,
            "d": d,
            "record": _record(played),
            "actual": factors.get(team, {}),
            "rotation": _rotation_rows(rotation, stints, team),
            "lineups": _lineups(stints, team, names),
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


def what_if(page: dict, minutes: dict[int, float], other_nets: list[float]) -> dict:
    """The team's rating with some players' minutes set by hand.

    Set players keep their minutes; everyone else who is playing shrinks or grows in
    proportion to fill the rest of the 240. (If the set minutes alone pass 240, all are
    scaled down together.) The site's team page does the same in the browser."""
    rows = page["rotation"]
    base = {r["id"]: r["min"] or 0.0 for r in rows}
    locked = {pid: min(max(float(m), 0.0), 48.0) for pid, m in minutes.items()}
    free = {pid: m for pid, m in base.items() if pid not in locked and m > 0}
    room = max(TEAM_MINUTES - sum(locked.values()), 0.0)
    scale = room / sum(free.values()) if free else 0.0
    new = {pid: locked.get(pid, free.get(pid, 0.0) * scale) for pid in base}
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


def _rotation(team: str, roster: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Roster with ``recent`` (minutes per game over the last few team games, a missed
    game counting as zero), ``share`` (the same scaled to 240) and per-game detail."""
    mine = box[box["team"] == team]
    dates = mine.groupby("game_id")["game_date"].first().sort_values()
    window = list(dates.index[-RECENT_GAMES:])
    joined = mine.groupby("player_id")["game_date"].min()
    minutes = mine.pivot_table(index="player_id", columns="game_id", values="minutes")
    starts = mine.pivot_table(index="player_id", columns="game_id", values="starter")

    rows = []
    for pid in roster.index:
        since = [g for g in window if dates[g] >= joined.get(pid, "9999")]
        recent = [_get(minutes, pid, g) for g in since]
        rows.append(
            {
                "player_id": pid,
                "recent": sum(m or 0.0 for m in recent) / len(since) if since else 0.0,
                "last_minutes": [_get(minutes, pid, g) for g in window],
                "starts": int(sum(bool(_get(starts, pid, g)) for g in since)),
                "season_mpg": float(minutes.loc[pid].mean()) if pid in minutes.index else 0.0,
                "season_gp": int(minutes.loc[pid].notna().sum()) if pid in minutes.index else 0,
            }
        )
    out = roster.join(pd.DataFrame(rows).set_index("player_id"))
    total = out["recent"].sum()
    out["share"] = out["recent"] * (TEAM_MINUTES / total) if total > 0 else 0.0
    return out.sort_values(["share", "avpm"], ascending=False)


def _get(table: pd.DataFrame, pid, game_id) -> float | None:
    if pid not in table.index or game_id not in table.columns:
        return None
    v = table.at[pid, game_id]
    return None if pd.isna(v) else float(v)


def _rotation_rows(rotation: pd.DataFrame, stints: pd.DataFrame, team: str) -> list[dict]:
    onoff = _on_off(stints, team, rotation.index)
    rows = []
    for pid, r in rotation.iterrows():
        on = onoff.get(pid, {})
        rows.append(
            {
                "id": int(pid),
                "name": r["name"],
                "min": _r(r["share"], 1),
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


def _team_stints(stints: pd.DataFrame, team: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the team's offensive stints, its defensive stints), lineup columns renamed p0..p4."""
    offense = stints[stints["off_team"] == team]
    defense = stints[stints["def_team"] == team]
    cols = [f"p{i}" for i in range(5)]
    offense = offense[["poss", "pts", *OFF_COLS]].set_axis(["poss", "pts", *cols], axis=1)
    defense = defense[["poss", "pts", *DEF_COLS]].set_axis(["poss", "pts", *cols], axis=1)
    return offense, defense


def _per100(pts: float, poss: float) -> float | None:
    return _r(100 * pts / poss, 1) if poss > 0 else None


def _on_off(stints: pd.DataFrame, team: str, pids) -> dict[int, dict]:
    """Team net points per 100 possessions with each player on and off the floor."""
    offense, defense = _team_stints(stints, team)
    cols = [f"p{i}" for i in range(5)]
    o_tot, d_tot = offense[["poss", "pts"]].sum(), defense[["poss", "pts"]].sum()

    def by_player(side: pd.DataFrame) -> pd.DataFrame:
        long = side.melt(id_vars=["poss", "pts"], value_vars=cols, value_name="pid")
        return long.groupby("pid")[["poss", "pts"]].sum()

    o_on, d_on = by_player(offense), by_player(defense)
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


def _lineups(stints: pd.DataFrame, team: str, names: pd.Series) -> list[dict]:
    """The most-used five-man units."""
    offense, defense = _team_stints(stints, team)
    cols = [f"p{i}" for i in range(5)]
    o = offense.groupby(cols)[["poss", "pts"]].sum()
    d = defense.groupby(cols)[["poss", "pts"]].sum()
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


def _factors(box: pd.DataFrame) -> dict[str, dict]:
    """Per 100 possessions, pace and the four factors, for and against, with league
    ranks (1 = best: high offense, low defense)."""
    sums = ["minutes", "off_poss", "pts", "fg2m", "fg2a", "fg3m", "fg3a", "ftm", "tov", "oreb"]
    games = box.groupby(["game_id", "team"])[[*sums, "dreb"]].sum().reset_index()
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
