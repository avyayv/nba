"""``nba``: everything the site shows, from a terminal (and for agents).

Each command is one API call. It hits the public API (``--api``, default
https://nba.avyayv.com) or, with ``--db data/nba.duckdb``, reads the database
``avpm publish`` builds, without any server. ``--json`` prints the raw response.

    nba players --team SAS          nba player wembanyama        nba movers
    nba teams                       nba team OKC                 nba rapm --season 2025-26
    nba rotation LAL                nba schema                   nba sql "SELECT ..."
    nba clips curry --kind Dunks    nba clip 50469006            nba search jokic
    nba meta | method | endpoints   nba get "/api/players?sort=d&limit=5"
    nba serve                       nba sync-clips
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_API = os.environ.get("NBA_API", "https://nba.avyayv.com")
AS_OF = "YYYY-MM-DD: as it stood that night (default: latest)"


def sg(v, d: int = 2) -> str:
    return "–" if v is None else f"{v:+.{d}f}"


def table(rows: list[dict], cols: list[tuple[str, str]], fmt: dict | None = None) -> str:
    """Plain aligned columns. ``cols`` is [(key, header)]; numbers right-aligned."""
    fmt = fmt or {}
    cells = [
        [str(fmt.get(k, lambda v: "–" if v is None else v)(r.get(k))) for k, _ in cols]
        for r in rows
    ]
    heads = [h for _, h in cols]
    widths = [max([len(h), *(len(c[i]) for c in cells)]) for i, h in enumerate(heads)]
    numeric = [bool(cells) and all(_numberish(c[i]) for c in cells) for i in range(len(cols))]

    def line(xs: list[str]) -> str:
        pairs = enumerate(zip(xs, widths, strict=True))
        return "  ".join(x.rjust(w) if numeric[i] else x.ljust(w) for i, (x, w) in pairs)

    return "\n".join([line(heads), line(["─" * w for w in widths]), *map(line, cells)])


def _numberish(s: str) -> bool:
    return (
        s.replace("+", "")
        .replace("-", "")
        .replace(".", "")
        .replace("–", "")
        .replace("%", "")
        .isdigit()
        or s == "–"
    )


SIGNED = {k: sg for k in ("avpm", "o", "d", "box", "onoff", "d30", "net", "rapm", "impact")}


# --------------------------------------------------------------------- teams


def _record(t: dict) -> str:
    return "–" if t.get("w") is None else f"{t['w']}-{t['l']}"


def _projected(proj: dict | None) -> str:
    return "–" if not proj else f"{proj['w']:.0f}-{proj['l']:.0f}"


def _teams_text(d: dict) -> str:
    rows = [{**r, "rec": _record(r), "pace": _projected(r.get("proj"))} for r in d["rows"]]
    cols = [("rank", "#"), ("team", "Tm"), ("name", "Name"), ("net", "Net"), ("o", "Off"),
            ("d", "Def"), ("rec", "W-L"), ("pace", "Proj"), ("last10", "L10"),
            ("streak", "Strk"), ("actual_net", "Act Net")]  # fmt: skip
    return table(rows, cols, {**SIGNED, "actual_net": lambda v: sg(v, 1)})


def _pct(v) -> str:
    return "–" if v is None else f"{round(v * 100)}%"


def _games_text(d: dict) -> str:
    rows = []
    for g in d["games"]:
        h, a = g["home"], g["away"]
        score = f"{a['score']}-{h['score']}" if g["status"] > 1 else ""
        odds = g.get("odds") or {}
        rows.append({
            "game": f"{a['team']} @ {h['team']}", "status": g["status_text"], "score": score,
            "wp": f"{h['team']} {_pct(g['wp'])}", "pre": _pct(g["pregame"]),
            "kalshi": _pct(odds.get("kalshi")), "poly": _pct(odds.get("polymarket")),
            "id": g["id"],
        })  # fmt: skip
    cols = [("game", "Game"), ("status", "Status"), ("score", "Score"), ("wp", "Home Win"),
            ("pre", "Pregame"), ("kalshi", "Kalshi"), ("poly", "Polymarket"),
            ("id", "Id")]  # fmt: skip
    return f"Games {d['date']}\n\n" + (table(rows, cols, {}) if rows else "No games.")


def _game_text(d: dict) -> str:
    h, a, w = d["home"], d["away"], d["wp"]
    odds = d.get("odds") or {}
    head = [
        f"{a['team']} {a['score'] if a['score'] is not None else ''}  @  "
        f"{h['team']} {h['score'] if h['score'] is not None else ''}   {d['status_text']}",
        f"{h['team']} win probability {_pct(w['now'])} (pregame {_pct(w['pregame'])}, "
        f"expected margin {sg(w['expected_margin'], 1)})"
        + "".join(f"  {k.title()} {_pct(v['price'])}" for k, v in odds.items()),
    ]
    for side in (a, h):
        out = side["strength"]["out"]
        if out:
            head.append(f"{side['team']} out: " + ", ".join(
                f"{p['name']} ({sg(p['avpm'])}, {p['min']:.0f} min)" for p in out))  # fmt: skip
    cols = [("name", "Player"), ("min", "Min"), ("pts", "Pts"), ("reb", "Reb"), ("ast", "Ast"),
            ("fg", "FG"), ("fg3", "3P"), ("ft", "FT"), ("pm", "+/-"), ("avpm", "AvPM")]  # fmt: skip
    for side in (a, h):
        rows = [{**p, "fg": f"{p['fgm']}-{p['fga']}", "fg3": f"{p['fg3m']}-{p['fg3a']}",
                 "ft": f"{p['ftm']}-{p['fta']}"}
                for p in side["players"] if p["played"]]  # fmt: skip
        if rows:
            head += ["", side["team"], table(rows, cols, {"avpm": sg, "pm": lambda v: sg(v, 0)})]
    swings = sorted(d["plays"], key=lambda p: -abs(p["swing"] or 0))[:5]
    if swings:
        head += ["", "Biggest swings"] + [
            f"  Q{p['period']} {int(p['clock'] // 60)}:{int(p['clock'] % 60):02d}  "
            f"{sg((p['swing'] or 0) * 100, 0)}  {p['desc']}" for p in swings]  # fmt: skip
    return "\n".join(head)


def _matchup_text(d: dict) -> str:
    h, a, now, base, delta = d["home"], d["away"], d["scenario"], d["baseline"], d["delta"]
    where = "neutral floor" if d["venue"] == "neutral" else f"at {h['team']}"
    out = [
        f"{a['team']} vs {h['team']}, {where}   {h['team']} win probability {_pct(now['wp'])}"
        f" (baseline {_pct(base['wp'])}, {sg(100 * delta['wp'], 1)} pts)",
        f"Expected margin {h['team']} {sg(now['margin'], 1)} (baseline {sg(base['margin'], 1)}),"
        f" 80% range {sg(now['range'][0], 1)} to {sg(now['range'][1], 1)}",
    ]
    for side in (a, h):
        b = side["base"]
        out += [
            "",
            f"{side['name']}  Net {sg(side['net'])} (baseline {sg(b['net'])}, "
            f"{sg(side['change'])})  Off {sg(side['o'])}  Def {sg(side['d'])}  "
            f"#{side['rank']}",
        ]
        rows = [
            {**p, "delta": p["min"] - p["base"], "status": "OUT" if p["out"] else ""}
            for p in side["players"]
            if p["min"] > 0 or p["base"] > 0
        ]
        cols = [("name", "Player"), ("status", ""), ("base", "Base"), ("min", "Min"),
                ("delta", "+/-"), ("avpm", "AvPM"), ("impact", "Team Pts"),
                ("change", "Change")]  # fmt: skip
        out.append(table(rows, cols, {**SIGNED, "delta": lambda v: sg(v, 1),
                                      "change": sg}))  # fmt: skip
    return "\n".join(out)


def _team_text(d: dict) -> str:
    rec = d.get("record") or {}
    head = f"{d['name']}  #{d['rank']}  Net {sg(d['net'])}  Off {sg(d['o'])}  Def {sg(d['d'])}"
    if "rotation" not in d:  # a site built before team pages
        rows, cols = d["roster"], [("name", "Player"), ("min", "Min"), ("avpm", "AvPM"),
                                   ("impact", "Team Pts")]  # fmt: skip
        return f"{head}\n\n" + table(rows, cols, SIGNED)
    proj = d["proj"]
    out = [
        head,
        f"Record {rec['w']}-{rec['l']} (home {rec['home']}, away {rec['away']}, last 10 "
        f"{rec['last10']}, {rec['streak']})  Projected {_projected(proj)}",
    ]
    a = d.get("actual") or {}
    if a:
        out.append(
            f"Actual  ORtg {a['ortg']} (#{a['ortg_rank']})  DRtg {a['drtg']} (#{a['drtg_rank']})"
            f"  Net {sg(a['net'], 1)} (#{a['net_rank']})  Pace {a['pace']}"
        )
        pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
        factors = [
            {"side": side, **{k: f"{pct(a[p + k])} #{a[p + k + '_rank']}" for k in
                              ("efg", "tov", "orb", "ftr")}}
            for side, p in (("Team", ""), ("Opponent", "opp_"))
        ]  # fmt: skip
        out += ["", "Four factors", table(factors, [("side", ""), ("efg", "eFG%"),
                ("tov", "TOV%"), ("orb", "ORB%"), ("ftr", "FT/FGA")])]  # fmt: skip
    rotation = [
        {**r, "last5": " ".join("--" if m is None else f"{m:.0f}" for m in r["last"])}
        for r in d["rotation"]
    ]
    cols = [("name", "Player"), ("min", "Min"), ("last5", "Last 5 (old→new)"),
            ("starts", "GS"), ("avpm", "AvPM"), ("impact", "Team Pts"), ("on", "On"),
            ("off", "Off")]  # fmt: skip
    one = {"on": lambda v: sg(v, 1), "off": lambda v: sg(v, 1)}
    out += ["", "Rotation (each player's last 5 games available)", table(rotation, cols,
            {**SIGNED, **one})]  # fmt: skip
    if d["lineups"]:
        units = [{**u, "unit": ", ".join(n.split()[-1] for n in u["names"])} for u in d["lineups"]]
        cols = [("unit", "Lineup"), ("poss", "Poss"), ("ortg", "ORtg"), ("drtg", "DRtg"),
                ("net", "Net")]  # fmt: skip
        out += ["", "Top lineups", table(units, cols, {"net": lambda v: sg(v, 1)})]
    games = [
        {**g, "where": "vs" if g["home"] else "@", "score": f"{g['pts']}-{g['opp_pts']}"}
        for g in d["games"][:10]
    ]
    out += ["", "Last 10 games", table(games, [("date", "Date"), ("where", ""), ("opp", "Opp"),
            ("result", ""), ("score", "Score")])]  # fmt: skip
    if w := d.get("what_if"):
        out = [*out[:2], "", _what_if_text(d, w), *out[2:]]
    return "\n".join(out)


def _what_if_text(d: dict, w: dict) -> str:
    head = (
        f"What if: Net {sg(w['net'])} ({sg(w['change'])})  Off {sg(w['o'])}  Def {sg(w['d'])}"
        f"  #{w['rank']}  Projected {_projected(w['proj'])}"
    )
    rows = [r for r in w["rotation"] if r["min"]]
    return f"{head}\n" + table(
        rows, [("name", "Player"), ("min", "Min"), ("impact", "Team Pts")], SIGNED
    )


def _sql_text(d: dict) -> str:
    def cell(v) -> str:
        if v is None:
            return "–"
        if isinstance(v, float):
            return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.0f}"
        return str(v)

    rows = [{c: cell(v) for c, v in zip(d["columns"], r, strict=True)} for r in d["rows"]]
    out = table(rows, [(c, c) for c in d["columns"]])
    return out + ("\n(more rows: raise --limit)" if d["truncated"] else "")


def _rotation_text(d: dict, usage: bool) -> str:
    """One character per minute; quarters split by │."""

    def by_quarter(cells: list[str]) -> str:
        return "│".join("".join(cells[q : q + 12]) for q in range(0, len(cells), 12))

    if usage:
        shades = " ░▒▓█"
        rows = [
            f"{u['name'][:22]:<22} {u['mpg']:>4.1f}  "
            + by_quarter([shades[min(4, round(x * 4))] for x in u["share"]])
            for u in d["usage"]
        ]
        return f"{d['name']}: share of games on the floor, minute by minute\n" + "\n".join(rows)
    g = d["game"]
    if not g:
        return "no games yet"
    minutes = max(48, int(-(-g["length"] // 60)))
    head = (
        f"{d['name']} {'vs' if g['home'] else '@'} {g['opp']}  {g['date']}  "
        f"{g['result']} {g['pts']}-{g['opp_pts']}"
    )

    def seconds_on(stints: list, m: int) -> float:
        return sum(max(0, min(b, (m + 1) * 60) - max(a, m * 60)) for a, b, _ in stints)

    rows = []
    for p in g["players"]:
        on = ["█" if seconds_on(p["stints"], m) >= 30 else "·" for m in range(minutes)]
        pm = sum(x for *_, x in p["stints"])
        rows.append(f"{p['name'][:22]:<22} {p['min']:>4.1f} {pm:+4d}  {by_quarter(on)}")
    return head + "\n" + "\n".join(rows)


# ------------------------------------------------------------------ commands


def _commands() -> dict:
    """name -> (help, add_args(parser), request(args) -> (path, params), render(data, args))"""

    def page(p, limit=25):
        p.add_argument("--limit", type=int, default=limit)
        p.add_argument("--offset", type=int, default=0)

    def players_args(p):
        p.add_argument("-q", "--query", help="part of a name")
        p.add_argument("--team")
        p.add_argument("--all", action="store_true", help="everyone, not just rotation players")
        p.add_argument("--sort", default="avpm")
        p.add_argument("--asc", action="store_true")
        p.add_argument("--date", help=AS_OF)
        page(p)

    def clips_args(p):
        p.add_argument("query", nargs="*", help="words to find")
        p.add_argument("--team")
        p.add_argument(
            "--kind", help="Highlights, Dunks, Three-Pointers, Blocks, Assists, Steals, Layups"
        )
        p.add_argument("--date", help="YYYY-MM-DD")
        p.add_argument("--player", help="full player name")
        p.add_argument("--sort", default="newest", choices=["newest", "oldest", "shortest"])
        page(p, 15)

    def show_clips(d, a):
        rows = d["clips"]
        out = table(
            rows,
            [
                ("id", "Id"),
                ("gameDate", "Date"),
                ("kind", "Kind"),
                ("duration", "Secs"),
                ("title", "Title"),
            ],
        )
        more = f"\n{d['total']} Clips Total" + (" (More With --offset)" if d.get("hasMore") else "")
        return out + more + "\nPlay: nba clip ID  (Prints The Video URL)"

    return {
        "players": (
            "AvPM leaderboard",
            players_args,
            lambda a: (
                "/api/players",
                {
                    "q": a.query,
                    "team": a.team,
                    "scope": "all" if a.all else None,
                    "sort": a.sort,
                    "order": "asc" if a.asc else None,
                    "limit": a.limit,
                    "offset": a.offset,
                    "date": a.date,
                },
            ),  # fmt: skip
            lambda d, a: (
                table(
                    d["rows"],
                    [
                        ("rank", "#"),
                        ("name", "Name"),
                        ("team", "Tm"),
                        ("avpm", "AvPM"),
                        ("o", "Off"),
                        ("d", "Def"),
                        ("box", "Box"),
                        ("onoff", "On/Off"),
                        ("min", "Min"),
                        ("d30", "30D"),
                    ],  # fmt: skip
                    SIGNED,
                )
                + f"\n{d['total']} Players"
            ),
        ),
        "player": (
            "one player by id or name",
            lambda p: (
                p.add_argument("key", help="id or name, e.g. wembanyama"),
                p.add_argument("--games", type=int, default=10),
                p.add_argument("--season", help="that season's whole game log, e.g. 2008-09"),
                p.add_argument("--date", help=AS_OF),
            ),  # fmt: skip
            lambda a: (
                f"/api/players/{urllib.parse.quote(a.key)}",
                {"history": "false", "games": a.games, "season": a.season, "date": a.date},
            ),
            _show_player,
        ),
        "movers": (
            "biggest 30-day AvPM moves",
            lambda p: (
                p.add_argument("--limit", type=int, default=8),
                p.add_argument("--date", help=AS_OF),
            ),
            lambda a: ("/api/movers", {"limit": a.limit, "date": a.date}),
            lambda d, a: (
                "Risers\n"
                + table(
                    d["up"],
                    [("name", "Name"), ("team", "Tm"), ("avpm", "AvPM"), ("d30", "30D")],
                    SIGNED,
                )
                + "\n\nFallers\n"
                + table(
                    d["down"],
                    [("name", "Name"), ("team", "Tm"), ("avpm", "AvPM"), ("d30", "30D")],
                    SIGNED,
                )
            ),
        ),
        "distribution": (
            "rotation players per point of AvPM",
            lambda p: None,
            lambda a: ("/api/distribution", {}),
            lambda d, a: "\n".join(
                f"{b['from']:+3d}  {'█' * b['count']} {b['count']}" for b in reversed(d["bins"])
            ),
        ),
        "games": (
            "games on a date: scores, win probability, Kalshi and Polymarket odds",
            lambda p: p.add_argument("--date", help="YYYY-MM-DD, US Eastern (default today)"),
            lambda a: ("/api/games", {"date": a.date}),
            lambda d, a: _games_text(d),
        ),
        "game": (
            "one game: box score, win probability, odds, biggest swings",
            lambda p: p.add_argument("game_id"),
            lambda a: (f"/api/games/{a.game_id}", {}),
            lambda d, a: _game_text(d),
        ),
        "teams": (
            "team net ratings",
            lambda p: (
                p.add_argument("--season", help="a past season, e.g. 2015-16"),
                p.add_argument("--date", help=AS_OF),
            ),
            lambda a: ("/api/teams", {"season": a.season, "date": a.date}),
            lambda d, a: _teams_text(d),
        ),
        "team": (
            "one team: rotation, lineups, on/off, four factors, games",
            lambda p: (
                p.add_argument("abbr"),
                p.add_argument(
                    "--minutes",
                    help="what-if: player:minutes pairs, e.g. reaves:34,looney:0; the rest "
                    "of the rotation rescales to 240",
                ),
                p.add_argument("--season", help="a past season, e.g. 2015-16"),
                p.add_argument("--date", help=AS_OF),
            ),
            lambda a: (
                f"/api/teams/{a.abbr.upper()}",
                {"minutes": a.minutes, "season": a.season, "date": a.date},
            ),
            lambda d, a: _team_text(d),
        ),
        "matchup": (
            "win probability playground: two rotations, players out, minutes set",
            lambda p: (
                p.add_argument("away"),
                p.add_argument("home", help="the home team (the second on a neutral floor)"),
                p.add_argument("--neutral", action="store_true", help="no home-court edge"),
                p.add_argument(
                    "--manual",
                    action="store_true",
                    help="only players set move (else the rest fill the minutes)",
                ),
                p.add_argument("--home-out", help="players out, e.g. doncic,reaves"),
                p.add_argument("--away-out"),
                p.add_argument("--home-minutes", help="player:minutes pairs, e.g. reaves:34"),
                p.add_argument("--away-minutes"),
                p.add_argument("--date", help=AS_OF),
            ),  # fmt: skip
            lambda a: (
                "/api/matchup",
                {
                    "home": a.home,
                    "away": a.away,
                    "venue": "neutral" if a.neutral else None,
                    "fill": "manual" if a.manual else None,
                    "home_out": a.home_out,
                    "away_out": a.away_out,
                    "home_minutes": a.home_minutes,
                    "away_minutes": a.away_minutes,
                    "date": a.date,
                },
            ),  # fmt: skip
            lambda d, a: _matchup_text(d),
        ),
        "rotation": (
            "who was on the floor when, one game (or --usage for the season)",
            lambda p: (
                p.add_argument("abbr"),
                p.add_argument("--game", help="date (YYYY-MM-DD) or game id; newest by default"),
                p.add_argument("--usage", action="store_true", help="season minute-by-minute"),
                p.add_argument("--date", help=AS_OF),
            ),
            lambda a: (
                f"/api/teams/{a.abbr.upper()}/rotations",
                {"game": a.game, "date": a.date},
            ),
            lambda d, a: _rotation_text(d, a.usage),
        ),
        "sql": (
            "one read-only SQL query against the database (see `nba schema`)",
            lambda p: (p.add_argument("query"), p.add_argument("--limit", type=int, default=50)),
            lambda a: ("/api/sql", {"q": a.query, "limit": a.limit}),
            lambda d, a: _sql_text(d),
        ),
        "schema": (
            "every table and view in the database",
            lambda p: None,
            lambda a: ("/api/schema", {}),
            lambda d, a: "\n".join(
                f"{t['name']}{' (view)' if t['view'] else ''}  {t['rows']:,} rows\n  "
                + ", ".join(c["name"] for c in t["columns"])
                for t in d["tables"]
            ),
        ),
        "rapm": (
            "single-season RAPM",
            lambda p: (p.add_argument("--season"), p.add_argument("-q", "--query"), page(p)),
            lambda a: (
                "/api/rapm",
                {"season": a.season, "q": a.query, "limit": a.limit, "offset": a.offset},
            ),
            lambda d, a: (
                f"RAPM {d['season']}\n"
                + table(
                    d["rows"],
                    [
                        ("rank", "#"),
                        ("name", "Name"),
                        ("team", "Tm"),
                        ("rapm", "RAPM"),
                        ("o", "Off"),
                        ("d", "Def"),
                        ("poss", "Poss"),
                    ],
                    SIGNED,
                )
            ),  # fmt: skip
        ),
        "clips": (
            "search Film Room video clips",
            clips_args,
            lambda a: (
                "/api/clips",
                {
                    "q": " ".join(a.query) or None,
                    "team": a.team,
                    "kind": a.kind,
                    "date": a.date,
                    "player": a.player,
                    "sort": a.sort,
                    "limit": a.limit,
                    "offset": a.offset,
                },
            ),  # fmt: skip
            show_clips,
        ),
        "clip": (
            "one clip and its video URL",
            lambda p: p.add_argument("clip_id"),
            lambda a: (f"/api/clips/{a.clip_id}", {}),
            lambda d, a: (
                f"{d['title']}\n{d['matchup']}  {d['gameDate']}  {d['kind']}  {d['duration']}s\n"
                f"Players: {', '.join(p['name'] for p in d['players']) or '–'}\n"
                f"Video: {d['video']}\nSource: {d['sourceUrl']}"
            ),
        ),
        "search": (
            "players, teams and clips at once",
            lambda p: p.add_argument("query", nargs="+"),
            lambda a: ("/api/search", {"q": " ".join(a.query)}),
            lambda d, a: (
                "Players\n"
                + table(
                    d["players"],
                    [("id", "Id"), ("name", "Name"), ("team", "Tm"), ("avpm", "AvPM")],
                    SIGNED,
                )
                + "\n\nTeams\n"
                + table(d["teams"], [("team", "Tm"), ("name", "Name")])
                + "\n\nClips\n"
                + table(d["clips"], [("id", "Id"), ("gameDate", "Date"), ("title", "Title")])
            ),
        ),
        "meta": ("data freshness and coverage", lambda p: None, lambda a: ("/api/meta", {}), None),
        "method": (
            "how AvPM works, with accuracy",
            lambda p: None,
            lambda a: ("/api/method", {}),
            None,
        ),
        "endpoints": (
            "every API endpoint",
            lambda p: None,
            lambda a: ("/api", {}),
            lambda d, a: "\n".join(
                f"GET {e['path']}\n    {e['summary']}"
                + "".join(f"\n    ?{k}  {v}" for k, v in e["params"].items())
                for e in d["endpoints"]
            ),
        ),
    }


def _show_player(d: dict, a) -> str:
    n = d["now"]
    head = (
        f"{d['name']}  {d['team']}  "
        f"{'#' + str(d['rank']) if d['rank'] else 'Outside Rotation'}  {n['gp']} GP\n"
        f"AvPM {sg(n['avpm'])}   Off {sg(n['o'])}   Def {sg(n['d'])}   30D {sg(d['d30'])}\n"
        f"Box  O {sg(n['box_o'])} D {sg(n['box_d'])}   "
        f"On/Off  O {sg(n['onoff_o'])} D {sg(n['onoff_d'])}   "
        f"Weights On/Off  O {n['wo']:.0%} D {n['wd']:.0%}\n"
    )
    proj = [
        {"stat": k, "proj": v["now"], "league": v["league"], "pctile": v["pctile"]}
        for k, v in d["projections"].items()
    ]
    num = lambda v: "–" if v is None else (f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}")  # noqa: E731
    games = [
        {
            **g,
            "fg": f"{g['fg2m'] + g['fg3m']}-{g['fg2a'] + g['fg3a']}",
            "reb": g["oreb"] + g["dreb"],
        }
        for g in d["games"]
    ]
    pct = lambda v: "–" if v is None else f"{100 * v:.1f}"  # noqa: E731
    seasons = table(
        d.get("seasons", []),
        [("season", "Season"), ("team", "Tm"), ("gp", "GP"), ("min", "Min"), ("pts", "Pts"),
         ("reb", "Reb"), ("ast", "Ast"), ("ts_pct", "TS%"), ("avpm", "AvPM"), ("rapm", "RAPM")],
        {**SIGNED, "ts_pct": pct},
    )  # fmt: skip
    return (
        head
        + "\nSeasons\n"
        + seasons
        + "\n\nProjected Box Score\n"
        + table(
            proj,
            [("stat", "Stat"), ("proj", "Proj"), ("league", "League"), ("pctile", "Pctl")],
            {"proj": num, "league": num, "pctile": lambda v: "–" if v is None else f"{v:.0f}"},
        )  # fmt: skip
        + "\n\nGame Log\n"
        + table(
            games,
            [
                ("date", "Date"),
                ("opp", "Opp"),
                ("min", "Min"),
                ("pts", "Pts"),
                ("fg", "FG"),
                ("reb", "Reb"),
                ("ast", "Ast"),
                ("plus_minus", "+/-"),
                ("avpm", "AvPM"),
            ],
            SIGNED,
        )  # fmt: skip
    )


# ------------------------------------------------------------------ transport


def fetch(args, path: str, params: dict) -> tuple[int, dict]:
    params = {k: v for k, v in params.items() if v not in (None, "")}
    if args.db:
        from nba.api.live import Live
        from nba.api.queries import Store
        from nba.api.server import dispatch
        from nba.data.clips import ClipCatalog
        from nba.data.store import Reader

        store = Store(Reader(Path(args.db)), ClipCatalog(Path(args.clips_db)))
        store.live = Live(store, Path(args.db).parent / "nba")
        return dispatch(store, path, {k: [str(v)] for k, v in params.items()})
    url = args.api.rstrip("/") + path + ("?" + urllib.parse.urlencode(params) if params else "")
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "nba-cli/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def main(argv: list[str] | None = None) -> int:
    commands = _commands()
    parser = argparse.ArgumentParser(
        prog="nba", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--api", default=DEFAULT_API, help=f"API base URL (default {DEFAULT_API}, env NBA_API)"
    )
    parser.add_argument(
        "--db", metavar="PATH", help="read a local database (data/nba.duckdb) instead of the API"
    )
    parser.add_argument(
        "--clips-db", default="data/clips.sqlite3", help="Film Room index for --db and serve"
    )
    parser.add_argument("--json", action="store_true", help="print the raw JSON response")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (help_text, add_args, _, _) in commands.items():
        add_args(sub.add_parser(name, help=help_text))
    g = sub.add_parser("get", help="raw GET of any API path, e.g. /api/players?team=SAS")
    g.add_argument("path")
    s = sub.add_parser("serve", help="serve the site and /api locally")
    s.add_argument("--site-dir", default="output/site")
    s.add_argument("--db", dest="serve_db", default="data/nba.duckdb", help="the database")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    s.add_argument("--no-sync", action="store_true", help="don't refresh clips from ESPN")
    s.add_argument("--raw-dir", default="data/nba", help="the NBA response cache, for games")
    y = sub.add_parser("sync-clips", help="refresh the Film Room index from ESPN")
    y.add_argument("--days", type=int, default=7)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command == "serve":
        from nba.api.server import serve

        serve(
            Path(args.site_dir),
            Path(args.serve_db),
            Path(args.clips_db),
            args.host,
            args.port,
            sync=not args.no_sync,
            raw_dir=Path(args.raw_dir),
        )
        return 0
    if args.command == "sync-clips":
        from nba.data.clips import ClipCatalog

        print(f"Stored {ClipCatalog(Path(args.clips_db)).sync(args.days)} Clips")
        return 0
    if args.command == "get":
        url = urllib.parse.urlsplit(args.path)
        status, data = fetch(
            args, url.path, {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
        )
        render = None
    else:
        _, _, request, render = commands[args.command]
        status, data = fetch(args, *request(args))

    if status != 200 or args.json or render is None:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(render(data, args))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
