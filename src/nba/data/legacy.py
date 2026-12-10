"""Games before 2020-21: stats.nba.com's feeds rebuilt into the live feed's shape.

The live CDN only has play-by-play from 2019-20 onward, and only about two thirds of
that season's games. For older games stats.nba.com has the play-by-play
(``playbyplayv3``) and the box score (``boxscoretraditionalv3``), but that play-by-play
lacks three things ``games.parse_game`` needs. They are rebuilt here, and the result
goes through ``parse_game`` like any live game, with the same checks against the box
score (five on court, points, every player's minutes).

Possession. Each action gets the team with the ball when the action itself says so:
  * a shot, free throw, turnover or rebound belongs to the team that made it;
  * everything else (fouls, steals, blocks, timeouts, violations, jump balls,
    substitutions) names no team, so it never splits a possession;
  * technical free throws name no team (the other team keeps the ball), and neither
    does the dead-ball "rebound" logged after a missed free throw that isn't the last.

Who came in. A substitution names the player leaving by id and the one entering only
by name ("SUB: Bremer FOR Miles"). The entering player is looked up on his team's box
score by surname, initial and surname, or full name.

Period starters. Substitutions between periods aren't logged. A player started a
period if he shows up in it (an action of his, or leaving in a substitution) before
entering it. Anyone still missing (a player with no action until he left, say) comes
from the five who finished the previous period and didn't come back in during this
one. When that leaves a choice, every reading is tried and the one whose minutes best
match the box score is kept. The change is written as substitutions at the start of
the period, as the live feed does.
"""

from __future__ import annotations

import itertools
import math
import re

from nba.data.clips import fold

LINEUP_SIZE = 5

_SUB = re.compile(r"SUB:\s*(.+?)\s+FOR\s+(.+?)\s*$")
_FT_OF = re.compile(r"(\d) of (\d)")
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
# Fouls a player can pick up from the bench, so they don't put him on court.
_BENCH_FOULS = ("technical", "double technical", "non-unsportsmanlike", "delay technical")
_NO_PLAYER_ON_COURT = {"timeout", "ejection", "instant replay", "substitution", "period", ""}


def to_live(game_id: str, game_date: str, raw: dict) -> tuple[dict, dict, list[str]]:
    """(box score, play-by-play) in the live feed's shape, plus problems that make the
    game unusable."""
    box = _box(game_id, game_date, raw["box"], raw.get("misc"))
    teams = {"home": box["game"]["homeTeam"], "away": box["game"]["awayTeam"]}
    side_of_team = {t["teamId"]: side for side, t in teams.items()}
    side_of_player = {p["personId"]: side for side, t in teams.items() for p in t["players"]}
    names = {side: _NameIndex(t["players"]) for side, t in teams.items()}
    # Descriptions keep the names players had then ("Kanter" for Enes Freedom, "Mark
    # Morris" for Markieff), so the name each description gives its player is an alias.
    for a in raw["pbp"]["actions"]:
        if a["personId"] in side_of_player:
            names[side_of_player[a["personId"]]].alias(_written_name(a), a["personId"])
    problems: list[str] = []

    actions = []
    # The feed's own order is chronological; actionNumber isn't (a substitution can carry
    # a lower number than plays made after it). Sorting by time keeps ties in feed order.
    for a in sorted(raw["pbp"]["actions"], key=lambda a: (a["period"], -_clock_secs(a["clock"]))):
        # Team plays (a shot-clock turnover, a team rebound) carry the team's id in
        # teamId or, in some seasons, in personId.
        side = (
            side_of_team.get(a["teamId"])
            or side_of_team.get(a["personId"])
            or side_of_player.get(a["personId"])
        )
        live = _action(a, side)
        if a["personId"] in side_of_team:
            live["personId"] = 0
        if live["actionType"] == "substitution":
            if side is None or a["personId"] not in side_of_player:
                problems.append(f"action {a['actionNumber']}: substitution without a player")
                continue
            m = _SUB.match(a["description"])
            incoming = names[side].find(m[1], a["personId"]) if m else []
            if not incoming:
                problems.append(f"action {a['actionNumber']}: can't tell who came in")
                continue
            live["incoming"] = incoming
        actions.append(live)
    _mark_possessions(actions, teams)
    _narrow_incoming(actions)

    starters = {side: {p["personId"] for p in t["players"] if p["starter"] == "1"}
                for side, t in teams.items()}  # fmt: skip
    official = {
        p["personId"]: _minutes_secs(p["statistics"]["minutes"])
        for side in ("homeTeam", "awayTeam")
        for p in raw["box"][side]["players"]
    }
    rosters = {
        side: [p["personId"] for p in t["players"] if p["played"] == "1"]
        for side, t in teams.items()
    }
    periods = [
        [a for a in actions if a["period"] == p] for p in sorted({a["period"] for a in actions})
    ]
    plans = _plans(periods, starters, rosters, side_of_player)
    out, unsettled = min(
        plans,
        key=lambda plan: (
            len(plan[1]),
            _minutes_error(plan[0], starters, side_of_player, official),
        ),
    )
    problems += unsettled
    for i, a in enumerate(out):
        a["orderNumber"] = i
    return box, {"game": {"gameId": game_id, "actions": out}}, problems


# ---------------------------------------------------------------------------- box score


def _box(game_id: str, game_date: str, box: dict, misc: dict | None) -> dict:
    fouls_drawn = (
        {p["personId"]: p["statistics"]["foulsDrawn"]
         for side in ("homeTeam", "awayTeam") for p in misc[side]["players"]}
        if misc else {}
    )  # fmt: skip
    teams = {}
    for side in ("homeTeam", "awayTeam"):
        t = box[side]
        players = []
        for p in t["players"]:
            s = p["statistics"]
            secs = _minutes_secs(s.get("minutes"))
            fgm, fga = s["fieldGoalsMade"] or 0, s["fieldGoalsAttempted"] or 0
            fg3m, fg3a = s["threePointersMade"] or 0, s["threePointersAttempted"] or 0
            players.append(
                {
                    "personId": p["personId"],
                    "name": f"{p['firstName']} {p['familyName']}".strip(),
                    "familyName": p["familyName"],
                    "nameI": p.get("nameI", ""),
                    "starter": "1" if p.get("position") else "0",
                    "played": "1" if secs > 0 else "0",
                    "statistics": {
                        "minutes": f"PT{int(secs // 60):02d}M{secs % 60:05.2f}S",
                        "points": s["points"] or 0,
                        "twoPointersMade": fgm - fg3m,
                        "twoPointersAttempted": fga - fg3a,
                        "threePointersMade": fg3m,
                        "threePointersAttempted": fg3a,
                        "freeThrowsMade": s["freeThrowsMade"] or 0,
                        "freeThrowsAttempted": s["freeThrowsAttempted"] or 0,
                        "reboundsOffensive": s["reboundsOffensive"] or 0,
                        "reboundsDefensive": s["reboundsDefensive"] or 0,
                        "assists": s["assists"] or 0,
                        "steals": s["steals"] or 0,
                        "blocks": s["blocks"] or 0,
                        "turnovers": s["turnovers"] or 0,
                        "foulsPersonal": s["foulsPersonal"] or 0,
                        # Not tracked before 2005-06: NaN, so it's left out, not zero.
                        "foulsDrawn": fouls_drawn.get(p["personId"], math.nan)
                        if misc
                        else math.nan,
                        "plusMinusPoints": s.get("plusMinusPoints") or 0,
                    },
                }
            )
        teams[side] = {
            "teamId": t["teamId"],
            "teamTricode": t["teamTricode"],
            "score": sum(p["statistics"]["points"] for p in players),
            "players": players,
        }
    minutes = [p["statistics"]["minutes"] for t in box.values() if isinstance(t, dict)
               for p in t.get("players", []) if p["statistics"].get("minutes")]  # fmt: skip
    return {
        "game": {
            "gameId": game_id,
            "gameEt": game_date,
            "minutesRounded": all(m.endswith(":00") for m in minutes),
            "homeTeam": teams["homeTeam"],
            "awayTeam": teams["awayTeam"],
        }
    }


def _clock_secs(clock: str) -> float:
    """'PT11M24.00S' -> 684."""
    m = re.fullmatch(r"PT(\d+)M([\d.]+)S", clock or "")
    return int(m[1]) * 60 + float(m[2]) if m else 0.0


def _minutes_secs(text: str | None) -> float:
    """'40:30' or '40:30.00' -> 2430."""
    if not text:
        return 0.0
    minutes, _, seconds = text.partition(":")
    return int(minutes) * 60 + float(seconds or 0)


# -------------------------------------------------------------------------- play-by-play


def _action(a: dict, side: str | None) -> dict:
    """One stats.nba.com action in the live feed's vocabulary."""
    kind, sub, text = a["actionType"], a["subType"] or "", a["description"] or ""
    if kind in ("Made Shot", "Missed Shot"):
        kind = "3pt" if a.get("shotValue") == 3 or "3PT" in text else "2pt"
    elif kind == "Free Throw":
        kind = "freethrow"
    elif kind == "Foul":
        kind, low = "foul", sub.lower()
        sub = "offensive" if low.startswith("offensive") else (
            "personal" if low in ("personal", "shooting", "loose ball", "personal take")
            else low
        )  # fmt: skip
    elif kind == "" and "STEAL" in text:
        kind = "steal"
    elif kind == "" and "BLOCK" in text:
        kind = "block"
    elif kind == "Jump Ball":
        kind = "jumpball"
    elif kind == "period":
        sub = sub.lower()
    else:
        kind = kind.lower()
    return {
        "actionNumber": a["actionNumber"],
        "period": a["period"],
        "clock": a["clock"],
        "actionType": kind,
        "subType": sub,
        "description": text,
        "personId": a["personId"] or 0,
        "side": side,
        "scoreHome": a["scoreHome"],
        "scoreAway": a["scoreAway"],
        "shotDistance": a.get("shotDistance"),
        "shotResult": a.get("shotResult"),
        "assisted": kind in ("2pt", "3pt") and _ASSISTED.search(text) is not None,
    }


# A made shot's description names its passer: "Payton 14' Jump Shot (2 PTS) (Grant 1 AST)".
_ASSISTED = re.compile(r"\(.+ \d+ AST\)")


def _mark_possessions(actions: list[dict], teams: dict) -> None:
    """Fill ``possession`` (team id or 0) and carry the running score forward."""
    team_id = {side: t["teamId"] for side, t in teams.items()}
    score = {"scoreHome": "0", "scoreAway": "0"}
    after_missed_ft = False  # the last play was a missed free throw that isn't the last
    for a in actions:
        # Older feeds put 0-0 on every play that doesn't score, where newer ones leave
        # it blank; neither is the score. A real score never goes back to 0-0.
        given = {key: str(a[key]).strip() for key in score}
        if any(v not in ("", "0") for v in given.values()):
            score.update({key: v for key, v in given.items() if v})
        for key in score:
            a[key] = score[key]
        kind, text = a["actionType"], a["description"]
        owner = a["side"] in team_id and (
            kind in ("2pt", "3pt", "turnover")
            or (kind == "freethrow" and "technical" not in a["subType"].lower())
            or (kind == "rebound" and not after_missed_ft)
        )
        if kind == "turnover" and "no turnover" in a["subType"].lower():
            owner = False
        a["possession"] = team_id[a["side"]] if owner else 0
        if kind not in ("substitution", "timeout"):
            ft = _FT_OF.search(a["subType"]) if kind == "freethrow" else None
            after_missed_ft = bool(ft and text.startswith("MISS") and ft[1] != ft[2])


def _narrow_incoming(actions: list[dict]) -> None:
    """When a substitution's name fits several players ("SUB: Green FOR ..." with Jalen
    and Jeff Green on the roster), the one who came in is whichever of them shows up
    first afterwards in the same period, not counting one who enters again first."""
    for i, a in enumerate(actions):
        if a["actionType"] != "substitution" or len(a["incoming"]) < 2:
            continue
        candidates = list(a["incoming"])
        for later in actions[i + 1 :]:
            if later["period"] != a["period"] or len(candidates) < 2:
                break
            if later["personId"] in candidates and (
                later["actionType"] == "substitution" or _puts_player_on_court(later)
            ):
                candidates = [later["personId"]]
            elif later["actionType"] == "substitution" and len(later["incoming"]) == 1:
                # He comes in later, so he isn't the one coming in now.
                candidates = [p for p in candidates if p != later["incoming"][0]] or candidates
        a["incoming"] = candidates


MAX_PLANS = 64  # lineup readings tried per game when period starters are ambiguous


def _plans(
    periods: list[list[dict]], starters: dict, rosters: dict, side_of_player: dict
) -> list[tuple[list[dict], list[str]]]:
    """Every reading of the game's lineups (up to ``MAX_PLANS``): the live-feed actions,
    with period-start substitutions, and the periods that couldn't be settled."""
    plans = []

    def walk(i: int, on_court: dict, out: list, problems: list, width: int) -> None:
        if i == len(periods):
            plans.append((out, problems))
            return
        acts = periods[i]
        period = acts[0]["period"]
        options = {side: [set(on_court[side])] for side in on_court}
        if i > 0:
            for side in on_court:
                options[side] = _period_starter_options(
                    acts, side, side_of_player, on_court[side], rosters[side]
                ) or [None]
        combos = [(h, a) for h in options["home"] for a in options["away"]]
        if width * len(combos) > MAX_PLANS:
            combos = combos[:1]
        for combo in combos:
            now, branch_out, branch_problems = {}, list(out), list(problems)
            for side, first in zip(("home", "away"), combo, strict=True):
                if first is None:
                    branch_problems.append(f"period {period}: can't tell who started for {side}")
                    first = set(on_court[side])
                clock = f"PT{12 if period <= 4 else 5:02d}M00.00S"
                branch_out += _period_subs(
                    period, clock, on_court[side] - first, first - on_court[side]
                )
                now[side] = set(first)
            for a in acts:
                if a["actionType"] != "substitution":
                    branch_out.append(a)
                    continue
                side = side_of_player[a["personId"]]
                now[side].discard(a["personId"])
                coming = _pick(a["incoming"], now[side])
                branch_out.append({**a, "subType": "out"})
                branch_out.append({**a, "subType": "in", "personId": coming})
                now[side].add(coming)
            walk(i + 1, now, branch_out, branch_problems, width * len(combos))

    walk(0, {side: set(s) for side, s in starters.items()}, [], [], 1)
    return plans


def _minutes_error(out: list[dict], starters: dict, side_of_player: dict, official: dict) -> float:
    """Total seconds by which a reading's minutes miss the official ones."""
    on_court = {side: set(s) for side, s in starters.items()}
    played: dict[int, float] = dict.fromkeys(official, 0.0)
    prev = 0.0
    for a in out:
        now = _elapsed(a["period"], a["clock"])
        for players in on_court.values():
            for pid in players:
                played[pid] = played.get(pid, 0.0) + now - prev
        prev = now
        if a["actionType"] == "substitution":
            players = on_court[side_of_player[a["personId"]]]
            (players.discard if a["subType"] == "out" else players.add)(a["personId"])
    return sum(abs(played.get(pid, 0.0) - secs) for pid, secs in official.items())


def _elapsed(period: int, clock: str) -> float:
    length = 720 if period <= 4 else 300
    before = 720 * min(period - 1, 4) + 300 * max(period - 5, 0)
    return before + length - _clock_secs(clock)


def _period_starter_options(
    actions: list[dict], side: str, side_of_player: dict, finished_last: set[int], roster: list
) -> list[set[int]]:
    """Who could have been on court for ``side`` when a period began (see the module
    docstring), most likely first. Empty when no reading works."""
    seen: list[int] = []
    entered: set[int] = set()
    for a in actions:
        if a["actionType"] == "substitution":
            if side_of_player.get(a["personId"]) != side:
                continue
            if a["personId"] not in entered and a["personId"] not in seen:
                seen.append(a["personId"])
            entered.update(a["incoming"])
            continue
        pid = a["personId"]
        if (
            pid
            and side_of_player.get(pid) == side
            and pid not in entered
            and pid not in seen
            and _puts_player_on_court(a)
        ):
            seen.append(pid)
    missing = LINEUP_SIZE - len(seen)
    if missing < 0:
        return []
    if missing == 0:
        return [set(seen)]
    # Players who finished the last period and don't come back in now, then anyone else.
    stayed = sorted(p for p in finished_last if p not in seen and p not in entered)
    others = [p for p in roster if p not in seen and p not in entered and p not in stayed]
    pool = stayed if len(stayed) >= missing else stayed + others
    return [set(seen) | set(c) for c in itertools.combinations(pool, missing)]


def _puts_player_on_court(a: dict) -> bool:
    kind, sub = a["actionType"], a["subType"].lower()
    if kind in _NO_PLAYER_ON_COURT:
        return False
    if kind == "foul" and sub in _BENCH_FOULS:
        return False
    return not (kind == "freethrow" and "technical" in sub)  # anyone may shoot a technical


def _period_subs(period: int, clock: str, leaving: set[int], coming: set[int]) -> list[dict]:
    base = {
        "period": period,
        "clock": clock,
        "actionType": "substitution",
        "possession": 0,
        "scoreHome": "",
        "scoreAway": "",
        "actionNumber": 0,
        "qualifiers": ["startperiod"],
    }
    return [{**base, "subType": "out", "personId": p} for p in sorted(leaving)] + [
        {**base, "subType": "in", "personId": p} for p in sorted(coming)
    ]


def _pick(candidates: list[int], on_court: set[int]) -> int:
    """The entering player, when a name fits more than one: whoever isn't on court."""
    off_court = [p for p in candidates if p not in on_court]
    return (off_court or candidates)[0]


class _NameIndex:
    """Finds a team's players by the name a substitution uses."""

    def __init__(self, players: list[dict]):
        self.exact: dict[str, list[int]] = {}  # surname, full name, initial + surname
        self.loose: dict[str, list[int]] = {}  # the same without Jr., III, ...
        for p in players:
            family, full = _norm(p["familyName"]), _norm(p["name"])
            first = full[: max(0, len(full) - len(family))].strip()
            exact = {family, full, _norm(p["nameI"])}
            if first:
                exact.add(f"{first[0]} {family}")
            for index, keys in (
                (self.exact, exact),
                (self.loose, {_drop_suffix(k) for k in exact}),
            ):
                for key in keys - {""}:
                    index.setdefault(key, []).append(p["personId"])
        # (first name, surname) for "Jay. Williams" or "Ja. Green": a first-name prefix.
        self.split = {
            p["personId"]: (
                _norm(p["name"])[
                    : max(0, len(_norm(p["name"])) - len(_norm(p["familyName"])))
                ].strip(),
                _drop_suffix(_norm(p["familyName"])),
            )
            for p in players
        }
        self.played = {p["personId"] for p in players if p["played"] == "1"}
        self.words = {p["personId"]: set(_norm(p["name"]).split()) - _SUFFIXES for p in players}

    def alias(self, name: str | None, pid: int) -> None:
        for index, key in ((self.exact, _norm(name)), (self.loose, _drop_suffix(_norm(name)))):
            if key and pid not in index.setdefault(key, []):
                index[key].append(pid)

    def find(self, text: str, leaving: int) -> list[int]:
        """Players the name could mean, most likely first (never the one leaving)."""
        key = _norm(text)
        for hits in (self.exact.get(key, []), self.loose.get(_drop_suffix(key), [])):
            hits = [p for p in dict.fromkeys(hits) if p != leaving]
            if hits:
                return sorted(hits, key=lambda p: p not in self.played)
        prefix, _, family = _drop_suffix(key).partition(" ")
        hits = [
            pid
            for pid, (first, surname) in self.split.items()
            if pid != leaving and surname == family and first.startswith(prefix)
        ]
        if hits:
            return sorted(hits, key=lambda p: p not in self.played)
        # Nicknames and name order vary ("Mark Morris" for Markieff, "Yue" for Sun Yue):
        # fall back to the players sharing the most words with the text.
        words = set(_drop_suffix(key).split())
        overlap = {pid: len(words & ws) for pid, ws in self.words.items() if pid != leaving}
        best = max(overlap.values(), default=0)
        hits = [pid for pid, n in overlap.items() if best and n == best]
        return sorted(hits, key=lambda p: p not in self.played)


def _written_name(a: dict) -> str:
    """How an action's description names its player: the leaving player of a
    substitution, else the first word ("MISS Kanter 5' Jump Shot" -> "Kanter")."""
    text = a.get("description") or ""
    if m := _SUB.match(text):
        return m[2]
    words = text.removeprefix("MISS ").split()
    return words[0] if words and not words[0][0].isdigit() else ""


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[.,']", " ", fold(text or "")).split())


def _drop_suffix(name: str) -> str:
    words = name.split()
    while len(words) > 1 and words[-1] in _SUFFIXES:
        words.pop()
    return " ".join(words)
