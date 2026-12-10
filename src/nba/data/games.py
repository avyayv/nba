"""Turn one game's raw NBA box score + play-by-play into events with on-court lineups.

Lineups: the box score names each team's five starters, and the play-by-play records
every substitution, including the ones made between periods (tagged ``startperiod``),
so the ten players on court are known at every action by replaying substitutions.

Possessions: every action carries ``possession``, the id of the team with the ball. A
possession ends at the last action of each run of the same team, or at the end of a
period. The lineup on court for that action gets credit for the possession.

Points: the change in the running score at each action, credited to the lineup on
court when it happened.

Each game is checked against the box score. It is excluded when a lineup ever has
other than five players, summed points miss the final score, or any player's minutes
rebuilt from the lineups are off from the official minutes by more than a minute
(2.5 minutes for old box scores that only give whole minutes).
Smaller minute gaps and stats credited to players not on court are reported as
warnings.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LINEUP_SIZE = 5
GAME_TYPES = {"2": "regular", "4": "playoffs", "5": "playin", "6": "cup_final", "1": "preseason"}

# Actions whose player(s) must be on the floor when they happen.
_ON_COURT_ACTIONS = {"2pt", "3pt", "freethrow", "rebound", "turnover", "steal", "block", "jumpball"}
_ON_COURT_FOULS = {"personal", "offensive"}
_SECONDARY_PLAYERS = ("assistPersonId", "stealPersonId", "blockPersonId", "foulDrawnPersonId")

MINUTES_TOLERANCE_SECS = 5.0  # warn above this
MINUTES_ERROR_SECS = 60.0  # lineups are wrong; exclude the game
# Box scores before 2006-07 give whole minutes, rounded so each team's add up to 240,
# which leaves honest gaps of up to ~1.8 minutes; wrong lineups are off by far more.
ROUNDED_MINUTES_ERROR_SECS = 150.0

_HOME, _AWAY = 1, -1  # team with the ball, per action (0: none)

# Garbage time: 4th quarter, a big enough lead for the time left, and no more than two
# starters on court across both teams (Cleaning the Glass's definition).
_GARBAGE_MARGINS = ((9 * 60, 25), (6 * 60, 20), (0, 10))  # (secs left above, min margin)
_GARBAGE_MAX_STARTERS = 2


SHIFT_COLUMNS = ["game_id", "team", "player_id", "start", "end", "pm"]
# Every player listed in a game's box score who didn't play. reason: the NBA's code
# (INACTIVE_INJURY, DND_REST, INACTIVE_GLEAGUE_TWOWAY, ...), or COACH for a coach's
# decision (see ``coachs_decision``). A player missing from the box score altogether
# wasn't with the team that night.
DNP_COLUMNS = ["game_id", "team", "player_id", "reason"]
# Every player-game's field goals by where they were taken, from each shot's distance in
# the play-by-play, made and attempted, and how many of his makes were assisted. The
# zones are Basketball-Reference's: rim (under 3 feet), close (3 to under 10), mid (10
# feet out to the arc) and threes. stats.nba.com gives whole feet, the live feed tenths;
# on 2024-25 the shares and percentages match Basketball-Reference's within a point.
SHOT_COLUMNS = [
    "game_id", "team", "player_id", "rim_fgm", "rim_fga", "close_fgm", "close_fga",
    "mid_fgm", "mid_fga", "fg3m", "fg3a", "fg2m_ast", "fg3m_ast",
]  # fmt: skip
RIM_UNDER_FT, CLOSE_UNDER_FT = 3, 10


@dataclass
class ParsedGame:
    game_id: str
    season: int
    season_type: str
    game_date: str
    home: str
    away: str
    events: pd.DataFrame
    players: pd.DataFrame  # player_id -> name, team
    box: pd.DataFrame = field(default_factory=pd.DataFrame)  # one row per player who played
    errors: list[str] = field(default_factory=list)  # game unusable
    warnings: list[str] = field(default_factory=list)  # usable, but worth knowing
    final: tuple[int, int] = (0, 0)  # (home, away) points, from the box score
    # (home, away) turnovers charged to the team rather than a player (shot-clock and
    # 8-second violations, ...); None where the box score doesn't say (stats.nba.com).
    team_tov: tuple[int | None, int | None] = (None, None)
    # Every stretch a player spent on the floor: team, player_id, start, end (seconds
    # since tip-off), pm (his team's margin over it).
    shifts: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=SHIFT_COLUMNS))
    dnps: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=DNP_COLUMNS)
    )  # DNP_COLUMNS; empty for stats.nba.com games, which don't list them
    shots: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=SHOT_COLUMNS))

    @property
    def usable(self) -> bool:
        return not self.errors


def season_of(game_id: str) -> int:
    """'0022500001' -> 2026 (the year the 2025-26 season ends)."""
    return 2000 + int(game_id[3:5]) + 1


def season_type_of(game_id: str) -> str:
    return GAME_TYPES.get(game_id[2], "other")


def parse_game(box: dict, pbp: dict) -> ParsedGame:
    game = box["game"]
    game_id = game["gameId"]
    teams = {"home": game["homeTeam"], "away": game["awayTeam"]}
    offense_code = {teams["home"]["teamId"]: _HOME, teams["away"]["teamId"]: _AWAY}
    side_of_player = {p["personId"]: side for side, t in teams.items() for p in t["players"]}
    starters = {p["personId"] for t in teams.values() for p in t["players"] if p["starter"] == "1"}

    parsed = ParsedGame(
        game_id=game_id,
        season=season_of(game_id),
        season_type=season_type_of(game_id),
        game_date=game["gameEt"][:10],
        home=teams["home"]["teamTricode"],
        final=(int(teams["home"]["score"]), int(teams["away"]["score"])),
        team_tov=(_team_tov(teams["home"]), _team_tov(teams["away"])),
        away=teams["away"]["teamTricode"],
        events=pd.DataFrame(),
        players=pd.DataFrame(
            [
                (p["personId"], p["name"], t["teamTricode"])
                for t in teams.values()
                for p in t["players"]
                if p["played"] == "1"
            ],
            columns=["player_id", "name", "team"],
        ).set_index("player_id"),
    )

    parsed.dnps = pd.DataFrame(
        [
            (game_id, t["teamTricode"], p["personId"], reason)
            for t in teams.values()
            for p in t["players"]
            if p["played"] != "1" and (reason := _dnp_reason(p))
        ],
        columns=DNP_COLUMNS,
    )

    on_court = {
        side: {p["personId"] for p in t["players"] if p["starter"] == "1"}
        for side, t in teams.items()
    }
    seconds_played: dict[int, float] = defaultdict(float)
    off_court_stats: list[str] = []
    rows = []
    prev_elapsed, prev_home, prev_away = 0.0, 0, 0
    entered = {pid: (0.0, 0, 0) for side in on_court for pid in on_court[side]}
    shifts = []
    shots: dict[int, dict[str, int]] = {}

    def leave(pid: int, side: str, at: float) -> None:
        start, home, away = entered.pop(pid)
        margin = (prev_home - home) - (prev_away - away)
        if at > start:
            shifts.append((teams[side]["teamTricode"], pid, start, at,
                           margin if side == "home" else -margin))  # fmt: skip

    # orderNumber is the feed's intended sequence, but it is occasionally corrupted for
    # a block of actions (e.g. a period's last plays sorting after the game's end), so
    # never let it move an action out of its period.
    actions = sorted(pbp["game"]["actions"], key=lambda a: (a["period"], a["orderNumber"]))
    for action in actions:
        if action["actionType"] == "game":  # game-end marker, sometimes filed under period 5
            continue
        period = action["period"]
        elapsed = _elapsed(period, action["clock"])
        for side in on_court:
            for pid in on_court[side]:
                seconds_played[pid] += elapsed - prev_elapsed
        prev_elapsed = elapsed

        kind = action["actionType"]
        if kind == "substitution":
            pid = action["personId"]
            side = side_of_player.get(pid)
            if side is None:
                parsed.errors.append(f"substitution of unknown player {pid}")
                continue
            if action["subType"] == "out":
                on_court[side].discard(pid)
                if pid in entered:
                    leave(pid, side, elapsed)
            else:
                on_court[side].add(pid)
                entered.setdefault(pid, (elapsed, prev_home, prev_away))
            continue

        if any(len(on_court[s]) != LINEUP_SIZE for s in on_court):
            sizes = {s: len(p) for s, p in on_court.items()}
            parsed.errors.append(f"action {action['actionNumber']}: lineup sizes {sizes}")
            break

        for pid in _players_who_must_be_on_court(action):
            side = side_of_player.get(pid)
            if side is not None and pid not in on_court[side]:
                off_court_stats.append(f"action {action['actionNumber']}: {pid} not on court")
        if kind in ("2pt", "3pt") and action.get("personId") in side_of_player:
            _count_shot(shots, action)

        score_home, score_away = int(action["scoreHome"]), int(action["scoreAway"])
        home_ids = sorted(on_court["home"])
        away_ids = sorted(on_court["away"])
        rows.append(
            {
                "period": period,
                "secs_left": _secs_left(action["clock"]),
                "offense": 0
                if _is_bookkeeping(action)
                else offense_code.get(action["possession"], 0),
                **{f"home_{i}": pid for i, pid in enumerate(home_ids)},
                **{f"away_{i}": pid for i, pid in enumerate(away_ids)},
                "pts_home": score_home - prev_home,
                "pts_away": score_away - prev_away,
                "score_home": score_home,
                "score_away": score_away,
                "starters_on_court": len(starters & (on_court["home"] | on_court["away"])),
            }
        )
        prev_home, prev_away = score_home, score_away

    if not rows and not parsed.errors:
        parsed.errors.append("no play-by-play")
    if parsed.errors:
        return parsed

    game_end = _elapsed(rows[-1]["period"], "PT00M00.00S")
    for side in on_court:
        for pid in list(on_court[side]):
            if pid in entered:
                leave(pid, side, max(game_end, prev_elapsed))
    parsed.shifts = pd.DataFrame(
        [(game_id, *s) for s in shifts], columns=SHIFT_COLUMNS
    ).sort_values(["team", "start"], ignore_index=True)

    events = pd.DataFrame(rows)
    events["poss_home"], events["poss_away"] = _possession_credit(events)
    events["garbage_time"] = _garbage_time(events)
    events.insert(0, "game_id", game_id)
    events.insert(1, "season", parsed.season)
    events.insert(2, "game_date", parsed.game_date)
    events.insert(3, "team_home", parsed.home)
    events.insert(4, "team_away", parsed.away)
    parsed.events = events.drop(
        columns=["offense", "score_home", "score_away", "starters_on_court"]
    )
    parsed.box = _player_box(parsed, teams, parsed.events)
    parsed.shots = _shot_table(game_id, teams, side_of_player, shots)
    _check_shots(parsed, teams)

    if off_court_stats:
        parsed.warnings.append(f"{len(off_court_stats)} stat(s) by players not on court")
    for side, team in teams.items():
        scored = events[f"pts_{side}"].sum()
        if team["score"] != scored:
            parsed.errors.append(f"{side} points {scored} != final score {team['score']}")
        error_secs = (
            ROUNDED_MINUTES_ERROR_SECS if game.get("minutesRounded") else MINUTES_ERROR_SECS
        )
        for p in team["players"]:
            official = _duration_secs(p["statistics"]["minutes"])
            gap = abs(official - seconds_played.get(p["personId"], 0.0))
            if gap > MINUTES_TOLERANCE_SECS:
                message = (
                    f"{p['name']}: rebuilt {seconds_played.get(p['personId'], 0.0) / 60:.1f} min"
                    f" vs official {official / 60:.1f}"
                )
                (parsed.errors if gap > error_secs else parsed.warnings).append(message)
    return parsed


# Box-score columns kept per player-game: our name -> the feed's statistics key.
BOX_STATS = {
    "pts": "points",
    "fg2m": "twoPointersMade",
    "fg2a": "twoPointersAttempted",
    "fg3m": "threePointersMade",
    "fg3a": "threePointersAttempted",
    "ftm": "freeThrowsMade",
    "fta": "freeThrowsAttempted",
    "oreb": "reboundsOffensive",
    "dreb": "reboundsDefensive",
    "ast": "assists",
    "stl": "steals",
    "blk": "blocks",
    "tov": "turnovers",
    "pf": "foulsPersonal",
    "pfd": "foulsDrawn",
    "plus_minus": "plusMinusPoints",
}


def _player_box(parsed: ParsedGame, teams: dict, events: pd.DataFrame) -> pd.DataFrame:
    """Box score line for every player who played, plus the possessions his team used
    on offense and defense while he was on court (garbage time included, to match the
    box score)."""
    off_poss: dict[int, float] = defaultdict(float)
    def_poss: dict[int, float] = defaultdict(float)
    for side, opp in (("home", "away"), ("away", "home")):
        ids = events[[f"{side}_{i}" for i in range(LINEUP_SIZE)]].to_numpy().ravel()
        for pid, off, dfn in zip(
            ids,
            np.repeat(events[f"poss_{side}"].to_numpy(), LINEUP_SIZE),
            np.repeat(events[f"poss_{opp}"].to_numpy(), LINEUP_SIZE),
            strict=True,
        ):
            off_poss[pid] += off
            def_poss[pid] += dfn

    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        for p in teams[side]["players"]:
            if p["played"] != "1":
                continue
            stats = p["statistics"]
            pid = p["personId"]
            rows.append(
                {
                    "game_id": parsed.game_id,
                    "season": parsed.season,
                    "game_date": parsed.game_date,
                    "player_id": pid,
                    "name": p["name"],
                    "team": teams[side]["teamTricode"],
                    "opp": teams[opp]["teamTricode"],
                    "home": side == "home",
                    "starter": p["starter"] == "1",
                    "minutes": _duration_secs(stats["minutes"]) / 60,
                    "off_poss": off_poss.get(pid, 0.0),
                    "def_poss": def_poss.get(pid, 0.0),
                    **{ours: _stat(stats, theirs) for ours, theirs in BOX_STATS.items()},
                }
            )
    return pd.DataFrame(rows)


def shot_zone(action: dict) -> str:
    """rim, close, mid or three, from the shot's type and distance."""
    if action["actionType"] == "3pt":
        return "three"
    feet = float(action.get("shotDistance") or 0)
    return "rim" if feet < RIM_UNDER_FT else "close" if feet < CLOSE_UNDER_FT else "mid"


def _count_shot(shots: dict[int, dict[str, int]], action: dict) -> None:
    row = shots.setdefault(action["personId"], dict.fromkeys(SHOT_COLUMNS[3:], 0))
    zone = shot_zone(action)
    made = action.get("shotResult") == "Made"
    prefix = "fg3" if zone == "three" else zone + "_fg"
    row[prefix + "a"] += 1
    row[prefix + "m"] += made
    # The live feed names the passer; stats.nba.com's text ends "(Camby 2 AST)".
    if made and (action.get("assistPersonId") or action.get("assisted")):
        row["fg3m_ast" if zone == "three" else "fg2m_ast"] += 1


def _shot_table(game_id: str, teams: dict, side_of_player: dict, shots: dict) -> pd.DataFrame:
    rows = [
        {"game_id": game_id, "team": teams[side_of_player[pid]]["teamTricode"],
         "player_id": pid, **counts}
        for pid, counts in shots.items()
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=SHOT_COLUMNS)


def _check_shots(parsed: ParsedGame, teams: dict) -> None:
    """Warn when the play-by-play's shots don't add up to a player's box score line."""
    shots = parsed.shots.set_index("player_id")
    two = shots["rim_fga"] + shots["close_fga"] + shots["mid_fga"]
    for t in teams.values():
        for p in t["players"]:
            stats = p.get("statistics", {})
            if p["played"] != "1" or "twoPointersAttempted" not in stats:
                continue
            pid = p["personId"]
            logged = (int(two.get(pid, 0)), int(shots["fg3a"].get(pid, 0)))
            box = tuple(
                int(stats[k] or 0) for k in ("twoPointersAttempted", "threePointersAttempted")
            )
            if logged != box:
                parsed.warnings.append(
                    f"{p['name']}: play-by-play shots {logged[0]}+{logged[1]}"
                    f" vs box {box[0]}+{box[1]}"
                )


def _dnp_reason(player: dict) -> str | None:
    """Why a listed player didn't play: the NBA's code, INACTIVE if it gives none, COACH
    for an active player with no reason; None where the feed has no status at all."""
    if player.get("notPlayingReason"):
        return player["notPlayingReason"]
    return {"INACTIVE": "INACTIVE", "ACTIVE": "COACH"}.get(player.get("status"))


def coachs_decision(reason: str) -> bool:
    """A DNP the player was available for (COACH, DND_COACH, INACTIVE_COACH)."""
    return reason == "COACH" or reason.endswith("_COACH")


def _team_tov(team: dict) -> int | None:
    value = team.get("statistics", {}).get("turnoversTeam")
    return None if value is None else int(value)


def _stat(stats: dict, key: str) -> float:
    """A missing or null stat is zero; NaN (not tracked that season) stays NaN."""
    value = stats.get(key)
    return 0 if value is None else value


def _is_bookkeeping(action: dict) -> bool:
    """Period-start and game-end markers carry a ``possession`` value but no play; only
    the period-end marker's is meaningful (a possession with no logged action before
    the buzzer)."""
    kind = action["actionType"]
    return kind == "game" or (kind == "period" and action["subType"] == "start")


def _players_who_must_be_on_court(action: dict) -> list[int]:
    kind = action["actionType"]
    if kind == "foul" and action["subType"] not in _ON_COURT_FOULS:
        return []
    if kind not in _ON_COURT_ACTIONS and kind != "foul":
        return []
    pids = [action.get("personId")] + [action.get(k) for k in _SECONDARY_PLAYERS]
    return [p for p in pids if p]


def _possession_credit(events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Credit each possession to the action(s) where it happened.

    A possession is a run of actions with the same team in possession, cut at the end
    of each period; actions with no team in possession don't break a run. Its single
    possession of credit is spread over the run's scoring actions in proportion to the
    points each produced, or put on the run's last action if it scored nothing.

    Spreading by points keeps every point attached to a share of a possession even when
    a substitution splits the possession between two lineups (e.g. a sub between free
    throws): the lineup that scored keeps both the points and the possession.
    """
    offense = events["offense"].to_numpy()
    period = events["period"].to_numpy()
    points = np.where(offense == _HOME, events["pts_home"], events["pts_away"]).clip(min=0)
    credit = np.zeros(len(events))

    run: list[int] = []
    for i in range(len(events) + 1):
        ends_run = i == len(events) or (
            run
            and (period[i] != period[run[-1]] or (offense[i] and offense[i] != offense[run[-1]]))
        )
        if ends_run and run:
            scored = points[run].sum()
            if scored > 0:
                credit[run] = points[run] / scored
            else:
                credit[run[-1]] = 1.0
            run = []
        if i < len(events) and offense[i]:
            run.append(i)

    home = offense == _HOME
    return np.where(home, credit, 0.0), np.where(home, 0.0, credit)


def _garbage_time(events: pd.DataFrame) -> np.ndarray:
    margin = (events["score_home"] - events["score_away"]).abs()
    needed = np.select(
        [events["secs_left"] > secs for secs, _ in _GARBAGE_MARGINS],
        [m for _, m in _GARBAGE_MARGINS],
        default=_GARBAGE_MARGINS[-1][1],
    )
    return (
        (events["period"] == 4)
        & (margin >= needed)
        & (events["starters_on_court"] <= _GARBAGE_MAX_STARTERS)
    ).to_numpy(dtype=int)


_DURATION = re.compile(r"PT(?:(\d+)M)?(?:([\d.]+)S)?")


def _duration_secs(text: str) -> float:
    m = _DURATION.fullmatch(text or "")
    if not m:
        return 0.0
    return int(m[1] or 0) * 60 + float(m[2] or 0)


def _secs_left(clock: str) -> float:
    return _duration_secs(clock)


def _period_length(period: int) -> int:
    return 12 * 60 if period <= 4 else 5 * 60


def _elapsed(period: int, clock: str) -> float:
    before = sum(_period_length(p) for p in range(1, period))
    return before + _period_length(period) - _secs_left(clock)
