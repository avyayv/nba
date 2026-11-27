"""Collapse lineup-tagged events into offensive stints.

A stint is every stretch of a game with the same ten players on the floor, seen from
one team's offense: who was on offense, who was defending, how many possessions the
offense used, and how many points it scored. Each event carries both lineups, its
possession credit per team, and the points it produced, so a stint is the sum over
the events that share a (game, home lineup, away lineup).

Possession credit is assigned per event upstream (see ``nba.data.games``) so that a lineup
that scores always holds a share of the possession. The only stints left with points
but no possessions come from points scored by the team without the ball (a technical
free throw, say); those few points are dropped and counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

LINEUP_SIZE = 5
OFF_COLS = [f"off_{i}" for i in range(LINEUP_SIZE)]
DEF_COLS = [f"def_{i}" for i in range(LINEUP_SIZE)]
_HOME = [f"home_{i}" for i in range(LINEUP_SIZE)]
_AWAY = [f"away_{i}" for i in range(LINEUP_SIZE)]


@dataclass(frozen=True)
class Stints:
    """``table`` has one row per (game, offense lineup, defense lineup) with columns
    season, game_id, game_date, off_team, def_team, off_home, poss, pts, off_0..4,
    def_0..4.
    ``players`` is indexed by player id with name and team columns."""

    table: pd.DataFrame
    players: pd.DataFrame
    dropped_points: float


def build_stints(
    events: pd.DataFrame, players: pd.DataFrame, exclude_garbage_time: bool = True
) -> Stints:
    if exclude_garbage_time:
        events = events[events["garbage_time"] != 1]

    keys = ["season", "game_id", "game_date", "team_home", "team_away", *_HOME, *_AWAY]
    agg = (
        events.groupby(keys, sort=False)[["poss_home", "poss_away", "pts_home", "pts_away"]]
        .sum()
        .reset_index()
    )

    sides = []
    for off, dfn in (("home", "away"), ("away", "home")):
        side = pd.DataFrame(
            {
                "season": agg["season"],
                "game_id": agg["game_id"],
                "game_date": agg["game_date"],
                "off_team": agg[f"team_{off}"],
                "def_team": agg[f"team_{dfn}"],
                "off_home": off == "home",
                "poss": agg[f"poss_{off}"],
                "pts": agg[f"pts_{off}"],
            }
        )
        side[OFF_COLS] = agg[[f"{off}_{i}" for i in range(LINEUP_SIZE)]].to_numpy()
        side[DEF_COLS] = agg[[f"{dfn}_{i}" for i in range(LINEUP_SIZE)]].to_numpy()
        sides.append(side)
    table = pd.concat(sides, ignore_index=True)

    orphaned = table["poss"] <= 0
    return Stints(
        table=table[~orphaned].reset_index(drop=True),
        players=players,
        dropped_points=float(table.loc[orphaned, "pts"].sum()),
    )
