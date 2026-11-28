"""The box-score components DARKO projects, each as a rate with its own exposure.

Counting stats are projected per 100 possessions on court, shooting percentages per
attempt, and minutes per game played. Every component gets its own decay rate, Kalman
noise levels and blending model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Stat:
    name: str
    label: str
    made: str  # box column counted in the numerator
    exposure: str  # "poss" (per 100 possessions), "game" (per game), or an attempts column
    scale: float = 1.0  # multiplier for display (100 for per-100 rates)

    @property
    def is_pct(self) -> bool:
        return self.exposure not in ("poss", "game")


STATS: tuple[Stat, ...] = (
    Stat("minutes", "Minutes Per Game", "minutes", "game"),
    Stat("pts", "Points", "pts", "poss", 100),
    Stat("fg2a", "2-Point Attempts", "fg2a", "poss", 100),
    Stat("fg3a", "3-Point Attempts", "fg3a", "poss", 100),
    Stat("fta", "Free-Throw Attempts", "fta", "poss", 100),
    Stat("ast", "Assists", "ast", "poss", 100),
    Stat("tov", "Turnovers", "tov", "poss", 100),
    Stat("oreb", "Offensive Rebounds", "oreb", "poss", 100),
    Stat("dreb", "Defensive Rebounds", "dreb", "poss", 100),
    Stat("stl", "Steals", "stl", "poss", 100),
    Stat("blk", "Blocks", "blk", "poss", 100),
    Stat("pf", "Personal Fouls", "pf", "poss", 100),
    Stat("pfd", "Fouls Drawn", "pfd", "poss", 100),
    Stat("fg2_pct", "2-Point %", "fg2m", "fg2a"),
    Stat("fg3_pct", "3-Point %", "fg3m", "fg3a"),
    Stat("ft_pct", "Free-Throw %", "ftm", "fta"),
)
STAT_BY_NAME = {s.name: s for s in STATS}


def observations(box: pd.DataFrame, stat: Stat) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, exposure) per player-game. A rate's projection is numerator/exposure:
    per possession for counting stats (times ``scale`` for per 100), per attempt for
    percentages, per game for minutes. Untracked values count as no exposure."""
    made = box[stat.made].to_numpy(dtype=float)
    if stat.exposure == "poss":
        exposure = ((box["off_poss"] + box["def_poss"]) / 2).to_numpy(dtype=float)
    elif stat.exposure == "game":
        exposure = np.ones(len(box))
    else:
        exposure = box[stat.exposure].to_numpy(dtype=float)
    # A stat not tracked that season (fouls drawn before 2005-06) is NaN: no observation.
    untracked = np.isnan(made)
    return np.where(untracked, 0.0, made), np.where(untracked, 0.0, exposure)
