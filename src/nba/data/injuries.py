"""Injury reports for player pages. Only injury-coded DNPs count, never calendar gaps."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RETURN_GAMES = 20
MAX_PREVIEW_GAP = np.timedelta64(7, "D")


def injury_absences(raw, game_days):
    """Index completed, usable regular-season games by numeric player id."""
    result = defaultdict(list)
    for path in sorted(Path(raw).glob("002*.json.gz")):
        gid = path.name.split(".")[0]
        day = game_days.get(gid)
        if day is None:
            continue
        with gzip.open(path) as fp:
            g = json.load(fp)["game"]
        if g.get("gameId") != gid:
            continue
        for side in ("homeTeam", "awayTeam"):
            team = g[side]["teamTricode"]
            for p in g[side]["players"]:
                if str(p.get("played")) == "0" and (p.get("notPlayingReason") or "").endswith(
                    "_INJURY"
                ):
                    result[int(p["personId"])].append(
                        (
                            np.datetime64(day, "D"),
                            team,
                            (p.get("notPlayingDescription") or "").strip(),
                        )
                    )
    return result


def return_windows(games, today, absences):
    """Map appearance positions to (stage, reason); -2 denotes a pending return."""
    dates = games.date.to_numpy(dtype="datetime64[D]")
    teams = games.team.to_numpy()
    seasons = games.season.to_numpy()
    count = len(games)
    as_of = None if today.empty else np.datetime64(today.date.iloc[0], "D")
    starts = {}
    for missed, team, reason in sorted(absences):
        after = int(dates.searchsorted(missed))
        if after == 0 or teams[after - 1] != team:
            continue
        if after < count and (dates[after] == missed or teams[after] != team):
            continue
        if after == count and (as_of is None or missed > as_of):
            continue
        starts[after] = reason  # consecutive injury DNPs: retain the latest description

    windows = {}
    for start, reason in starts.items():
        if start == count:
            windows[count] = (-2, reason)
            continue
        for pos in range(start, min(start + RETURN_GAMES, count + 1)):
            if pos == count and (as_of is None or as_of - dates[-1] > MAX_PREVIEW_GAP):
                break
            last_game = min(pos, count - 1)
            if teams[last_game] != teams[start] or seasons[last_game] != seasons[start]:
                break
            windows[pos] = (pos - start, reason)  # newer spells replace older ones
    return windows
