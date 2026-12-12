"""Injury status for player pages. The frozen box adjustment is for research replays only.

Only an explicitly injury-coded missed game starts a spell. A gap alone isn't evidence.
Missing source data or a new box mapping leaves the original scores intact. No forecast
of participation. A pending absence is shown as context, not scored as a return.
"""

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from nba.algorithms.avpm import BoxModel, box_features
from nba.algorithms.stats import STATS, observations

RETURN_GAMES = 20
RECENT_GAMES = 10
MAX_PREVIEW_GAP = np.timedelta64(7, "D")
FIRST_FORECAST = np.datetime64("2025-10-01")
BOX_HASH = "aad772dc394965aa3fc424a639a6d1e50eedee2ed32c89706ca8625c9ea63b39"

# Raw-unit ridge coefficients: feature -> (offensive delta, defensive delta).
# Fit on five-appearance box outcomes ending before FIRST_FORECAST.
INTERCEPT = (0.18927568613656034, -0.15400040707598273)
WEIGHTS = {
    "prior_o": (-0.0433023321489832, -0.006166526318613634),
    "prior_d": (0.017732424176681503, -0.08235405057385406),
    "minutes": (0.0013591762587344943, -0.0016831807280085402),
    "recent_minutes": (0.0010937344247484513, 0.00031080668329080014),
    "trend_o": (0.002572233171930857, 0.0065835943441793),
    "trend_d": (0.01766010583635793, 0.012727320484394565),
    "experience": (-0.007580192100343406, 0.017234133636911446),
    "break_days": (-0.012093554631005128, 0.007383988037849931),
    "previous_o": (0.041175957564489586, 0.00448058052207523),
    "previous_d": (-0.09401535778226698, 0.04102806580139029),
    "rate_fg2a": (-0.00017272374325971745, -0.0019876501615809995),
    "rate_fg3a": (-0.010530291080080335, -0.0016228593148816491),
    "rate_fta": (-0.00781685155726974, 0.005025792378694447),
    "rate_ast": (-0.01671271373241488, -0.00019986003046663686),
    "rate_tov": (0.07496277095172701, 0.029647417216561483),
    "rate_oreb": (-0.020300267492025834, 0.025976134707289964),
    "rate_dreb": (0.0037363984930565797, -0.009873923965257308),
    "rate_stl": (0.0037262652654636067, 0.0035054610354602676),
    "rate_blk": (0.01731652316729467, 0.02420315017446661),
    "rate_pf": (-0.02831274676580104, -0.003265717396165489),
    "rate_pfd": (-0.006555514513620416, -0.01423774213711414),
    "rate_fg2_value": (0.01684632220190499, -0.002700678756413602),
    "rate_fg3_value": (0.030778781361720686, 0.0053931434412264525),
    "rate_ft_value": (0.06328337469289973, -0.005894501034635523),
}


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


def _return_windows(games, today, absences):
    """Map appearance positions to (stage, reason); -2 denotes an unscored pending return."""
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
            if (as_of if pos == count else dates[pos]) >= FIRST_FORECAST:
                windows[pos] = (pos - start, reason)  # newer spells replace older ones
    return windows


def _recent_rates(box_games, positions, fallback):
    """Pool the last ten *completed* appearances, excluding the game being predicted."""
    left = np.maximum(positions - RECENT_GAMES, 0)

    def totals(values):
        cumulative = np.r_[0.0, np.cumsum(values)]
        return cumulative[positions] - cumulative[left]

    rates = fallback.copy()
    for stat in STATS:
        numerator, denominator = observations(box_games, stat)
        exposure = totals(denominator)
        rates[stat.name] = np.divide(
            totals(numerator),
            exposure,
            out=fallback[stat.name].to_numpy(copy=True),
            where=exposure > 0,
        )
    return rates


def _score(model, projections, box_games, positions):
    selected = projections.iloc[positions]
    previous = projections.iloc[positions - 1]
    names = [stat.name for stat in STATS]
    rates = selected[names].reset_index(drop=True)
    recent = _recent_rates(box_games, positions, rates)
    prior = model.predict(rates)
    trend = model.predict(recent) - prior
    change = model.predict(previous[names].reset_index(drop=True)) - prior
    gap = (selected.date.to_numpy() - previous.date.to_numpy()).astype("timedelta64[D]").astype(int)
    features = (
        box_features(rates, model.league)
        .add_prefix("rate_")
        .assign(
            prior_o=prior.box_o,
            prior_d=prior.box_d,
            minutes=rates.minutes,
            recent_minutes=recent.minutes,
            trend_o=trend.box_o,
            trend_d=trend.box_d,
            experience=np.log1p(selected.poss_off.to_numpy(float)),
            break_days=np.log1p(gap),
            previous_o=change.box_o,
            previous_d=change.box_d,
        )
    )
    return features[list(WEIGHTS)].to_numpy() @ np.array(list(WEIGHTS.values())) + INTERCEPT


def annotate_returns(cells, box, raw):
    """Attach report context without changing any rating or projection."""
    _annotate(cells, box, raw, model=None)


def apply_return_calibration(cells, box, spec, raw):
    """Reproduce the retired adjustment for research replays only."""
    cells["return_box_o"] = cells["return_box_d"] = 0.0
    if hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() != BOX_HASH:
        raw = None
    _annotate(cells, box, raw, BoxModel.from_dict(spec) if raw is not None else None)


def _annotate(cells, box, raw, model):
    cells["return_stage"] = -1
    cells["injury_note"] = ""
    if raw is None:
        return
    game_days = box.loc[box.minutes > 0].groupby("game_id").game_date.first()
    absences = injury_absences(raw, game_days.to_dict())
    for pid, player in cells[cells.player_id.isin(absences)].groupby("player_id", sort=False):
        games = player[~player.is_today & (pd.to_numeric(player.game_minutes) > 0)]
        today = player[player.is_today]
        windows = _return_windows(games, today, absences[pid])
        if not windows:
            continue
        projections = pd.concat([games, today])
        positions = np.array(sorted(windows))
        indices = projections.index[positions]
        cells.loc[indices, "return_stage"] = [windows[p][0] for p in positions]
        cells.loc[indices, "injury_note"] = [windows[p][1] for p in positions]
        if model is None:
            continue
        active = positions[[windows[p][0] >= 0 for p in positions]]
        if len(active):
            delta = _score(model, projections, box.iloc[games.row.to_numpy(int)], active)
            indices = projections.index[active]
            cells.loc[indices, ["return_box_o", "return_box_d"]] = delta
            cells.loc[indices, ["box_o", "box_d"]] += delta
