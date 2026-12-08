"""AvPM: box-score value and on/off value, blended by how much a player has played.

Box AvPM maps a player's box-score rates to points per 100 possessions. It is a
weighted ridge regression of RAPM on season box rates (player-seasons, weighted by
possessions), fit separately for offense and defense, and then applied each night to
the *projected* rates.

On/off AvPM is RAPM from play-by-play alone (no box-score prior), with a rating per
season that the prior ties to the player's other seasons (``season_rapm.py``), so it
tracks current form without forgetting his history.

AvPM = w * on/off + (1 - w) * box on each side, with w = 0.8 * P / (P + K), P being
the player's career possessions on that side: K = 2,500 on offense, 250 on defense.
So on/off never takes more than 80%: the box score keeps a fifth of the weight even for
a long career. On offense on/off grows over the first couple of seasons; on defense it
reaches its share within a few games.

The constants were tuned on 2014-15 to 2020-21 game margins, with a box model refit
each season on earlier seasons only, and tested on 2021-22 to 2026-27: game-margin MSE
1.5 lower than the 30%/40% caps they replace (95% CI 0.7 to 2.4) and 2.2 lower than
DARKO's P / (P + 10,000) and P / (P + 6,000) (1.7 to 2.7). At these weights one point of
AvPM summed over a team's minutes is about one point of margin, so no extra scale is
needed. A heavier penalty on defensive on/off was tested too (1.5x to 5x) and predicted
worse at every strength.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba.algorithms.season_rapm import SeasonPrior

ONOFF_MAX = 0.8  # on/off's largest share of the blend, on either side
ONOFF_K_OFFENSE = 2_500  # career possessions at which on/off reaches half its share
ONOFF_K_DEFENSE = 250
ONOFF_PRIOR = SeasonPrior()

_COUNTING = ("fg2a", "fg3a", "fta", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf", "pfd")
FEATURE_NAMES = (*_COUNTING, "fg2_value", "fg3_value", "ft_value", "minutes")


def box_features(rates: pd.DataFrame, league: dict[str, float]) -> pd.DataFrame:
    """Per-100 counting rates, points above league-average shooting per 100, minutes.

    ``rates`` holds per-possession counting rates, shooting percentages and minutes per
    game, one column per stat name."""
    feats = pd.DataFrame(index=rates.index)
    for name in _COUNTING:
        feats[name] = rates[name] * 100
    feats["fg2_value"] = feats["fg2a"] * (rates["fg2_pct"] - league["fg2_pct"]) * 2
    feats["fg3_value"] = feats["fg3a"] * (rates["fg3_pct"] - league["fg3_pct"]) * 3
    feats["ft_value"] = feats["fta"] * (rates["ft_pct"] - league["ft_pct"])
    feats["minutes"] = rates["minutes"]
    return feats[list(FEATURE_NAMES)]


@dataclass
class BoxModel:
    league: dict[str, float]
    offense: dict[str, float]  # feature -> coefficient, plus "intercept"
    defense: dict[str, float]

    def predict(self, rates: pd.DataFrame) -> pd.DataFrame:
        feats = box_features(rates, self.league)
        out = pd.DataFrame(index=rates.index)
        for side, coefs in (("box_o", self.offense), ("box_d", self.defense)):
            out[side] = coefs["intercept"] + sum(feats[f] * coefs[f] for f in FEATURE_NAMES)
        return out

    def to_dict(self) -> dict:
        return {"league": self.league, "offense": self.offense, "defense": self.defense}

    @classmethod
    def from_dict(cls, d: dict) -> BoxModel:
        return cls(**d)


def fit_box_model(
    rates: pd.DataFrame,
    targets: pd.DataFrame,
    weights: pd.Series,
    league: dict[str, float],
    ridge: float = 1.0,
) -> BoxModel:
    """Weighted ridge of RAPM (``targets``: o_rapm, d_rapm) on box features, one row per
    player-season. Features are standardised for the penalty, which is reported back
    in raw units."""
    feats = box_features(rates, league)
    X = feats.to_numpy(float)
    w = weights.to_numpy(float)
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    Z = (X - mu) / sd

    fitted = {}
    for side, column in (("offense", "o_rapm"), ("defense", "d_rapm")):
        y = targets[column].to_numpy(float)
        y_mean = np.average(y, weights=w)
        A = Z.T @ (w[:, None] * Z) + ridge * w.sum() / len(w) * np.eye(Z.shape[1])
        beta_z = np.linalg.solve(A, Z.T @ (w * (y - y_mean)))
        beta = beta_z / sd
        fitted[side] = {
            "intercept": float(y_mean - mu @ beta),
            **dict(zip(FEATURE_NAMES, map(float, beta), strict=True)),
        }
    return BoxModel(league=league, offense=fitted["offense"], defense=fitted["defense"])


def blend_avpm(box: pd.DataFrame, onoff: pd.DataFrame, career: pd.DataFrame) -> pd.DataFrame:
    """box: box_o, box_d. onoff: onoff_o, onoff_d (missing for players RAPM hasn't
    seen). career: poss_off, poss_def. All indexed by player id."""
    out = box.join(onoff, how="left").join(career, how="left")
    out[["onoff_o", "onoff_d"]] = out[["onoff_o", "onoff_d"]].fillna(0.0)
    out[["poss_off", "poss_def"]] = out[["poss_off", "poss_def"]].fillna(0.0)
    out["w_o"] = ONOFF_MAX * out["poss_off"] / (out["poss_off"] + ONOFF_K_OFFENSE)
    out["w_d"] = ONOFF_MAX * out["poss_def"] / (out["poss_def"] + ONOFF_K_DEFENSE)
    out["o_avpm"] = out["w_o"] * out["onoff_o"] + (1 - out["w_o"]) * out["box_o"]
    out["d_avpm"] = out["w_d"] * out["onoff_d"] + (1 - out["w_d"]) * out["box_d"]
    out["avpm"] = out["o_avpm"] + out["d_avpm"]
    return out
