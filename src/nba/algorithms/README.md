# The Math

Everything that turns clean possessions into ratings lives in this folder. Read the
files in this order; each one is short and starts with its own derivation.

| Step | File | What it computes |
|---|---|---|
| 1 | [`stints.py`](stints.py) | Possessions grouped into stints: same ten players, one offense |
| 2 | [`rapm.py`](rapm.py) | Ridge regression of points per 100 on who was on the floor |
| 3 | [`stats.py`](stats.py) | The 16 box-score rates AvPM projects, and what each is "per" |
| 4 | [`filters.py`](filters.py) | Two projections per stat: an exponential decay and a Kalman filter |
| 5 | [`projections.py`](projections.py) | Tuning both filters, then blending them into one projection |
| 6 | [`avpm.py`](avpm.py) | Box AvPM, on/off AvPM, and the blend into AvPM |
| 7 | [`winprob.py`](winprob.py) | In-game win probability from the score, the clock and both teams' active AvPM |

Data collection (the NBA API client, game parsing, possession credit, garbage time) is
in [`../data/`](../data). Wiring it all together each night is in
[`../pipeline/`](../pipeline).

## 1. Stints

A **stint** is a stretch of one game with the same ten players on the floor, seen from
one team's offense. For each stint we know the five offensive players, the five
defenders, the possessions the offense used (`poss`) and the points it scored (`pts`).
Every game becomes about 60 to 100 stints in each direction.

## 2. RAPM

One regression row per stint:

```
100 · pts / poss  =  μ  +  h · home  +  Σ oᵢ (offense on floor)  −  Σ dⱼ (defense on floor)  +  ε
```

- `oᵢ` is player *i*'s offensive rating and `dⱼ` is player *j*'s defensive rating
  (positive means better defense).
- Each row is weighted by `poss`, times an optional extra weight. On/off AvPM uses
  that extra weight to fade old games.

With `X` the 0/1 design matrix and `W` the weights, the fit minimises

```
(y − Xβ)ᵀ W (y − Xβ)  +  α · ‖β_players‖²
```

Only the player coefficients are penalised; `μ` and `h` are free. The penalty `α`
shrinks low-sample players toward average and splits credit between players who are
always on the floor together.

**Solving.** Partition the normal equations `G = XᵀWX`, `b = XᵀWy` into unpenalised (u)
and player (p) blocks. Eliminating the unpenalised block gives

```
(S + αI) β_p = t,     S = G_pp − G_pu G_uu⁻¹ G_up,     t = b_p − G_pu G_uu⁻¹ b_u
```

- **Choosing α:** cross-validation with folds split by game, so a held-out stint never
  shares a game with training data. One eigendecomposition `S = QΛQᵀ` solves every α
  at once: `β_p = Q (Qᵀt / (λ + α))`.
- **Final fit at one α:** a Cholesky solve.

## 3. What gets projected

Sixteen rates, each with its own denominator ("exposure"):

| Kind | Stats | Rate |
|---|---|---|
| Counting | points, 2PA, 3PA, FTA, assists, turnovers, OREB, DREB, steals, blocks, fouls, fouls drawn | per possession on the floor (shown per 100) |
| Shooting | 2P%, 3P%, FT% | per attempt |
| Playing time | minutes | per game |

## 4. Two filters per stat

The filters run over every player's games in date order. At each game they output the
projection the player had going *into* that game, then fold the game in.

**Exponential decay.** A game played `t` days ago counts `0.5^(t / half_life)`. A prior
worth `κ` units of exposure pulls small samples toward the population mean `m₀`:

```
projection = (Σ fade · made + κ · m₀) / (Σ fade · exposure + κ)
```

**Kalman filter.** The player's true rate `θ` is hidden and drifts like a random walk.
Each game is a noisy reading of it.

```
predict:   P ← P + q · days_since_last_game + q_move · [changed teams]
observe:   reading = made / exposure,   noise R = c / exposure
update:    K = P / (P + R),   θ ← θ + K (reading − θ),   P ← (1 − K) P
```

Uncertainty `P` grows over an offseason or after a trade, so the filter learns fastest
exactly when a player's role is most likely to have changed.

## 5. Tuning and blending

For each stat:

1. **Priors.** Separate population means for veterans (in the league when the data
   begins) and newcomers (who start below average).
2. **Tuning.** Differential evolution picks the parameters that minimise the
   exposure-weighted squared error of each player's pre-game projection against what
   happened next. The decay filter tunes `half_life` and `κ`; the Kalman filter tunes
   `P₀`, `q`, `c` and `q_move`.
3. **Blending.** Four ways to make the final projection, trained on every season
   but one: decay alone, Kalman alone, a weighted linear mix of the two, or a
   gradient-boosted tree over both filters plus sample size and rest. The model keeps
   whichever does best on the held-out season.

## 6. AvPM

**Box AvPM** maps projected box-score rates to points per 100 possessions. The features
are:

- per-100 counting rates;
- shooting value above league average, e.g. `3PA/100 · (3P% − league 3P%) · 3`;
- minutes per game.

The weights come from a weighted ridge regression of RAPM on those features, one row
per player-season. The target is three-season RAPM (the season and its neighbours) for
stability, weighted by possessions. It is fit separately for offense and defense.

**On/off AvPM** is RAPM (step 2) with a rating per player per season
(`season_rapm.py`). Instead of pulling each season toward zero on its own, the prior
ties a player's seasons together: a season is expected to sit near last season, may
drift further from seasons long ago, and stays anchored to a career level. It fits the
latest season with the six before it, and a player who hasn't played yet this season
is projected from his earlier ones.

**The blend.** With `P` the player's career possessions on that side of the ball:

```
w_off = 0.3 · P / (P + 250)      w_def = 0.4 · P / (P + 250)

AvPM_off = 1.31 · (w_off · OnOff_off + (1 − w_off) · Box_off)
AvPM_def = 1.31 · (w_def · OnOff_def + (1 − w_def) · Box_def)
AvPM     = AvPM_off + AvPM_def
```

A debut is all box score. After a few games on/off gets its full share, at most 30% on
offense and 40% on defense, so the box score carries most of the weight for everyone.
DARKO's weights, P/(P+10,000) and P/(P+6,000), go almost all on/off for a veteran; the
capped weights predicted future stints better. They were tuned on 2014-15 to 2020-21
with a box model refit each season on earlier seasons only, and tested on 2021-22 to
2026-27. Leaning on the shrunk box projection compresses the ratings, so the 1.31
(fit on 2014-15 to 2020-21 game margins) stretches them back: one point of AvPM,
summed over a team's minutes, is one point of margin.
