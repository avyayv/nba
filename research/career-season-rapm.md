# Career + season player ratings vs AvPM's pooled, faded RAPM

**Question.** In lineups_ml, a "career rating + per-season deviation" RAPM beat one-rating-per-player-season
RAPM by +2.48 MSE (95% CI +0.25 to +4.45) on a random game split. Does that parameterisation beat what
AvPM's on/off RAPM actually does (one pooled rating per player, games faded with a 365-day half-life,
alpha 1259), when you forecast forward in time? Brief: `research/career-season-brief.md`.

**Answer.**
- **The plain career + season model doesn't beat a tuned pooled rating.** It's +0.11 MSE (95% CI −0.20 to +0.40).
  The lineups_ml gain came from comparing against per-season RAPM, which forecasts badly: 8.6 MSE worse than
  career + season here.
- **A career rating plus an AR(1) season deviation, with no game fading, does beat it.** Against today's
  production setup it's +1.28 (95% CI +0.94 to +1.59). Against the best-tuned pooled rating it's +0.73
  (+0.52 to +0.93). It wins in 12 of 13 seasons and in every sixth of the season. The AR(1) deviation means
  adjacent seasons are tied more tightly than distant ones.
- **There's also a free win in today's form.** Production's alpha of 1259 is too small for forward
  forecasting. Alpha 2000 alone gains +0.65 (+0.44 to +0.86).
- **Recommendation: adopt the career + AR(1) variant, not plain career + season, after one more check.** The
  check is that the gain survives AvPM's box-prior blend, because I scored raw RAPM forecasts only.
  Re-tuning alpha to about 2000 is safe to do on its own now.

## Setup

- **Data.** The `stints` table in `data/nba.duckdb` (garbage time already excluded), read-only.
- **Rolling origin.** Each test season S (2013-14 to 2025-26) is split by game count into six blocks. For
  each block, the model trains on the 6 seasons before S plus every game of S before that block, then
  predicts the block. That makes 78 fits per model, and every prediction uses only earlier games.
  - Hyperparameters were picked on 2009-10 to 2012-13, run the same way, then frozen for the evaluation
    seasons. On the evaluation seasons the picked setting also turned out to be the best one in each
    family, so this isn't selection noise.
- **Metric.** Possession-weighted MSE of points per 100 on held-out stints, reported as the gain over a
  season-mean baseline (league average for S so far, or last season for block 1). Baseline MSE is 3505.6.
  - The evaluation covers 15,610 games and 3.0M possessions.
  - 95% CIs come from 500 bootstrap resamples of games. Paired differences use the same resamples.
- **Models.** Each is a ridge regression on player-season ratings θ[p,s] (offense and defense separately),
  with a Gaussian prior across a player's seasons:

  | family | prior covariance of one player's seasons |
  |---|---|
  | pooled (AvPM today) | one rating for all seasons; precision α; stints faded `0.5^(days/h)` |
  | per-season | independent, `I/α` |
  | career + season | `(r·11ᵀ + I)/α`. This is lineups_ml's model, where career columns penalised 4x less means r = 4. |
  | career + AR(1) | `(r·11ᵀ + ρ^|s−s′|)/α` |
  | random walk | `1/α₀ + (min(s,s′) − first)/α_w`. Deviation penalised against the previous season. |

  - Hierarchical models get unpenalised season intercepts plus a home term.
  - A player with no games yet in S gets his Gaussian conditional mean given his fitted earlier seasons.
  - `pooled_single h=365 a=1259` is production's `fit_rapm(..., weights=fading_weights(...))` exactly. It
    matches to 1e-11 on a test fit.
- **Grid.** 255 configurations in total:
  - half-life h ∈ {∞, 730, 365, 182, 91}
  - α from 250 to 64,000
  - r from 0 to 32
  - ρ ∈ {0.5, 0.65, 0.8, 0.9}

## Results

Gain over the season mean, 2013-14 to 2025-26 (higher is better), with each family's setting picked on
2009-10 to 2012-13:

| Model | Setting | Gain | 95% CI | vs AvPM today | 95% CI |
|---|---|---|---|---|---|
| **AvPM today**: one rating, 365-day fade, α 1259 | `pooled_single h=365 a=1259` | 25.11 | 23.56 to 26.61 | — | |
| same, α re-tuned | `pooled_single h=365 a=2000` | 25.76 | 24.37 to 27.11 | +0.65 | +0.44 to +0.86 |
| one rating, fade and α tuned, season intercepts | `pooled h=730 a=2000` | 25.65 | 24.21 to 27.07 | +0.55 | +0.20 to +0.86 |
| per-season RAPM | `season h=365 a=2000` | 17.12 | 15.97 to 18.35 | −7.98 | −8.81 to −7.14 |
| career + season, 4x (lineups_ml) | `career h=inf a=16000 r=4` | 25.67 | 24.27 to 27.00 | +0.56 | +0.05 to +1.01 |
| career + season, ratio tuned | `career h=inf a=8000 r=2` | 25.77 | 24.32 to 27.07 | +0.66 | +0.16 to +1.06 |
| career + season + 365-day fade | `career h=365 a=64000 r=32` | 25.48 | 24.12 to 26.78 | +0.38 | +0.10 to +0.64 |
| career + season + 730-day fade | `career h=730 a=16000 r=8` | 25.86 | 24.33 to 27.26 | +0.76 | +0.47 to +1.02 |
| random walk across seasons | `rw h=inf a=4000 aw=32000` | 25.75 | 24.24 to 27.20 | +0.64 | +0.17 to +1.07 |
| **career + AR(1) deviation** | `ar h=inf a=4000 r=0.5 rho=0.8` | **26.39** | 24.91 to 27.69 | **+1.28** | **+0.94 to +1.59** |
| career + AR(1) + 365-day fade | `ar h=365 a=4000 r=1 rho=0.9` | 25.37 | 24.01 to 26.65 | +0.26 | −0.03 to +0.54 |
| career + AR(1) + 730-day fade | `ar h=730 a=4000 r=0.5 rho=0.9` | 26.05 | 24.70 to 27.29 | +0.94 | +0.61 to +1.28 |

The CIs on each row are wide because season-to-season variance in how predictable games are is shared by
every model. Use the paired CIs. The paired differences, all against the tuned pooled rating
(`pooled h=730 a=2000`) unless another comparison is named:

| Comparison | Difference | 95% CI |
|---|---|---|
| career + AR(1), no fade | **+0.73** | **+0.52 to +0.93** |
| career + season, ratio tuned | +0.11 | −0.20 to +0.40 |
| career + season + 365-day fade | −0.17 | −0.43 to +0.08 |
| career + AR(1) vs α-re-tuned AvPM (`pooled_single a=2000`) | +0.63 | +0.31 to +0.93 |
| career + AR(1) vs career + season | +0.62 | +0.40 to +0.86 |
| career + AR(1) vs random walk | +0.63 | +0.40 to +0.89 |
| career + season (tuned) vs per-season RAPM, the lineups_ml comparison | +8.64 | +7.81 to +9.33 |

### Where the AR(1) gain comes from

The gain is largest in block 1, when the forecast rests entirely on earlier seasons, but it holds in every
block:

| Block of season | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| AR(1) vs AvPM today | +2.00 | +0.84 | +1.35 | +1.45 | +0.94 | +1.10 |
| AR(1) vs tuned pooled | +1.41 | +0.93 | +0.83 | +0.17 | +0.86 | +0.22 |

By season, AR(1) vs the tuned pooled rating is positive in 12 of 13 seasons. The exception is 2016-17 at
−0.01; the best season gained +1.43. Against AvPM today, the only clearly negative season is 2021-22
(−1.46). The tuned pooled rating also lost to today's model that season (−2.54).

The result isn't sensitive to the exact setting. The neighbours of the picked setting, a=4000 with
r = 0.5 and ρ from 0.65 to 0.9, or a=8000 with r = 1 and ρ from 0.65 to 0.8, all score 26.1 to 26.4, above every
non-AR model. It falls apart only at small α (1000) or with no career term (r = 0) at small ρ.

**Why AR(1) works and plain career + season doesn't.** Career + season treats every past season as
equally informative about this one. A pooled rating with game fading discounts the past but forces one
rating across years. AR(1) does both: last season counts a lot, three seasons ago much less, and a small
career term keeps long-run level.

Fading games on top of a season prior double-discounts the past, which is why every "+ fade" variant is
worse than the same prior without a fade. If AR(1) is adopted, drop `fading_weights`.

### Rating stability, season to season

The rating each model would publish at the start of a season, compared year over year, for players with
2,000+ possessions in both of the seasons just completed (3,339 player pairs):

| Model | corr (total) | corr (off) | corr (def) | mean abs change | SD |
|---|---|---|---|---|---|
| AvPM today | 0.787 | 0.771 | 0.755 | 1.17 | 2.25 |
| same, α 2000 | 0.797 | 0.782 | 0.758 | 0.97 | 1.90 |
| tuned pooled (730-day fade) | 0.873 | 0.866 | 0.855 | 0.89 | 2.23 |
| career + season (tuned) | 0.937 | 0.934 | 0.931 | 0.57 | 2.00 |
| random walk | 0.903 | 0.899 | 0.892 | 0.85 | 2.41 |
| **career + AR(1)** | 0.859 | 0.855 | 0.842 | 0.86 | 2.02 |

AR(1) is noticeably steadier than today's model: correlation 0.86 vs 0.79, and 27% smaller average
year-over-year moves. Plain career + season is the steadiest, but its forecasts are no better than the
pooled rating's, so that steadiness is partly stiffness. Per-season RAPM has no opening rating. Its
completed-season ratings correlate only 0.41 year over year.

### Caveats

- **This scores raw on/off RAPM, not AvPM.** Production blends on/off with box AvPM, weighting on/off by
  `P / (P + 10,000)` on offense and `P / (P + 6,000)` on defense. Box AvPM carries most of the weight for
  low-minute players, which is where a better on/off prior might matter least or most. That's the open
  check before shipping.
- **The effect is small in absolute terms.** +0.73 MSE is about 3% of the skill over the season mean;
  stint-level noise dominates. It is consistent, though: 12 of 13 seasons and all six blocks.
- **The training window is the 6 prior seasons.** Production's on/off history starts in 2019-20 with a
  365-day fade, so older seasons carry almost no weight there anyway.
- **Production picks α by random-game CV over the whole history.** Under forward forecasting that picks
  too small an α, which is why re-tuning α gains +0.65.

## What adopting it would look like

The change to `fit_rapm` is opt-in, so existing callers are unchanged.

```python
@dataclass(frozen=True)
class SeasonPrior:
    """theta[p, s] ~ N(0, (career * 11' + rho ** |s - s'|) / alpha) across a player's seasons."""
    career: float = 0.5
    rho: float = 0.8

def fit_rapm(stints, alpha=None, ..., season_prior: SeasonPrior | None = None) -> RAPMResult: ...
```

1. **Design.** With `season_prior`, the penalised columns are (player, season) pairs on each side instead
   of players. The unpenalised block becomes one intercept per season plus home, replacing the single
   intercept (`_N_UNPENALIZED` grows to `n_seasons + 1`). `pool_under` and `weights` keep working, but
   don't pass `fading_weights`.
2. **Penalty.** The penalty is block-diagonal: `alpha * K_p^-1` for each player and side. `K_p` depends only
   on which seasons the player appears in, so cache it by that pattern.
   - `_solve` keeps its one-eigh-per-fold CV. Factor the penalty `P = L Lᵀ`, which is cheap because it's
     block-diagonal. Then solve `(L⁻¹ S L⁻ᵀ + αI) γ = L⁻¹ t` and recover `β = L⁻ᵀ γ`.
3. **Output.** `ratings` stays one row per player, "as of" the latest season:
   - θ[p, S] if the player has stints in S.
   - Otherwise the conditional mean `K[S, past] K[past, past]⁻¹ θ[p, past]`.
   - Also add a `season_ratings` frame (player, season, o, d).
4. **α selection.** Pick α (and optionally r and ρ) by forward-chained folds rather than random games.
   Random-game CV is what left production's α too small.
5. **Callers.**
   - `darko._fit_onoff_alpha` and `history._onoff_snapshots`: drop `fading_weights`, pass
     `season_prior=SeasonPrior(0.5, 0.8)` with α ≈ 4000, and cap the window at the last ~6 seasons.
   - The snapshot cache key in `history._onoff_snapshots` must include r, ρ and the window.
   - Re-tune the blend constants (10,000 / 6,000), since on/off ratings get less noisy.
   - Box AvPM's 3-season-window RAPM targets (`_fit_box_avpm`) could use the per-season θ instead. That
     is separate and untested.
6. **Cost.** A 6-season window has about 3,800 player-seasons, so roughly 7,600 penalised parameters
   against about 2,200 today. One fit takes about 0.4s to solve and about 1s end to end, against about
   0.2s today. Nightly updates only refit recent dates. A full snapshot rebuild since 2019-20 (about 1,500
   dates) goes from minutes to about 25 minutes.

**Suggested order:**
1. Re-tune the on/off α under forward chaining (about 2000). It's free, and the gain is significant on its
   own.
2. Implement `season_prior` behind the flag. Shadow-run it in the darko pipeline, scoring blended AvPM and
   the downstream win forecasts against the current model.
3. Switch over if the gain holds after blending.

## Reproducing

All of this lives uncommitted in the worktree, under `research/`:

```
uv run python research/career_season_rapm.py run 4      # main grid, ~85 min on 4 workers
uv run python research/career_season_extra.py 4         # grid extensions, ~15 min
uv run python research/career_season_report.py          # tables (cached per task)
```

Per-task results are in `research/career-season-results/` (`task_<season>_<block>.pkl`, `extra/`), with the
full report output in `report.txt`.

## Follow-up: through the AvPM blend to Kalshi Brier (November 30)

**Setup.** I swapped the on/off component inside the research AvPM (`research/blended_forecasts.py`,
switch `NBA_ONOFF`) and rebuilt the market-free forecast chain end to end. The chain runs: monthly AvPM
snapshots → expected rotations → availability → opponent form → live replay panel → creators → inferred
five → possession value → rotation turnover.

- Everything else is unchanged: box mapping, blend constants 10,000 / 6,000, and features.
- Every model was refit on games before 2026-02-06 and scored on the same matched panel: 740 games, 17,919
  in-game minutes, Feb 6 – Nov 27, 2026.
- Kalshi and Polymarket prices come from the existing caches.
- The baseline chain reproduces every published number exactly: locked .140032, challenger .138645,
  production formula .144847.

**Variants:**

| Variant | On/off model | Window |
|---|---|---|
| fade (baseline) | research AvPM today: one rating, 365-day fade, alpha 1,500 | 3 years |
| fade2000 | same, alpha 2,000 | 3 years |
| ar | career + AR(1), alpha 4,000, r 0.5, ρ 0.8, no fade | 6 seasons |
| ar3 | same as ar | 3 seasons |

Brier scores (lower is better), with each variant's difference from baseline and a 95% paired
game-bootstrap interval:

| Model | Kalshi | baseline | fade2000 | **ar** | ar3 |
|---|---|---|---|---|---|
| pregame, 5 min before tip | .17267 | .18455 | +.00018 (−.00002, +.00037) | **−.00092 (−.00205, +.00023)** | −.00015 (−.00094, +.00063) |
| production formula, in-game | .13539 | .14485 | +.00078 (+.00040, +.00112) | **−.00083 (−.00179, +.00012)** | +.00010 (−.00061, +.00082) |
| locked candidate, in-game | .13539 | .14003 | +.00008 (−.00003, +.00020) | **−.00048 (−.00110, +.00017)** | −.00032 (−.00078, +.00016) |
| rotation-turnover challenger | .13539 | .13865 | +.00001 (−.00009, +.00011) | **−.00036 (−.00102, +.00032)** | −.00025 (−.00078, +.00029) |

**Results:**

- **The 6-season AR model improves all four forecasts.** It closes about 8–11% of each model's gap to
  Kalshi:
  - pregame: .01188 → .01096
  - production formula: .00945 → .00863
  - locked candidate: .00464 → .00416
  - challenger: .00325 → .00289
- **None of those improvements is significant on 740 games.** Every interval includes zero, the pregame
  and production ones only just.
- **The challenger still doesn't beat Kalshi.** It is +.00289 (−.00071, +.00633) behind.
- **The window matters.** With a 3-season window, AR keeps only small in-game gains. The value comes partly
  from the longer history, which the AR prior can use without the history going stale.
- **Alpha 2,000 doesn't survive the blend.** It's neutral or worse, and significantly worse for the
  production formula, whose 2.02 coefficient isn't refit and therefore sees a compressed rating
  difference. Drop the earlier "re-tune alpha now" suggestion.

**Updated recommendation: lean adopt, not yet proven.** The direction is consistent from raw RAPM through
every downstream forecast, but the Kalshi-panel gain is too small to confirm on 740 games. Two next steps:

1. Run it in the prospective shadow alongside the locked candidate, without replacing it mid-test.
2. Re-tune the blend constants and the production `drift` coefficient for the new ratings, which this test
   held fixed.

Reproduce with `research/avpm-kalshi/chain.sh <variant>`, then `score.py one` in each variant directory,
then `score.py compare fade ar fade2000 ar3`.
