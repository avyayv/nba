# Investigate: career + season player ratings in RAPM

## Background

While revisiting an old lineups project (`~/code/side-projects/lineups_ml`), we fit RAPM on
ten seasons of stints (2016-17 to 2025-26, 2.3M possessions) from this repo's database
(`data/nba.duckdb`, table `stints`; exported to `~/code/side-projects/lineups_ml/stints.parquet`).
Held out 20% of games, scored by possession-weighted MSE of points per 100, 95% CIs by
bootstrapping held-out games (500 resamples).

| Model | MSE gain over constant | 95% CI |
|---|---|---|
| RAPM, one rating per player-season (ridge, alpha 3000 picked on a validation slice) | 31.3 | 27.7–34.5 |
| RAPM, career rating + per-season deviation (career columns penalised 4x less) | 33.8 | 28.6–38.1 |
| Neural additive model with player + player-season embeddings | 33.0 | 28.5–36.7 |
| Adding MLP / Transformer lineup interactions | no gain (MLP significantly worse) | |

Paired difference, career+season vs per-season: **+2.48 MSE, 95% CI +0.25 to +4.45**. That is
the one improvement that held up. Interactions didn't help at all; lineup value looked additive.

Code: `~/code/side-projects/lineups_ml/investigate.py` (function `part2`; the career+season model
is the `Xh` block — season-token columns plus player columns scaled by sqrt(4)), `synergy.py`,
logs in `part2b.log`. Run with
`uv run --no-project --python 3.12 --with torch --with pandas --with pyarrow --with scikit-learn --with scipy python investigate.py 2`.

## The question

Does a hierarchical "career + season deviation" parameterisation beat what AvPM's RAPM does
today, and should AvPM adopt it?

AvPM's RAPM (`src/nba/algorithms/rapm.py`, `fit_rapm`) pools seasons with one rating per
player and `season_decay` down-weighting older seasons (README: `--years 3 --decay 0.6`), and
the AvPM blend uses "RAPM where games fade with a 1-year half-life". So the fair comparison is
not against per-season RAPM (which is what we beat), but against:

1. Single pooled rating per player with season decay (what AvPM does), at a few decay values.
2. Career + season deviation, at a few career:season penalty ratios (we only tried 4x).
3. Possibly: career + season deviation + decay, or a random-walk prior across seasons
   (deviation penalised relative to the *previous* season's rating rather than the career mean).

Evaluate the way AvPM is actually used: **predict a season's held-out games using only data up
to that point** (e.g. train on seasons before S plus the first part of S, test on the rest of S),
not a random game split across all ten years, which lets a 2019 game inform a 2017 prediction.
Report possession-weighted MSE gain over the season-mean baseline with bootstrap CIs over games,
and paired differences between methods. Also report how stable the ratings are season to season.

## Rules

- Work in a new worktree: from the repo, `git checkout main && git pull`, then
  `tunnel new rapm-career-season` and work in the path it prints. Don't edit main.
- This is an investigation. Don't change the production pipeline, don't commit to main, don't
  push, don't deploy, don't touch the Hetzner box. Scripts can live in the worktree (or a
  `research/` folder there) uncommitted.
- Read-only access to `data/nba.duckdb` is fine.
- Done = a short written report (in the worktree as `research/career-season-rapm.md`) with the
  table of methods, CIs, the recommendation (adopt / don't / needs more), and what the change
  to `fit_rapm` would look like if adopted. Then reply with the summary.
