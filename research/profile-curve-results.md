# Profile correction replay (2026-11-29)

No change to production. Run `python research/profile_curve_replay.py /path/to/nba.duckdb` from the worktree with the archived inputs named in that file. The runtime box-return adjustment is included; historical ratings are reconstructed with the current model, not prospective forecasts. The evaluation period has been examined in earlier research.

## Point estimates

Fit a common event-stage correction, then shrink each group's correction toward it (40 pseudo-windows). Score successive five-appearance windows starting at appearances 1, 6, 11 and 16 in a season or after return. Train only on windows ending before the test split. Test age and draft groups from 2025-10-01; for diagnosis, train on the period the frozen return correction covers, then test from 2026-10-01. Outcomes are conditional on playing, not forecasts of availability. Unknown bios are excluded from the relevant age/draft test. Age is approximate at season start; draft picks are round-relative. Diagnosis uses the last reported reason.

| Event | Windows / players | Existing RMSE | Stage only | Stage + group |
|---|---:|---:|---:|---:|
| Veteran season start, age band | 2,600 / 511 | 2.0938 | 2.0968 | 2.0990 |
| Rookie season start, draft band | 363 / 130 | 2.7213 | 2.7634 | 2.7582 |
| Return, diagnosis family | 322 / 130 | 1.9484 | 1.9533 | 1.9527 |

Lower is better. None merits changing scores. One test player each for structural ACL and Achilles means there is no reliable family-specific effect estimate.

## Predictive ranges

Calibrate empirical error quantiles on completed 2025–26 windows; check on early 2026–27. Score every fifth appearance, within-season. The performance target is the combined box score over five appearances; the rating target is the model's pregame blended AvPM at the sixth appearance. The latter requires an observed sixth appearance. Neither is an interval for latent talent. Alongside global and role/context bins, season-phase/context bins were explored after seeing the early-season shortfall; they need fresh validation. Full 50/80/95 coverage, widths and proper interval scores by subgroup are written to `output/profile-interval-results.csv`.

The exploratory season-phase/context 80% range covered 80.3% (1,042 box windows; mean width 5.14) and 79.1% (960 rating windows; width 1.25). For the 82 non-return rookie rating windows, coverage was only 64.6% even with width 1.49. Do not publish these as calibrated individual probabilities. Next validation: fit rookie-only phase/experience calibration on earlier seasons and lock it before a fresh chronological test.
