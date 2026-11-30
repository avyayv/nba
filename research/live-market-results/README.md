# Market-free live game forecasts — November 29, 2026

**No overall Kalshi edge.** The development replay covers 740 regular-season games and 17,919 snapshots from February 6–November 27, 2026. Compare at the same wall-clock minute on both venues; exclude the last five minutes of regulation and all OT snapshots (the target is the eventual winner). At most one matched observation per elapsed game minute. Average squared probability errors within each game, then weight each game equally. The market prices are benchmarks only, never regressors. They are not executable returns after fees.

| Home-win probability | Development Brier |
|---|---:|
| Production formula with honest expected pregame minutes | .144847 |
| Creator participation (scoring role and playmaking) | .140650 |
| Plus season phase × available rotation strength | .140187 |
| Plus expected starting five and Q1 evidence, **locked** | .140032 |
| Subsequent challenger: outstanding free throws and possession | .139928 |
| Subsequent challenger: rotation turnover and form | .138645 |
| Kalshi | .135393 |
| Polymarket | .136989 |

Locked-minus-Kalshi paired game bootstrap: +.004640 [.001376,.007838]; seven-slate circular blocks sampled separately within season: [.001628,.007979]. Challenger +.004535 [.001302,.007730] using game resampling. These intervals do not adjust for repeated research on this period. All families use three expanding date validation folds before February 6. `experiments.json` includes the family-specific fold scores, selected coefficients, readout and intervals. Earlier validation failures include competitive-only team/player ratings, scoring/assist pairs, shot-variance and pace, expected closing rotations, and a score/clock surface trained on 18,068 older games. Official Out-list refresh changed only three test game ratings, not evidence about a complete near-tip feed.

**What improved:** AvPM gets more weight later in the season. Predict the starting unit from ten earlier starting fives; update uncertain slots using only Q1 events that have occurred and been edited by the forecast cutoff. The candidate predicts home win using an additive logistic equation; a starter's effect is relative to his own team's rotation, not a blanket starter bonus. The challenger treats a made basket and two awarded but unattempted free throws as different game states even if the scoreboard shows the same lead. It is not the locked model. No production or rating changes.

**Rejected archive shortcut:** Treating timezone-free NBA daily lineup row timestamps as UTC yields .139353 with both team sheets available in 673 test games. But live Expected rows arrived around 23:50 UTC with stamps around 18:47. Among 3,722 nonempty archived games, interpreting the latest stamp as Eastern puts the median 155 minutes *after* tip. A conservative Pacific-time gate yields no confirmed teams on the development panel. Do not call this a pre-tip improvement; retain observed receipt times going forward. Cached PDF requests that failed with HTTP 403 are unknown, not verified missing.

**Separate post-lock replay:** Generate all forecasts for the entire November 28 slate from histories ending November 27 before scoring them against prices and final outcomes. Five games, 86 matched timestamps: .235497 candidate, .252317 Kalshi, .256424 Poly. Won 2 of 5 game-level comparisons vs Kalshi; 95% paired game bootstrap difference [-.05054,+.01361], with only five games. `2026-11-28-matched.csv` records the paired observations. This is still a replay with occurrence/edit timestamps, **not** five receipt-timed live forecasts. No model change based on it.

**Prospective test:** `../locked-live-candidate.json` fixes coefficients and the 200-new-game superiority criterion. No second model may replace it mid-test. On November 29 the initial receipt-timed pilot is the two still-unstarted games LAC@GSW and MIN@SAC. Local player/game histories ended November 27; do not represent them as fully current. Store frozen inputs, receipt timestamps and payload hashes under `output/live-receipts/<day>/`. The forecaster writes before the close of the minute, never fetches prices, and skips stale or late ticks. The independent settlement step waits for final boxes; it does not claim missing observations as wins. The local monitors are bounded to this slate, not a persistent season-long service. Accumulating 200 games needs additional slates and refreshed histories (including monthly ratings).

## Running the experiments

From the research worktree, use `.venv/bin/python` and `DATA` pointing at the read-only data root containing `nba.duckdb` and `nba/{boxscore,playbyplay}`. Standard caches live under `output/`; reproduce the exact benchmark from the saved snapshots (compressed CSV SHA256 `407135e1d9a12559c56a1e3acb4a68a22cd29b0c50ca2a3c01ff206752a115db`). External archives can change. The following is the build order, not an instruction to overwrite existing data:

1. `blended_forecasts.py "$DATA/nba.duckdb"`, `injury_reports.py "$DATA/nba.duckdb"`, `availability_forecasts.py "$DATA"`, `opponent_form.py "$DATA/nba.duckdb"` create rotation, injury and strength histories. `pregame_quotes.py "$DATA"` and `clock_market_brier.py "$DATA"` establish the matched panel.
2. `live_basketball_replay.py "$DATA"`, `creator_availability.py "$DATA"`, `standings_incentive.py "$DATA"`, `inferred_five.py "$DATA"`, then `possession_value.py "$DATA"`. All script paths are under `research/`; set `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` for small linear fits.
3. For unseen historical games, `unseen_slate.py "$DATA" YYYY-MM-DD` uses a DB ending strictly before that day and matching monthly AvPM snapshots; it never writes prospective forecasts. For a live slate, run `freeze_slate.py "$DATA" DATE GAME_IDS... --dest DIR` **before** tip, then `shadow_forecast.py DIR` and `score_shadow.py DIR --wait`. `DIR` ends in the NBA game date. `lineup_receipts.py DATE GAME_IDS...` captures independent lineup evidence for future challengers.

**Repeat-opponent check:** On the earlier validation games, possession-aware Brier was .160750. Adding the opponents’ shrunk season head-to-head margin residual worsened it to .161085; using only a rematch within seven days gave .160907. Neither advanced. Reproduce with `research/repeat_matchups.py "$DATA"` after step 2.

**Rotation turnover:** `research/rotation_turnover.py "$DATA"` compares projected minutes to a 5%-per-game moving average of actual minute shares through the previous slate, measuring both the change in player value and the fraction of minutes reassigned. Earlier folds selected the value change plus a turnover × team-form interaction (.160233 vs .160750 for possession alone); a season-phase control did not replace it. The fitted interaction was positive: do not interpret this as a blanket discount on team form. On the same development snapshots, candidate minus Kalshi was +.003253 (paired game bootstrap 95% interval −.000407 to +.006808). No live candidate or production changes.
