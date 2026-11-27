# nba

NBA player impact ratings built straight from the NBA's own live play-by-play feed:

- **RAPM:** how many points per 100 possessions each player adds on offense and saves
  on defense, controlling for every teammate and opponent who shared the floor.
- **DPM:** a rebuild of DARKO's daily plus-minus. It projects each player's next-game
  box score and blends that with play-by-play impact.

The output is published nightly at [apm.avyayv.com](https://apm.avyayv.com).

## Layout

```
src/nba/
  data/         collecting and cleaning games      client.py · games.py · seasons.py
  algorithms/   all the math (start here)          stints → rapm → stats → filters → projections → dpm
  pipeline/     the nightly run that wires them    darko.py · history.py
  web/          JSON for the site                  build.py
  cli/          the `rapm` and `darko` commands
site/           the front end (plain HTML/CSS/JS)
deploy/         Docker, nginx and the midnight scheduler
tests/
```

[`src/nba/algorithms/README.md`](src/nba/algorithms/README.md) walks through the
math end to end with the equations, and
[`src/nba/data/README.md`](src/nba/data/README.md) covers data collection.

```sh
uv sync
uv run rapm                                        # current season RAPM, through last night
uv run rapm --season 2025-26 --years 3 --decay 0.6 # three seasons, older ones down-weighted
uv run darko fit                                   # train the DPM model (~7 min)
uv run darko                                       # score everyone as of today (~10 s)
uv run darko publish                               # ...and write the static site to output/site
```

## Data: the NBA's live CDN

Everything comes from `cdn.nba.com`, the JSON behind nba.com's game pages:

| Endpoint | Used for |
|---|---|
| `staticData/scheduleLeagueV2.json` | the current season's finished games |
| `liveData/boxscore/boxscore_{game_id}.json` | teams, starters, official minutes, final score |
| `liveData/playbyplay/playbyplay_{game_id}.json` | every action, with the team in possession |

The play-by-play goes back to 2019-20. Past seasons aren't in the schedule endpoint,
so their games are found by walking the NBA's game-id scheme once and remembering the
result. Responses for finished games are cached in `data/nba/` (about 40 KB per game)
and never re-fetched. A full season takes 20–30 minutes to download the first time at
the default 2 requests/second (`--rate`), and seconds after that. `--offline` runs on
the cache alone.

The CDN is behind Akamai bot detection, which rejects requests that don't look like
they came from Chrome on nba.com. `nba/data/client.py` sends that header set, as hoopR
and nba_api do. Akamai also blocks an IP for a few minutes when it requests too fast.
That happened here at roughly 5 requests/second, which is why the default is 2.
Either kind of refusal raises `BlockedError`:

- **Requests worked before:** it's a rate block. Wait and rerun.
- **Requests never worked:** the header set needs refreshing from a current Chrome.

## Method

1. **Lineups** (`nba/data/games.py`). The box score names the starters, and the
   play-by-play logs every substitution, including the ones between periods, so the
   ten players on court are known at every action.

2. **Possessions and points.** Every action carries the id of the team with the ball.
   A possession is a run of actions with the same team in possession, cut at the end
   of each period. Points are the change in the running score at each action, credited
   to the lineup on court. Each possession's one unit of credit goes to the actions
   that scored, in proportion to their points (or to its last action if it scored
   nothing). So when a substitution happens between free throws, each lineup keeps
   the points it scored and its share of the possession. Possession totals match an
   independent count to within one per team per game.

3. **Validation.** Every game is checked against its box score. A game is excluded
   when a lineup ever has other than five players, summed points don't match the
   final score, or any player's minutes rebuilt from the lineups are off from the
   official minutes by more than a minute. In practice about 1 game in 250 is
   excluded, because the NBA's own feed has a substitution that contradicts itself.
   Smaller issues are counted, and `--show-warnings` lists them.

4. **Garbage time** is excluded by default (`--include-garbage-time` keeps it). It
   uses Cleaning the Glass's definition: 4th quarter, a lead of 25+ with 9–12 minutes
   left, 20+ with 6–9, or 10+ under 6, and at most two starters on the floor across
   both teams.

5. **Stints** (`nba/algorithms/stints.py`). Events with the same ten players in a game are
   summed into two rows, one per offense: offensive lineup, defensive lineup,
   possessions, points.

6. **Regression** (`nba/algorithms/rapm.py`). One row per stint:

   ```
   100 * pts / poss = intercept + home + Σ offense players − Σ defense players
   ```

   - Each row is weighted by its possessions, and by `decay^(seasons ago)` across seasons.
   - Player effects get a ridge (L2) penalty; the intercept and home-court term don't.
   - `alpha` is chosen by 5-fold cross-validation, with folds split by game.
   - The unpenalized block is eliminated with a Schur complement, then one
     eigendecomposition solves every alpha, so the full CV sweep runs in seconds.
   - Positive `d_rapm` means better defense, and `rapm = o_rapm + d_rapm`.

`--pool-under N` puts every player under N possessions on one shared "replacement"
rating.

## DARKO

`darko` is a rebuild of Kostya Medvedovsky's DARKO, following the method on
[darko.app/about](https://www.darko.app/about). It projects every player's box score
for his next game and turns that into DPM, a forecast of the points per 100
possessions he adds.

```sh
uv run darko fit      # train: tune every stat, fit Box DPM, report accuracy (~7 min)
uv run darko          # nightly: pull last night's games, re-score everyone (~10 s)
```

`darko` writes `output/darko/latest.csv` and a dated copy in `output/darko/history/`.
Each has DPM and its pieces for every player active in the last year, plus his
projected box score. Run `fit` once now, then again every few weeks or each offseason.
The nightly run only applies the saved model, so it is cheap to schedule.

Trained on 2020-21 to 2024-25 and tested on 2025-26:

- **Next-game error vs. a career average:** minutes 24% lower, shot volume 3–6%,
  points 3%, rebounds/steals/blocks/fouls 0.3–1.5%, shooting percentages about 0%
  (single games are mostly noise).
- **Fitted half-lives:** minutes 7 days, points about 3½ months, 3-point % about two
  seasons, close to DARKO's table.
- **Box DPM:** explains 49% of 3-season RAPM on offense and 25% on defense.

How it maps to DARKO:

| DARKO | Here |
|---|---|
| Each stat projected separately (per 100 possessions, per attempt, minutes per game) | 16 components in `algorithms/stats.py` |
| Exponential decay by days since each game, with a per-stat rate | `decay_filter`; half-life and prior weight tuned per stat |
| Modified Kalman filter that learns faster when uncertain, and after a team change | `kalman_filter`; drift per day grows uncertainty over the offseason, plus an extra jump on a team change |
| Rates tuned with differential evolution to predict future games | `scipy.optimize.differential_evolution` on next-game error |
| Gradient-boosted trees combine the two | Each stat tries decay alone, Kalman alone, a linear mix, and a GBDT, and keeps whichever predicts a held-out season best |
| Box DPM from projected box score | Weighted ridge of 3-season RAPM on season box rates, applied to the projections |
| On/off from play-by-play with no box prior | RAPM where games fade with a 1-year half-life |
| Blend by career possessions: P/(P+10,000) offense, P/(P+6,000) defense | `blend_dpm` |

Not reproduced:

- Rookie priors from age, draft slot and height, and per-stat aging curves. The NBA
  endpoints used here don't serve player bios, so newcomers start from the average
  debut line.
- Rest, travel, opponent and seasonality adjustments.
- Career totals start in 2019-20, the first season the NBA's live feed covers. Long
  careers are undercounted, so veterans lean a little more on Box DPM than they
  would in DARKO.

## Website (apm.avyayv.com)

`uv run darko publish` scores today's ratings and writes a static site to
`output/site/`. The front end (`site/`) is plain HTML, CSS and JS over the JSON in
`data/`. It has:

It is styled like a market terminal: amber on black, keyboard driven (`/` to search,
`1`–`4` to switch pages).

- **Leaders:** sortable DPM table with trend sparklines, 30-day movers, the DPM
  distribution and top teams.
- **Player pages:** DPM history (overall, offense/defense, box vs on/off), box/on-off
  weights, projected box score with percentiles, and the game log.
- **Teams:** net ratings with expandable rosters.
- **RAPM:** season leaderboards.
- **Method:** the model in brief, plus projection accuracy.

`deploy/` runs it on the Hetzner box behind Traefik (`/home/avyay/apm.avyayv.com`):

- `web`: nginx serving `site/current`, routed for `apm.avyayv.com`.
- `worker`: this repo's image running `deploy/scheduler.py`. It runs `darko publish`
  every night at 00:00 Pacific and `darko fit` first on Mondays, retrying a failed
  night up to 4 times, 30 minutes apart. NBA data, the model and CSVs live in
  `data/`.

Games still in progress at midnight are picked up the next night.

To redeploy after code changes:

```sh
R=/home/avyay/apm.avyayv.com
rsync -az --delete --exclude .venv --exclude .git --exclude data --exclude output --exclude models ./ hetzner:$R/app/
ssh hetzner "cd $R && docker compose up -d --build"
```

## Python API

```python
from pathlib import Path
from nba import NBAClient, build_stints, fit_rapm, load_seasons

data = load_seasons([2025, 2026], "regular", NBAClient(Path("data/nba")))
data.events     # one row per action: lineups, points, possession credit, garbage time
data.excluded   # game_id -> why it was dropped

result = fit_rapm(build_stints(data.events, data.players), season_decay=0.6)
result.ratings.head(20)  # name, team, poss_off, poss_def, o_rapm, d_rapm, rapm
```

## Tests

```sh
uv run pytest
```

- `tests/test_games.py`
  - Turns a hand-built raw box score and play-by-play into stints, including a
    possession split by a substitution between free throws.
  - Checks that games contradicting their box score are excluded.
- `tests/test_darko.py`
  - Checks that projections never see the game they predict.
  - Checks the decay and Kalman filters against closed-form answers.
  - Checks that Box DPM recovers a known linear target.
  - Checks DARKO's career-possession blend weights.
- `tests/test_model.py`
  - Checks the solver against a direct dense weighted-ridge solve.
  - Checks that cross-validated RAPM recovers known player effects in a simulated
    league.
