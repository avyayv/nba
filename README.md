# nba

**AvPM (Avyay Plus-Minus)**: NBA player impact ratings built straight from the NBA's own
live play-by-play feed, plus RAPM, team ratings and a Film Room of recent video clips.
Everything is on [nba.avyayv.com](https://nba.avyayv.com), in a JSON API, and in a CLI.

- **AvPM:** started as a rebuild of DARKO's daily plus-minus (DPM) and has since moved away from it where that predicted better. It projects each player's
  next-game box score and blends that with play-by-play impact.
- **Fair market salary:** `fmv` estimates annual USD for a full season in the projected
  role, not actual pay. Impact above replacement is `x = max(AvPM + 2, 0) × projected minutes / 48`.
  Each matched player gets a base equal to the 10th-percentile salary. The rest of the
  matched payroll is split in proportion to `x² / (x + k)`, with zero weight at zero impact.
  Each build fits `k` from 0 to 10 by comparing estimated and actual salaries in rank order
  and minimizing mean squared log error. The same uncapped curve prices unmatched players.
  See `/api/method` for the calibration. No estimate on dated views or with fewer than
  300 matched salaries.
- **RAPM:** how many points per 100 possessions each player adds on offense and saves
  on defense, controlling for every teammate and opponent who shared the floor.
- **Shooting and Profile:** each player's shots by zone (rim, 3–10 ft, 10 ft to the arc,
  threes) against the league, every season; bio, draft, contract, awards and transactions.
- **What-if rotations:** on a game's pregame page, rule players out or back in, or drag
  their minutes, and the win probability and spread move with them.
- **Film Room:** recent ESPN clips, searchable by player, team, play type and date.
  It replaces the old nba-video-website project.

## Layout

```
src/nba/
  data/         collecting, cleaning, storing       client.py · games.py · seasons.py · store.py · clips.py
  algorithms/   all the math (start here)          stints → rapm → stats → filters → projections → avpm
  pipeline/     the nightly run that wires them    avpm.py · history.py
  api/          every read, as JSON                queries.py · server.py
  web/          pages and tables for the site      build.py · teams.py
  cli/          the `nba`, `rapm` and `avpm` commands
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
uv run avpm fit                                    # train the AvPM model (~7 min)
uv run avpm                                        # score everyone as of today (~10 s)
uv run avpm publish                                # ...and rebuild data/nba.duckdb and output/site
uv run nba serve                                   # site + /api on localhost:8080
uv run nba --db data/nba.duckdb sql "SELECT name, avpm FROM players ORDER BY avpm DESC LIMIT 10"
```

## For Agents: API And CLI

Everything the site shows is one GET away, read-only, no key, CORS open. Players, teams and
rotations take `date=YYYY-MM-DD` to show how things stood on any past night (the site's
date picker uses the same pages, built on request). `GET /api`
lists every endpoint and parameter; `/llms.txt` is the same as a plain-text guide.

| Endpoint | Returns |
|---|---|
| `/api/players` | AvPM leaderboard (`sort=salary` for current contract pay or `sort=fmv` for the AvPM estimate; `q`, `team`, `scope`, `sort`, `order`, `limit`, `offset`) |
| `/api/players/{id or name}` | ratings including `now.fmv`, history, projected box score, game log |
| `/api/players/{key}/profile` | bio and draft, shots by zone each season (with the league's), contract, awards, transactions |
| `/api/players/{key}/clips` | that player's clips |
| `/api/movers`, `/api/distribution` | 30-day risers and fallers; AvPM histogram |
| `/api/teams`, `/api/teams/{abbr}` | ratings, records and projections; one team's rotation, on/off, lineups, four factors and games (`minutes=reaves:34` for a what-if, `date=2016-01-15` for how things stood that night) |
| `/api/rapm` | single-season RAPM (`season`, `q`, `sort`) |
| `/api/matchup` | what-if rotations for a game (the pregame page uses it): two teams (`home`, `away`, `venue=neutral`), players out (`home_out=doncic`) or minutes set (`home_minutes=reaves:34`), `fill=manual` to move only what you set; win probability, spread and ratings, before and after |
| `/api/teams/{abbr}/rotations` | rotation chart for one game (`game=2026-11-23`) and minute-by-minute usage for the season |
| `/api/games` | games on a date (`date`, default today): score, clock, win probability, Kalshi and Polymarket odds |
| `/api/games/{id}` | one game: box score, play-by-play, win probability over the game with both markets alongside, who's out |
| `/api/clips`, `/api/clips/{id}` | Film Room search (`q`, `team`, `kind`, `date`, `player`, `sort`); one clip with its video URL |
| `/api/search` | players, teams and clips at once |
| `/api/sql` | one read-only SQL query against the database (`q`, `limit`) |
| `/api/schema` | every table and view, with columns and row counts |
| `/api/meta`, `/api/method`, `/api/health` | coverage, model and accuracy, liveness |

The `nba` command wraps every endpoint. It talks to nba.avyayv.com by default
(`--api` or `NBA_API` to change it), reads a local database with `--db data/nba.duckdb`,
and prints raw JSON with `--json`:

```sh
uv run nba players --team SAS --limit 5
uv run nba player jokic
uv run nba clips curry --kind Three-Pointers
uv run nba team okc
uv run nba team lal --minutes reaves:34   # what if he came back for 34 a night
uv run nba teams --date 2016-01-15        # the league as it stood that night
uv run nba rotation lal                   # last game's rotation chart, one column a minute
uv run nba matchup bos lal --home-out doncic   # BOS at LAL without Dončić: win %, spread, minutes
uv run nba games                          # tonight: scores, win probability, market odds
uv run nba game 0022600301                # box score, who's out, biggest swings
uv run nba search wemby
uv run nba schema                         # the tables you can query
uv run nba sql "SELECT team, players, poss, net FROM lineups WHERE poss > 150 ORDER BY net DESC"
uv run nba endpoints
uv run nba --json get "/api/players?sort=d&limit=3"
```

## Data: The NBA's Own Feeds, Since 2003-04

Regular seasons from 2003-04 (LeBron James's rookie year) on. Two sources feed one
parser:

**2020-21 on: the live CDN** (`cdn.nba.com`, the JSON behind nba.com's game pages).

| Endpoint | Used for |
|---|---|
| `staticData/scheduleLeagueV2.json` | the current season's finished games |
| `liveData/boxscore/boxscore_{game_id}.json` | teams, starters, official minutes, final score |
| `liveData/playbyplay/playbyplay_{game_id}.json` | every action, with the team in possession |

Past seasons aren't in the schedule endpoint, so their games are found by walking the
NBA's game-id scheme once and remembering the result. Responses for finished games
are cached in `data/nba/` (about 40 KB per game) and never re-fetched. `--offline`
runs on the cache alone.

**2003-04 to 2019-20: stats.nba.com** (`leaguegamelog`, `playbyplayv3`,
`boxscoretraditionalv3`, and `boxscoremiscv3` for fouls drawn, tracked from 2005-06).
That play-by-play has no possession field, names the player entering a substitution
only by name, and skips substitutions between periods. `nba/data/legacy.py` rebuilds
all three, then the game goes through the same parser and the same checks against the
box score as a live game. On 2023-24 games, where both feeds exist, the rebuilt
possessions match the live feed's within about 1% per team and 0.4 per player-game.
stats.nba.com drops connections from cloud servers, so these seasons are downloaded
once from a home connection and copied to the server; they never change:

```bash
uv run avpm backfill --rate 3         # ~5 hours; safe to stop and rerun
rsync -az data/nba/stats data/nba/seasons hetzner:$R/data/nba/   # then a publish there parses them
```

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

## AvPM

`avpm` started as a rebuild of Kostya Medvedovsky's DARKO, following the method on
[darko.app/about](https://www.darko.app/about), and departs from it where tests on
future games said to (the box/on-off blend and game-day minutes, below). It projects every player's box score
for his next game and turns that into AvPM, a forecast of the points per 100
possessions he adds.

```sh
uv run avpm fit       # train: tune every stat, fit Box AvPM, report accuracy (~7 min)
uv run avpm           # nightly: pull last night's games, re-score everyone (~10 s)
```

`avpm` writes `output/avpm/latest.csv` and a dated copy in `output/avpm/history/`.
Each has AvPM and its pieces for every player active in the last year, plus his
projected box score. Run `fit` once now, then again every few weeks or each offseason.
The nightly run only applies the saved model, so it is cheap to schedule.

Trained on 2020-21 to 2024-25 and tested on 2025-26:

- **Next-game error vs. a career average:** minutes 24% lower, shot volume 3–6%,
  points 3%, rebounds/steals/blocks/fouls 0.3–1.5%, shooting percentages about 0%
  (single games are mostly noise).
- **Fitted half-lives:** minutes 7 days, points about 3½ months, 3-point % about two
  seasons, close to DARKO's table.
- **Box AvPM:** explains 49% of 3-season RAPM on offense and 25% on defense.

How it maps to DARKO:

| DARKO | Here |
|---|---|
| Each stat projected separately (per 100 possessions, per attempt, minutes per game) | 16 components in `algorithms/stats.py` |
| Exponential decay by days since each game, with a per-stat rate | `decay_filter`; half-life and prior weight tuned per stat |
| Modified Kalman filter that learns faster when uncertain, and after a team change | `kalman_filter`; drift per day grows uncertainty over the offseason, plus an extra jump on a team change |
| Rates tuned with differential evolution to predict future games | `scipy.optimize.differential_evolution` on next-game error |
| Gradient-boosted trees combine the two | Each stat tries decay alone, Kalman alone, a linear mix, and a GBDT, and keeps whichever predicts a held-out season best |
| Box DPM from projected box score | Weighted ridge of 3-season RAPM on season box rates, applied to the projections |
| On/off from play-by-play with no box prior | RAPM with a rating per season, each tied to the player's other seasons |
| Blend by career possessions: P/(P+10,000) offense, P/(P+6,000) defense | `blend_avpm`: 0.8·P/(P+2,500) offense, 0.8·P/(P+250) defense, so the box score always keeps a fifth; this predicted future games better |

Not reproduced:

- Rookie priors from age, draft slot and height, and per-stat aging curves. The NBA
  endpoints used here don't serve player bios, so newcomers start from the average
  debut line.
- Rest, travel, opponent and seasonality adjustments.
- Career totals start in 2003-04. Players who debuted earlier (a handful still
  active then, none now) have their first seasons undercounted.

### Team ratings

A team's rating is its players' AvPM weighted by the minutes each plays, centred so the
average team is zero, and worth about 2.7 wins per point over a season. Each player's
minutes are his average over his last five games he was available for: games missed
hurt, resting or in the G League are skipped, so a starter back from injury is at his
usual minutes, while a coach's-decision DNP counts as zero. Anyone who missed the
team's latest game counts as out until he plays again (game pages use who is active
that night instead), and a new arrival counts from the games since he joined. The
minutes are fitted to 240 a game, each player giving or taking a share in proportion
to m × (48 − m), so a 37-minute star moves less than the bench around him. Projected records add the current
record to the remaining games played at that strength. The rest of a team page is the
season as played, from box scores and lineup stints (`src/nba/web/teams.py`). Every
past season since 2003-04 has team pages too, rating each team as it played: each
player's AvPM after the season's last game, weighted by his share of the team's minutes
that season.

### Win probability

During a game, the home team's chance is `Phi((margin + drift * r) / (20.3 * sqrt(r)))`,
where `r` is the share of 48 minutes left and `drift = 3.73 + 2.14 * (home rating - away
rating)`. Each rating is the team rating above with tonight's inactive rotation players
given no minutes, so a star sitting out moves the line before tip-off. The constants are
fitted by maximum likelihood on every 20-second snapshot of 2015-16 to 2024-25. On
2025-26, which the fit never saw, the Brier score is 0.144 and every probability decile
is within about 2 points of how often those teams won (0.169 without the ratings). The
spread is wider than final margins alone suggest because leads shrink. Refit and check
with `uv run --with scipy python -m nba.algorithms.winprob`
(`src/nba/algorithms/winprob.py`).

## Storage

Raw NBA responses stay as files in `data/nba/` (gzipped JSON, one per game, downloaded
once). Everything built from them is one DuckDB database, `data/nba.duckdb` (about
450 MB): parsed play-by-play with lineups, box scores, final scores, shifts, on/off
snapshots, season RAPM, today's ratings, every player's AvPM by game, per-season lines,
team ratings, rotations and lineups, and the JSON pages the site serves. `nba schema`
lists it all; `/api/sql` and `nba sql` query it (read-only, sandboxed, 10-second limit).

Only `avpm` writes it, once a night (plus the yearly refit). Each run works on a copy
and swaps it in when it finishes, so the API never sees a half-built database and a
failed night leaves the last good one. The Film Room's clip index, refreshed every 30
minutes, is a separate SQLite file (`data/clips.sqlite3`).

## Website (nba.avyayv.com)

`uv run avpm publish` scores today's ratings, writes the site's pages into the
database and the front end to `output/site/`. The front end (`site/`) is plain HTML,
CSS and JS over the pages at `/data/` (served from the database) and `/api`. It is styled
like a market terminal: amber on black, every label in Title Case, keyboard driven (`/` to
search, `1`–`4` for Players, Teams, Games and Film, `N`/`P`/`Esc` in the video player).
RAPM, Method and API are linked from the footer.

- **Players:** sortable AvPM table with trend sparklines, 30-day movers, the AvPM
  distribution and top teams.
- **Player pages:** a header with AvPM and its parts, then tabs: Overview (AvPM history,
  box/on-off weights, last 5 games), Projections (next-game box score with percentiles;
  click a stat for its projection over time), Seasons (per-game averages, shooting, AvPM
  and RAPM for every season since 2003-04), Game Log (any season) and Film.
- **Teams:** every team's rating, record, projected record and actual net rating. Each
  team has a page with tabs:
  - **Overview:** record splits, actual ratings and four factors with league ranks, top
    contributors, point margin over the season, last five games. Ratings, pace and TOV%
    are per possession, as NBA.com counts them (TOV% includes team turnovers such as
    shot-clock violations); ORB% and FT/FGA are Basketball-Reference's.
  - **Minutes:** the rotation's minutes over the last five games, AvPM, contribution and
    on/off. The minutes are editable: type a player's minutes (or "Bring Back" someone
    who's out) and the rating, rank and projected record update, with the rest of the
    rotation rescaled to 240. The link keeps the edited lineup.
  - **Rotation:** the rotation chart. Who was on the floor when in any game this season,
    each stint coloured by the margin while he was on, plus a season view of how often
    each player is on the floor in each minute.
  - **Players**, **Lineups** (most-used five-man units), **Games** and **Film**.
- **Games:** any day's games with score, clock, win probability, Kalshi and Polymarket
  prices and the model's spread; it refreshes itself while games are on. Each game has a
  page with tabs:
  - **Overview:** the win probability chart (the model and both markets through the game,
    each line switchable, the play under the cursor), the score by quarter, leaders, who's
    out and what it costs, and the biggest swings. Before tip-off it is both teams'
    rotations instead, editable: rule a player out or back in, or drag his minutes, and
    the win probability and spread at the top move with them (the rest of the rotation
    fills the 240).
  - **Players** (box scores with AvPM; before tip-off, expected minutes), **Play-By-Play**
    (all, scoring or the big swings), **Team Stats** and **Odds** (model against Kalshi and
    Polymarket, now and pregame, with volume).

  Games are fetched from the NBA when someone asks, at most every 15 seconds per game
  however many are watching, and served from memory in between.
- **RAPM:** season leaderboards.
- **Method:** the model in brief, plus projection accuracy.
- **Film:** the clip grid with search and filters; clips play in an overlay straight
  from ESPN's CDN. Player pages and team rosters link to their clips.
- **API:** every endpoint, live from `GET /api`.

`deploy/` runs it on the Hetzner box behind Traefik (`/home/avyay/apm.avyayv.com`):

- `web`: nginx serving the front end in `site/current` and proxying `/api` and `/data`,
  routed for `nba.avyayv.com`.
- `api`: `nba serve`, the JSON API and pages, read from `data/nba.duckdb`. It also
  refreshes the Film Room from ESPN every 30 minutes into `data/clips.sqlite3`.
- `worker`: this repo's image running `deploy/scheduler.py`. It runs `avpm publish`
  every night at 00:00 Pacific, retrying a failed night up to 4 times, 30 minutes
  apart. Once a year, on October 1, it runs `avpm fit` first. If that refit fails,
  the night publishes with the old model and the refit is tried again the next night.
  Refitting once a year keeps a season's past ratings fixed. The raw NBA data, the
  database, the model and CSVs live in `data/`.

Games still in progress at midnight are picked up the next night.

### Automatic deploys

Once installed, `deploy/host/nba-deploy.timer` checks public `main` one minute after
boot and two minutes after each run finishes. The first run deploys the current tip.
It skips unchanged revisions, 23:00–04:00 Pacific and workers with child processes.
It never fetches PR heads. Treat merging to main as granting application access to
production data. Only the API and worker are recreated; nginx stays up.

On the existing Hetzner host, install reviewed, root-owned copies of `Dockerfile`
and `deploy/docker-compose.yml` in `/etc/nba-deploy/`, `deploy/host/nba-deploy`
in `/usr/local/sbin/` (0755), and the two units in `/etc/systemd/system/`.
Changes to these files require manual review and reinstallation. The build uses a
fresh archive, not the old `app/` checkout. Do not rebuild from that stale directory.

```sh
systemd-analyze verify /etc/systemd/system/nba-deploy.{service,timer}
systemctl daemon-reload
systemctl enable --now nba-deploy.timer
journalctl -u nba-deploy.service -n 50
cat /var/lib/nba-deploy/deployed
```

The deploy mirrors `site/` into `site/current/` except for generated `llms.txt`.
Build failures leave production alone. On rollout or public API/index check failure,
the service attempts to restore the running image and static snapshot, not database
writes. Inspect the journal and retained `backup.*` under `/var/lib/nba-deploy/`.
The failed SHA is skipped until a new commit or manual removal of the `failed`
marker there. Stop the timer before manual recovery.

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
- `tests/test_avpm.py`
  - Checks that projections never see the game they predict.
  - Checks the decay and Kalman filters against closed-form answers.
  - Checks that Box AvPM recovers a known linear target.
  - Checks the capped career-possession blend weights and the scale.
- `tests/test_api.py`
  - Checks that clip search filters intersect, page, hide expired clips and treat
    input literally, and that bad parameters are 400s and unknown things 404s.
  - Checks players by id or name (ambiguous names list candidates), the rotation
    filter and sorting.
  - Calls every endpoint and runs every `nba` command against a small fixture site.
- `tests/test_model.py`
  - Checks the solver against a direct dense weighted-ridge solve.
  - Checks that cross-validated RAPM recovers known player effects in a simulated
    league.

### Live win probability

For regular-season games before the final five minutes of regulation, the live game list
and detail page use the `rotation-turnover` model when the box score and play-by-play
agree. Its inputs include recent rotations, inferred starters, availability, fouls,
score, clock and possession. The nightly worker publishes `live-rotation.json` next to
`nba.duckdb` after the ratings update and refreshes it on warm startup. A snapshot must
predate the game by no more than seven days. Missing or inconsistent inputs, the final
five minutes and overtime fall back to the existing score-clock model.

The list's `wp_model` and the live detail's `wp.model` identify the current estimate;
the play-by-play chart and swings still use score-clock probabilities. The coefficients
come from research commit `6ea012c`; live inputs use published player ratings and box-score
inactive flags rather than the replay's monthly ratings and historical injury reports.
Replay results are not a measure of live performance.
