# Data Collection

Everything between the NBA's feeds and a clean table of possessions and player-games.

| File | What it does |
|---|---|
| [`client.py`](client.py) | Fetches the schedule, box scores and play-by-play from `cdn.nba.com`, and older games from `stats.nba.com` |
| [`games.py`](games.py) | Turns one game's raw feed into events with both lineups, possession credit, points and garbage-time flags |
| [`legacy.py`](legacy.py) | Rebuilds a pre-2020-21 game from stats.nba.com into the live feed's shape |
| [`seasons.py`](seasons.py) | Lists a season's games, parses them, drops broken ones, and keeps finished seasons in the database |
| [`store.py`](store.py) | The DuckDB database: tables, the copy-and-swap writer, the sandboxed reader |
| [`clips.py`](clips.py) | The Film Room: indexes recent ESPN video clips (metadata only) into SQLite and searches them |
| [`people.py`](people.py) | Players' bios (height, weight, birth date), the draft, awards and transactions from stats.nba.com |
| [`markets.py`](markets.py) | Kalshi and Polymarket prices for a game, now and minute by minute (public, keyless) |

## client.py

- **Rate and retries:** 2 requests per second by default, with retries.
- **Headers:** sends the same browser header set NBA.com's own pages send. Without it,
  Akamai answers 403.
- **Cache:** finished games are cached on disk as gzip JSON, so each game is
  downloaded once.

## games.py

- **Lineups.** Start from the five starters in the box score, then replay every
  substitution, including those between periods (`startperiod`).
- **Possessions.** Each action names the team with the ball. A possession ends at the
  last action of a run by one team.
  - Bookkeeping actions at period starts and game end are ignored.
  - A possession's credit is spread over its scoring actions in proportion to points,
    so a lineup that scores always holds part of the possession (for example, after a
    substitution between free throws).
- **Garbage time.** Follows Cleaning the Glass. A fourth-quarter action is garbage
  time when two or fewer starters are on the floor and the margin is at least 25 points
  with more than 9 minutes left, 20 with 6 to 9 minutes left, or 10 under that.
- **Shot zones.** Every field goal is put in a zone by its distance, the zones
  Basketball-Reference uses: rim (under 3 feet), close (3 to under 10), mid (10 feet
  out to the arc) and three. Each player-game's makes, attempts and assisted makes by
  zone go in the `shots` table (assists from the live feed's passer, or the
  "(Camby 2 AST)" in stats.nba.com's text). On 2024-25, league and player shares and
  percentages match Basketball-Reference's within about a point; 3PA share and 3P% match
  the NBA's own for 2003-04, 2009-10 and 2024-25. A player whose logged shots don't add
  up to his box score line gets a warning (1 player-game in 2024-25, none in 2009-10).
- **Validation against the official box score.** A game is excluded if:
  - a lineup ever has other than five players;
  - points don't add up to the final score;
  - a player's rebuilt minutes are off by more than a minute.

## legacy.py

stats.nba.com's play-by-play (2003-04 to 2019-20) lacks three things `games.py`
needs. They are rebuilt, and the game then gets the same checks as any other.

- **Possession.** Shots, free throws, turnovers and rebounds belong to the team that
  made them. Everything else carries no team, so it never splits a possession.
  Technical free throws and the dead-ball rebound after a missed free throw that
  isn't the last also carry no team.
- **Who came in.** A substitution names the player entering only by name
  (`SUB: Bremer FOR Miles`). Names are matched against the box score by surname,
  initial, first-name prefix (`Jay. Williams`) and the names the play-by-play itself
  uses, which keeps players' old names (`Kanter` for Enes Freedom). When a name fits
  two teammates, it is whichever shows up next.
- **Period starters.** Substitutions between periods aren't logged. A player started
  a period if he shows up in it before entering it. Anyone missing comes from the
  five who finished the last period. When that leaves a choice, each reading is
  tried and the one whose minutes best match the box score is kept.
- **Minutes.** Box scores before 2006-07 give whole minutes, rounded to add up to
  240 per team, so a game is only excluded when a player is off by more than 2.5
  minutes there.
- **Fouls drawn** weren't tracked before 2005-06. They are left missing, not zero, so
  those seasons simply don't inform that projection.
- **Checked against the live feed:** on 2023-24 games both feeds cover, possessions
  match within about 1% per team. About 2% of old games are excluded, mostly for
  feed errors such as a missing substitution.

## seasons.py

- **Game ids:** past seasons are enumerated once and saved; the current season comes
  from the live schedule.
- **Coverage:** regular seasons from 2003-04. 2020-21 on comes from the live feed,
  earlier seasons from stats.nba.com (`avpm backfill`).

## clips.py

- **Source:** ESPN's public site API: each day's scoreboard, each game's summary
  (videos plus the box score, used to tag which players a clip names) and the news
  feed for recaps.
- **Storage:** metadata only, in one SQLite file. Videos play from ESPN's CDN.
- **Rights:** clips ESPN marks as not syndicatable, or past their expiry, are never
  listed.
- **Search:** every word must appear in the title, description, teams or players
  (accents ignored, input matched literally). Filters for team, play type, date and
  player intersect.

## people.py

- **Sources (stats.nba.com):** `playerindex` (every player in NBA history: height,
  weight, position, college, country, jersey, draft year/round/pick, first and last
  season, in one request), `commonplayerinfo` (birth date, one request per player,
  fetched once), `drafthistory` (every pick with the team that made it),
  `playerawards` (one request per player; re-fetched for active players on each run)
  and the NBA's player-movement log (signings, trades, waivers, releases).
- **Run from home:** stats.nba.com drops cloud servers, so `uv run avpm people` runs on
  a home connection (about 45 minutes the first time, at 2 requests a second; later
  runs fetch only new players and active players' awards). Copy `data/nba/people` to
  the server like the old seasons; every publish rebuilds the tables from it. The
  movement log is a static file the server can reach, so each publish refreshes the
  transactions itself.
- **Contracts** (`contracts.py`): Basketball-Reference's contracts page, fetched by each
  publish (one request a night; a failed fetch keeps the last copy) and matched to NBA
  ids by name, then team, then first initial and team ("Ron Holland" is "Ronald Holland
  II" to the NBA). On 2026-12-09 every one of its 460 players matched.
- **Tables:** `bios` (players whose careers reach 2003-04), `draft`, `awards`,
  `transactions`. A birth date not fetched yet is missing, never guessed. The first
  run (2026-12-09) took 43 minutes: 2,486 players, every one with a birth date and all
  but 4 with a height; 4,776 awards for 713 players; 10,163 transactions, which the NBA
  logs only from July 2015.
