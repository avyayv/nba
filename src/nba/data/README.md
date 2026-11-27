# Data Collection

Everything between the NBA's CDN and a clean table of possessions and player-games.

| File | What it does |
|---|---|
| [`client.py`](client.py) | Fetches the schedule, box scores and play-by-play from `cdn.nba.com` |
| [`games.py`](games.py) | Turns one game's raw feed into events with both lineups, possession credit, points and garbage-time flags |
| [`seasons.py`](seasons.py) | Lists a season's games, parses them, drops broken ones, and caches finished seasons as parquet |
| [`clips.py`](clips.py) | The Film Room: indexes recent ESPN video clips (metadata only) into SQLite and searches them |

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
- **Validation against the official box score.** A game is excluded if:
  - a lineup ever has other than five players;
  - points don't add up to the final score;
  - a player's rebuilt minutes are off by more than a minute.

## seasons.py

- **Game ids:** past seasons are enumerated once and saved; the current season comes
  from the live schedule.
- **Coverage:** starts in 2019-20, the first season the live feed covers.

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
