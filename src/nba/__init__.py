"""NBA player impact from the NBA's own play-by-play.

nba.data        collect and clean games: API client, game parser, season loader
nba.algorithms  the math: stints, RAPM, stat filters, projections, AvPM
nba.pipeline    the nightly DARKO-style run that ties them together
nba.web         writes the static site's JSON
nba.cli         the `rapm` and `darko` commands
"""

from nba.algorithms.rapm import RAPMResult, fit_rapm
from nba.algorithms.stints import Stints, build_stints
from nba.data.client import NBAClient
from nba.data.seasons import SeasonData, load_seasons, parse_season

__all__ = [
    "NBAClient",
    "RAPMResult",
    "SeasonData",
    "Stints",
    "build_stints",
    "fit_rapm",
    "load_seasons",
    "parse_season",
]
