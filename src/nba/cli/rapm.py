"""Command line: pull play-by-play from the NBA, fit RAPM, print a leaderboard, write a CSV."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from nba.algorithms.rapm import REPLACEMENT_ID, fit_rapm
from nba.algorithms.stints import build_stints
from nba.data import store
from nba.data.client import NBAClient
from nba.data.seasons import FIRST_SEASON, current_season, format_season, load_seasons, parse_season

log = logging.getLogger("rapm")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    last = parse_season(args.season) if args.season else current_season()
    seasons = list(range(last - args.years + 1, last + 1))
    label = format_season(seasons[0]) + (f" to {format_season(last)}" if len(seasons) > 1 else "")

    client = NBAClient(Path(args.cache_dir), requests_per_second=args.rate, offline=args.offline)
    with store.writer(Path(args.db)) as db:  # finished seasons parse once, then load from here
        client.db = db
        data = load_seasons(seasons, args.season_type, client)
    for game_id, errors in data.excluded.items():
        log.warning("excluded %s: %s", game_id, "; ".join(errors))
    if data.warnings:
        log.info("%d game(s) with minor data issues (see --show-warnings)", len(data.warnings))
        if args.show_warnings:
            for game_id, warnings in data.warnings.items():
                log.info("  %s: %s", game_id, "; ".join(warnings))

    stints = build_stints(
        data.events, data.players, exclude_garbage_time=not args.include_garbage_time
    )
    total_pts = stints.table["pts"].sum()
    log.info(
        "%s %s: %d games, %d stints, %d possessions",
        label,
        args.season_type,
        data.n_games,
        len(stints.table),
        stints.table["poss"].sum(),
    )
    if stints.dropped_points:
        log.info(
            "dropped %d points scored with no possession credited to the lineup (%.3f%%)",
            stints.dropped_points,
            100 * stints.dropped_points / (total_pts + stints.dropped_points),
        )

    result = fit_rapm(
        stints,
        alpha=args.alpha,
        season_decay=args.decay,
        pool_under=args.pool_under,
        n_folds=args.folds,
    )
    how = "fixed" if result.cv is None else f"chosen by {args.folds}-fold CV over games"
    log.info(
        "alpha=%g (%s) | intercept %.1f pts/100 | home offense +%.2f pts/100\n",
        result.alpha,
        how,
        result.intercept,
        result.home_advantage,
    )

    ratings = result.ratings
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        ratings.round(3).to_csv(out)
        log.info("wrote %d players to %s\n", len(ratings), out)

    total_poss = ratings["poss_off"] + ratings["poss_def"]
    min_poss = args.min_poss if args.min_poss is not None else int(total_poss.max() / 4)
    shown = ratings[(ratings.index == REPLACEMENT_ID) | (total_poss >= min_poss)]
    print(f"RAPM {label} (players with {min_poss:,}+ possessions)\n")
    print(_format(shown.head(args.top), first_rank=1))
    if args.bottom:
        print("\n...\n")
        tail = shown.tail(args.bottom)
        print(_format(tail, first_rank=len(shown) - len(tail) + 1))
    return 0


def _format(df: pd.DataFrame, first_rank: int) -> str:
    view = df.reset_index(drop=True)
    view.index = view.index + first_rank
    view["poss"] = (df["poss_off"] + df["poss_def"]).to_numpy()
    view = view[["name", "team", "poss", "o_rapm", "d_rapm", "rapm"]]
    return view.to_string(
        na_rep="",
        formatters={
            "poss": "{:,.0f}".format,
            "o_rapm": "{:+.2f}".format,
            "d_rapm": "{:+.2f}".format,
            "rapm": "{:+.2f}".format,
        },
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rapm",
        description="Regularized Adjusted Plus-Minus from NBA play-by-play.",
    )
    p.add_argument(
        "--season",
        help=f"last season to include, e.g. 2025-26; {format_season(FIRST_SEASON)} or later "
        "(default: current)",
    )
    p.add_argument(
        "--years", type=int, default=1, help="number of seasons ending at --season (default: 1)"
    )
    p.add_argument(
        "--decay",
        type=float,
        default=1.0,
        help="weight per season back from the last; 0.5 halves each prior season (default: 1)",
    )
    p.add_argument("--season-type", choices=["regular", "playoffs"], default="regular")
    p.add_argument("--include-garbage-time", action="store_true")
    p.add_argument("--alpha", type=float, help="ridge penalty (default: cross-validated)")
    p.add_argument("--folds", type=int, default=5, help="cross-validation folds (default: 5)")
    p.add_argument(
        "--pool-under",
        type=float,
        default=0,
        help="pool players under this many possessions into one replacement rating (default: off)",
    )
    p.add_argument("--top", type=int, default=30, help="leaderboard rows to print (default: 30)")
    p.add_argument("--bottom", type=int, default=0, help="also print this many from the bottom")
    p.add_argument(
        "--min-poss",
        type=int,
        help="leaderboard possession cutoff (default: a quarter of the most by any player)",
    )
    p.add_argument("--out", help="write every player's rating to this CSV")
    p.add_argument(
        "--cache-dir", default="data/nba", help="where NBA responses are cached (default: data/nba)"
    )
    p.add_argument(
        "--db", default=str(store.DEFAULT_PATH), help="the database (default: %(default)s)"
    )
    p.add_argument(
        "--rate", type=float, default=2.0, help="max requests per second to the NBA (default: 2)"
    )
    p.add_argument(
        "--offline", action="store_true", help="use only cached games; don't contact the NBA"
    )
    p.add_argument(
        "--show-warnings", action="store_true", help="list per-game data-quality warnings"
    )
    return p


if __name__ == "__main__":
    sys.exit(main())
