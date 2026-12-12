"""``avpm fit`` trains the model; ``avpm update`` (or plain ``avpm``) scores today;
``avpm publish`` scores today and rebuilds the website; ``avpm backfill`` downloads
the seasons before 2020-21 from stats.nba.com, and ``avpm people`` the players' bios,
draft, awards and transactions (run both from a home connection).

Nightly use is just ``uv run avpm``: it downloads last night's games, re-projects
every player and writes output/avpm/latest.csv plus a dated copy.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from nba.data import contracts, people, store
from nba.data.client import NBAClient
from nba.data.seasons import (
    FIRST_SEASON,
    LIVE_FIRST_SEASON,
    backfill,
    current_season,
    format_season,
    parse_season,
    parser_version,
)
from nba.pipeline.avpm import fit, fitted_on, update
from nba.web.build import build_site

log = logging.getLogger("avpm")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    client = NBAClient(Path(args.cache_dir), requests_per_second=args.rate, offline=args.offline)
    db_path = Path(args.db)
    new = not db_path.exists()
    # Every command works on a copy of the database that replaces it only on success.
    with store.writer(db_path) as db:
        client.db = db
        if new:
            log.info("new database at %s; importing the file caches", db_path)
            versions = {s: parser_version(s) for s in range(FIRST_SEASON, current_season() + 1)}
            store.import_file_caches(db, client.cache_dir, versions)
        return _run(args, client, db)


def _run(args, client: NBAClient, db) -> int:
    model_dir = Path(args.model_dir)

    if args.command == "backfill":
        since = parse_season(args.since) if args.since else FIRST_SEASON
        summary = backfill(client, range(since, LIVE_FIRST_SEASON))
        for season, row in summary.items():
            print(f"{format_season(season)}: {row['games']} games, {row['excluded']} excluded")
        return 0

    if args.command == "people":
        if not args.offline:
            people.fetch(client)
            contracts.fetch(client.cache_dir)
        written = people.write_tables(db, client.cache_dir)
        print(f"people: wrote {', '.join(written) or 'nothing (nothing cached)'}")
        return 0

    if args.command == "fit":
        since = parse_season(args.since) if args.since else FIRST_SEASON
        validation = parse_season(args.validate_on) if args.validate_on else None
        report = fit(client, model_dir, since, validation)
        _print_report(report)
        return 0

    if not (model_dir / "model.json").exists():
        log.error("no trained model in %s; run `avpm fit` first", model_dir)
        return 1
    as_of = pd.Timestamp(args.as_of) if args.as_of else None
    ratings, cells, history = update(client, model_dir, as_of)

    out_dir = Path(args.out_dir)
    (out_dir / "history").mkdir(parents=True, exist_ok=True)
    day = ratings["as_of"].iloc[0]
    rounded = ratings.round(3)
    rounded.to_csv(out_dir / "latest.csv")
    rounded.to_csv(out_dir / "history" / f"{day}.csv")
    log.info("wrote %d players to %s and history/%s.csv", len(ratings), out_dir / "latest.csv", day)

    if args.command == "publish":
        # Bios, draft and awards from whatever `avpm people` has cached; tonight's
        # transactions and contracts (both answer servers, unlike the stats API).
        if not args.offline:
            people.fetch_movement(client)
            contracts.fetch(client.cache_dir)
        people.write_tables(db, client.cache_dir)
        report = json.loads((model_dir / "report.json").read_text())
        build_site(
            Path(args.site_dir), db, ratings, cells, history, report, fitted_on(model_dir),
            injury_boxes=client.cache_dir / "boxscore",
        )
        log.info("built the site: pages in %s, front end in %s", args.db, args.site_dir)

    regulars = ratings[ratings["games_this_season"] >= args.min_games]
    view = regulars.head(args.top)[
        ["name", "team", "avpm", "o_avpm", "d_avpm", "w_o", "w_d"]
    ].reset_index(drop=True)
    view.index += 1
    print(f"\nAvPM As Of {day} (Players With {args.min_games}+ Games This Season)\n")
    print(
        view.to_string(
            formatters={
                "avpm": "{:+.2f}".format,
                "o_avpm": "{:+.2f}".format,
                "d_avpm": "{:+.2f}".format,
                "w_o": "{:.0%}".format,
                "w_d": "{:.0%}".format,
            }
        )
    )
    return 0


def _print_report(report: dict) -> None:
    table = pd.DataFrame(report["projection_rmse"]).T
    chosen = table.pop("chosen")
    table = table.astype(float)
    best = pd.Series([table.loc[s, m] for s, m in chosen.items()], index=table.index)
    table["chosen"] = chosen
    table["vs career avg"] = (1 - best / table["career average"]).map("{:+.1%}".format)
    print("\nNext-game RMSE on the held-out season (lower is better)\n")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nBox AvPM fit: {report['box_avpm']}")
    print(f"On/off RAPM prior strength (alpha): {report['onoff_alpha']:g}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="avpm", description="Daily player projections and AvPM (Avyay Plus-Minus)."
    )
    p.add_argument(
        "command",
        nargs="?",
        choices=["update", "fit", "publish", "backfill", "people"],
        default="update",
    )
    p.add_argument(
        "--since",
        help=f"fit, backfill: first season (default: {format_season(FIRST_SEASON)}, the earliest)",
    )
    p.add_argument(
        "--validate-on", help="fit: season held out for the report (default: last finished)"
    )
    p.add_argument(
        "--as-of", help="score after the games on this date, YYYY-MM-DD (default: today)"
    )
    p.add_argument("--top", type=int, default=30, help="rows to print (default: 30)")
    p.add_argument(
        "--min-games", type=int, default=5, help="games this season to be printed (default: 5)"
    )
    p.add_argument("--model-dir", default="models/avpm", help="(default: models/avpm)")
    p.add_argument("--out-dir", default="output/avpm", help="(default: output/avpm)")
    p.add_argument("--site-dir", default="output/site", help="publish: where to write the website")
    p.add_argument("--cache-dir", default="data/nba", help="raw NBA responses (default: data/nba)")
    p.add_argument(
        "--db", default=str(store.DEFAULT_PATH), help="the database (default: %(default)s)"
    )
    p.add_argument("--rate", type=float, default=2.0, help="max requests per second (default: 2)")
    p.add_argument(
        "--offline", action="store_true", help="use only cached games; don't contact the NBA"
    )
    return p


if __name__ == "__main__":
    sys.exit(main())
