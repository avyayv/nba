"""Publish AvPM every night at midnight Pacific, and refit the model once a year.

Runs in the worker container. Each night it publishes the site (pull new games, score
everyone, rebuild the JSON). The model is refit only when it predates the most recent
October 1, so a season's past ratings never shift mid-season. A failed refit leaves the
old model in place and is tried again the next night. A failed publish (say, the NBA's
CDN briefly refusing requests) is retried a few times before giving up until the next
night. On start it publishes immediately if the site or database has never been built.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from nba.pipeline.darko import fitted_on
from nba.pipeline.live_rotation import publish

PACIFIC = ZoneInfo("America/Los_Angeles")
RUN_AT = dt.time(0, 0)
REFIT_ON = (10, 1)  # October 1: before the season, with last season's data complete
RETRIES = 4
RETRY_WAIT = dt.timedelta(minutes=30)

DATA = Path(os.environ.get("DATA_DIR", "/data"))
SITE = Path(os.environ.get("SITE_DIR", "/site/current"))
COMMON = [
    "--cache-dir",
    str(DATA / "nba"),
    "--db",
    str(DATA / "nba.duckdb"),
    "--model-dir",
    str(DATA / "models"),
    "--out-dir",
    str(DATA / "output"),
]

log = logging.getLogger("scheduler")


def last_refit_day(today: dt.date) -> dt.date:
    """The most recent October 1 on or before ``today``."""
    this_year = dt.date(today.year, *REFIT_ON)
    return this_year if today >= this_year else dt.date(today.year - 1, *REFIT_ON)


def needs_refit(today: dt.date) -> bool:
    fitted = fitted_on(DATA / "models")
    return fitted is None or dt.date.fromisoformat(fitted) < last_refit_day(today)


def darko(*args: str) -> bool:
    cmd = ["darko", *args, *COMMON]
    log.info("running %s", " ".join(cmd))
    return subprocess.run(cmd, check=False).returncode == 0


def rotation_snapshot():
    try:
        publish(DATA)
    except Exception:
        log.exception("could not refresh live rotation inputs; keeping previous snapshot")


def nightly(today: dt.date) -> None:
    for attempt in range(1, RETRIES + 1):
        if needs_refit(today) and not darko("fit"):
            log.warning("refit failed; publishing with the previous model if there is one")
        has_model = fitted_on(DATA / "models") is not None
        if has_model and darko("publish", "--site-dir", str(SITE), "--top", "10"):
            rotation_snapshot()
            log.info("published for %s", today)
            return
        if attempt < RETRIES:
            log.warning("run failed (attempt %d/%d); retrying in %s", attempt, RETRIES, RETRY_WAIT)
            time.sleep(RETRY_WAIT.total_seconds())
    log.error("giving up until tomorrow night")


def next_run(now: dt.datetime) -> dt.datetime:
    run = dt.datetime.combine(now.date(), RUN_AT, tzinfo=PACIFIC)
    return run if run > now else run + dt.timedelta(days=1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    if not (SITE / "index.html").exists() or not (DATA / "nba.duckdb").exists():
        nightly(dt.datetime.now(PACIFIC).date())
    else:
        rotation_snapshot()
    while True:
        when = next_run(dt.datetime.now(PACIFIC))
        log.info("next run at %s", when.isoformat())
        time.sleep(max(0.0, (when - dt.datetime.now(PACIFIC)).total_seconds()))
        nightly(dt.datetime.now(PACIFIC).date())


if __name__ == "__main__":
    main()
