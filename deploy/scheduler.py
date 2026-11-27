"""Run DARKO every night at midnight Pacific, and refit the model once a week.

Runs in the worker container. Each night it publishes the site (pull new games, score
everyone, rebuild the JSON); on Mondays it first refits the model. A failed run (say,
the NBA's CDN briefly refusing requests) is retried a few times before giving up until
the next night. On start it publishes immediately if the site has never been built.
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

PACIFIC = ZoneInfo("America/Los_Angeles")
RUN_AT = dt.time(0, 0)
REFIT_WEEKDAY = 0  # Monday
RETRIES = 4
RETRY_WAIT = dt.timedelta(minutes=30)

DATA = Path(os.environ.get("DATA_DIR", "/data"))
SITE = Path(os.environ.get("SITE_DIR", "/site/current"))
COMMON = [
    "--cache-dir",
    str(DATA / "nba"),
    "--model-dir",
    str(DATA / "models"),
    "--out-dir",
    str(DATA / "output"),
]

log = logging.getLogger("scheduler")


def darko(*args: str) -> bool:
    cmd = ["darko", *args, *COMMON]
    log.info("running %s", " ".join(cmd))
    return subprocess.run(cmd, check=False).returncode == 0


def nightly(today: dt.date) -> None:
    for attempt in range(1, RETRIES + 1):
        refit_ok = True
        if today.weekday() == REFIT_WEEKDAY or not (DATA / "models" / "model.json").exists():
            refit_ok = darko("fit")
        if refit_ok and darko("publish", "--site-dir", str(SITE), "--top", "10"):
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
    if not (SITE / "index.html").exists():
        nightly(dt.datetime.now(PACIFIC).date())
    while True:
        when = next_run(dt.datetime.now(PACIFIC))
        log.info("next run at %s", when.isoformat())
        time.sleep(max(0.0, (when - dt.datetime.now(PACIFIC)).total_seconds()))
        nightly(dt.datetime.now(PACIFIC).date())


if __name__ == "__main__":
    main()
