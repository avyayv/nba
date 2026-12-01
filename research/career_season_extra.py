"""Extend the grids where the first pass picked an edge value (tuning seasons):
career + 365-day fade (a=16000, r=8), random walk (aw=32000), career (a=8000-16000).
Results go to career-season-results/extra/ and the report merges them.

    uv run python research/career_season_extra.py 4
"""

from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import career_season_rapm as M  # noqa: E402

INF = M.INF
EXTRA = M.OUT / "extra"


def extra_configs() -> list[dict]:
    out = []
    for a, r in itertools.product([16000, 32000, 64000], [8, 16, 32]):
        out.append(dict(fam="career", h=365, a=a, r=r))
    for a, r in itertools.product([32000], [2, 4, 8]):
        out.append(dict(fam="career", h=INF, a=a, r=r))
    for a0, aw in itertools.product([4000, 8000], [64000, 128000, 256000]):
        out.append(dict(fam="rw", h=INF, a=a0, aw=aw))
    for a, r, rho in itertools.product([4000, 8000], [0.25, 0.5], [0.8, 0.9]):
        out.append(dict(fam="ar", h=730, a=a, r=r, rho=rho))
    for a, r in itertools.product([8000, 16000, 32000], [2, 4, 8]):
        out.append(dict(fam="career", h=730, a=a, r=r))
    return out


def task(season: int, k: int):
    M.OUT = EXTRA
    M.configs = extra_configs
    M.run_task(season, k)


if __name__ == "__main__":
    EXTRA.mkdir(exist_ok=True)
    M.load()
    tasks = [(s, k) for s in [*M.TUNE_SEASONS, *M.EVAL_SEASONS] for k in range(M.N_CUTS)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        list(pool.map(task, *zip(*tasks, strict=True)))
