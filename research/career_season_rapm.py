"""Does a career + season-deviation RAPM beat AvPM's pooled, time-faded RAPM?

Rolling-origin evaluation. For each test season S and each of six cut points through S
(by game count), fit on the six seasons before S plus the games of S before the cut,
then predict every stint in the next block of S (up to the next cut). So every game of
S is predicted using only games played before its block, the way AvPM is used.

All models are ridge regressions over player-season ratings theta[p, s] (offense and
defense separately) with a Gaussian prior per player across his seasons:

    pooled   theta[p, s] = theta[p] for every s; prior precision alpha (AvPM today,
             with games faded by 0.5 ** (days ago / h))
    season   independent per season, precision alpha (the lineups_ml baseline)
    career   cov = r/alpha * 11' + 1/alpha * I              (career + season deviation)
    ar       cov = r/alpha * 11' + 1/alpha * rho^|s - s'|    (career + AR(1) deviation)
    rw       cov = 1/alpha0 + (min(s, s') - first)/alpha_w   (random walk across seasons)

Each fit has unpenalized season intercepts and a home term ("pooled_single" uses one
intercept, exactly like fit_rapm). A player's rating for a season he has no games in
yet is the Gaussian conditional mean given his fitted earlier seasons.

    uv run python research/career_season_rapm.py run      # all tasks, cached per task
    uv run python research/career_season_rapm.py report
"""

from __future__ import annotations

import itertools
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

DB = Path("/Users/avyay/code/side-projects/nba-analytics/data/nba.duckdb")
HERE = Path(__file__).parent
OUT = HERE / "career-season-results"
PARQUET = OUT / "stints.parquet"
WINDOW = 6  # previous seasons in each fit
N_CUTS = 6
TUNE_SEASONS = range(2010, 2014)  # 2009-10 .. 2012-13: hyperparameters picked here
EVAL_SEASONS = range(2014, 2027)  # 2013-14 .. 2025-26: reported
OFF = [f"off_{i}" for i in range(5)]
DEF = [f"def_{i}" for i in range(5)]
INF = float("inf")


def configs() -> list[dict]:
    out = []
    for h, a in itertools.product([INF, 730, 365, 182, 91], [250, 500, 1000, 2000, 4000, 8000]):
        out.append(dict(fam="pooled", h=h, a=a))
    for a in [250, 500, 1000, 1259, 2000, 4000, 8000]:
        out.append(dict(fam="pooled_single", h=365, a=a))
    for h, a in itertools.product([INF, 365], [500, 1000, 2000, 4000, 8000, 16000]):
        out.append(dict(fam="season", h=h, a=a))
    for h, a, r in itertools.product(
        [INF, 365], [500, 1000, 2000, 4000, 8000, 16000], [0.5, 1, 2, 4, 8]
    ):
        out.append(dict(fam="career", h=h, a=a, r=r))
    for h, a, r, rho in itertools.product(
        [INF, 365], [1000, 2000, 4000, 8000], [0, 0.5, 1], [0.5, 0.65, 0.8, 0.9]
    ):
        out.append(dict(fam="ar", h=h, a=a, r=r, rho=rho))
    for a0, aw in itertools.product([1000, 2000, 4000], [2000, 4000, 8000, 16000, 32000]):
        out.append(dict(fam="rw", h=INF, a=a0, aw=aw))
    return out


def name(c: dict) -> str:
    h = "inf" if c["h"] == INF else f"{c['h']:.0f}"
    extra = "".join(f" {k}={c[k]}" for k in ("r", "rho", "aw") if k in c)
    return f"{c['fam']} h={h} a={c['a']}{extra}"


def cov(c: dict, seasons: np.ndarray) -> np.ndarray:
    """Prior covariance of one player's ratings over ``seasons`` (sorted ints)."""
    s = seasons.astype(float)
    d = np.abs(s[:, None] - s[None, :])
    fam, a = c["fam"], c["a"]
    if fam == "season":
        return np.eye(len(s)) / a
    if fam == "career":
        return c["r"] / a + np.eye(len(s)) / a
    if fam == "ar":
        return c["r"] / a + c["rho"] ** d / a
    if fam == "rw":
        first = s.min()
        return 1 / a + (np.minimum(s[:, None], s[None, :]) - first) / c["aw"]
    raise ValueError(fam)


# ----------------------------------------------------------------------------- data


def load() -> pd.DataFrame:
    if not PARQUET.exists():
        import duckdb

        OUT.mkdir(exist_ok=True)
        con = duckdb.connect(str(DB), read_only=True)
        cols = ", ".join(["season", "game_id", "game_date", "off_home", "poss", "pts", *OFF, *DEF])
        con.sql(f"SELECT {cols} FROM stints WHERE season <= 2026").write_parquet(str(PARQUET))
    df = pd.read_parquet(PARQUET)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["y"] = 100 * df["pts"] / df["poss"]
    return df


def cut_dates(df: pd.DataFrame, season: int) -> list[pd.Timestamp]:
    games = (
        df.loc[df["season"] == season, ["game_id", "game_date"]]
        .drop_duplicates("game_id")
        .sort_values("game_date")
    )
    dates = games["game_date"].to_numpy()
    cuts = [pd.Timestamp(dates[int(k * len(dates) / N_CUTS)]) for k in range(N_CUTS)]
    return [*cuts, pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)]


# ----------------------------------------------------------------------------- fitting


class Task:
    def __init__(self, df: pd.DataFrame, season: int, k: int):
        cuts = cut_dates(df, season)
        lo, hi = cuts[k], cuts[k + 1]
        s, d = df["season"].to_numpy(), df["game_date"]
        train = ((s >= season - WINDOW) & (s < season)) | ((s == season) & (d < lo).to_numpy())
        test = (s == season) & (d >= lo).to_numpy() & (d < hi).to_numpy()
        self.season, self.k, self.cut = season, k, lo
        self.tr, self.te = df[train].reset_index(drop=True), df[test].reset_index(drop=True)

        tr = self.tr
        # player-season columns
        pid = np.concatenate([tr[OFF].to_numpy().ravel(), tr[DEF].to_numpy().ravel()])
        sea = np.concatenate([np.repeat(tr["season"].to_numpy(), 5)] * 2)
        ps = pd.DataFrame({"p": pid, "s": sea}).drop_duplicates().sort_values(["p", "s"])
        self.ps = ps.reset_index(drop=True)
        self.nps = len(ps)
        key = pd.Series(np.arange(self.nps), index=pd.MultiIndex.from_frame(self.ps))
        self.ps_key = key

        def ps_index(cols):
            m = tr[cols].to_numpy()
            idx = pd.MultiIndex.from_arrays([m.ravel(), np.repeat(tr["season"].to_numpy(), 5)])
            return key.reindex(idx).to_numpy().reshape(m.shape)

        self.off_ps, self.def_ps = ps_index(OFF), ps_index(DEF)
        self.fe_seasons = np.sort(tr["season"].unique())
        self.y = tr["y"].to_numpy()
        self.poss = tr["poss"].to_numpy()
        self.age = (lo - tr["game_date"]).dt.days.to_numpy(float)
        self.X = self._design(self.off_ps, self.def_ps)
        self._G = {}

    def _design(self, off_ps, def_ps, intercept="season"):
        tr = self.tr
        n = len(tr)
        nU = len(self.fe_seasons) + 1
        fe_col = np.searchsorted(self.fe_seasons, tr["season"].to_numpy())
        rows = np.repeat(np.arange(n), 12)
        cols = np.column_stack(
            [fe_col, np.full(n, nU - 1), nU + off_ps, nU + self.nps + def_ps]
        ).ravel()
        vals = np.column_stack(
            [np.ones(n), tr["off_home"].to_numpy(float), np.ones((n, 10))]
        ).ravel()
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, nU + 2 * self.nps))

    def normal(self, h: float):
        if h not in self._G:
            w = self.poss * (0.5 ** (self.age / h) if h != INF else 1.0)
            XtW = self.X.T.multiply(w).tocsr()
            self._G[h] = ((XtW @ self.X).toarray(), XtW @ self.y)
        return self._G[h]


def schur(G, b, nU):
    Guu, Gup, Gpp = G[:nU, :nU], G[:nU, nU:], G[nU:, nU:]
    bu, bp = b[:nU], b[nU:]
    M = np.linalg.solve(Guu, Gup)
    return Gpp - Gup.T @ M, bp - M.T @ bu, (Guu, Gup, bu)


def solve(S, t, P_rows, P_cols, P_vals, unp):
    A = S.copy()
    A[P_rows, P_cols] += P_vals
    beta_p = scipy.linalg.cho_solve(
        scipy.linalg.cho_factor(A, overwrite_a=True, check_finite=False), t, check_finite=False
    )
    Guu, Gup, bu = unp
    beta_u = np.linalg.solve(Guu, bu - Gup @ beta_p)
    return beta_u, beta_p


def run_task(season: int, k: int) -> dict:
    path = OUT / f"task_{season}_{k}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    df = load()
    T = Task(df, season, k)
    nU = len(T.fe_seasons) + 1
    nps = T.nps
    te = T.te
    games, gi = np.unique(te["game_id"].to_numpy(), return_inverse=True)
    w_te, y_te = te["poss"].to_numpy(), te["y"].to_numpy()

    # season-mean baseline: S so far, else last season
    base_season = season if k > 0 else season - 1
    m = T.tr["season"].to_numpy() == base_season
    base = np.average(T.y[m], weights=T.poss[m])
    out = {
        "season": season,
        "k": k,
        "games": games,
        "w": np.bincount(gi, weights=w_te),
        "sse": {"baseline": np.bincount(gi, weights=w_te * (y_te - base) ** 2)},
        "ratings": {},
    }
    fe_idx = list(T.fe_seasons).index(base_season)

    # player groupings
    players, p_start = np.unique(T.ps["p"].to_numpy(), return_index=True)
    p_end = np.append(p_start[1:], nps)
    ps_season = T.ps["s"].to_numpy()

    # test-side lookups
    te_off, te_def = te[OFF].to_numpy(), te[DEF].to_numpy()
    need = np.unique(np.concatenate([te_off.ravel(), te_def.ravel()]))
    prev_players = np.unique(T.ps.loc[T.ps["s"] == season - 1, "p"])
    report_players = np.union1d(need, prev_players) if k == 0 else need

    def predict(theta_o: pd.Series, theta_d: pd.Series, intercept: float, home: float):
        o = theta_o.reindex(te_off.ravel()).fillna(0).to_numpy().reshape(te_off.shape).sum(1)
        d = theta_d.reindex(te_def.ravel()).fillna(0).to_numpy().reshape(te_def.shape).sum(1)
        pred = intercept + home * te["off_home"].to_numpy(float) + o + d
        return np.bincount(gi, weights=w_te * (y_te - pred) ** 2)

    # ---- pooled: collapse player-season columns to players
    agg = sp.csr_matrix(
        (np.ones(nps), (np.arange(nps), np.searchsorted(players, T.ps["p"].to_numpy()))),
        shape=(nps, len(players)),
    )
    for single in (False, True):
        U = sp.identity(nU, format="csr")
        if single:  # one intercept (season FEs merged) + home, like fit_rapm
            U = sp.csr_matrix(
                (np.ones(nU), (np.arange(nU), [0] * (nU - 1) + [1])), shape=(nU, 2)
            )
        A2 = sp.block_diag([U, agg, agg], format="csr")
        nU2 = U.shape[1]
        fam = "pooled_single" if single else "pooled"
        for h in sorted({c["h"] for c in configs() if c["fam"] == fam}):
            G, b = T.normal(h)
            G2 = (A2.T @ sp.csr_matrix(G) @ A2).toarray()
            b2 = A2.T @ b
            S, t, unp = schur(G2, b2, nU2)
            diag = np.arange(len(S))
            for c in configs():
                if c["fam"] != fam or c["h"] != h:
                    continue
                bu, bp = solve(S, t, diag, diag, np.full(len(S), float(c["a"])), unp)
                n = len(players)
                th_o = pd.Series(bp[:n], index=players)
                th_d = pd.Series(bp[n:], index=players)
                icpt = bu[0] if single else bu[fe_idx]
                out["sse"][name(c)] = predict(th_o, th_d, icpt, bu[-1])
                if k == 0:
                    out["ratings"][name(c)] = (
                        th_o.reindex(report_players).astype("float32"),
                        (-th_d).reindex(report_players).astype("float32"),
                    )
                if single and c["a"] == 1259 and k == 0:
                    out["single_check"] = (th_o, th_d, bu)

    # ---- hierarchical families over player-season columns
    hier = [c for c in configs() if c["fam"] not in ("pooled", "pooled_single")]
    for h in sorted({c["h"] for c in hier}):
        G, b = T.normal(h)
        S, t, unp = schur(G, b, nU)
        for c in [c for c in hier if c["h"] == h]:
            rows, cols, vals = [], [], []
            krig = {}  # player -> weights mapping his fitted seasons to season S
            cache = {}
            for p, a, e in zip(players, p_start, p_end, strict=True):
                ss = ps_season[a:e]
                key = tuple(ss - season)  # every family is shift-invariant
                if key not in cache:
                    K = cov(c, ss)
                    kw = None
                    if ss[-1] != season and c["fam"] != "season":
                        K_all = cov(c, np.append(ss, season))
                        kw = np.linalg.solve(K, K_all[:-1, -1])
                    cache[key] = (np.linalg.inv(K), kw)
                P, kw = cache[key]
                idx = np.arange(a, e)
                r_, c_ = np.meshgrid(idx, idx, indexing="ij")
                for off in (0, nps):
                    rows.append((r_ + off).ravel())
                    cols.append((c_ + off).ravel())
                    vals.append(P.ravel())
                if kw is not None:
                    krig[p] = (idx, kw)
            bu, bp = solve(
                S, t, np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), unp
            )
            th_o_ps, th_d_ps = bp[:nps], bp[nps:]
            # rating for season S: fitted if he has games in S, else conditional mean
            cur = T.ps["s"].to_numpy() == season
            o = dict(zip(T.ps["p"].to_numpy()[cur], th_o_ps[cur], strict=True))
            d = dict(zip(T.ps["p"].to_numpy()[cur], th_d_ps[cur], strict=True))
            for p, (idx, kw) in krig.items():
                o[p] = float(kw @ th_o_ps[idx])
                d[p] = float(kw @ th_d_ps[idx])
            th_o, th_d = pd.Series(o, dtype=float), pd.Series(d, dtype=float)
            out["sse"][name(c)] = predict(th_o, th_d, bu[fe_idx], bu[-1])
            if k == 0:
                out["ratings"][name(c)] = (
                    th_o.reindex(report_players).astype("float32"),
                    (-th_d).reindex(report_players).astype("float32"),
                )
                prev = T.ps["s"].to_numpy() == season - 1
                ids = T.ps["p"].to_numpy()[prev]
                out.setdefault("last_season", {})[name(c)] = (
                    pd.Series(th_o_ps[prev], index=ids).astype("float32"),
                    pd.Series(-th_d_ps[prev], index=ids).astype("float32"),
                )
    out["seconds"] = time.time() - t0
    path.write_bytes(pickle.dumps(out))
    print(f"{season} cut {k}: {len(te):,} test stints, {time.time() - t0:.0f}s", flush=True)
    return out


def run(workers: int = 4):
    load()
    tasks = [(s, k) for s in [*TUNE_SEASONS, *EVAL_SEASONS] for k in range(N_CUTS)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run_task, *zip(*tasks, strict=True)))


if __name__ == "__main__":
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == "one":
        r = run_task(int(sys.argv[2]), int(sys.argv[3]))
        base = r["sse"]["baseline"].sum() / r["w"].sum()
        for k, v in sorted(r["sse"].items(), key=lambda kv: kv[1].sum()):
            print(f"{base - v.sum() / r['w'].sum():8.2f}  {k}")
