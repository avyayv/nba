"""On/off RAPM with a career + AR(1) season prior, as of a date (research only).

theta[p, s] ~ N(0, (career * 11' + rho ** |s - s'|) / alpha) over each player's seasons,
separately for offense and defense; season intercepts and home are unpenalized; stints
are weighted by possessions only (no fading). A player with no stints yet in the
as-of season gets his conditional mean given his fitted earlier seasons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

OFF = [f"off_{i}" for i in range(5)]
DEF = [f"def_{i}" for i in range(5)]


def season_of(date: np.datetime64) -> int:
    d = pd.Timestamp(date)
    return d.year + 1 if d.month >= 8 else d.year


def ar_onoff(
    stints: pd.DataFrame,
    date,
    alpha: float = 4000,
    career: float = 0.5,
    rho: float = 0.8,
    window: int = 6,
) -> pd.DataFrame:
    """``stints``: season, game_date, off_home, poss, pts, off_0..4, def_0..4.
    Uses stints strictly before ``date`` from the ``window`` seasons before the as-of
    season plus the as-of season so far. Returns onoff_o, onoff_d by player_id."""
    S = season_of(date)
    gd = pd.to_datetime(stints["game_date"]).to_numpy()
    s = stints["season"].to_numpy()
    use = (s >= S - window) & (s <= S) & (gd < np.datetime64(pd.Timestamp(date)))
    tr = stints[use]
    seasons = tr["season"].to_numpy()
    off, dfn = tr[OFF].to_numpy(), tr[DEF].to_numpy()
    pid = np.concatenate([off.ravel(), dfn.ravel()])
    sea = np.tile(np.repeat(seasons, 5), 2)
    ps = pd.DataFrame({"p": pid, "s": sea}).drop_duplicates().sort_values(["p", "s"])
    ps = ps.reset_index(drop=True)
    nps = len(ps)
    key = pd.Series(np.arange(nps), index=pd.MultiIndex.from_frame(ps))

    def idx(m):
        return key.reindex(
            pd.MultiIndex.from_arrays([m.ravel(), np.repeat(seasons, 5)])
        ).to_numpy().reshape(m.shape)

    fe = np.sort(np.unique(seasons))
    nU = len(fe) + 1
    n = len(tr)
    rows = np.repeat(np.arange(n), 12)
    cols = np.column_stack(
        [np.searchsorted(fe, seasons), np.full(n, nU - 1), nU + idx(off), nU + nps + idx(dfn)]
    ).ravel()
    vals = np.column_stack(
        [np.ones(n), tr["off_home"].to_numpy(float), np.ones((n, 10))]
    ).ravel()
    X = sp.csr_matrix((vals, (rows, cols)), shape=(n, nU + 2 * nps))
    poss = tr["poss"].to_numpy(float)
    y = 100 * tr["pts"].to_numpy(float) / poss
    XtW = X.T.multiply(poss).tocsr()
    G, b = (XtW @ X).toarray(), XtW @ y

    Guu, Gup, Gpp = G[:nU, :nU], G[:nU, nU:], G[nU:, nU:]
    M = np.linalg.solve(Guu, Gup)
    A = Gpp - Gup.T @ M
    t = b[nU:] - M.T @ b[:nU]

    def cov(ss):
        d = np.abs(ss[:, None] - ss[None, :]).astype(float)
        return career + rho**d

    players, start = np.unique(ps["p"].to_numpy(), return_index=True)
    end = np.append(start[1:], nps)
    ps_s = ps["s"].to_numpy()
    cache, krig = {}, {}
    for p, a, e in zip(players, start, end, strict=True):
        ss = ps_s[a:e]
        k = tuple(ss - S)
        if k not in cache:
            K = cov(ss)
            kw = None
            if ss[-1] != S:
                kw = np.linalg.solve(K, cov(np.append(ss, S))[:-1, -1])
            cache[k] = (alpha * np.linalg.inv(K), kw)
        P, kw = cache[k]
        ii = np.arange(a, e)
        for o in (0, nps):
            A[np.ix_(ii + o, ii + o)] += P
        if kw is not None:
            krig[p] = (ii, kw)
    beta = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A, check_finite=False), t)
    th_o, th_d = beta[:nps], beta[nps:]
    cur = ps_s == S
    o = dict(zip(ps["p"].to_numpy()[cur], th_o[cur], strict=True))
    d = dict(zip(ps["p"].to_numpy()[cur], th_d[cur], strict=True))
    for p, (ii, kw) in krig.items():
        o[p] = float(kw @ th_o[ii])
        d[p] = float(kw @ th_d[ii])
    out = pd.DataFrame({"onoff_o": pd.Series(o), "onoff_d": -pd.Series(d)})
    out.index.name = "player_id"
    return out
