"""Tables for research/career-season-rapm.md from the cached task results.

    uv run python research/career_season_report.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import career_season_rapm as M  # noqa: E402

rng = np.random.default_rng(0)
B = 500

tasks = {}
for path in sorted(M.OUT.glob("task_*.pkl")):
    r = pickle.loads(path.read_bytes())
    extra = M.OUT / "extra" / path.name
    if extra.exists():
        e = pickle.loads(extra.read_bytes())
        r["sse"].update(e["sse"])
        r["ratings"].update(e["ratings"])
        r.setdefault("last_season", {}).update(e.get("last_season", {}))
    tasks[(r["season"], r["k"])] = r
names = sorted(set.intersection(*(set(t["sse"]) for t in tasks.values())))


def stack(seasons, ks=range(M.N_CUTS)):
    sel = [tasks[(s, k)] for s in seasons for k in ks if (s, k) in tasks]
    w = np.concatenate([t["w"] for t in sel])
    sse = {n: np.concatenate([t["sse"][n] for t in sel]) for n in names}
    return w, sse


def gain(w, sse, n):
    return (sse["baseline"].sum() - sse[n].sum()) / w.sum()


# ---- tuning: best config per family on 2009-10 .. 2012-13
w_tune, sse_tune = stack(M.TUNE_SEASONS)


def best(pred):
    cands = [n for n in names if n != "baseline" and pred(n)]
    return max(cands, key=lambda n: gain(w_tune, sse_tune, n))


rows = {
    "AvPM today: one rating, games fade (365-day half-life), alpha 1259": "pooled_single h=365 a=1259",
    "same, alpha re-tuned": best(lambda n: n.startswith("pooled_single")),
    "one rating, fading, season intercepts (decay + alpha tuned)": best(
        lambda n: n.startswith("pooled ")
    ),
    "per-season RAPM": best(lambda n: n.startswith("season ")),
    "career + season, 4x ratio (lineups_ml)": best(
        lambda n: n.startswith("career h=inf") and n.endswith("r=4")
    ),
    "career + season (ratio tuned)": best(lambda n: n.startswith("career h=inf")),
    "career + season + 365-day fade": best(lambda n: n.startswith("career h=365")),
    "random walk across seasons": best(lambda n: n.startswith("rw ")),
    "career + AR(1) deviation": best(lambda n: n.startswith("ar h=inf")),
    "career + AR(1) deviation + 365-day fade": best(lambda n: n.startswith("ar h=365")),
}
if any(n.startswith("career h=730") for n in names):
    rows["career + season + 730-day fade"] = best(lambda n: n.startswith("career h=730"))
    rows["career + AR(1) deviation + 730-day fade"] = best(lambda n: n.startswith("ar h=730"))

w, sse = stack(M.EVAL_SEASONS)
games_n = len(w)
boot = rng.integers(0, games_n, (B, games_n))
W = w.sum()


def ci_gain(n, ref="baseline"):
    d = (sse[ref] - sse[n])[boot].sum(1) / w[boot].sum(1)
    return (sse[ref].sum() - sse[n].sum()) / W, *np.percentile(d, [2.5, 97.5])


print(f"Eval: seasons {M.EVAL_SEASONS.start}-{M.EVAL_SEASONS.stop - 1} (end year), "
      f"{games_n:,} games, {W:,.0f} possessions; baseline MSE {sse['baseline'].sum() / W:.1f}\n")
print("| Model | config (picked on 2010-13) | MSE gain over season mean | 95% CI | vs AvPM today | 95% CI |")
print("|---|---|---|---|---|---|")
today = rows["AvPM today: one rating, games fade (365-day half-life), alpha 1259"]
for label, n in rows.items():
    g, lo, hi = ci_gain(n)
    d, dlo, dhi = ci_gain(n, today)
    print(f"| {label} | `{n}` | {g:.2f} | {lo:.2f} to {hi:.2f} | {d:+.2f} | {dlo:+.2f} to {dhi:+.2f} |")

print("\nPaired differences:")
pairs = [
    ("career + season (ratio tuned)", "one rating, fading, season intercepts (decay + alpha tuned)"),
    ("career + season + 365-day fade", "one rating, fading, season intercepts (decay + alpha tuned)"),
    ("career + AR(1) deviation", "one rating, fading, season intercepts (decay + alpha tuned)"),
    ("career + AR(1) deviation + 365-day fade", "one rating, fading, season intercepts (decay + alpha tuned)"),
    ("career + season (ratio tuned)", "per-season RAPM"),
    ("career + AR(1) deviation + 365-day fade", "career + season + 365-day fade"),
    ("one rating, fading, season intercepts (decay + alpha tuned)", "same, alpha re-tuned"),
]
for a, b in pairs:
    d, lo, hi = ci_gain(rows[a], rows[b])
    print(f"- {a} vs {b}: {d:+.2f} ({lo:+.2f} to {hi:+.2f})")

print("\nBest in each family if tuned on the eval seasons themselves (optimistic):")
for fam in ["pooled_single", "pooled ", "season ", "career h=inf", "career h=365", "career h=730", "rw ", "ar h=inf", "ar h=365", "ar h=730"]:
    if not any(n.startswith(fam) for n in names):
        continue
    cands = [n for n in names if n.startswith(fam)]
    n = max(cands, key=lambda n: gain(w, sse, n))
    print(f"- {fam.strip()}: `{n}` {gain(w, sse, n):.2f}")

print("\nGain over season mean by block of the season (eval seasons):")
show = [today, rows["one rating, fading, season intercepts (decay + alpha tuned)"],
        rows["per-season RAPM"], rows["career + season (ratio tuned)"],
        rows["career + season + 365-day fade"], rows["career + AR(1) deviation + 365-day fade"]]
print("| block | " + " | ".join(f"`{n}`" for n in show) + " |")
print("|---" * (len(show) + 1) + "|")
for k in range(M.N_CUTS):
    wk, sk = stack(M.EVAL_SEASONS, [k])
    print(f"| {k + 1} of {M.N_CUTS} | " + " | ".join(f"{gain(wk, sk, n):.2f}" for n in show) + " |")

print("\nBy season, gain over AvPM today:")
print("| season | " + " | ".join(f"`{n}`" for n in show[1:]) + " |")
print("|---" * len(show) + "|")
for s in M.EVAL_SEASONS:
    ws, ss = stack([s])
    print(f"| {s} | " + " | ".join(
        f"{(ss[today].sum() - ss[n].sum()) / ws.sum():+.2f}" for n in show[1:]) + " |")

# ---- stability of the season-opening rating
df = M.load()
long = pd.concat([
    pd.DataFrame({"season": df["season"], "p": df[c], "poss": df["poss"]}) for c in M.OFF + M.DEF
])
poss = long.groupby(["p", "season"])["poss"].sum()


def stability(kind):
    print("| model | corr(total) | corr(off) | corr(def) | mean abs change (total) | rating SD |")
    print("|---|---|---|---|---|---|")
    for label, n in rows.items():
        recs = []
        for s in M.EVAL_SEASONS:
            if (s, 0) not in tasks or (s + 1, 0) not in tasks:
                continue
            src = lambda t: t.get(kind, {}).get(n) or t["ratings"][n]  # noqa: E731
            o1, d1 = src(tasks[(s, 0)])
            o2, d2 = src(tasks[(s + 1, 0)])
            a = pd.DataFrame({"o1": o1, "d1": d1}).join(
                pd.DataFrame({"o2": o2, "d2": d2}), how="inner"
            )
            p1 = poss.reindex(pd.MultiIndex.from_arrays([a.index, np.full(len(a), s - 1)]))
            p2 = poss.reindex(pd.MultiIndex.from_arrays([a.index, np.full(len(a), s)]))
            keep = (np.nan_to_num(p1.to_numpy()) >= 2000) & (np.nan_to_num(p2.to_numpy()) >= 2000)
            recs.append(a[keep])
        a = pd.concat(recs).dropna()
        t1, t2 = a["o1"] + a["d1"], a["o2"] + a["d2"]
        if t1.std() < 1e-6:
            print(f"| {label} | n/a (opening rating is 0 for everyone) | | | | |")
            continue
        print(
            f"| {label} | {np.corrcoef(t1, t2)[0, 1]:.3f} | {np.corrcoef(a['o1'], a['o2'])[0, 1]:.3f} "
            f"| {np.corrcoef(a['d1'], a['d2'])[0, 1]:.3f} | {np.abs(t2 - t1).mean():.2f} "
            f"| {t1.std():.2f} |"
        )
    print(f"({len(a):,} player pairs)")


print("\nSeason-opening rating (forecast for the new season), year over year; players with "
      "2,000+ possessions in both of the seasons just completed:")
stability("ratings")
print("\nRating fit for the season just completed, year over year (same players):")
stability("last_season")
