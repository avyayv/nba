"""Per-game Brier for one on/off variant, then paired comparisons across variants.

    cd research/avpm-kalshi/<variant> && ../../../.venv/bin/python ../score.py one
    .venv/bin/python research/avpm-kalshi/score.py compare fade ar fade2000

Models scored on the matched Kalshi/Polymarket panel (games from 2026-02-06):
  pregame     logistic pregame forecast (available-predictions.csv "model") vs the
              Kalshi price five minutes before tip
  production  the production win-probability formula with the available-rotation AvPM
              difference, at every matched in-game minute
  locked      the locked market-free candidate (inferred-five "revealed_starters")
  challenger  the rotation-turnover challenger ("rotation_form_interaction")
In-game losses are averaged within each game first, so each game weighs one.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path("/Users/avyay/code/side-projects/nba-analytics/data")


def one():
    import live_basketball_replay as live
    from rotation_turnover import features
    from repeat_matchups import possession_panel

    from nba.algorithms.winprob import win_prob

    out = Path("output")
    market = pd.read_csv(out / "before-final-five.csv.gz", dtype={"id": str})
    avail = pd.read_csv(out / "available-predictions.csv", dtype={"id": str})

    # ---- pregame, both venues quoted
    q = pd.read_csv(out / "quotes-2026-02-06-2026-11-27.csv", dtype={"id": str})
    pre = avail[["id", "won", "model"]].merge(q[["id", "kalshi", "poly"]], on="id")
    pre = pre.dropna(subset=["kalshi", "poly"])
    pre_loss = pd.DataFrame(
        {
            "pregame": (pre.model - pre.won) ** 2,
            "pregame_kalshi": (pre.kalshi - pre.won) ** 2,
            "pregame_poly": (pre.poly - pre.won) ** 2,
        }
    ).set_index(pre.id)

    # ---- in-game
    x, cols = possession_panel(DATA)
    x = x.merge(features(DATA), how="left", on="id", validate="many_to_one")
    x["shift"] *= x.home
    x["form_churn"] = x.form * x.churn
    tr = x[x.date < live.SPLIT]
    te = x[x.date >= live.SPLIT].copy()
    locked = ["lead" if k == "corrected_lead" else k for k in cols]
    te["locked"], _ = live.predict(tr, te, locked)
    te["challenger"], _ = live.predict(tr, te, cols + ["shift", "form_churn"])
    te = te.merge(avail[["id", "available_avpm"]], on="id", validate="many_to_one")
    margin = te.lead * te.home
    left = te.home**2 * 2880
    te["production"] = [
        win_prob(m, s, d) for m, s, d in zip(margin, left, te.available_avpm, strict=True)
    ]
    te = te.merge(
        market[["id", "epoch", "kalshi", "polymarket", "pregame_rotation"]],
        on=["id", "epoch"],
        validate="one_to_one",
    )
    assert len(te) == len(market)
    cols_ = ["production", "locked", "challenger", "kalshi", "polymarket", "pregame_rotation"]
    game = te[cols_].sub(te.won, axis=0).pow(2).groupby(te.id).mean()
    game = game.rename(columns={"kalshi": "ingame_kalshi", "polymarket": "ingame_poly"})
    game.join(pre_loss, how="outer").to_csv("losses.csv")
    print(game.mean().round(6).to_dict())
    print(pre_loss.mean().round(6).to_dict(), len(pre_loss))


def boot(v, n=4000):
    v = np.asarray(v)
    m = np.random.default_rng(42).choice(v, (n, len(v))).mean(1)
    return v.mean(), *np.quantile(m, [0.025, 0.975])


def compare(variants):
    L = {v: pd.read_csv(HERE / v / "losses.csv", dtype={"id": str}).set_index("id") for v in variants}
    base = variants[0]
    for model, kal in [
        ("pregame", "pregame_kalshi"),
        ("production", "ingame_kalshi"),
        ("locked", "ingame_kalshi"),
        ("challenger", "ingame_kalshi"),
    ]:
        print(f"\n### {model}")
        print("| variant | games | Brier | minus Kalshi (95% CI) | minus baseline (95% CI) |")
        print("|---|---|---|---|---|")
        for v in variants:
            d = L[v][[model, kal]].dropna()
            k = boot(d[model] - d[kal])
            b = L[base][model].reindex(d.index)
            c = boot(d[model] - b)
            print(
                f"| {v} | {len(d)} | {d[model].mean():.6f} | {k[0]:+.6f} ({k[1]:+.6f}, {k[2]:+.6f}) "
                f"| {c[0]:+.6f} ({c[1]:+.6f}, {c[2]:+.6f}) |"
            )
        print(f"| Kalshi | | {L[base][kal].dropna().mean():.6f} | | |")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one()
    else:
        compare(sys.argv[2:])
