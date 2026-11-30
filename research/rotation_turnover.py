"""Contrast projected minutes with the rotation that earned each club's recent results."""

import sys
from pathlib import Path

import duckdb
import live_basketball_replay as live
import pandas as pd
from competitive_strength import evaluate
from repeat_matchups import possession_panel


def features(data):
    with duckdb.connect(str(data / "nba.duckdb"), read_only=True) as db:
        boxes = db.sql("""select game_date,game_id,team,home,player_id,minutes from box
            where season>=2023 and season_type='regular' and minutes>0 order by game_date""").df()
    rotations = pd.read_csv(live.OUT / "rotations.csv.gz", dtype={"id": str})
    teams = {
        (g, t): dict(zip(v.pid, zip(v.share, v.avpm, strict=True), strict=True))
        for (g, t), v in rotations.groupby(["id", "team"])
    }
    histories = {}
    ratings = {}
    rows = []
    for _, slate in boxes.groupby("game_date", sort=True):
        changes = {}
        updates = {}
        for (gid, team, home), box in slate.groupby(["game_id", "team", "home"]):
            past = histories.get(team, {})
            proj = teams.get((gid, team))
            if proj is not None:
                # Departed players retain their last known (past) rating. No new box stats yet.
                quality = ratings | {p: a for p, (w, a) in proj.items()}
                updates.update({p: a for p, (w, a) in proj.items()})
                diff = {
                    p: proj.get(p, (0, 0))[0] - past.get(p, 0) for p in past.keys() | proj.keys()
                }
                shift = sum(w * quality.get(p, 0) for p, w in diff.items())
                churn = sum(abs(w) for w in diff.values()) / 10
                rows.append((gid, home, shift, churn))
            actual = dict(zip(box.player_id, 5 * box.minutes / box.minutes.sum(), strict=True))
            changes[team] = (
                {
                    p: 0.95 * past.get(p, 0) + 0.05 * actual.get(p, 0)
                    for p in past.keys() | actual.keys()
                }
                if past
                else actual
            )
        histories.update(changes)
        ratings.update(updates)
    t = pd.DataFrame(rows, columns=["id", "home", "shift", "churn"]).set_index(["id", "home"])
    h, a = t.xs(True, level="home"), t.xs(False, level="home")
    return pd.DataFrame(
        {"shift": h["shift"] - a["shift"], "churn": (h.churn + a.churn) / 2}
    ).reset_index()


def run(data):
    x, cols = possession_panel(data)
    x = x.merge(features(data), how="left", on="id", validate="many_to_one")
    assert x[["shift", "churn"]].notna().all().all()
    x["shift"] *= x.home
    x["form_churn"] = x.form * x.churn
    x["season_form"] = x.form * x.progress
    evaluate(
        x,
        {
            "possession": cols,
            "rotation_change": cols + ["shift"],
            "rotation_form_interaction": cols + ["shift", "form_churn"],
            "phase_control": cols + ["shift", "season_form"],
            "phase_and_churn": cols + ["shift", "season_form", "form_churn"],
        },
        "rotation-turnover",
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
