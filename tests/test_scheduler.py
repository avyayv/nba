"""The nightly scheduler refits once a year, so a season's past ratings stay fixed."""

import datetime as dt
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "scheduler", Path(__file__).parents[1] / "deploy" / "scheduler.py"
)
scheduler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scheduler)


def test_refits_only_when_the_model_predates_the_last_october_first(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    assert scheduler.needs_refit(dt.date(2026, 11, 27))  # no model yet

    models = tmp_path / "models"
    models.mkdir()
    (models / "model.json").write_text(json.dumps({"fitted": "2026-10-01T07:00:00+00:00"}))
    for day in (dt.date(2026, 10, 2), dt.date(2027, 3, 1), dt.date(2027, 9, 30)):
        assert not scheduler.needs_refit(day), day
    assert scheduler.needs_refit(dt.date(2027, 10, 1))
    # A missed October 1 (server down) is caught up the next night.
    assert scheduler.needs_refit(dt.date(2027, 10, 9))
