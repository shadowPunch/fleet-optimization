from __future__ import annotations

import json
from datetime import time

import polars as pl
import pytest

from dispatch_eval.studies.dashboard import _percent_intervals, build_dashboard, render_dashboard


def test_dashboard_embeds_results_as_json(tmp_path):
    eda = tmp_path / "eda"
    eda.mkdir()
    pl.DataFrame({"slot": [time(12, 0)], "mean_requests": [10.0], "min_requests": [8],
                  "max_requests": [12]}).write_parquet(eda / "demand_by_slot.parquet")
    pl.DataFrame({"hour": [12], "trips": [5], "mean_wait_s": [190.0], "mean_approach_s": [130.0],
                  "mean_boarding_s": [60.0]}).write_parquet(eda / "wait_components_by_hour.parquet")
    (eda / "summary.json").write_text(json.dumps({"trips": 5}))
    (tmp_path / "nyc_validation.json").write_text(json.dumps({
        "wait_ks_distance": 0.03, "hour_of_day_cosine": 0.98, "quantiles": [],
        "calibration_grid": [],
    }))
    (tmp_path / "nyc_study_tight.json").write_text(json.dumps({"fleet_size": 4000, "note": "</script>"}))

    snapshot = tmp_path / "results.json"
    html = build_dashboard(tmp_path, tmp_path / "out.html", snapshot=snapshot).read_text()
    reproduced = render_dashboard(json.loads(snapshot.read_text()), tmp_path / "reproduced.html")
    assert reproduced.read_text() == html

    payload = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    assert data["validation"]["wait_ks_distance"] == 0.03
    assert data["eda"]["demand"][0]["slot"] == "12:00"
    assert list(data["studies"]) == ["tight"]
    assert data["studies"]["tight"]["note"] == "</script>"
    assert "</script>\"" not in payload  # embedded strings can't close the script tag


def test_percent_intervals_pair_draws_after_averaging_replications(tmp_path):
    path = tmp_path / "cells.parquet"
    pl.DataFrame({
        "bootstrap_draw": [0, 0, 1, 1] * 2,
        "policy": ["greedy"] * 4 + ["lookahead_rebalance"] * 4,
        "mean_wait_seconds": [60, 140, 180, 220, 80, 100, 80, 120],
    }).write_parquet(path)

    intervals = _percent_intervals(path)

    assert intervals["greedy"] == [0, 0]
    assert intervals["lookahead_rebalance"] == pytest.approx([11, 49])
