"""Build the self-contained HTML dashboard from saved NYC study results."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from base64 import b64encode
from pathlib import Path

import polars as pl

from dispatch_eval.policies.registry import POLICY_LABELS
from dispatch_eval.studies.report import MIN_CURVE_RESPONSE, REGIME_ORDER, greedy_curve_response

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
PLACEHOLDER = "/*__DATA__*/null"


def _eda(eda_dir: Path) -> dict:
    demand = pl.read_parquet(eda_dir / "demand_by_slot.parquet")
    components = pl.read_parquet(eda_dir / "wait_components_by_hour.parquet")
    return {
        "summary": json.loads((eda_dir / "summary.json").read_text()),
        "demand": [
            {"slot": r["slot"].strftime("%H:%M"), "mean": r["mean_requests"],
             "min": r["min_requests"], "max": r["max_requests"]}
            for r in demand.iter_rows(named=True)
        ],
        "components": [
            {"hour": r["hour"], "trips": r["trips"], "wait": r["mean_wait_s"],
             "approach": r["mean_approach_s"], "boarding": r["mean_boarding_s"]}
            for r in components.iter_rows(named=True)
        ],
    }


def _percent_intervals(path: Path) -> dict[str, list[float]]:
    """Quantiles of per-draw percent gains, after averaging replications."""
    if not path.is_file():
        return {}
    means = (
        pl.scan_parquet(path)
        .group_by("policy", "bootstrap_draw")
        .agg(pl.col("mean_wait_seconds").mean().alias("wait"))
        .collect()
    )
    greedy = means.filter((pl.col("policy") == "greedy") & (pl.col("wait") > 0)).select(
        "bootstrap_draw", pl.col("wait").alias("reference_wait")
    )
    gains = (
        means.join(greedy, on="bootstrap_draw")
        .with_columns((100 * (1 - pl.col("wait") / pl.col("reference_wait"))).alias("gain"))
        .group_by("policy")
        .agg(
            pl.col("gain").quantile(0.025, interpolation="linear").alias("low"),
            pl.col("gain").quantile(0.975, interpolation="linear").alias("high"),
        )
    )
    return {policy: [low, high] for policy, low, high in gains.iter_rows()}


def _json_safe(value):
    """Represent unavailable numeric metrics as null in the embedded JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def dashboard_payload(results_dir: Path) -> dict:
    validation = json.loads((results_dir / "nyc_validation.json").read_text())
    studies = {
        regime: json.loads(path.read_text())
        for regime in REGIME_ORDER
        if (path := results_dir / f"nyc_study_{regime}.json").exists()
    }
    for regime, study in studies.items():
        study["cars_priceable"] = (
            "fleet_curve" in study and greedy_curve_response(study) >= MIN_CURVE_RESPONSE
        )
        study["percent_intervals"] = _percent_intervals(
            results_dir / f"nyc_study_{regime}.parquet"
        )
    return {
        "labels": POLICY_LABELS,
        "policy_order": list(POLICY_LABELS),
        "regime_order": REGIME_ORDER,
        "eda": _eda(results_dir / "eda"),
        "validation": {**validation, "grid": validation["calibration_grid"]},
        "studies": studies,
    }


def build_dashboard(results_dir: Path, output: Path, *, snapshot: Path | None = None) -> Path:
    payload = _json_safe(dashboard_payload(results_dir))
    if snapshot is not None:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return render_dashboard(payload, output)


def render_dashboard(data: dict, output: Path) -> Path:
    """Render from a published aggregate without raw study data or simulator runs."""
    template = TEMPLATE.read_text()
    if PLACEHOLDER not in template:
        raise ValueError(f"{TEMPLATE} has no {PLACEHOLDER} placeholder")
    payload = json.dumps(data, allow_nan=False)
    payload = payload.replace("<", "\\u003c")
    hero = TEMPLATE.with_name("dashboard_manhattan.jpg")
    hero_style = ""
    if hero.is_file():
        encoded = b64encode(hero.read_bytes()).decode("ascii")
        hero_style = f"--hero-image: url(data:image/jpeg;base64,{encoded})"
    profile_image = b64encode(TEMPLATE.with_name("dashboard_profile.jpg").read_bytes()).decode("ascii")
    page = (
        template.replace("/*__STYLES__*/", TEMPLATE.with_name("dashboard.css").read_text())
        .replace("/*__SCRIPT__*/", TEMPLATE.with_name("dashboard.js").read_text())
        .replace("/*__SPRITES__*/", TEMPLATE.with_name("dashboard_sprites.js").read_text())
        .replace("/*__WALKTHROUGH__*/", TEMPLATE.with_name("dashboard_walkthrough.js").read_text())
        .replace("/*__PROBLEM__*/", TEMPLATE.with_name("dashboard_problem.js").read_text())
        .replace("/*__HERO_STYLE__*/", hero_style)
        .replace("__PROFILE_IMAGE__", profile_image)
        .replace(PLACEHOLDER, payload)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page)
    return output


CHROME_NAMES = ("google-chrome", "chromium", "chromium-browser", "chrome")


def export_pdf(dashboard_html: Path, pdf: Path) -> Path:
    """Print the dashboard's default view to an A4 PDF with headless Chrome."""
    chrome = next((path for name in CHROME_NAMES if (path := shutil.which(name))), None)
    if chrome is None:
        raise RuntimeError(f"PDF export needs one of {CHROME_NAMES} on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "dashboard.html"
        page.write_bytes(dashboard_html.read_bytes())
        subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
             "--disable-background-networking", f"--user-data-dir={Path(tmp) / 'chrome'}",
             "--virtual-time-budget=10000", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf.resolve()}", page.as_uri()],
            check=True, capture_output=True,
        )
    return pdf
