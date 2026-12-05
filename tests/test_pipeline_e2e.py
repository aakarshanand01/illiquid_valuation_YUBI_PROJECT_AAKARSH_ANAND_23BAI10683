"""End-to-end integration test for CLI, report.html, predictions.csv, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

from valuation.cli import main as cli_main
from valuation.pipeline import run_full_pipeline


def test_pipeline_outputs_and_cli_value(tmp_path: Path, capsys: object) -> None:
    out_dir = tmp_path / "artifacts"
    ov = {"n_bonds": 300, "n_issuers": 30, "n_days": 140}
    metrics = run_full_pipeline(
        seeds=(99,), out_dir=out_dir, max_workers=1, include_stress=False, config_overrides=ov
    )

    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "report.html").exists()
    assert (out_dir / "predictions.csv").exists()

    loaded = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["seeds"] == [99]
    assert loaded["baselines"]["mondrian_cqr"]["spread_picp"]["mean"] >= 0.85
    assert "reliability_curve" in metrics

    html = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "Reliability Diagram" in html
    assert "data:image/png;base64," in html

    rc = cli_main(["value", "--isin", "SYN000123", "--as-of", "2025-06-30", "--seed", "99"])
    assert rc == 0
