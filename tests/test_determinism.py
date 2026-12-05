"""Tests verifying byte-identical metrics.json determinism for identical seeds."""

from __future__ import annotations

import hashlib
from pathlib import Path

from valuation.pipeline import run_full_pipeline


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_byte_identical_metrics_json_for_same_seed(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    d3 = tmp_path / "run3"

    ov = {"n_bonds": 300, "n_issuers": 30, "n_days": 140}
    run_full_pipeline(
        seeds=(77,), out_dir=d1, max_workers=1, include_stress=False, config_overrides=ov
    )
    run_full_pipeline(
        seeds=(77,), out_dir=d2, max_workers=1, include_stress=False, config_overrides=ov
    )
    run_full_pipeline(
        seeds=(78,), out_dir=d3, max_workers=1, include_stress=False, config_overrides=ov
    )

    h1 = _sha256(d1 / "metrics.json")
    h2 = _sha256(d2 / "metrics.json")
    h3 = _sha256(d3 / "metrics.json")

    assert h1 == h2
    assert h1 != h3
