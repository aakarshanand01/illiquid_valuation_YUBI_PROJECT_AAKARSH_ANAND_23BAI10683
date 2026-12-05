"""Render SUBMISSION.md strictly under 800 words from artifacts/metrics.json and bench.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Template


def render_submission(
    metrics_path: Path = Path("artifacts/metrics.json"),
    bench_path: Path = Path("artifacts/bench.json"),
    template_path: Path = Path("scripts/submission_template.md.j2"),
    out_path: Path = Path("SUBMISSION.md"),
) -> str:
    """Populate the 8-section SUBMISSION.md template and assert word count < 800."""
    m: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
    b: dict[str, Any] = json.loads(bench_path.read_text(encoding="utf-8"))
    tmpl = Template(template_path.read_text(encoding="utf-8"))

    rendered = tmpl.render(
        env=m["environment"],
        ds=m["dataset_summary"],
        base=m["baselines"],
        imp=m["improvements"],
        asweep=m["alpha_sweep"],
        ood_rate=m["ood_flag_rate"]["mean"],
        rb=m["stress_scenarios"]["regime_shift_150bps"]["regime_breakdown"],
        bench=b,
    )
    words = len(rendered.split())
    out_path.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Rendered {out_path} ({words} words)")
    if words >= 800:
        raise SystemExit(f"ERROR: SUBMISSION.md has {words} words (limit < 800)")
    return rendered


if __name__ == "__main__":
    render_submission()
