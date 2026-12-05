"""Command-line interface for valuation pipeline, single-bond pricing, and benchmarking."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from valuation.synthetic import BENCHMARK_TENORS, SimulatorConfig, simulate_market


def _save_dry_sanity_plots(seed: int, out_dir: Path) -> None:
    """Run curve & market simulator sanity check and save diagnostic plots to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = simulate_market(SimulatorConfig(seed=seed))
    assert ds.ground_truth is not None

    # Plot 1: Fitted NSS benchmark curves on first, mid, and last day
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    grid = np.linspace(0.25, 20.0, 120)
    for label, d in [
        ("Day 0", ds.business_days[0]),
        ("Mid", ds.business_days[len(ds.business_days) // 2]),
        ("End", ds.business_days[-1]),
    ]:
        ax.plot(grid, ds.curves[d].rates(grid) * 100.0, label=f"{label} ({d})")
    ax.set_title(f"Simulated NSS Benchmark Yield Curves (seed={seed})")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Yield (%)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "curve_fit_sanity.png")
    plt.close(fig)

    # Plot 2: Observed spread distribution by rating
    gt = ds.ground_truth
    fig2, ax2 = plt.subplots(figsize=(7, 4), dpi=140)
    ratings_order = ("AAA", "AA", "A", "BBB", "BB", "B")
    data = [
        gt.loc[gt["isin"].map(lambda x: ds.bonds[str(x)].rating) == r, "obs_spread_bps"].to_numpy()
        for r in ratings_order
    ]
    ax2.boxplot(data, tick_labels=list(ratings_order), showfliers=False)
    ax2.set_title(
        f"Simulated Observed Spreads by Rating (n_trades={len(ds.trades)}, seed={seed})"
    )
    ax2.set_ylabel("Observed Spread (bps)")
    ax2.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(out_dir / "sim_spread_sanity.png")
    plt.close(fig2)

    print(
        f"Dry run complete: seed={seed}, bonds={len(ds.bonds)}, trades={len(ds.trades)}, "
        f"tenors={BENCHMARK_TENORS.size}, plots saved to {out_dir}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="valuation.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run valuation pipeline or dry simulator check")
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--dry", action="store_true", help="Run simulator sanity check only")
    run_p.add_argument("--all", action="store_true", help="Run full multi-seed evaluation")
    run_p.add_argument("--out-dir", type=Path, default=Path("artifacts"))

    args = parser.parse_args(argv)
    if args.command == "run":
        if args.dry:
            _save_dry_sanity_plots(seed=args.seed, out_dir=args.out_dir)
            return 0
        print("Full pipeline will be enabled in Phase 6; use --dry for Phase 2.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
