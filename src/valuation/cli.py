"""Command-line interface for valuation pipeline, single-bond pricing, and benchmarking."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from valuation.pipeline import DEFAULT_SEEDS, run_full_pipeline
from valuation.synthetic import BENCHMARK_TENORS, SimulatorConfig, simulate_market
from valuation.valuer import Valuer


def _save_dry_sanity_plots(seed: int, out_dir: Path) -> None:
    """Run curve & market simulator sanity check and save diagnostic plots to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = simulate_market(SimulatorConfig(seed=seed))
    assert ds.ground_truth is not None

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
    run_p.add_argument("--all", action="store_true", help="Run full 10-seed + stress evaluation")
    run_p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    run_p.add_argument("--workers", type=int, default=None)

    val_p = sub.add_parser("value", help="Value a single bond as of a date")
    val_p.add_argument("--isin", required=True, type=str)
    val_p.add_argument("--as-of", required=True, type=str)
    val_p.add_argument("--alpha", type=float, default=0.10)
    val_p.add_argument("--seed", type=int, default=42)

    sub.add_parser("bench", help="Run latency, throughput, and memory benchmark")

    args = parser.parse_args(argv)
    if args.command == "run":
        if args.dry:
            _save_dry_sanity_plots(seed=args.seed, out_dir=args.out_dir)
            return 0
        seeds = DEFAULT_SEEDS if args.all else (int(args.seed),)
        res = run_full_pipeline(seeds=seeds, out_dir=args.out_dir, max_workers=args.workers)
        m = res["baselines"]["mondrian_cqr"]
        print(
            f"Pipeline complete ({len(seeds)} seeds): "
            f"spread_mae={m['spread_mae']['mean']:.2f}bps, "
            f"price_mae={m['price_mae']['mean']:.3f}, "
            f"picp90={m['spread_picp']['mean']:.3f}, "
            f"mpiw90={m['spread_mpiw']['mean']:.1f}bps -> {args.out_dir / 'metrics.json'}"
        )
        return 0

    if args.command == "value":
        ds = simulate_market(SimulatorConfig(seed=args.seed))
        if args.isin not in ds.bonds:
            raise SystemExit(f"Unknown ISIN {args.isin!r} in simulated universe")
        valuer = Valuer(alpha=args.alpha, seed=args.seed, n_estimators=150).fit(
            ds.trades,
            ds.bonds,
            ds.curves,
            train_end_date=ds.train_end_date,
            cal_start_date=ds.cal_start_date,
            cal_end_date=ds.cal_end_date,
        )
        val = valuer.value(ds.bonds[args.isin], date.fromisoformat(args.as_of), alpha=args.alpha)
        print(
            json.dumps(
                {
                    "isin": val.isin,
                    "as_of": val.as_of.isoformat(),
                    "price": round(val.price, 4),
                    "price_lo": round(val.price_lo, 4),
                    "price_hi": round(val.price_hi, 4),
                    "yield_spread_bps": round(val.yield_spread_bps, 2),
                    "confidence_flag": val.confidence_flag,
                    "explanation": val.explanation,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "bench":
        from scripts.bench import run_benchmark

        run_benchmark()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
