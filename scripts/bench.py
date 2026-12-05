"""Latency, 10k-bond batch throughput, and memory benchmark script."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from valuation.conventions import DayCount, settlement_date, year_fraction
from valuation.features import FEATURE_COLUMNS
from valuation.pipeline import collect_environment_info
from valuation.synthetic import SimulatorConfig, simulate_market
from valuation.valuer import Valuer


def _process_peak_memory_mb() -> float:
    """Query OS process peak resident set size (MB) without allocation-tracing slowdown."""
    if platform.system() == "Windows":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            windll.kernel32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_ulong,
            ]
            handle = windll.kernel32.GetCurrentProcess()
            if windll.kernel32.K32GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return round(float(counters.PeakWorkingSetSize) / (1024.0**2), 2)
    else:
        import resource

        getrusage_fn = getattr(resource, "getrusage", None)
        rusage_self = getattr(resource, "RUSAGE_SELF", None)
        if getrusage_fn is not None and rusage_self is not None:
            usage = getrusage_fn(rusage_self)
            return round(float(usage.ru_maxrss) / 1024.0, 2)
    return 0.0


def run_benchmark(out_path: Path = Path("artifacts/bench.json"), seed: int = 42) -> dict[str, Any]:
    """Benchmark training time, single-bond p50/p95/p99, 10k-bond batch throughput, and memory."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = simulate_market(SimulatorConfig(seed=seed))
    valuer = Valuer(alpha=0.10, seed=seed, n_estimators=130)

    t0 = time.perf_counter()
    valuer.fit(
        ds.trades,
        ds.bonds,
        ds.curves,
        train_end_date=ds.train_end_date,
        cal_start_date=ds.cal_start_date,
        cal_end_date=ds.cal_end_date,
    )
    train_time_sec = time.perf_counter() - t0

    as_of = ds.business_days[-1]
    bond_list = list(ds.bonds.values())

    # Warm-up and measure 300 single-bond valuations
    _ = valuer.value(bond_list[0], as_of)
    lat_ms: list[float] = []
    for i in range(300):
        b = bond_list[i % len(bond_list)]
        ts = time.perf_counter()
        _ = valuer.value(b, as_of)
        lat_ms.append((time.perf_counter() - ts) * 1000.0)

    # Batch 10,000 bonds: build feature batch and price all 10,000
    n_batch = 10_000
    batch_bonds = [bond_list[i % len(bond_list)] for i in range(n_batch)]
    settle_d = settlement_date(as_of, settle_days=2)
    curve = ds.curves[as_of]
    t_batch_start = time.perf_counter()
    rows = [valuer.feature_store_.build_row(b, as_of, settle_date=settle_d) for b in batch_bonds]
    feat_df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    rf_arr = np.array(
        [
            curve.rate(year_fraction(settle_d, b.maturity_date, DayCount.ACT_365F))
            for b in batch_bonds
        ],
        dtype=np.float64,
    )
    _ = valuer.value_feature_batch(
        batch_bonds,
        [as_of] * n_batch,
        [settle_d] * n_batch,
        rf_arr,
        feat_df,
    )
    batch_sec = time.perf_counter() - t_batch_start

    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    bench: dict[str, Any] = {
        "seed": seed,
        "environment": collect_environment_info(),
        "train_time_sec": round(train_time_sec, 3),
        "single_bond_latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
            "n_samples": len(lat_ms),
        },
        "batch_10k": {
            "n_bonds": n_batch,
            "elapsed_sec": round(batch_sec, 3),
            "throughput_bonds_per_sec": round(float(n_batch / max(batch_sec, 1e-9)), 1),
        },
        "peak_memory_mb": _process_peak_memory_mb(),
    }
    out_path.write_text(json.dumps(bench, sort_keys=True, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(bench, indent=2))
    return bench


if __name__ == "__main__":
    run_benchmark()
