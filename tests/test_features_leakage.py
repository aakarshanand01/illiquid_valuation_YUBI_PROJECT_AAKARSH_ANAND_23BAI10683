"""Strict temporal leakage tests for causal feature construction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from valuation.features import build_feature_table, enrich_trades_with_spreads
from valuation.synthetic import SimulatorConfig, simulate_market


def test_shuffling_future_trades_does_not_change_past_features() -> None:
    ds = simulate_market(SimulatorConfig(seed=11, n_bonds=150, n_issuers=20, n_days=90))
    cutoff = ds.business_days[45]

    records_orig = enrich_trades_with_spreads(ds.trades, ds.bonds, ds.curves)
    df_orig, y_orig, _ = build_feature_table(records_orig)

    # Corrupt and shuffle all trades at or after `cutoff`
    rng = np.random.default_rng(999)
    mutated_trades = []
    future_prices = [t.clean_price for t in ds.trades if t.trade_date >= cutoff]
    rng.shuffle(future_prices)
    f_idx = 0
    for t in ds.trades:
        if t.trade_date >= cutoff:
            mutated_trades.append(
                replace(
                    t,
                    clean_price=max(40.0, future_prices[f_idx] + float(rng.normal(0.0, 12.0))),
                    volume=t.volume * 3.0,
                )
            )
            f_idx += 1
        else:
            mutated_trades.append(t)

    records_mut = enrich_trades_with_spreads(mutated_trades, ds.bonds, ds.curves)
    df_mut, y_mut, _ = build_feature_table(records_mut)

    past_mask = np.array([r.trade.trade_date <= cutoff for r in records_orig])
    # Note: trades strictly on `cutoff` also use ONLY trades `< cutoff`, so <= cutoff must match!
    pd.testing.assert_frame_equal(
        df_orig.loc[past_mask].reset_index(drop=True),
        df_mut.loc[past_mask].reset_index(drop=True),
        check_exact=True,
    )
    strict_past = np.array([r.trade.trade_date < cutoff for r in records_orig])
    np.testing.assert_array_equal(y_orig[strict_past], y_mut[strict_past])
