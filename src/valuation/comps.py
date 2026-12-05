"""Kernel-weighted comparables (matrix pricing) baseline and Gaussian interval model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

from valuation.synthetic import RATING_BASE_SPREAD_BPS


@dataclass
class CompsBaseline:
    """Matrix-pricing comparables baseline using peer kernel spread + issuer residual."""

    residual_std_by_rating: dict[int, float] = field(default_factory=dict)
    pooled_std_bps: float = 35.0
    issuer_shrinkage: float = 0.5

    def predict_point(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """Predict spread in bps from causal peer-comparable and market features."""
        n = len(features)
        r_ord = np.clip(
            features["rating_ordinal"].to_numpy(dtype=np.float64, na_value=3.0),
            0.0,
            5.0,
        ).astype(int)
        base_table = np.array(RATING_BASE_SPREAD_BPS, dtype=np.float64)
        fallback = base_table[r_ord] + features["market_spread_factor_bps"].to_numpy(
            dtype=np.float64, na_value=0.0
        )

        peer_comp = features["peer_comp_spread_bps"].to_numpy(dtype=np.float64)
        peer_rat = features["peer_rating_spread_bps"].to_numpy(dtype=np.float64)
        pred = np.where(np.isnan(peer_comp), peer_rat, peer_comp)
        pred = np.where(np.isnan(pred), fallback, pred)

        # Blend in issuer residual when available (shrunk for stability)
        iss_res = features["issuer_residual_bps"].to_numpy(dtype=np.float64)
        has_iss = ~np.isnan(iss_res)
        pred = np.where(has_iss, 0.75 * pred + 0.25 * (base_table[r_ord] + iss_res), pred)

        # Light blend with bond's own EWMA spread when recent (< 20d)
        ewma_s = features["ewma_bond_spread_bps"].to_numpy(dtype=np.float64)
        stale = features["staleness_days"].to_numpy(dtype=np.float64)
        w_own = np.where(
            (~np.isnan(ewma_s)) & (~np.isnan(stale)),
            0.35 * np.exp(-np.nan_to_num(stale, nan=999.0) / 15.0),
            0.0,
        )
        pred = (1.0 - w_own) * pred + w_own * np.nan_to_num(ewma_s, nan=0.0)
        return np.asarray(pred, dtype=np.float64).reshape(n)

    def fit(self, features: pd.DataFrame, targets: NDArray[np.float64]) -> CompsBaseline:
        """Estimate per-rating Gaussian residual scales on training residuals."""
        preds = self.predict_point(features)
        resid = targets - preds
        self.pooled_std_bps = float(max(5.0, np.std(resid)))
        r_ord = features["rating_ordinal"].to_numpy(dtype=np.float64, na_value=3.0).astype(int)
        self.residual_std_by_rating = {}
        for r in range(6):
            mask = r_ord == r
            if int(np.sum(mask)) >= 20:
                self.residual_std_by_rating[r] = float(max(5.0, np.std(resid[mask])))
            else:
                self.residual_std_by_rating[r] = self.pooled_std_bps
        return self

    def predict_interval(
        self,
        features: pd.DataFrame,
        alpha: float = 0.10,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return `(q_lo, point, q_hi)` using parametric Gaussian residual intervals."""
        point = self.predict_point(features)
        z = float(norm.ppf(1.0 - alpha / 2.0))
        r_ord = np.clip(
            features["rating_ordinal"].to_numpy(dtype=np.float64, na_value=3.0),
            0.0,
            5.0,
        ).astype(int)
        sigmas = np.array(
            [self.residual_std_by_rating.get(int(r), self.pooled_std_bps) for r in r_ord],
            dtype=np.float64,
        )
        return point - z * sigmas, point, point + z * sigmas
