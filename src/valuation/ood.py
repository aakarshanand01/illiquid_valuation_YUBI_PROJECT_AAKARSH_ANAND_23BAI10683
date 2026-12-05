"""Out-of-distribution (OOD) and low-confidence guard for fixed-income valuation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors

from valuation.features import FEATURE_COLUMNS

OOD_NUMERIC_COLS: tuple[str, ...] = (
    "rating_ordinal",
    "ttm_years",
    "coupon_rate",
    "log_amount_outstanding",
    "bond_age_years",
    "peer_spread_std_bps",
    "bid_ask_proxy_bps",
)


@dataclass
class OODDetector:
    """Detects out-of-distribution bonds via Mahalanobis + k-NN feature distance and width rules."""

    k_neighbors: int = 5
    distance_quantile: float = 0.995
    width_multiplier: float = 3.5
    medians_: NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=np.float64))
    stds_: NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=np.float64))
    mean_vec_: NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=np.float64))
    inv_cov_: NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=np.float64))
    nn_model_: NearestNeighbors | None = None
    knn_threshold_: float = 6.0
    mahal_threshold_: float = 6.0
    width_threshold_bps_: float = 250.0
    is_fitted_: bool = False

    def _transform(self, df: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Extract `OOD_NUMERIC_COLS`, compute missingness fraction, and standardize."""
        raw = df[list(OOD_NUMERIC_COLS)].to_numpy(dtype=np.float64)
        missing_frac = np.mean(np.isnan(raw), axis=1)
        filled = np.where(np.isnan(raw), self.medians_[None, :], raw)
        z = (filled - self.medians_[None, :]) / self.stds_[None, :]
        return z, missing_frac

    def fit(
        self,
        train_features: pd.DataFrame,
        cal_widths_bps: NDArray[np.float64] | None = None,
    ) -> OODDetector:
        """Fit distance thresholds strictly on training features and calibration interval widths."""
        if len(train_features) < 10:
            self.is_fitted_ = False
            self.width_threshold_bps_ = 250.0
            return self

        raw = train_features[list(OOD_NUMERIC_COLS)].to_numpy(dtype=np.float64)
        medians = np.nanmedian(raw, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        filled = np.where(np.isnan(raw), medians[None, :], raw)
        stds = np.std(filled, axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)

        self.medians_ = medians
        self.stds_ = stds
        z = (filled - medians[None, :]) / stds

        # Regularized Ledoit-Wolf precision matrix for Mahalanobis distance
        lw = LedoitWolf().fit(z)
        cov = lw.covariance_ + 1e-4 * np.eye(z.shape[1], dtype=np.float64)
        self.mean_vec_ = np.mean(z, axis=0)
        self.inv_cov_ = np.linalg.inv(cov)

        k = min(self.k_neighbors, len(z))
        if len(z) > 4000:
            sub_idx = np.linspace(0, len(z) - 1, 4000, dtype=int)
            z_ref = z[sub_idx]
        else:
            z_ref = z
        self.nn_model_ = NearestNeighbors(
            n_neighbors=min(k, len(z_ref)), metric="euclidean", algorithm="kd_tree"
        ).fit(z_ref)
        if len(z_ref) > k:
            nn_plus = NearestNeighbors(
                n_neighbors=min(k + 1, len(z_ref)), metric="euclidean", algorithm="kd_tree"
            ).fit(z_ref)
            dists_plus, _ = nn_plus.kneighbors(z_ref)
            knn_scores = np.mean(dists_plus[:, 1:], axis=1)
        else:
            dists, _ = self.nn_model_.kneighbors(z_ref)
            knn_scores = np.mean(dists, axis=1)
        mahal_scores = self._mahalanobis(z)

        self.knn_threshold_ = float(np.quantile(knn_scores, self.distance_quantile))
        self.mahal_threshold_ = float(np.quantile(mahal_scores, self.distance_quantile))

        if cal_widths_bps is not None and cal_widths_bps.size >= 10:
            med_w = float(np.median(cal_widths_bps))
            q99_w = float(np.quantile(cal_widths_bps, 0.995))
            self.width_threshold_bps_ = max(self.width_multiplier * med_w, q99_w, 120.0)
        else:
            self.width_threshold_bps_ = 250.0

        self.is_fitted_ = True
        return self

    def _mahalanobis(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        diff = z - self.mean_vec_[None, :]
        quad = np.einsum("ij,jk,ik->i", diff, self.inv_cov_, diff)
        return np.asarray(np.sqrt(np.maximum(quad, 0.0)), dtype=np.float64)

    def evaluate_batch(
        self,
        features: pd.DataFrame,
        interval_widths_bps: NDArray[np.float64],
    ) -> tuple[list[str], NDArray[np.float64], list[tuple[str, ...]]]:
        """Return `(flags, ood_scores, reasons)` for every row in `features`."""
        n = len(features)
        if not self.is_fitted_ or self.nn_model_ is None:
            unfitted_flags = ["LOW_CONFIDENCE"] * n
            unfitted_scores = np.full(n, 999.0, dtype=np.float64)
            unfitted_reasons: list[tuple[str, ...]] = [
                ("insufficient_training_support",) for _ in range(n)
            ]
            return unfitted_flags, unfitted_scores, unfitted_reasons

        # Check all FEATURE_COLUMNS for NaN saturation
        all_mat = features[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        all_missing_frac = np.mean(np.isnan(all_mat), axis=1)
        z, core_missing = self._transform(features)

        dists, _ = self.nn_model_.kneighbors(z)
        knn_scores = np.mean(dists, axis=1)
        mahal_scores = self._mahalanobis(z)

        r_ord = features["rating_ordinal"].to_numpy(dtype=np.float64, na_value=-1.0)
        s_idx = features["sector_idx"].to_numpy(dtype=np.float64, na_value=-1.0)
        has_prior = features["has_prior_trade"].to_numpy(dtype=np.float64, na_value=0.0)
        peer_cnt = features["peer_count"].to_numpy(dtype=np.float64, na_value=0.0)

        flags: list[str] = []
        ood_scores = np.maximum(
            knn_scores / max(self.knn_threshold_, 1e-6),
            mahal_scores / max(self.mahal_threshold_, 1e-6),
        )
        reasons_list: list[tuple[str, ...]] = []

        for i in range(n):
            row_reasons: list[str] = []
            if r_ord[i] < 0 or np.isnan(r_ord[i]):
                row_reasons.append("unknown_rating")
            if s_idx[i] < 0 or np.isnan(s_idx[i]):
                row_reasons.append("unknown_sector")
            if core_missing[i] > 0.25 or all_missing_frac[i] > 0.40:
                row_reasons.append("high_feature_missingness")
            if knn_scores[i] > self.knn_threshold_:
                row_reasons.append("knn_feature_ood")
            if mahal_scores[i] > self.mahal_threshold_:
                row_reasons.append("mahalanobis_ood")
            if interval_widths_bps[i] > self.width_threshold_bps_:
                row_reasons.append("wide_uncertainty_interval")
            if has_prior[i] == 0.0 and peer_cnt[i] == 0.0:
                row_reasons.append("no_prior_or_peer_trades")

            if row_reasons:
                flags.append("LOW_CONFIDENCE")
            else:
                flags.append("OK")
            reasons_list.append(tuple(row_reasons))

        return flags, ood_scores, reasons_list
