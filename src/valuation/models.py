"""Deterministic LightGBM quantile spread regression and validation-blended point model."""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from valuation.comps import CompsBaseline
from valuation.features import FEATURE_COLUMNS


def _make_lgb_quantile(quantile: float, seed: int, n_estimators: int = 130) -> lgb.LGBMRegressor:
    """Create a strictly deterministic LightGBM quantile regressor."""
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=float(quantile),
        n_estimators=n_estimators,
        learning_rate=0.06,
        num_leaves=31,
        max_bin=127,
        min_child_samples=35,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=int(seed),
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbosity=-1,
    )


def pinball_loss(y_true: NDArray[np.float64], y_pred: NDArray[np.float64], q: float) -> float:
    """Pinball (check) loss: `mean(max(q*(y - y_hat), (q - 1)*(y - y_hat)))`."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


@dataclass
class QuantileSpreadModel:
    """LightGBM quantile regressor `(alpha/2, 0.5, 1-alpha/2)` blended with `CompsBaseline`.

    Guarantees non-crossing quantile predictions via element-wise sorting.
    """

    alpha: float = 0.10
    seed: int = 42
    n_estimators: int = 130
    blend_weight_lgb: float = 1.0
    comps: CompsBaseline = field(default_factory=CompsBaseline)
    model_lo: lgb.LGBMRegressor | None = None
    model_med: lgb.LGBMRegressor | None = None
    model_hi: lgb.LGBMRegressor | None = None
    extra_quantile_models: dict[float, lgb.LGBMRegressor] = field(default_factory=dict)

    def fit(
        self,
        features: pd.DataFrame,
        targets: NDArray[np.float64],
        fit_extra_quantiles: tuple[float, ...] = (),
    ) -> QuantileSpreadModel:
        """Fit comps + LightGBM quantile models; tune blend weight on trailing 20% of `features`."""
        x_df = features[list(FEATURE_COLUMNS)]
        n = len(x_df)
        if n < 50:
            self.comps.fit(x_df, targets)
            self.blend_weight_lgb = 0.0
            return self

        val_start = max(20, int(0.80 * n))
        x_tr, y_tr = x_df.iloc[:val_start], targets[:val_start]
        x_val, y_val = x_df.iloc[val_start:], targets[val_start:]

        self.comps.fit(x_tr, y_tr)
        comps_val = self.comps.predict_point(x_val)

        q_lo = self.alpha / 2.0
        q_hi = 1.0 - self.alpha / 2.0

        m_med_val = _make_lgb_quantile(0.5, self.seed + 1, max(60, self.n_estimators // 2))
        m_med_val.fit(x_tr, y_tr)
        lgb_val = np.asarray(m_med_val.predict(x_val), dtype=np.float64)

        best_w = 1.0
        best_mae = float("inf")
        for w in (0.0, 0.25, 0.5, 0.75, 0.85, 0.95, 1.0):
            blend = w * lgb_val + (1.0 - w) * comps_val
            mae = float(np.mean(np.abs(y_val - blend)))
            if mae < best_mae:
                best_mae = mae
                best_w = w
        self.blend_weight_lgb = best_w

        # Refit final models on the full training window
        self.comps.fit(x_df, targets)
        self.model_lo = _make_lgb_quantile(q_lo, self.seed + 10, self.n_estimators).fit(
            x_df, targets
        )
        self.model_med = _make_lgb_quantile(0.5, self.seed + 20, self.n_estimators).fit(
            x_df, targets
        )
        self.model_hi = _make_lgb_quantile(q_hi, self.seed + 30, self.n_estimators).fit(
            x_df, targets
        )

        self.extra_quantile_models = {}
        for idx, q in enumerate(fit_extra_quantiles):
            if abs(q - q_lo) < 1e-6 and self.model_lo is not None:
                self.extra_quantile_models[q] = self.model_lo
            elif abs(q - 0.5) < 1e-6 and self.model_med is not None:
                self.extra_quantile_models[q] = self.model_med
            elif abs(q - q_hi) < 1e-6 and self.model_hi is not None:
                self.extra_quantile_models[q] = self.model_hi
            else:
                self.extra_quantile_models[q] = _make_lgb_quantile(
                    q, self.seed + 100 + idx, max(45, self.n_estimators // 3)
                ).fit(x_df, targets)
        return self

    def predict_quantiles(
        self,
        features: pd.DataFrame,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Predict non-crossing `(q_lo, point_estimate, q_hi)` in spread bps."""
        x_df = features[list(FEATURE_COLUMNS)]
        comps_pred = self.comps.predict_point(x_df)
        if self.model_lo is None or self.model_med is None or self.model_hi is None:
            q_lo, pt, q_hi = self.comps.predict_interval(x_df, alpha=self.alpha)
            return q_lo, pt, q_hi

        raw_lo = np.asarray(self.model_lo.predict(x_df), dtype=np.float64)
        raw_med = np.asarray(self.model_med.predict(x_df), dtype=np.float64)
        raw_hi = np.asarray(self.model_hi.predict(x_df), dtype=np.float64)

        w = self.blend_weight_lgb
        point = w * raw_med + (1.0 - w) * comps_pred
        stacked = np.sort(np.column_stack([raw_lo, point, raw_hi]), axis=1)
        return stacked[:, 0], stacked[:, 1], stacked[:, 2]

    def predict_quantile_grid(
        self,
        features: pd.DataFrame,
        quantiles: tuple[float, ...],
    ) -> NDArray[np.float64]:
        """Predict sorted matrix `(n_samples, len(quantiles))` across `quantiles`."""
        x_df = features[list(FEATURE_COLUMNS)]
        cols: list[NDArray[np.float64]] = []
        for q in quantiles:
            model = self.extra_quantile_models.get(q)
            if model is not None:
                cols.append(np.asarray(model.predict(x_df), dtype=np.float64))
            else:
                # Linear interpolation fallback from (lo, med, hi)
                q_lo, pt, q_hi = self.predict_quantiles(x_df)
                if q <= 0.5:
                    t = q / 0.5
                    cols.append((1.0 - t) * q_lo + t * pt)
                else:
                    t = (q - 0.5) / 0.5
                    cols.append((1.0 - t) * pt + t * q_hi)
        mat = np.column_stack(cols)
        return np.sort(mat, axis=1)
