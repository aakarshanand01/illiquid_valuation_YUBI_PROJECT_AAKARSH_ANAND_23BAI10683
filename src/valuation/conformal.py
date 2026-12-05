"""Conformalized Quantile Regression (Split CQR, Mondrian CQR, Weighted CQR, and ACI).

References:
- Romano, Patterson, Candes (2019): Conformalized Quantile Regression (CQR).
- Vovk et al. (2005): Mondrian Conformal Prediction (group-conditional).
- Gibbs & Candes (2021): Adaptive Conformal Inference Under Distribution Shift (ACI).
- Barber et al. (2023): Conformal Prediction Beyond Exchangeability (weighted quantiles).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from numpy.typing import NDArray


def conformity_scores(
    y_true: NDArray[np.float64],
    q_lo: NDArray[np.float64],
    q_hi: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute signed CQR conformity scores `E_i = max(q_lo_i - y_i, y_i - q_hi_i)`."""
    return np.maximum(q_lo - y_true, y_true - q_hi)


def conformal_quantile(
    scores: NDArray[np.float64],
    alpha: float,
    weights: NDArray[np.float64] | None = None,
    tail_step_bps: float = 300.0,
) -> float:
    """Compute finite-sample conformal quantile `Q` at miscoverage `alpha`.

    For unweighted scores of length `n`, selects the `k = ceil((n + 1) * (1 - alpha))`
    order statistic. When `alpha <= 0` or `k > n`, extrapolates above `max(scores)`
    smoothly so ACI remains finite in spread space while driving miscoverage to zero.
    """
    n = scores.size
    if n == 0:
        return tail_step_bps
    if alpha >= 1.0:
        return float(np.min(scores))

    if weights is None:
        sorted_s = np.sort(scores)
        if alpha <= 0.0:
            return float(sorted_s[-1] + tail_step_bps * (1.0 + abs(alpha)))
        k = int(math.ceil((n + 1) * (1.0 - alpha)))
        if k <= 0:
            return float(sorted_s[0])
        if k > n:
            # Smooth finite tail extension when (n+1)*(1-alpha) exceeds n
            deficit = (1.0 / (n + 1)) - alpha
            return float(sorted_s[-1] + tail_step_bps * max(1.0, deficit * (n + 1)))
        return float(sorted_s[k - 1])

    # Weighted conformal quantile (Barber et al., 2023): include w_{n+1} = 1.0 at +inf
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(np.sum(w)) + 1.0
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_w = w[order] / w_sum
    cum_w = np.cumsum(sorted_w)
    target = 1.0 - alpha
    idx = int(np.searchsorted(cum_w, target, side="left"))
    if idx >= n:
        deficit = max(0.0, target - float(cum_w[-1]))
        return float(sorted_s[-1] + tail_step_bps * max(1.0, deficit * 10.0))
    return float(sorted_s[idx])


def enforce_non_crossing(
    lo: NDArray[np.float64],
    point: NDArray[np.float64],
    hi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Ensure `lo <= point <= hi` pointwise while preserving monotonicity in `Q`."""
    lo_safe = np.minimum(lo, point)
    hi_safe = np.maximum(hi, point)
    return lo_safe, point, hi_safe


@dataclass
class SplitCQR:
    """Distribution-free Split Conformalized Quantile Regression."""

    scores_: NDArray[np.float64] = field(default_factory=lambda: np.array([], dtype=np.float64))
    weights_: NDArray[np.float64] | None = None

    def fit(
        self,
        y_cal: NDArray[np.float64],
        q_lo_cal: NDArray[np.float64],
        q_hi_cal: NDArray[np.float64],
        cal_dates: list[date] | None = None,
        decay_half_life_days: float | None = None,
    ) -> SplitCQR:
        """Store calibration conformity scores and optional exponential recency weights."""
        self.scores_ = conformity_scores(y_cal, q_lo_cal, q_hi_cal)
        if cal_dates is not None and decay_half_life_days is not None and len(cal_dates) > 0:
            max_d = max(cal_dates)
            ages = np.array([(max_d - d).days for d in cal_dates], dtype=np.float64)
            lam = math.log(2.0) / max(decay_half_life_days, 1.0)
            self.weights_ = np.exp(-lam * ages)
        else:
            self.weights_ = None
        return self

    def correction(self, alpha: float) -> float:
        """Return conformal correction `Q(alpha)` in spread bps."""
        return conformal_quantile(self.scores_, alpha=alpha, weights=self.weights_)

    def predict(
        self,
        q_lo: NDArray[np.float64],
        point: NDArray[np.float64],
        q_hi: NDArray[np.float64],
        alpha: float = 0.10,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Calibrate base intervals at nominal miscoverage `alpha`."""
        q_corr = self.correction(alpha)
        return enforce_non_crossing(q_lo - q_corr, point, q_hi + q_corr)


def liquidity_bucket(amount_outstanding: float) -> str:
    """Map issue notional (USD) to liquidity bucket for Mondrian grouping."""
    if amount_outstanding >= 450_000_000.0:
        return "LIQUID"
    if amount_outstanding >= 150_000_000.0:
        return "MEDIUM"
    return "ILLIQUID"


def mondrian_group_key(rating: str, amount_outstanding: float) -> tuple[str, str]:
    """Construct `(rating, liquidity_bucket)` Mondrian group identifier."""
    return (rating, liquidity_bucket(amount_outstanding))


@dataclass
class MondrianCQR:
    """Group-conditional Mondrian CQR over `(rating, liquidity_bucket)` with pooled fallback."""

    min_group_size: int = 30
    pooled_scores_: NDArray[np.float64] = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    group_scores_: dict[tuple[str, str], NDArray[np.float64]] = field(default_factory=dict)
    group_counts_: dict[tuple[str, str], int] = field(default_factory=dict)
    fallback_groups_: set[tuple[str, str]] = field(default_factory=set)

    def fit(
        self,
        y_cal: NDArray[np.float64],
        q_lo_cal: NDArray[np.float64],
        q_hi_cal: NDArray[np.float64],
        groups: list[tuple[str, str]],
    ) -> MondrianCQR:
        """Calibrate per-group conformity scores, recording groups below `min_group_size`."""
        if len(groups) != y_cal.size:
            raise ValueError("Length of `groups` must match calibration targets")
        scores = conformity_scores(y_cal, q_lo_cal, q_hi_cal)
        self.pooled_scores_ = scores
        self.group_scores_ = {}
        self.group_counts_ = {}
        self.fallback_groups_ = set()

        bucket_idx: dict[tuple[str, str], list[int]] = {}
        for i, g in enumerate(groups):
            bucket_idx.setdefault(g, []).append(i)

        for g, idxs in bucket_idx.items():
            cnt = len(idxs)
            self.group_counts_[g] = cnt
            if cnt >= self.min_group_size:
                self.group_scores_[g] = scores[idxs]
            else:
                self.fallback_groups_.add(g)
        return self

    def correction_for_group(self, group: tuple[str, str], alpha: float) -> tuple[float, bool]:
        """Return `(Q_g(alpha), used_fallback)` for `group`."""
        g_scores = self.group_scores_.get(group)
        if g_scores is None or g_scores.size < self.min_group_size:
            return conformal_quantile(self.pooled_scores_, alpha=alpha), True
        return conformal_quantile(g_scores, alpha=alpha), False

    def predict(
        self,
        q_lo: NDArray[np.float64],
        point: NDArray[np.float64],
        q_hi: NDArray[np.float64],
        groups: list[tuple[str, str]],
        alpha: float = 0.10,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return calibrated `(lo, point, hi)` using group-specific corrections."""
        n = len(groups)
        corrs = np.empty(n, dtype=np.float64)
        unique_cache: dict[tuple[str, str], float] = {}
        for i, g in enumerate(groups):
            if g not in unique_cache:
                q_g, _ = self.correction_for_group(g, alpha)
                unique_cache[g] = q_g
            corrs[i] = unique_cache[g]
        return enforce_non_crossing(q_lo - corrs, point, q_hi + corrs)


@dataclass
class AdaptiveConformalInference:
    """Adaptive Conformal Inference (ACI) for online recovery under distribution shift.

    Updates effective miscoverage level sequentially:
        alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
    coupled with a bounded rolling score buffer for regime-shift adaptation.
    """

    alpha: float = 0.10
    gamma: float = 0.08
    window_size: int = 300
    alpha_t: float = field(init=False)
    score_buffer_: list[float] = field(default_factory=list)
    alpha_history_: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.alpha_t = self.alpha

    def initialize(self, initial_scores: NDArray[np.float64]) -> AdaptiveConformalInference:
        """Seed the ACI rolling buffer from calibration conformity scores."""
        self.alpha_t = self.alpha
        tail = initial_scores[-self.window_size :] if initial_scores.size > 0 else initial_scores
        self.score_buffer_ = [float(x) for x in tail]
        self.alpha_history_ = [self.alpha_t]
        return self

    def current_correction(self) -> float:
        """Compute current conformal correction `Q(alpha_t)`."""
        arr = np.asarray(self.score_buffer_, dtype=np.float64)
        return conformal_quantile(arr, alpha=self.alpha_t)

    def step(
        self,
        y_true: float,
        q_lo: float,
        point: float,
        q_hi: float,
    ) -> tuple[float, float, float, bool]:
        """Predict interval for one online step, then update `alpha_t` and rolling scores."""
        q_corr = self.current_correction()
        lo = min(q_lo - q_corr, point)
        hi = max(q_hi + q_corr, point)
        covered = (y_true >= lo) and (y_true <= hi)
        err_t = 0.0 if covered else 1.0

        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - err_t), -0.25, 1.0))
        self.alpha_history_.append(self.alpha_t)

        new_score = float(max(q_lo - y_true, y_true - q_hi))
        self.score_buffer_.append(new_score)
        if len(self.score_buffer_) > self.window_size:
            self.score_buffer_.pop(0)

        return lo, point, hi, covered

    def run_online(
        self,
        y_stream: NDArray[np.float64],
        q_lo_stream: NDArray[np.float64],
        point_stream: NDArray[np.float64],
        q_hi_stream: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """Run sequential ACI over a chronologically ordered stream of observations."""
        n = y_stream.size
        lo_out = np.empty(n, dtype=np.float64)
        pt_out = np.empty(n, dtype=np.float64)
        hi_out = np.empty(n, dtype=np.float64)
        cov_out = np.empty(n, dtype=bool)
        for i in range(n):
            lo, pt, hi, cov = self.step(
                float(y_stream[i]),
                float(q_lo_stream[i]),
                float(point_stream[i]),
                float(q_hi_stream[i]),
            )
            lo_out[i] = lo
            pt_out[i] = pt
            hi_out[i] = hi
            cov_out[i] = cov
        return lo_out, pt_out, hi_out, cov_out
