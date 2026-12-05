"""Evaluation metrics for point accuracy, conformal coverage, sharpness, and calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as student_t

from valuation.models import pinball_loss


def regression_metrics(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
) -> dict[str, float]:
    """Compute MAE, RMSE, and mean bias (`pred - true`)."""
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
    }


def winkler_score(
    y_true: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    alpha: float,
) -> float:
    """Compute mean Winkler interval score at miscoverage level `alpha`.

    Formula:
        W_i = (u_i - l_i) + (2/alpha)*(l_i - y_i)*I(y_i < l_i) + (2/alpha)*(y_i - u_i)*I(y_i > u_i)
    """
    width = hi - lo
    below = np.maximum(lo - y_true, 0.0)
    above = np.maximum(y_true - hi, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def interval_metrics(
    y_true: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    alpha: float,
) -> dict[str, float]:
    """Compute PICP, MPIW, and Winkler interval score."""
    covered = (y_true >= lo) & (y_true <= hi)
    return {
        "picp": float(np.mean(covered)),
        "mpiw": float(np.mean(hi - lo)),
        "winkler": winkler_score(y_true, lo, hi, alpha),
        "nominal": float(1.0 - alpha),
    }


def multi_quantile_pinball(
    y_true: NDArray[np.float64],
    q_preds: NDArray[np.float64],
    quantiles: tuple[float, ...],
) -> dict[str, float]:
    """Compute pinball loss for each quantile in `quantiles` and their mean."""
    losses: dict[str, float] = {}
    vals: list[float] = []
    for idx, q in enumerate(quantiles):
        loss = pinball_loss(y_true, q_preds[:, idx], q)
        losses[f"q{int(round(q * 100)):02d}"] = loss
        vals.append(loss)
    losses["mean"] = float(np.mean(vals)) if vals else 0.0
    return losses


def reliability_curve_metrics(
    nominal_levels: tuple[float, ...],
    empirical_coverages: list[float],
) -> dict[str, object]:
    """Compute reliability curve pairs and ECE-style mean absolute coverage error."""
    diffs = [abs(emp - nom) for nom, emp in zip(nominal_levels, empirical_coverages, strict=True)]
    return {
        "nominal": [float(x) for x in nominal_levels],
        "empirical": [float(x) for x in empirical_coverages],
        "ece_coverage_error": float(np.mean(diffs)) if diffs else 0.0,
    }


def grouped_coverage(
    y_true: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    group_labels: list[str],
    alpha: float,
) -> dict[str, dict[str, float]]:
    """Compute count, PICP, MPIW, and Winkler score per string bucket label."""
    covered = (y_true >= lo) & (y_true <= hi)
    widths = hi - lo
    buckets: dict[str, list[int]] = {}
    for i, lbl in enumerate(group_labels):
        buckets.setdefault(lbl, []).append(i)

    out: dict[str, dict[str, float]] = {}
    for lbl in sorted(buckets.keys()):
        idx = buckets[lbl]
        out[lbl] = {
            "count": float(len(idx)),
            "picp": float(np.mean(covered[idx])),
            "mpiw": float(np.mean(widths[idx])),
            "winkler": winkler_score(y_true[idx], lo[idx], hi[idx], alpha),
        }
    return out


@dataclass(frozen=True)
class ConfidenceIntervalSummary:
    """Mean, standard deviation, and 95% t-confidence interval across independent seeds."""

    mean: float
    std: float
    ci95_low: float
    ci95_high: float


def summarize_across_seeds(values: list[float]) -> dict[str, float]:
    """Compute mean, sample std, and 95% Student-t CI half-width across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    mean = float(np.mean(arr))
    if n <= 1:
        return {"mean": mean, "std": 0.0, "ci95_half": 0.0, "ci95_low": mean, "ci95_high": mean}
    std = float(np.std(arr, ddof=1))
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    half = t_crit * std / float(np.sqrt(n))
    return {
        "mean": mean,
        "std": std,
        "ci95_half": half,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }
