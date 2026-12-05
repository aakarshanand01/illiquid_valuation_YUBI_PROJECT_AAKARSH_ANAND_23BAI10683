"""Nelson-Siegel-Svensson (NSS) risk-free benchmark yield curve fitting and evaluation.

NSS instantaneous/spot yield formula at maturity `t > 0`:
    r(t) = beta0
         + beta1 * ((1 - exp(-t / tau1)) / (t / tau1))
         + beta2 * (((1 - exp(-t / tau1)) / (t / tau1)) - exp(-t / tau1))
         + beta3 * (((1 - exp(-t / tau2)) / (t / tau2)) - exp(-t / tau2))
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from valuation.conventions import PricingConvergenceError


@dataclass(frozen=True)
class NSSParameters:
    """Immutable Nelson-Siegel-Svensson curve parameters."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def __post_init__(self) -> None:
        if self.tau1 <= 0.0 or self.tau2 <= 0.0:
            raise PricingConvergenceError(
                f"NSS decay parameters tau1, tau2 must be positive; got {self.tau1}, {self.tau2}"
            )


def _nss_loadings(
    tenors: NDArray[np.float64],
    tau1: float,
    tau2: float,
) -> NDArray[np.float64]:
    """Compute `(n, 4)` NSS factor loadings `[1, L1, L2, L3]` safely near `t -> 0`."""
    t = np.maximum(np.asarray(tenors, dtype=np.float64), 1e-8)
    x1 = t / tau1
    x2 = t / tau2
    e1 = np.exp(-x1)
    e2 = np.exp(-x2)
    l1 = np.where(x1 < 1e-6, 1.0 - 0.5 * x1, (1.0 - e1) / x1)
    l2 = l1 - e1
    l3 = np.where(x2 < 1e-6, 0.5 * x2, ((1.0 - e2) / x2) - e2)
    return np.column_stack([np.ones_like(t), l1, l2, l3])


def evaluate_nss(tenors: float | NDArray[np.float64], params: NSSParameters) -> NDArray[np.float64]:
    """Evaluate NSS spot yields at `tenors` (years)."""
    t_arr = np.atleast_1d(np.asarray(tenors, dtype=np.float64))
    loadings = _nss_loadings(t_arr, params.tau1, params.tau2)
    betas = np.array([params.beta0, params.beta1, params.beta2, params.beta3], dtype=np.float64)
    return loadings @ betas


@dataclass(frozen=True)
class YieldCurve:
    """Fitted risk-free benchmark yield curve."""

    params: NSSParameters
    fit_rmse_bps: float = 0.0

    def rate(self, tenor_years: float) -> float:
        """Evaluate scalar benchmark yield (decimal, e.g. 0.045) at `tenor_years`."""
        t = max(float(tenor_years), 1e-6)
        p = self.params
        x1 = t / p.tau1
        x2 = t / p.tau2
        e1 = math.exp(-x1)
        e2 = math.exp(-x2)
        l1 = 1.0 - 0.5 * x1 if x1 < 1e-6 else (1.0 - e1) / x1
        l2 = l1 - e1
        l3 = 0.5 * x2 if x2 < 1e-6 else ((1.0 - e2) / x2) - e2
        return float(p.beta0 + p.beta1 * l1 + p.beta2 * l2 + p.beta3 * l3)

    def rates(self, tenors: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vectorized benchmark yield evaluation for an array of tenors (years)."""
        return evaluate_nss(np.maximum(tenors, 1e-6), self.params)

    def discount_factor(self, tenor_years: float) -> float:
        """Continuous discount factor `exp(-r(t) * t)`."""
        t = max(float(tenor_years), 0.0)
        return float(np.exp(-self.rate(t) * t))


def _solve_betas(
    t: NDArray[np.float64],
    y: NDArray[np.float64],
    sqrt_w: NDArray[np.float64],
    tau1: float,
    tau2: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve linear NSS betas via ridge-stabilized weighted least squares."""
    x_mat = _nss_loadings(t, tau1, tau2)
    xw = x_mat * sqrt_w[:, None]
    yw = y * sqrt_w
    ridge = 1e-10 * np.eye(4, dtype=np.float64)
    betas = np.linalg.solve(xw.T @ xw + ridge, xw.T @ yw)
    res = (x_mat @ betas - y) * sqrt_w
    return betas, res


def fit_nss(
    tenors: NDArray[np.float64],
    yields: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
    initial_params: NSSParameters | None = None,
) -> YieldCurve:
    """Fit an NSS yield curve via variable projection (2D nonlinear over `tau1, tau2`).

    For any `(tau1, tau2)`, the linear parameters `(beta0, beta1, beta2, beta3)` are solved
    in closed form via 4x4 weighted least squares. Bounded `least_squares` then optimizes
    only `(tau1, tau2)`, avoiding flat 6D ridges and speeding convergence ~100x.
    """
    t = np.asarray(tenors, dtype=np.float64)
    y = np.asarray(yields, dtype=np.float64)
    if t.ndim != 1 or y.ndim != 1 or t.size != y.size or t.size < 4:
        raise PricingConvergenceError(
            "fit_nss requires 1D arrays of equal length >= 4 for tenors and yields"
        )
    if np.any(t <= 0.0):
        raise PricingConvergenceError("Benchmark tenors must be strictly positive")

    w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=np.float64)
    sqrt_w = np.sqrt(np.maximum(w, 1e-12))

    if initial_params is not None:
        tau0 = np.array([initial_params.tau1, initial_params.tau2], dtype=np.float64)
    else:
        tau_grid = (0.5, 1.5, 3.0, 6.0, 10.0)
        best_sse = np.inf
        tau0 = np.array([1.5, 5.0], dtype=np.float64)
        for tau1 in tau_grid:
            for tau2 in tau_grid:
                if abs(tau1 - tau2) < 0.4:
                    continue
                _, res = _solve_betas(t, y, sqrt_w, tau1, tau2)
                sse = float(np.dot(res, res))
                if sse < best_sse:
                    best_sse = sse
                    tau0 = np.array([tau1, tau2], dtype=np.float64)

    lower = np.array([0.10, 0.20], dtype=np.float64)
    upper = np.array([20.0, 30.0], dtype=np.float64)
    tau0 = np.clip(tau0, lower + 1e-4, upper - 1e-4)

    def residuals_tau(taus: NDArray[np.float64]) -> NDArray[np.float64]:
        _, res = _solve_betas(t, y, sqrt_w, float(taus[0]), float(taus[1]))
        return res

    sol = least_squares(
        residuals_tau,
        x0=tau0,
        bounds=(lower, upper),
        method="trf",
        ftol=1e-8 if initial_params is not None else 1e-11,
        xtol=1e-8 if initial_params is not None else 1e-11,
        gtol=1e-8 if initial_params is not None else 1e-11,
        max_nfev=12 if initial_params is not None else 120,
    )
    if not sol.success and sol.cost > 1.0:
        raise PricingConvergenceError(f"NSS curve fit failed: {sol.message}")

    tau1_opt, tau2_opt = float(sol.x[0]), float(sol.x[1])
    betas, _ = _solve_betas(t, y, sqrt_w, tau1_opt, tau2_opt)
    params = NSSParameters(
        beta0=float(betas[0]),
        beta1=float(betas[1]),
        beta2=float(betas[2]),
        beta3=float(betas[3]),
        tau1=tau1_opt,
        tau2=tau2_opt,
    )
    fitted = evaluate_nss(t, params)
    rmse_bps = float(np.sqrt(np.mean((fitted - y) ** 2)) * 1e4)
    return YieldCurve(params=params, fit_rmse_bps=rmse_bps)
