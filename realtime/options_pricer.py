"""Black-Scholes pricing and SSVI with time-dependent rho(theta) calibration.

SSVI (Surface Stochastic Volatility Inspired) model augmented with an
exponential decay function for rho: rho(theta) = rho_infty + (rho_0 - rho_infty)*exp(-lambda*theta).
This allows the skew to change naturally across expiries.

Optimized with Numba (JIT compilation to C++) for HFT-grade performance.
Stateless module: every function receives inputs explicitly and returns
results without maintaining state. Safe for concurrent calls.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from numba import njit


logger = logging.getLogger(__name__)

# Candidate starting points for the global optimizer: (rho0, rho_infty, lambda, eta, gamma).
_SSVI_SEEDS = [
    (0.0, -0.1, 0.5, 1.0, 0.5),
    (-0.5, -0.1, 1.0, 1.0, 0.4),
    (-0.3, 0.0, 0.3, 0.8, 0.5),
    (-0.6, -0.05, 0.8, 1.2, 0.3),
    (-0.2, -0.15, 2.0, 0.9, 0.6),
]

_ETA_DEGENERATE_FLOOR = 0.05

# ==============================================================================
# NUMBA C++ KERNELS (The Muscle)
# These run entirely outside the Python interpreter at C-speeds.
# ==============================================================================

@njit(cache=True, fastmath=True)
def _norm_cdf_jit(x: float) -> float:
    """Standard Normal CDF using the C-optimized math.erf function."""
    return 0.5 * (1.0 + math.erf(x / 1.4142135623730951))

@njit(cache=True, fastmath=True)
def _norm_pdf_jit(x: float) -> float:
    """Standard Normal PDF."""
    return math.exp(-0.5 * x**2) / 2.5066282746310002

@njit(cache=True, fastmath=True)
def _compute_d1_jit(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
    sigma = max(sigma, 1e-4)
    t = max(t, 1e-6)
    return (math.log(spot / strike) + (r - div_yield + 0.5 * sigma**2) * t) / (sigma * math.sqrt(t))

@njit(cache=True, fastmath=True)
def _compute_d2_jit(d1: float, sigma: float, t: float) -> float:
    sigma = max(sigma, 1e-4)
    t = max(t, 1e-6)
    return d1 - sigma * math.sqrt(t)

@njit(cache=True, fastmath=True)
def _call_price_jit(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
    d1 = _compute_d1_jit(spot, strike, t, r, sigma, div_yield)
    d2 = _compute_d2_jit(d1, sigma, t)
    return spot * math.exp(-div_yield * t) * _norm_cdf_jit(d1) - strike * math.exp(-r * t) * _norm_cdf_jit(d2)

@njit(cache=True, fastmath=True)
def _put_price_jit(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
    d1 = _compute_d1_jit(spot, strike, t, r, sigma, div_yield)
    d2 = _compute_d2_jit(d1, sigma, t)
    return strike * math.exp(-r * t) * _norm_cdf_jit(-d2) - spot * math.exp(-div_yield * t) * _norm_cdf_jit(-d1)

@njit(cache=True, fastmath=True)
def _vega_jit(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
    t = max(t, 1e-6)
    d1 = _compute_d1_jit(spot, strike, t, r, sigma, div_yield)
    return spot * math.sqrt(t) * math.exp(-div_yield * t) * _norm_pdf_jit(d1)

@njit(cache=True, fastmath=True)
def _implied_vol_bisection_jit(market_price: float, spot: float, strike: float, t: float, r: float, div_yield: float, is_call: bool, n_iter: int, tol: float) -> float:
    intrinsic = max(0.0, spot * math.exp(-div_yield * t) - strike * math.exp(-r * t)) if is_call else max(0.0, strike * math.exp(-r * t) - spot * math.exp(-div_yield * t))
    if not math.isfinite(market_price) or market_price <= intrinsic:
        return math.nan

    low, high = 0.001, 4.0
    
    # --- NUEVO PARCHE DE LIMITES ---
    if is_call:
        p_low = _call_price_jit(spot, strike, t, r, low, div_yield)
        p_high = _call_price_jit(spot, strike, t, r, high, div_yield)
    else:
        p_low = _put_price_jit(spot, strike, t, r, low, div_yield)
        p_high = _put_price_jit(spot, strike, t, r, high, div_yield)
        
    if market_price <= p_low or market_price >= p_high:
        return math.nan
    # -------------------------------

    mid = low
    for _ in range(n_iter):
        mid = (low + high) / 2.0
        if is_call:
            theo_price = _call_price_jit(spot, strike, t, r, mid, div_yield)
        else:
            theo_price = _put_price_jit(spot, strike, t, r, mid, div_yield)

        if theo_price > market_price:
            high = mid
        else:
            low = mid
        if (high - low) < tol:
            break
    return mid


@njit(cache=True, fastmath=True)
def _ssvi_total_variance_jit(k, theta, rho_0, rho_infty, lam, eta, gamma):
    """Numba-compiled vectorized SSVI equation."""
    theta = np.maximum(theta, 1e-6)
    rho = rho_infty + (rho_0 - rho_infty) * np.exp(-lam * theta)
    phi = eta / ((theta ** gamma) * ((1.0 + theta) ** (1.0 - gamma)))
    sqrt_term = np.sqrt((phi * k + rho) ** 2 + 1.0 - rho ** 2)
    return (theta / 2.0) * (1.0 + rho * phi * k + sqrt_term)

@njit(cache=True, fastmath=True)
def _ssvi_objective_jit(params, k_arr, theta_arr, w_obs):
    """
    Numba-compiled Objective Function.
    Avoids allocating Numpy arrays entirely by doing the MSE loop in C++.
    """
    rho_0, rho_infty, lam, eta, gamma = params[0], params[1], params[2], params[3], params[4]
    
    # Calculate bounds
    theta_min = np.min(theta_arr)
    theta_max = np.max(theta_arr)
    rho_min = rho_infty + (rho_0 - rho_infty) * math.exp(-lam * theta_min)
    rho_max = rho_infty + (rho_0 - rho_infty) * math.exp(-lam * theta_max)
    
    max_rho_abs = max(abs(rho_min), abs(rho_max))
    max_rho_bound = eta * (1.0 + max_rho_abs)
    
    if max_rho_bound > 2.0:
        return 1e6
        
    mse = 0.0
    for i in range(len(k_arr)):
        k = k_arr[i]
        theta = max(theta_arr[i], 1e-6)
        w_o = w_obs[i]
        
        rho = rho_infty + (rho_0 - rho_infty) * math.exp(-lam * theta)
        phi = eta / ((theta ** gamma) * ((1.0 + theta) ** (1.0 - gamma)))
        sqrt_term = math.sqrt((phi * k + rho)**2 + 1.0 - rho**2)
        w_model = (theta / 2.0) * (1.0 + rho * phi * k + sqrt_term)
        
        weight = 1.0 / theta
        mse += weight * (w_o - w_model)**2
        
    regularization = 0.05 * (rho_infty - rho_0)**2
    return mse + regularization


# ==============================================================================
# PUBLIC PYTHON CLASS (The API Wrapper)
# ==============================================================================

class OptionsPricer:
    """Stateless collection of Black-Scholes and global SSVI+rho(theta) pricing routines."""

    @staticmethod
    def compute_d1(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
        return _compute_d1_jit(spot, strike, t, r, sigma, div_yield)

    @staticmethod
    def compute_d2(d1: float, sigma: float, t: float) -> float:
        return _compute_d2_jit(d1, sigma, t)

    @staticmethod
    def theoretical_call_price(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
        return _call_price_jit(spot, strike, t, r, sigma, div_yield)

    @staticmethod
    def theoretical_put_price(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
        return _put_price_jit(spot, strike, t, r, sigma, div_yield)

    @staticmethod
    def compute_vega(spot: float, strike: float, t: float, r: float, sigma: float, div_yield: float) -> float:
        return _vega_jit(spot, strike, t, r, sigma, div_yield)

    @staticmethod
    def implied_vol_bisection(
        market_price: float, spot: float, strike: float, t: float, r: float, div_yield: float, right: str, n_iter: int = 30, tol: float = 1e-5,
    ) -> float:
        # --- NUEVO SEGURO ---
        if not math.isfinite(market_price) or market_price <= 0:
            return math.nan
        # --------------------
        is_call = right.upper() == "C"
        return _implied_vol_bisection_jit(market_price, spot, strike, t, r, div_yield, is_call, n_iter, tol)
    
    @staticmethod
    def time_to_expiry(expiry_str: str) -> float:
        """Converts IBKR expiry string ('%Y%m%d') to year-fraction."""
        expiry_date = datetime.strptime(expiry_str, "%Y%m%d")
        delta = expiry_date - datetime.now()
        days = delta.days + delta.seconds / 86400
        return max(days / 365, 1e-6)

    @staticmethod
    def compute_ssvi_inputs(
        spot: float, 
        strikes: NDArray[np.float64], 
        ivs: NDArray[np.float64], 
        t: float, 
        r: float, 
        q: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Calculates the Forward price to derive log-moneyness (k) and total variance (w).
        Returns (k_arr, w_obs) cleaned of NaNs.
        """
        # 1. Calcular el Forward price
        forward = spot * math.exp((r - q) * t)
        
        # 2. Calcular Log-Moneyness y Total Variance Total
        k_arr = np.log(strikes / forward)
        w_obs = (ivs ** 2) * t
        
        # 3. Filtrar NaNs (que vienen de la bisección)
        valid_mask = ~np.isnan(w_obs)
        return k_arr[valid_mask], w_obs[valid_mask]

    @staticmethod
    def power_law_phi(theta: NDArray[np.float64] | float, eta: float, gamma: float) -> NDArray[np.float64] | float:
        theta = np.maximum(theta, 1e-6)
        return eta / ((theta ** gamma) * ((1.0 + theta) ** (1.0 - gamma)))

    @staticmethod
    def rho_theta(theta: NDArray[np.float64] | float, rho_0: float, rho_infty: float, lam: float) -> NDArray[np.float64] | float:
        theta = np.maximum(theta, 1e-6)
        return rho_infty + (rho_0 - rho_infty) * np.exp(-lam * theta)

    @staticmethod
    def ssvi_total_variance(
        k: NDArray[np.float64], 
        theta: NDArray[np.float64] | float, 
        rho_0: float, 
        rho_infty: float, 
        lam: float, 
        eta: float, 
        gamma: float
    ) -> NDArray[np.float64]:
        return _ssvi_total_variance_jit(k, theta, rho_0, rho_infty, lam, eta, gamma)

    @staticmethod
    def _ssvi_objective(
        params: NDArray[np.float64], 
        k_arr: NDArray[np.float64], 
        theta_arr: NDArray[np.float64], 
        w_obs: NDArray[np.float64]
    ) -> float:
        # We delegate directly to the C++ Numba kernel
        return _ssvi_objective_jit(params, k_arr, theta_arr, w_obs)

    @staticmethod
    def calibrate_global_ssvi(
        k_arr: NDArray[np.float64], 
        theta_arr: NDArray[np.float64], 
        w_obs: NDArray[np.float64]
    ) -> Optional[NDArray[np.float64]]:
        
        if len(k_arr) < 5:
            return None

        bounds = [(-0.99, 0.99), (-0.99, 0.99), (0.01, 10.0), (1e-5, 5.0), (0.0, 1.0)]

        best_result = None
        best_score = np.inf

        for x0 in _SSVI_SEEDS:
            # The 'minimize' function remains Python (The Director)
            # But the 'args' it evaluates repeatedly is our C++ kernel (The Muscle)
            result = minimize(
                OptionsPricer._ssvi_objective,
                x0,
                args=(k_arr, theta_arr, w_obs),
                method="L-BFGS-B",
                bounds=bounds,
            )

            if not result.success:
                continue

            rho_0_fit, rho_infty_fit, lam_fit, eta_fit, gamma_fit = result.x
            
            rho_range = OptionsPricer.rho_theta(np.array([theta_arr.min(), theta_arr.max()]), rho_0_fit, rho_infty_fit, lam_fit)
            if eta_fit * (1.0 + np.max(np.abs(rho_range))) > 2.0:
                continue

            is_degenerate = eta_fit < _ETA_DEGENERATE_FLOOR
            score = result.fun + (1e3 if is_degenerate else 0.0)

            if score < best_score:
                best_score = score
                best_result = result.x

        if best_result is None:
            logger.warning("Global SSVI+rho(theta) calibration failed across all seeds or hit arbitrage bounds.")
            return None

        if best_result[3] < _ETA_DEGENERATE_FLOOR:
            logger.warning(
                "SSVI+rho(theta) calibration converged but eta near-degenerate (eta=%.5f); "
                "surface curvature may be weak.", best_result[3]
            )

        return best_result