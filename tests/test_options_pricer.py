"""Unit tests for Black-Scholes pricing, IV bisection, and SSVI+rho(theta) calibration."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "realtime"))

from realtime.options_pricer import OptionsPricer


@pytest.mark.parametrize(
    "spot,strike,t,r,sigma,q",
    [
        (100.0, 100.0, 0.25, 0.05, 0.20, 0.00),
        (150.0, 140.0, 0.50, 0.045, 0.35, 0.015),
        (80.0, 95.0, 1.00, 0.03, 0.50, 0.03),
    ],
)
def test_put_call_parity(spot: float, strike: float, t: float, r: float, sigma: float, q: float) -> None:
    """C - P must equal S*exp(-qT) - K*exp(-rT) within floating-point precision."""
    call = OptionsPricer.theoretical_call_price(spot, strike, t, r, sigma, q)
    put = OptionsPricer.theoretical_put_price(spot, strike, t, r, sigma, q)
    expected_diff = spot * math.exp(-q * t) - strike * math.exp(-r * t)
    assert math.isclose(call - put, expected_diff, rel_tol=1e-9, abs_tol=1e-9)


def test_call_minus_put_delta_equals_discount_factor() -> None:
    """Finite-difference Delta_call - Delta_put must equal exp(-qT)."""
    spot, strike, t, r, sigma, q = 120.0, 125.0, 0.4, 0.04, 0.28, 0.02
    eps = 1e-4

    c_up = OptionsPricer.theoretical_call_price(spot + eps, strike, t, r, sigma, q)
    c_dn = OptionsPricer.theoretical_call_price(spot - eps, strike, t, r, sigma, q)
    delta_call = (c_up - c_dn) / (2.0 * eps)

    p_up = OptionsPricer.theoretical_put_price(spot + eps, strike, t, r, sigma, q)
    p_dn = OptionsPricer.theoretical_put_price(spot - eps, strike, t, r, sigma, q)
    delta_put = (p_up - p_dn) / (2.0 * eps)

    assert math.isclose(delta_call - delta_put, math.exp(-q * t), rel_tol=1e-6, abs_tol=1e-6)


def test_vega_is_positive_and_matches_finite_difference() -> None:
    """Analytical Vega must be positive and match central finite difference."""
    spot, strike, t, r, sigma, q = 100.0, 105.0, 0.5, 0.04, 0.25, 0.01
    eps = 1e-5
    vega_ana = OptionsPricer.compute_vega(spot, strike, t, r, sigma, q)
    c_up = OptionsPricer.theoretical_call_price(spot, strike, t, r, sigma + eps, q)
    c_dn = OptionsPricer.theoretical_call_price(spot, strike, t, r, sigma - eps, q)
    vega_num = (c_up - c_dn) / (2.0 * eps)

    assert vega_ana > 0.0
    assert math.isclose(vega_ana, vega_num, rel_tol=1e-5)



@pytest.mark.parametrize("right", ["C", "P"])
@pytest.mark.parametrize("sigma_true", [0.12, 0.30, 0.75, 1.40])
def test_iv_bisection_round_trip(right: str, sigma_true: float) -> None:
    """Price -> IV -> Price must recover the original volatility and price."""
    spot, strike, t, r, q = 100.0, 108.0, 0.25, 0.045, 0.012
    if right == "C":
        price = OptionsPricer.theoretical_call_price(spot, strike, t, r, sigma_true, q)
    else:
        price = OptionsPricer.theoretical_put_price(spot, strike, t, r, sigma_true, q)

    iv_est = OptionsPricer.implied_vol_bisection(price, spot, strike, t, r, q, right, n_iter=50, tol=1e-7)
    assert math.isfinite(iv_est)
    assert math.isclose(iv_est, sigma_true, abs_tol=1e-5)


@pytest.mark.parametrize(
    "bad_price,right",
    [
        (-1.0, "C"),       # Negative price
        (0.0, "P"),        # Zero price
        (math.nan, "C"),   # NaN input
        (math.inf, "P"),   # Infinite input
        (5.0, "C"),        # Below intrinsic value (S=100, K=80 -> intrinsic ~ 20)
        (120.0, "C"),      # Above spot upper bound
        (95.0, "P"),       # Above discounted strike upper bound
    ],
)
def test_iv_bisection_returns_nan_on_impossible_prices(bad_price: float, right: str) -> None:
    """Arbitrage-violating or non-finite market prices must return NaN."""
    spot, strike, t, r, q = 100.0, 80.0, 0.5, 0.04, 0.0
    iv = OptionsPricer.implied_vol_bisection(bad_price, spot, strike, t, r, q, right)
    assert math.isnan(iv)



def test_ssvi_total_variance_non_negative_across_grid() -> None:
    """SSVI total variance w(k, theta) must remain strictly non-negative across strikes and maturities."""
    k_grid = np.linspace(-1.5, 1.5, 100)
    for theta in [0.005, 0.04, 0.20, 0.80]:
        w = OptionsPricer.ssvi_total_variance(
            k_grid, theta=theta, rho_0=-0.6, rho_infty=-0.15, lam=1.2, eta=0.9, gamma=0.45
        )
        assert np.all(np.isfinite(w))
        assert np.all(w >= 0.0)


def test_ssvi_at_the_money_equals_theta() -> None:
    """At k = 0 (ATM forward), SSVI total variance must equal theta exactly."""
    theta = 0.0625
    w_atm = OptionsPricer.ssvi_total_variance(
        np.array([0.0]), theta=theta, rho_0=-0.5, rho_infty=-0.1, lam=0.8, eta=1.0, gamma=0.5
    )[0]
    assert math.isclose(float(w_atm), theta, rel_tol=1e-12)


def test_ssvi_calibration_beats_true_params_on_objective() -> None:
    """The optimizer must reach an objective at least as good as the true params,
    and the fit must be reasonable. Parameters themselves are not compared:
    rho_0, rho_infty and lambda are partly interchangeable, and the regularization
    deliberately biases the solution."""
    true_params = np.array([-0.55, -0.10, 1.0, 0.95, 0.45])
    k_list, theta_list, w_list = [], [], []

    for theta in [0.01, 0.03, 0.08, 0.16]:
        ks = np.linspace(-0.35, 0.35, 15)
        ws = OptionsPricer.ssvi_total_variance(ks, theta, *true_params)
        k_list.append(ks)
        theta_list.append(np.full_like(ks, theta))
        w_list.append(ws)

    k_arr = np.concatenate(k_list)
    theta_arr = np.concatenate(theta_list)
    w_obs = np.concatenate(w_list)

    fitted = OptionsPricer.calibrate_global_ssvi(k_arr, theta_arr, w_obs)
    assert fitted is not None

    obj_fit = OptionsPricer._ssvi_objective(fitted, k_arr, theta_arr, w_obs)
    obj_true = OptionsPricer._ssvi_objective(true_params, k_arr, theta_arr, w_obs)
    assert obj_fit <= obj_true + 1e-9

    w_pred = OptionsPricer.ssvi_total_variance(k_arr, theta_arr, *fitted)
    rmse = float(np.sqrt(np.mean((w_pred - w_obs) ** 2)))
    assert rmse < 2e-3

def test_compute_ssvi_inputs_uses_forward_not_spot() -> None:
    """k = 0 must occur at the forward strike F = S * exp((r - q) * t), not at spot."""
    spot, t, r, q = 100.0, 1.0, 0.06, 0.01
    forward = spot * math.exp((r - q) * t)
    strikes = np.array([spot, forward])
    ivs = np.array([0.25, 0.24])

    k_arr, w_obs = OptionsPricer.compute_ssvi_inputs(spot, strikes, ivs, t, r, q)
    assert len(k_arr) == 2
    assert k_arr[0] < 0.0  # Spot is below forward when r > q
    assert math.isclose(float(k_arr[1]), 0.0, abs_tol=1e-12)



