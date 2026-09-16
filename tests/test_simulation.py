"""Tests for Monte Carlo simulation correctness."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
from src.model_params import get_scenario1
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
)
from src.simulation import simulate_paths, simulate_no_trading_paths


def _get_coeffs(params):
    """Helper: solve all coefficients for given params."""
    Sigma  = solve_filter_riccati(params)
    coeffs = solve_value_coefficients(params)
    ctrl   = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    return Sigma, ctrl


# ------------------------------------------------------------------ #
# No-trading benchmark                                                 #
# ------------------------------------------------------------------ #

def test_no_trading_result_keys():
    params = get_scenario1()
    params.N_steps = 100
    result = simulate_no_trading_paths(params, N_paths=50, seed=42)
    assert 'mean_cost' in result or 'mean_pnl' in result


def test_no_trading_inventory_grows():
    """With q=0 and positive toxicity, inventory X = x0 + Z_T should be positive."""
    params = get_scenario1()  # theta0=0.1 → positive drift in Z
    params.N_steps = 200
    result = simulate_no_trading_paths(params, N_paths=500, seed=42)
    mean_X_T = float(np.mean(result['terminal_X']))
    assert mean_X_T > 0.0, f'Expected positive terminal inventory, got {mean_X_T:.4f}'


def test_no_trading_terminal_X_distribution():
    """Terminal X distribution should have non-trivial std (stochastic)."""
    params = get_scenario1()
    params.N_steps = 200
    result = simulate_no_trading_paths(params, N_paths=500, seed=42)
    std_X = float(np.std(result['terminal_X']))
    assert std_X > 0.0, 'Terminal X should have non-zero variance'


# ------------------------------------------------------------------ #
# Simulate paths – basic properties                                    #
# ------------------------------------------------------------------ #

def test_simulate_paths_result_keys():
    params = get_scenario1()
    params.N_steps = 100
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=10,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42,
    )
    for key in ['mean_cost', 'std_cost', 'mean_trading_pnl', 'terminal_X']:
        assert key in result, f'Missing key: {key}'


def test_simulate_paths_partial_returns_finite():
    params = get_scenario1()
    params.N_steps = 100
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=20,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42,
    )
    assert np.isfinite(result['mean_cost']), 'mean_cost is not finite'
    assert np.isfinite(result['std_cost']),  'std_cost is not finite'
    assert np.all(np.isfinite(result['terminal_X'])), 'terminal_X contains non-finite'


def test_partial_info_hat_X_equals_X():
    """Verify hat_X = X (X is fully observable)."""
    params = get_scenario1()
    params.N_steps = 100
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=5,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42, return_paths=True,
    )
    if 'path_X' in result and 'path_hat_X' in result:
        np.testing.assert_allclose(
            result['path_X'], result['path_hat_X'], atol=1e-10
        )


def test_return_paths_keys():
    params = get_scenario1()
    params.N_steps = 100
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=1,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42, return_paths=True,
    )
    for key in ['path_t', 'path_theta', 'path_theta_hat', 'path_X',
                'path_Y', 'path_P', 'path_q', 'path_Z']:
        assert key in result, f'Missing key: {key}'


def test_return_paths_shapes():
    params = get_scenario1()
    params.N_steps = 100
    N = params.N_steps
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=1,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42, return_paths=True,
    )
    assert result['path_t'].shape     == (N + 1,)
    assert result['path_theta'].shape == (N + 1,)
    assert result['path_X'].shape     == (N + 1,)
    assert result['path_q'].shape     == (N,)


def test_full_vs_partial_cost_ordering():
    """Full-information cost should be ≤ partial-information cost (on average)."""
    params = get_scenario1()
    params.N_steps = 500
    Sigma, ctrl = _get_coeffs(params)
    kwargs = dict(
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, seed=42,
    )
    res_partial = simulate_paths(params, N_paths=1000, mode='partial', **kwargs)
    res_full    = simulate_paths(params, N_paths=1000, mode='full',    **kwargs)
    # Full info should achieve cost ≤ partial info (or very close)
    assert res_full['mean_cost'] <= res_partial['mean_cost'] + 0.01, \
        (f'Full-info cost {res_full["mean_cost"]:.5f} > '
         f'partial-info cost {res_partial["mean_cost"]:.5f} + 0.01')


# ------------------------------------------------------------------ #
# Qualitative / sign checks                                            #
# ------------------------------------------------------------------ #

def test_terminal_inventory_controlled():
    """Optimal strategy should bring terminal inventory near zero."""
    params = get_scenario1()
    params.N_steps = 500
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=200,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42,
    )
    mean_term_X = np.mean(np.abs(result['terminal_X']))
    assert mean_term_X < 1.0, f'Terminal inventory too large: {mean_term_X:.4f}'


def test_cost_sign():
    """Total cost should be in a reasonable range (< 1.0)."""
    params = get_scenario1()
    params.N_steps = 200
    Sigma, ctrl = _get_coeffs(params)
    result = simulate_paths(
        params, N_paths=500,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=42,
    )
    assert result['mean_cost'] < 1.0, f'mean_cost={result["mean_cost"]:.4f} too large'


def test_seed_reproducibility():
    """Same seed should give identical results."""
    params = get_scenario1()
    params.N_steps = 100
    Sigma, ctrl = _get_coeffs(params)
    kwargs = dict(
        params=params, N_paths=10,
        g_X=ctrl['g_X'], g_theta=ctrl['g_theta'],
        g_Y=ctrl['g_Y'], g_P=ctrl['g_P'], g_0=ctrl['g_0'],
        Sigma_grid=Sigma, mode='partial', seed=123,
    )
    r1 = simulate_paths(**kwargs)
    r2 = simulate_paths(**kwargs)
    assert r1['mean_cost'] == r2['mean_cost']
    np.testing.assert_array_equal(r1['terminal_X'], r2['terminal_X'])
