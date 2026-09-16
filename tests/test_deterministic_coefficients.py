"""Tests for the Riccati ODE solver and control coefficient extraction."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
from src.model_params import get_scenario1, get_scenario2
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
)


# ------------------------------------------------------------------ #
# Filter Riccati                                                       #
# ------------------------------------------------------------------ #

def test_filter_riccati_positive():
    params = get_scenario1()
    Sigma = solve_filter_riccati(params)
    assert np.all(Sigma >= 0), 'Sigma must be non-negative'


def test_filter_riccati_shape():
    params = get_scenario1()
    Sigma = solve_filter_riccati(params)
    assert Sigma.shape == (params.N_steps + 1,)


def test_filter_riccati_initial_zero():
    params = get_scenario1()
    Sigma = solve_filter_riccati(params)
    assert abs(Sigma[0]) < 1e-10, 'Σ(0) should be zero (θ₀ known)'


def test_filter_riccati_converges():
    """For mean-reverting toxicity (a<0) Sigma should reach a positive steady state."""
    params = get_scenario1()
    Sigma = solve_filter_riccati(params)
    assert Sigma[-1] >= 0
    # Sigma should grow from 0 and stabilise (not blow up)
    assert np.isfinite(Sigma[-1])
    assert Sigma[-1] < 1e4


def test_filter_riccati_momentum():
    """Scenario 2 (a>0) Sigma may be larger but must stay non-negative."""
    params = get_scenario2()
    Sigma = solve_filter_riccati(params)
    assert np.all(Sigma >= 0)


# ------------------------------------------------------------------ #
# Value Riccati                                                        #
# ------------------------------------------------------------------ #

def test_riccati_terminal_condition():
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    A_T = coeffs['A'][-1]  # at t = T
    assert abs(A_T[0, 0] - params.alpha) < 1e-6,  f'A(T)[0,0] = {A_T[0,0]}'
    assert abs(A_T[0, 3] - (-0.5)) < 1e-6,         f'A(T)[0,3] = {A_T[0,3]}'
    assert abs(A_T[1, 1]) < 1e-6,                   f'A(T)[1,1] = {A_T[1,1]}'


def test_riccati_terminal_symmetry():
    """A(T) must be symmetric."""
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    A_T = coeffs['A'][-1]
    np.testing.assert_allclose(A_T, A_T.T, atol=1e-10)


def test_riccati_output_shape():
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    N = params.N_steps
    assert coeffs['A'].shape == (N + 1, 4, 4)
    assert coeffs['B'].shape == (N + 1, 4)


def test_riccati_A_symmetric_throughout():
    """A(t) should remain approximately symmetric for all t."""
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    A = coeffs['A']
    sym_err = float(np.max(np.abs(A - A.transpose(0, 2, 1))))
    assert sym_err < 1e-6, f'Max symmetry error: {sym_err}'


# ------------------------------------------------------------------ #
# Control coefficients                                                 #
# ------------------------------------------------------------------ #

def test_control_coefficients_shape():
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    ctrl = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    N = params.N_steps
    assert ctrl['g_X'].shape     == (N + 1,)
    assert ctrl['g_theta'].shape == (N + 1,)
    assert ctrl['g_Y'].shape     == (N + 1,)
    assert ctrl['g_P'].shape     == (N + 1,)
    assert ctrl['g_0'].shape     == (N + 1,)


def test_control_coefficients_finite():
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    ctrl = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    for key, arr in ctrl.items():
        assert np.all(np.isfinite(arr)), f'{key} contains non-finite values'


def test_control_coefficients_scenario2():
    """Momentum scenario (a>0) should produce non-trivial g_theta."""
    params = get_scenario2()
    coeffs = solve_value_coefficients(params)
    ctrl = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    assert not np.allclose(ctrl['g_theta'], 0), \
        'g_theta should be non-zero for momentum scenario'


def test_control_g0_zero():
    """g_0 should be identically zero (no affine offset with B(T)=0)."""
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    ctrl = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    np.testing.assert_allclose(ctrl['g_0'], 0.0, atol=1e-10)


def test_control_terminal_values():
    """At t=T the control coefficients follow directly from A(T).

    From A(T): g_X(T) = -2*alpha/eps (large), g_P(T) = 0 (by construction:
    2*A(T)[0,3] + h[3] = 2*(-0.5) + 1 = 0, the terminal control is zero).
    """
    params = get_scenario1()
    coeffs = solve_value_coefficients(params)
    ctrl = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    # g_X(T) = -2*alpha/eps (large negative)
    expected_gX_T = -2.0 * params.alpha / params.epsilon
    assert abs(ctrl['g_X'][-1] - expected_gX_T) < 1e-4, \
        f'g_X(T) = {ctrl["g_X"][-1]:.4f}, expected {expected_gX_T:.4f}'
    # g_P(T) = 0 by construction of the terminal condition
    assert abs(ctrl['g_P'][-1]) < 1e-6, \
        f'g_P(T) = {ctrl["g_P"][-1]:.2e} should be ~0 at terminal'
