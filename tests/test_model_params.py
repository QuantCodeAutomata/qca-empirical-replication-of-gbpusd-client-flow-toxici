"""Tests for model parameter initialization and scenario factories."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
from src.model_params import get_scenario1, get_scenario2, get_scenario3, ModelParams


def test_scenario1_params():
    p = get_scenario1()
    assert p.T == 1.0
    assert p.a == -0.4
    assert p.b == -0.25
    assert p.dt == p.T / p.N_steps


def test_scenario2_params():
    p = get_scenario2()
    assert p.a == 0.4   # momentum
    assert p.T == 1.0


def test_scenario3_params():
    p = get_scenario3()
    assert p.T == 0.04
    assert p.kappa is not None
    assert p.ell is not None


def test_dt_consistency():
    p = get_scenario1()
    assert abs(p.dt * p.N_steps - p.T) < 1e-10


def test_scenario1_full_params():
    p = get_scenario1()
    assert p.epsilon == 1.0
    assert p.beta == 10.0
    assert p.lam == 0.1
    assert p.alpha == 100.0
    assert p.c == -10.0
    assert p.d == 0.01
    assert p.sigma == 0.1
    assert abs(p.sigma_M - 6.3e-3) < 1e-12
    assert p.x0 == 0.0
    assert p.theta0 == 0.1
    assert p.p0 == 1.34
    assert p.Z0 == 0.0
    assert p.Y0 == 0.0


def test_scenario2_inherits_from_scenario1():
    p1 = get_scenario1()
    p2 = get_scenario2()
    # Only 'a' differs
    assert p2.T == p1.T
    assert p2.b == p1.b
    assert p2.epsilon == p1.epsilon
    assert p2.alpha == p1.alpha
    assert p2.a != p1.a


def test_scenario3_ou_params():
    p = get_scenario3()
    assert p.kappa == 1.0
    assert p.ell == 1.0
    assert p.U0 == 0.0
    assert p.T == 0.04


def test_scenario1_no_ou():
    p = get_scenario1()
    assert p.kappa is None
    assert p.ell is None


def test_modelparams_defaults():
    # ModelParams with only required fields (all others default)
    p = ModelParams(
        T=0.5, epsilon=1.0, beta=10.0, lam=0.1, alpha=50.0,
        a=-0.2, b=-0.1, c=0.0, d=0.01,
        sigma=0.1, sigma_M=0.01,
    )
    assert p.N_steps == 2000
    assert p.x0 == 0.0
    assert p.kappa is None
    assert p.dt == 0.5 / 2000
