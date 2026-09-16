"""Tests for empirical data-generation and analysis tools."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from src.empirical import (
    generate_synthetic_gbpusd_flow,
    aggregate_minute_flow,
    estimate_adv,
    normalize_flow,
    estimate_toxicity_daily_mean,
    select_representative_days,
    compute_correlation_hedge_vs_flow_change,
)


# ------------------------------------------------------------------ #
# generate_synthetic_gbpusd_flow                                       #
# ------------------------------------------------------------------ #

def test_synthetic_data_shape():
    df = generate_synthetic_gbpusd_flow(n_days=10, seed=42)
    assert len(df) > 0
    assert 'timestamp' in df.columns
    assert 'signed_flow' in df.columns


def test_synthetic_data_columns():
    df = generate_synthetic_gbpusd_flow(n_days=5, seed=0)
    expected_cols = {'timestamp', 'signed_flow', 'hedge_flow', 'is_low_sensitivity'}
    assert expected_cols.issubset(set(df.columns))


def test_synthetic_data_reproducible():
    df1 = generate_synthetic_gbpusd_flow(n_days=5, seed=7)
    df2 = generate_synthetic_gbpusd_flow(n_days=5, seed=7)
    np.testing.assert_array_equal(df1['signed_flow'].values, df2['signed_flow'].values)


def test_synthetic_data_seed_differs():
    df1 = generate_synthetic_gbpusd_flow(n_days=5, seed=1)
    df2 = generate_synthetic_gbpusd_flow(n_days=5, seed=2)
    # Different seeds should produce different data
    assert not np.all(df1['signed_flow'].values == df2['signed_flow'].values)


def test_synthetic_timestamps_monotone():
    df = generate_synthetic_gbpusd_flow(n_days=10, seed=42)
    ts = pd.to_datetime(df['timestamp'])
    assert ts.is_monotonic_increasing


def test_synthetic_is_low_sensitivity_bool():
    df = generate_synthetic_gbpusd_flow(n_days=20, seed=42)
    assert df['is_low_sensitivity'].dtype == bool


# ------------------------------------------------------------------ #
# aggregate_minute_flow                                                #
# ------------------------------------------------------------------ #

def test_aggregate_returns_dataframe():
    raw = generate_synthetic_gbpusd_flow(n_days=5, seed=42)
    agg = aggregate_minute_flow(raw)
    assert isinstance(agg, pd.DataFrame)
    assert 'signed_flow' in agg.columns
    assert 'timestamp' in agg.columns


def test_aggregate_minute_count():
    raw = generate_synthetic_gbpusd_flow(n_days=5, seed=42)
    agg = aggregate_minute_flow(raw)
    # After aggregation row count should not exceed original (no row expansion)
    assert len(agg) <= len(raw)


# ------------------------------------------------------------------ #
# estimate_adv                                                         #
# ------------------------------------------------------------------ #

def test_adv_positive():
    raw = generate_synthetic_gbpusd_flow(n_days=20, seed=42)
    minute_df = aggregate_minute_flow(raw)
    adv = estimate_adv(minute_df)
    assert adv > 0.0


def test_adv_scalar():
    raw = generate_synthetic_gbpusd_flow(n_days=20, seed=42)
    minute_df = aggregate_minute_flow(raw)
    adv = estimate_adv(minute_df)
    assert isinstance(adv, float)


# ------------------------------------------------------------------ #
# normalize_flow                                                       #
# ------------------------------------------------------------------ #

def test_normalize_reduces_scale():
    raw = generate_synthetic_gbpusd_flow(n_days=20, seed=42)
    minute_df = aggregate_minute_flow(raw)
    adv = estimate_adv(minute_df)
    normed = normalize_flow(minute_df, adv)
    # After normalisation, flows should be smaller (divided by ADV > 1 typically)
    orig_std = float(minute_df['signed_flow'].std())
    norm_std = float(normed['signed_flow'].std())
    assert abs(norm_std - orig_std / adv) < 1e-10


# ------------------------------------------------------------------ #
# estimate_toxicity_daily_mean                                         #
# ------------------------------------------------------------------ #

def test_toxicity_zero_mean():
    """For zero-drift flow, toxicity (cumulative sum) should be small relative to N*sigma.

    The estimator now returns np.sum(flow), so for N=100 i.i.d. N(0,1) samples
    the cumulative sum is N(0, sqrt(N)) = N(0, 10).  We use a 4-sigma bound (40).
    """
    rng = np.random.default_rng(42)
    flow = rng.normal(0, 1, 100)
    tox = estimate_toxicity_daily_mean(flow)
    # cumulative-sum estimator: std ≈ sqrt(N) * sigma = 10 for N=100, sigma=1
    assert abs(tox) < 40.0  # 4-sigma bound; fails only with P < 0.006 %


def test_toxicity_positive_for_buy():
    """For consistently positive flow, toxicity should be positive."""
    flow = np.ones(100) * 0.1
    tox = estimate_toxicity_daily_mean(flow)
    assert tox > 0


def test_toxicity_negative_for_sell():
    """For consistently negative flow, toxicity should be negative."""
    flow = -np.ones(50) * 0.2
    tox = estimate_toxicity_daily_mean(flow)
    assert tox < 0


def test_toxicity_returns_float():
    flow = np.linspace(-1, 1, 100)
    tox = estimate_toxicity_daily_mean(flow)
    assert isinstance(tox, float)


# ------------------------------------------------------------------ #
# select_representative_days                                           #
# ------------------------------------------------------------------ #

def test_select_representative_days_returns_two():
    """Should return exactly two distinct days."""
    rng = np.random.default_rng(42)
    dates = pd.date_range('2023-09-01', periods=30, freq='D')
    tox = pd.Series(rng.normal(0, 0.1, 30), index=dates)
    near_zero, directional = select_representative_days(tox)
    assert near_zero in tox.index
    assert directional in tox.index


def test_select_representative_near_zero():
    """Near-zero day should have the smallest |toxicity|."""
    dates = pd.date_range('2023-09-01', periods=10, freq='D')
    tox = pd.Series(
        [0.0, 0.05, 0.1, 0.15, 0.2, -0.05, -0.1, -0.2, 0.3, 0.001],
        index=dates,
    )
    near_zero, _ = select_representative_days(tox)
    assert abs(tox[near_zero]) == tox.abs().min()


# ------------------------------------------------------------------ #
# compute_correlation_hedge_vs_flow_change                            #
# ------------------------------------------------------------------ #

def test_correlation_negative_for_adverse():
    """Hedge flow should correlate negatively with flow changes."""
    rng = np.random.default_rng(42)
    n = 1000
    client_flow = np.cumsum(rng.normal(0.01, 0.1, n))
    # Hedge: responds adversely to flow increases
    hedge_flow = -0.3 * np.diff(client_flow) + rng.normal(0, 0.05, n - 1)
    corr = compute_correlation_hedge_vs_flow_change(
        np.concatenate([[0], hedge_flow]), client_flow
    )
    assert corr < 0, f'Expected negative correlation, got {corr:.4f}'


def test_correlation_in_valid_range():
    rng = np.random.default_rng(0)
    n = 500
    x = rng.normal(0, 1, n)
    y = rng.normal(0, 1, n)
    corr = compute_correlation_hedge_vs_flow_change(y, np.cumsum(x))
    assert -1.0 <= corr <= 1.0


def test_flow_increment_distribution():
    """Check that flow increments are roughly centred on zero."""
    df = generate_synthetic_gbpusd_flow(n_days=20, seed=42)
    mean_flow = df['signed_flow'].mean()
    assert abs(mean_flow) < 1.0   # centred on average
