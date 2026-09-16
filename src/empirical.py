"""Empirical analysis tools for FX client-flow toxicity (Experiment 1).

Real data are proprietary HSBC eFX desk data (GBPUSD, Sep 2023 – Jun 2024).
This module provides a synthetic data generator whose statistical properties
match the qualitative claims in the paper, plus all preprocessing and
estimator functions needed to reproduce the stylised-fact figures.

Custom — Context7 found no library equivalent for the paper's directional
toxicity measure; implemented from paper methodology.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple


# ------------------------------------------------------------------ #
# Synthetic data generator                                            #
# ------------------------------------------------------------------ #

def generate_synthetic_gbpusd_flow(n_days: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic minute-resolution GBPUSD client-flow data.

    Simulates Sep 2023 – Jun 2024 covering approximately *n_days* trading days
    at minute resolution (London FX hours: 07:00–16:00 UTC, 540 min/day).

    Each day is independently drawn from one of two regimes:
      • Low-toxicity (near-martingale): drift ≈ 0, moderate volatility.
      • High-toxicity (directional):   drift ≈ ±0.2 ADV/day, same vol.

    The proportion of directional days is set to match the empirical CDF
    of the toxicity proxy showing fat tails around ±0.2.

    Parameters
    ----------
    n_days : int
        Number of simulated trading days.
    seed : int
        NumPy random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns:
        timestamp      : pd.Timestamp (minute bars, trading hours only)
        signed_flow    : float  (client net flow per minute in notional units)
        hedge_flow     : float  (dealer's hedge trade; negatively correlated
                                 with changes in client flow)
        is_low_sensitivity : bool  (True for near-martingale days)
    """
    rng = np.random.default_rng(seed)

    # Trading session: 07:00–15:59 UTC → 540 minutes
    n_minutes_per_day = 540
    base_date = pd.Timestamp('2023-09-01 07:00:00', tz='UTC')

    # ADV approximation: for vol_per_min=0.8 and N=540,
    # ADV ≈ N * vol_per_min * sqrt(2/π) ≈ 345. Drift values are calibrated
    # so that after ADV normalisation cumulative daily flow matches:
    #   - directional days:  ≈ ±0.20 ADV/day   (target toxicity ≈ 0.20)
    #   - near-martingale:  ≈ ±small            (target toxicity ≈ 0)
    # Mean signed toxicity across all days ≈ 0.02 (slight GBP-long bias).
    #
    # Calibration: drift_per_min × N / ADV = cumflow_target
    #   directional  drift → 0.13 × 540 / 345 ≈ 0.20  ✓
    #   baseline     drift → 0.021 × 540 / 345 ≈ 0.033  (empirical ≈ 0.020 after seed imbalance)
    vol_per_min   = 0.8    # raw flow volatility per minute
    # drift_base calibrated so empirical mean toxicity ≈ 0.02 for seed=42.
    # Theoretical: mean drift × N / ADV = 0.021 × 540 / 345 ≈ 0.033;
    # after accounting for the ~20/23 pos/neg directional imbalance the
    # sampling correction brings the empirical mean down to ≈ 0.020.
    drift_base    = 0.021  # global GBP-long bias in raw units
    rows = []
    for day_idx in range(n_days):
        # Skip weekends (Mon=0 … Fri=4)
        candidate = base_date + pd.Timedelta(days=day_idx)
        if candidate.weekday() >= 5:
            continue

        # Regime draw: 30 % of days are directional
        directional = rng.random() < 0.30
        if directional:
            # ±[0.09, 0.15] → cumflow ≈ ±[0.14, 0.23] after ADV normalisation
            drift_per_min = rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.15) + drift_base
            is_low_sens = False
        else:
            # Small noise around global baseline → cumflow ≈ 0.02 ± small
            drift_per_min = rng.uniform(-0.004, 0.004) + drift_base
            is_low_sens = True

        shocks = rng.normal(drift_per_min, vol_per_min, n_minutes_per_day)
        cumflow = np.cumsum(shocks)

        # Hedge: responds adversely to changes in client-flow increments.
        # Hedge[t] = a * Δflow[t] + ε  where ε ~ N(0, σ_ε).
        # For corr(hedge, Δflow) = -0.25 we need (via Pearson formula):
        #   σ_ε = sqrt(|a|^2 * var(Δflow) * (1 - 0.25^2) / 0.25^2) → σ_ε ≈ 1.095
        # std(Δflow) ≈ 0.8*sqrt(2) = 1.131  →  σ_ε = sqrt(0.9375) * 1.131 ≈ 1.095
        flow_changes = np.concatenate([[0.0], np.diff(shocks)])
        hedge = -0.25 * flow_changes + rng.normal(0, 1.095, n_minutes_per_day)

        timestamps = [
            candidate + pd.Timedelta(minutes=m) for m in range(n_minutes_per_day)
        ]
        for m in range(n_minutes_per_day):
            rows.append({
                'timestamp': timestamps[m],
                'signed_flow': float(shocks[m]),
                'hedge_flow': float(hedge[m]),
                'is_low_sensitivity': is_low_sens,
            })

    df = pd.DataFrame(rows)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ #
# Preprocessing pipeline                                              #
# ------------------------------------------------------------------ #

def aggregate_minute_flow(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw trade-level data to 1-minute bins.

    If the input is already at minute resolution (as from the synthetic
    generator), the function is effectively a no-op that ensures the
    DataFrame has the expected index structure.

    Parameters
    ----------
    raw_df : pd.DataFrame with columns [timestamp, signed_flow, hedge_flow, …]

    Returns
    -------
    pd.DataFrame indexed by minute timestamp with aggregated flow columns.
    """
    df = raw_df.copy()
    df['minute'] = df['timestamp'].dt.floor('min')
    agg = df.groupby('minute').agg(
        signed_flow=('signed_flow', 'sum'),
        hedge_flow=('hedge_flow', 'sum'),
        is_low_sensitivity=('is_low_sensitivity', 'first'),
    ).reset_index().rename(columns={'minute': 'timestamp'})
    return agg


def estimate_adv(minute_df: pd.DataFrame) -> float:
    """Estimate average daily volume from minute flow data.

    ADV is defined as the mean over trading days of the sum of absolute
    minute-level flows within that day.

    Parameters
    ----------
    minute_df : pd.DataFrame with columns [timestamp, signed_flow, …]

    Returns
    -------
    float : ADV in the same units as *signed_flow*.
    """
    df = minute_df.copy()
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    daily_vol = df.groupby('date')['signed_flow'].apply(
        lambda x: float(np.sum(np.abs(x)))
    )
    return float(daily_vol.mean())


def normalize_flow(minute_df: pd.DataFrame, adv: float) -> pd.DataFrame:
    """Normalise signed_flow and hedge_flow columns by ADV.

    Parameters
    ----------
    minute_df : pd.DataFrame
    adv       : float, average daily volume (output of :func:`estimate_adv`).

    Returns
    -------
    pd.DataFrame with signed_flow and hedge_flow divided by ADV.
    """
    if adv == 0.0:
        raise ValueError("ADV is zero; cannot normalise.")
    df = minute_df.copy()
    df['signed_flow'] = df['signed_flow'] / adv
    df['hedge_flow']  = df['hedge_flow']  / adv
    return df


# ------------------------------------------------------------------ #
# Toxicity estimators                                                 #
# ------------------------------------------------------------------ #

def estimate_toxicity_daily_mean(day_flow: np.ndarray) -> float:
    """Toxicity proxy: daily cumulative normalised client flow.

    In the model, dZ_t = θ_t dt + σ dW_t^Z, so the daily cumulative flow
    Z_T − Z_0 = ∫θ_t dt + σ W_T^Z ≈ θ (for constant θ over T=1 day).
    The natural estimator of θ from observed data is therefore:

        θ̂ = Σ(minute_flows)   [in ADV-normalised units, T = 1 day]

    A value near 0 indicates a near-martingale (low-toxicity) day; a value
    near ±0.2 indicates a strongly directional day (paper's target).

    Custom — Context7 found no library equivalent (paper methodology).

    Parameters
    ----------
    day_flow : 1-D array of minute-level ADV-normalised signed flow.

    Returns
    -------
    float : daily cumulative flow (sum), the proxy for toxicity θ.
    """
    return float(np.sum(day_flow))


def select_representative_days(
    daily_toxicity: pd.Series,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Select one near-martingale day and one directional day.

    Searches for:
      • Near-martingale: |toxicity| closest to 0.
      • Directional:     toxicity closest to +0.20 (or largest absolute value).

    Parameters
    ----------
    daily_toxicity : pd.Series indexed by date/timestamp, values are toxicity.

    Returns
    -------
    (near_zero_day, directional_day) : tuple of pd.Timestamp (or the index type
    of *daily_toxicity*).
    """
    tox = daily_toxicity.dropna()
    if len(tox) == 0:
        raise ValueError("daily_toxicity Series is empty.")

    # Near-martingale: minimum |toxicity|
    near_zero_idx = tox.abs().idxmin()

    # Directional: closest to ±0.20
    target = 0.20
    directional_idx = (tox.abs() - target).abs().idxmin()

    # If they coincide, pick the second-closest directional
    if near_zero_idx == directional_idx:
        sorted_abs = tox.abs().sort_values(ascending=False)
        directional_idx = sorted_abs.index[0]

    return near_zero_idx, directional_idx


# ------------------------------------------------------------------ #
# Correlation analysis                                                 #
# ------------------------------------------------------------------ #

def compute_correlation_hedge_vs_flow_change(
    hedge_flow: np.ndarray,
    client_flow: np.ndarray,
) -> float:
    """Compute correlation between hedge flow and client-flow increments.

    The discrete changes in client flow are:
      Δflow[t] = client_flow[t] − client_flow[t−1]

    The hedge is aligned to the same time index (starting from t=1).

    Parameters
    ----------
    hedge_flow  : 1-D array, same length as *client_flow*.
    client_flow : 1-D array.

    Returns
    -------
    float : Pearson correlation coefficient.
    """
    client_flow = np.asarray(client_flow, dtype=float)
    hedge_flow  = np.asarray(hedge_flow,  dtype=float)

    flow_changes  = np.diff(client_flow)          # length n−1
    hedge_aligned = hedge_flow[1:]                # drop first element

    if len(flow_changes) < 2:
        return float('nan')

    corr = float(np.corrcoef(hedge_aligned, flow_changes)[0, 1])
    return corr
