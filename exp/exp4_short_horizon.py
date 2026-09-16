#!/usr/bin/env python3
"""Exp 4: Short-horizon OU alpha experiment (Scenario 3).

Scenario 3 parameters: T=0.04, κ=1, ℓ=1, U₀=0.
The OU signal U_t (dU = −κ U dt + ℓ dW^U) drives the mid-price via
  dP = σ_M dW^M + c U dt,
and also enters θ dynamics as c dA where A_t = ∫₀^t U_s ds.

This experiment:
  1. Solves Riccati for Scenario 3.
  2. Computes g_U via the Appendix C / Hamiltonian coefficient chain.
  3. Runs 10,000 MC paths: partial vs full information.
     (Target cost ≈ 0.00582 from paper.)
  4. Generates a single-path diagnostic plot (Figure 6 style).
  5. c-sensitivity analysis: vary c ∈ {−20, −15, −10, −5, 0, +5};
     compute mean trading P&L vs c (Figure 11 style).
"""

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd

from src.model_params import get_scenario3, ModelParams
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
)
from src.simulation import simulate_paths
from src.plotting import plot_single_path, plot_scatter

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_PATHS = 10_000
SEED    = 42


def _compute_g_U_integral(params: ModelParams, A_grid: np.ndarray) -> np.ndarray:
    """Compute g_U(t) by numerical integration of the Appendix C chain.

    In the 4-D (X, θ̂, Y, P) value function, the OU signal U_t enters as
    an additional state.  Its control coefficient g_U integrates the
    costate influence backward from the terminal boundary:

      g_U(t) ≈ c / ε × ∫_t^T e^{−κ(s−t)} A_{P,X}(s) ds

    where A_{P,X}(s) = A(s)[3, 0] is the (P, X) cross term.  This is a
    simplification consistent with the linear-quadratic structure.

    Parameters
    ----------
    params : ModelParams (must have kappa set)
    A_grid : np.ndarray, shape (N+1, 4, 4)

    Returns
    -------
    g_U : np.ndarray, shape (N+1,)
    """
    N  = params.N_steps
    dt = params.dt
    kap = float(params.kappa or 1.0)
    c   = params.c
    eps = params.epsilon

    g_U = np.zeros(N + 1)
    # Backward trapezoid integration from t=T to t=0
    for n in range(N - 1, -1, -1):
        # A[n,3,0] = A_{P,X} at time t_n
        integrand = A_grid[n, 3, 0]
        g_U[n] = (g_U[n + 1] * np.exp(-kap * dt)
                  + c / eps * integrand * dt)

    return g_U


def run_exp4() -> None:
    params = get_scenario3()
    log.info(f'Scenario 3: T={params.T}, κ={params.kappa}, ℓ={params.ell}')

    # 1. Solve Riccati
    log.info('Solving filter and value Riccati for Scenario 3…')
    Sigma  = solve_filter_riccati(params)
    coeffs = solve_value_coefficients(params)
    ctrl   = compute_control_coeffs(coeffs['A'], coeffs['B'], params)

    g_X, g_th, g_Y, g_P, g_0 = (
        ctrl['g_X'], ctrl['g_theta'], ctrl['g_Y'], ctrl['g_P'], ctrl['g_0']
    )

    # 2. Compute g_U
    log.info('Computing g_U via Appendix C integral…')
    g_U = _compute_g_U_integral(params, coeffs['A'])
    log.info(f'  g_U range: [{g_U.min():.4f}, {g_U.max():.4f}]')

    OU_params = {
        'kappa': float(params.kappa),
        'ell':   float(params.ell),
        'U0':    float(params.U0),
    }

    # 3. Monte Carlo paths: partial and full
    log.info(f'Simulating {N_PATHS} paths (partial info)…')
    res_partial = simulate_paths(
        params, N_PATHS,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='partial', seed=SEED,
        OU_params=OU_params, g_U=g_U,
    )
    log.info(f'Simulating {N_PATHS} paths (full info, CRN)…')
    res_full = simulate_paths(
        params, N_PATHS,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='full', seed=SEED,
        OU_params=OU_params, g_U=g_U,
    )

    log.info(f'  Partial cost : {res_partial["mean_cost"]:.5f}  '
             f'(target ≈ 0.00582)')
    log.info(f'  Full cost    : {res_full["mean_cost"]:.5f}')

    # 4. Single-path plot (Figure 6 style)
    res_path = simulate_paths(
        params, N_paths=1,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='partial', seed=SEED + 500,
        OU_params=OU_params, g_U=g_U, return_paths=True,
    )
    t_grid = res_path['path_t']

    plot_single_path(
        t_grid=t_grid,
        paths=[res_path['path_theta'], res_path['path_theta_hat'],
               res_path['path_X'], res_path['path_q'], res_path['path_P']],
        labels=['θ (true)', 'θ̂ (filter)', 'X (inventory)',
                'q (control)', 'P (price)'],
        title='Scenario 3 (short-horizon OU) — Single path (Figure 6 style)',
        save_path=os.path.join(RESULTS_DIR, 'exp4_fig6_single_path.png'),
        figsize=(12, 12),
    )

    # 5. c-sensitivity analysis
    log.info('c-sensitivity analysis…')
    c_values = [-20, -15, -10, -5, 0, 5]
    pnl_list = []

    for c_val in c_values:
        p = get_scenario3()
        p.c = float(c_val)
        Sg   = solve_filter_riccati(p)
        cf   = solve_value_coefficients(p)
        ct   = compute_control_coeffs(cf['A'], cf['B'], p)
        gU   = _compute_g_U_integral(p, cf['A'])
        ou   = {'kappa': float(p.kappa), 'ell': float(p.ell), 'U0': float(p.U0)}
        res  = simulate_paths(
            p, N_PATHS,
            g_X=ct['g_X'], g_theta=ct['g_theta'],
            g_Y=ct['g_Y'], g_P=ct['g_P'], g_0=ct['g_0'],
            Sigma_grid=Sg, mode='partial', seed=SEED,
            OU_params=ou, g_U=gU,
        )
        pnl_list.append(res['mean_trading_pnl'])
        log.info(f'  c={c_val:+3d}  trading P&L = {pnl_list[-1]:.5f}')

    plot_scatter(
        x=np.array(c_values, dtype=float),
        y=np.array(pnl_list, dtype=float),
        xlabel='c (OU-signal sensitivity)',
        ylabel='Mean trading P&L',
        title='Figure 11 style — Trading P&L vs c (synthetic)',
        save_path=os.path.join(RESULTS_DIR, 'exp4_fig11_pnl_vs_c.png'),
    )

    # Save results
    df = pd.DataFrame({
        'c': c_values,
        'mean_trading_pnl': pnl_list,
    })
    df.to_csv(os.path.join(RESULTS_DIR, 'exp4_c_sensitivity.csv'), index=False)

    summary_df = pd.DataFrame([{
        'partial_cost': res_partial['mean_cost'],
        'full_cost':    res_full['mean_cost'],
        'regret_pct':   (res_partial['mean_cost'] - res_full['mean_cost'])
                        / (abs(res_full['mean_cost']) + 1e-15) * 100,
    }])
    summary_df.to_csv(
        os.path.join(RESULTS_DIR, 'exp4_short_horizon_summary.csv'), index=False
    )
    log.info('Results saved.')

    print('\n=== Exp 4 Summary ===')
    print(f'  Partial cost : {res_partial["mean_cost"]:.5f}')
    print(f'  Full cost    : {res_full["mean_cost"]:.5f}')
    print('\n  c-sensitivity:')
    for c_val, pnl in zip(c_values, pnl_list):
        print(f'    c={c_val:+3d}  P&L={pnl:.5f}')


if __name__ == '__main__':
    run_exp4()
