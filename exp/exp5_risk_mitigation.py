#!/usr/bin/env python3
"""Exp 5: P&L distribution comparison — optimal strategy vs no-trading benchmark.

Uses Scenario 1 parameters with 10,000 MC paths.
Both strategies are run on the same Brownian shocks (CRN) to permit
direct path-by-path comparison.

Reproduces Figure 8 style:
  • Histograms of trading P&L: optimal vs no-trading (warehouse).
  • Shows the risk compression achieved by the optimal control.
"""

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd

from src.model_params import get_scenario1
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
)
from src.simulation import simulate_paths, simulate_no_trading_paths
from src.plotting import plot_histogram_comparison, plot_cdf

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_PATHS = 10_000
SEED    = 42


def run_exp5() -> None:
    params = get_scenario1()
    log.info(f'Scenario 1: T={params.T}, a={params.a}')

    # Solve coefficients
    log.info('Solving Riccati systems…')
    Sigma  = solve_filter_riccati(params)
    coeffs = solve_value_coefficients(params)
    ctrl   = compute_control_coeffs(coeffs['A'], coeffs['B'], params)

    g_X, g_th, g_Y, g_P, g_0 = (
        ctrl['g_X'], ctrl['g_theta'], ctrl['g_Y'], ctrl['g_P'], ctrl['g_0']
    )

    # Optimal strategy
    log.info(f'Simulating optimal strategy ({N_PATHS} paths)…')
    res_opt = simulate_paths(
        params, N_PATHS,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='partial', seed=SEED,
    )

    # No-trading benchmark (same seed for CRN)
    log.info(f'Simulating no-trading benchmark ({N_PATHS} paths)…')
    res_nt = simulate_no_trading_paths(params, N_PATHS, seed=SEED)

    # Compute trading P&L and total P&L
    pnl_opt = res_opt['mean_trading_pnl']
    pnl_nt  = res_nt['mean_pnl']

    log.info(f'  Optimal  — mean cost: {res_opt["mean_cost"]:.5f}, '
             f'std cost: {res_opt["std_cost"]:.5f}')
    log.info(f'  No-trade — mean cost: {res_nt["mean_cost"]:.5f}, '
             f'std cost: {res_nt["std_cost"]:.5f}')
    log.info(f'  Optimal  trading P&L: {pnl_opt:.5f}')
    log.info(f'  No-trade P&L:         {pnl_nt:.5f}')

    # Figure 8 style — histogram of total cost distribution
    plot_histogram_comparison(
        data_list=[res_opt['all_costs'], res_nt['all_costs']],
        labels=['Optimal (partial info)', 'No-trading benchmark'],
        title='Figure 8 style — Cost distributions: optimal vs no-trading',
        save_path=os.path.join(RESULTS_DIR, 'exp5_fig8_cost_histogram.png'),
        bins=80,
    )

    # CDF of costs
    plot_cdf(
        data_list=[res_opt['all_costs'], res_nt['all_costs']],
        labels=['Optimal', 'No-trading'],
        title='CDF of total cost: optimal vs no-trading benchmark',
        save_path=os.path.join(RESULTS_DIR, 'exp5_cost_cdf.png'),
    )

    # CDF of terminal inventory
    plot_cdf(
        data_list=[res_opt['terminal_X'], res_nt['terminal_X']],
        labels=['Optimal X_T', 'No-trading X_T'],
        title='CDF of terminal inventory X_T',
        save_path=os.path.join(RESULTS_DIR, 'exp5_terminal_X_cdf.png'),
    )

    # Quantile statistics
    q_levels = [0.05, 0.25, 0.50, 0.75, 0.95]
    rows = []
    for label, data in [('optimal', res_opt['all_costs']),
                        ('no_trade', res_nt['all_costs'])]:
        row = {'strategy': label, 'mean': float(np.mean(data)),
               'std': float(np.std(data))}
        for q in q_levels:
            row[f'q{int(q*100):02d}'] = float(np.quantile(data, q))
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, 'exp5_pnl_distributions.csv')
    df.to_csv(csv_path, index=False)
    log.info(f'Results saved to {csv_path}')

    print('\n=== Exp 5: Risk Mitigation Summary ===')
    print(df.to_string(index=False))
    print(f'\n  Risk compression (std ratio): '
          f'{res_opt["std_cost"] / (res_nt["std_cost"] + 1e-15):.4f}')


if __name__ == '__main__':
    run_exp5()
