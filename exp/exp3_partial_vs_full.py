#!/usr/bin/env python3
"""Exp 3: Monte Carlo comparison — partial vs full information strategies.

Reproduces Table 3 from the paper:

  Scenario 1 (a < 0, mean-reverting toxicity):
    Partial-info cost ≈ −0.09456
    Full-info cost    ≈ −0.09459
    Regret            ≈ 0.03 %

  Scenario 2 (a > 0, momentum toxicity):
    Partial-info cost ≈ −0.16015
    Full-info cost    ≈ −0.16020
    Regret            ≈ 0.03 %

Both strategies are simulated on identical Brownian paths (CRN) to
obtain the lowest-variance estimator of regret.
"""

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd

from src.model_params import get_scenario1, get_scenario2, ModelParams
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
)
from src.simulation import simulate_paths
from src.plotting import plot_single_path, plot_histogram_comparison

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_PATHS = 10_000
N_STEPS = 2_000


def run_scenario(
    scenario_name: str,
    params: ModelParams,
    N_paths: int = N_PATHS,
    seed: int = 42,
) -> dict:
    """Run partial and full information comparison for one scenario."""

    log.info(f'\n{"="*60}')
    log.info(f'{scenario_name}  (N={N_paths})')
    log.info(f'{"="*60}')

    # 1. Solve deterministic coefficients
    log.info('  Solving filter and value Riccati…')
    Sigma  = solve_filter_riccati(params)
    coeffs = solve_value_coefficients(params)
    ctrl   = compute_control_coeffs(coeffs['A'], coeffs['B'], params)

    g_X, g_th, g_Y, g_P, g_0 = (
        ctrl['g_X'], ctrl['g_theta'], ctrl['g_Y'], ctrl['g_P'], ctrl['g_0']
    )

    # 2a. Partial-information strategy
    log.info('  Simulating partial-info paths…')
    res_partial = simulate_paths(
        params, N_paths,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='partial', seed=seed,
    )

    # 2b. Full-information strategy (same seed → CRN)
    log.info('  Simulating full-info paths (CRN)…')
    res_full = simulate_paths(
        params, N_paths,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='full', seed=seed,
    )

    cost_partial = res_partial['mean_cost']
    cost_full    = res_full['mean_cost']
    regret = (cost_partial - cost_full) / (abs(cost_full) + 1e-15) * 100.0

    log.info(f'  Partial-info cost : {cost_partial:.5f}')
    log.info(f'  Full-info cost    : {cost_full:.5f}')
    log.info(f'  Regret (%)        : {regret:.4f}')

    # 3. Single-path diagnostic plot
    log.info('  Generating single-path plots…')
    res_path = simulate_paths(
        params, N_paths=1,
        g_X=g_X, g_theta=g_th, g_Y=g_Y, g_P=g_P, g_0=g_0,
        Sigma_grid=Sigma, mode='partial', seed=seed + 1000, return_paths=True,
    )
    t_grid = res_path['path_t']
    sname = scenario_name.replace(' ', '_').replace('(', '').replace(')', '')

    plot_single_path(
        t_grid=t_grid,
        paths=[
            res_path['path_theta'],
            res_path['path_theta_hat'],
            res_path['path_X'],
            res_path['path_Y'],
            res_path['path_q'],
            res_path['path_P'],
        ],
        labels=['θ (true)', 'θ̂ (filter)', 'X (inventory)',
                'Y (impact)', 'q (control)', 'P (price)'],
        title=f'{scenario_name} — Single representative path',
        save_path=os.path.join(RESULTS_DIR, f'exp3_{sname}_single_path.png'),
        figsize=(12, 14),
    )

    # 4. Cost distribution histogram
    plot_histogram_comparison(
        data_list=[res_partial['all_costs'], res_full['all_costs']],
        labels=['Partial info', 'Full info'],
        title=f'{scenario_name} — Cost distributions',
        save_path=os.path.join(RESULTS_DIR, f'exp3_{sname}_cost_hist.png'),
    )

    return {
        'scenario':        scenario_name,
        'N_paths':         N_paths,
        'cost_partial':    cost_partial,
        'std_partial':     res_partial['std_cost'],
        'cost_full':       cost_full,
        'std_full':        res_full['std_cost'],
        'regret_pct':      regret,
        'mean_term_X_partial': float(np.mean(np.abs(res_partial['terminal_X']))),
        'mean_term_X_full':    float(np.mean(np.abs(res_full['terminal_X']))),
    }


def run_exp3() -> None:
    rows = []
    for name, fn in [('Scenario 1 (a<0)', get_scenario1),
                     ('Scenario 2 (a>0)', get_scenario2)]:
        params = fn()
        params.N_steps = N_STEPS
        row = run_scenario(name, params, N_paths=N_PATHS)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, 'exp3_table3.csv')
    df.to_csv(csv_path, index=False)
    log.info(f'\nTable 3 saved to {csv_path}')

    print('\n=== Exp 3: Table 3 Reproduction ===')
    cols = ['scenario', 'cost_partial', 'cost_full', 'regret_pct']
    print(df[cols].to_string(index=False))


if __name__ == '__main__':
    run_exp3()
