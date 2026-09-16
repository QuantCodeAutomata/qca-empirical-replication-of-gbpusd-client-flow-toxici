#!/usr/bin/env python3
"""Exp 6: Naive-desk misspecification study.

Studies the cost of ignoring the b parameter (execution feedback on toxicity).
The naive desk believes b = 0 and runs the corresponding optimal strategy;
the informed desk uses the true b.

Reproduces Table 4 from the paper (qualitative targets):
  b = −0.1:  naive ≈ −0.0834,  optimal ≈ −0.0840
  b = −0.2:  naive ≈ −0.0876,  optimal ≈ −0.0903
  b = −0.3:  naive ≈ −0.0918,  optimal ≈ −0.0985
  b = −0.4:  naive ≈ −0.0961,  optimal ≈ −0.1091

Also generates:
  • Figure 9 style: single-path illustration for true b = −0.25.
  • Figure 10 style: P&L histogram for naive vs optimal desk.
"""

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd

from src.model_params import get_scenario1, ModelParams
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
)
from src.simulation import simulate_misspecified_desk, simulate_paths
from src.plotting import plot_single_path, plot_histogram_comparison

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_PATHS = 2_000
SEED    = 42


def _solve_for_b(base_params: ModelParams, b_val: float) -> tuple:
    """Solve Riccati for a specific b value, return (Sigma, ctrl_dict)."""
    import copy
    p = copy.copy(base_params)
    p.b = b_val
    Sigma  = solve_filter_riccati(p)
    coeffs = solve_value_coefficients(p)
    ctrl   = compute_control_coeffs(coeffs['A'], coeffs['B'], p)
    return Sigma, ctrl


def run_exp6() -> None:
    base = get_scenario1()

    true_b_values = [-0.1, -0.2, -0.3, -0.4]
    rows = []

    for true_b in true_b_values:
        log.info(f'\ntrue b = {true_b}')

        import copy
        params_true = copy.copy(base)
        params_true.b = true_b

        # Optimal desk (knows true b)
        Sigma_true, ctrl_true = _solve_for_b(base, true_b)

        # Naive desk (believes b = 0)
        Sigma_belief, ctrl_belief = _solve_for_b(base, 0.0)

        result = simulate_misspecified_desk(
            params_true, N_PATHS,
            g_X_true=ctrl_true['g_X'],   g_theta_true=ctrl_true['g_theta'],
            g_Y_true=ctrl_true['g_Y'],   g_P_true=ctrl_true['g_P'],
            g_0_true=ctrl_true['g_0'],
            g_X_belief=ctrl_belief['g_X'],  g_theta_belief=ctrl_belief['g_theta'],
            g_Y_belief=ctrl_belief['g_Y'],  g_P_belief=ctrl_belief['g_P'],
            g_0_belief=ctrl_belief['g_0'],
            Sigma_true=Sigma_true,
            Sigma_belief=Sigma_belief,
            seed=SEED,
        )

        log.info(f'  Naive cost   : {result["naive_mean_cost"]:.5f}')
        log.info(f'  Optimal cost : {result["optimal_mean_cost"]:.5f}')
        # cost_gain = naive - optimal (positive = improvement from correct specification)
        cost_gain = result['naive_mean_cost'] - result['optimal_mean_cost']
        log.info(f'  Gain from correct model: {cost_gain:.5f}')

        rows.append({
            'true_b':             true_b,
            'naive_mean_cost':    result['naive_mean_cost'],
            'optimal_mean_cost':  result['optimal_mean_cost'],
            'naive_std_cost':     result['naive_std_cost'],
            'optimal_std_cost':   result['optimal_std_cost'],
            'cost_gain':          cost_gain,
            'naive_trading_pnl':  result['naive_trading_pnl'],
            'optimal_trading_pnl': result['optimal_trading_pnl'],
        })

        # Figure 10 style: histogram for this b value
        plot_histogram_comparison(
            data_list=[result['naive_all_costs'], result['optimal_all_costs']],
            labels=[f'Naive (b=0 belief)', f'Optimal (true b={true_b})'],
            title=f'Figure 10 style — Cost distribution: b={true_b}',
            save_path=os.path.join(
                RESULTS_DIR, f'exp6_fig10_hist_b{int(abs(true_b)*10):02d}.png'
            ),
        )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, 'exp6_table4.csv')
    df.to_csv(csv_path, index=False)
    log.info(f'\nTable 4 saved to {csv_path}')

    # Figure 9 style: single-path illustration for b = -0.25
    log.info('\nGenerating Figure 9 style plot (true b = -0.25)…')
    import copy
    params_25 = copy.copy(base)
    params_25.b = -0.25
    Sigma_25, ctrl_25 = _solve_for_b(base, -0.25)

    res_path = simulate_paths(
        params_25, N_paths=1,
        g_X=ctrl_25['g_X'], g_theta=ctrl_25['g_theta'],
        g_Y=ctrl_25['g_Y'], g_P=ctrl_25['g_P'], g_0=ctrl_25['g_0'],
        Sigma_grid=Sigma_25, mode='partial', seed=SEED, return_paths=True,
    )
    t_grid = res_path['path_t']
    plot_single_path(
        t_grid=t_grid,
        paths=[res_path['path_theta'], res_path['path_theta_hat'],
               res_path['path_X'], res_path['path_q']],
        labels=['θ (true)', 'θ̂ (filter)', 'X (inventory)', 'q (control)'],
        title='Figure 9 style — Single path, true b=−0.25',
        save_path=os.path.join(RESULTS_DIR, 'exp6_fig9_single_path_b025.png'),
    )

    print('\n=== Exp 6: Table 4 Reproduction ===')
    cols = ['true_b', 'naive_mean_cost', 'optimal_mean_cost', 'cost_gain']
    print(df[cols].to_string(index=False))


if __name__ == '__main__':
    run_exp6()
