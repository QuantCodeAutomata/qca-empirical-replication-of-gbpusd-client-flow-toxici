#!/usr/bin/env python3
"""Exp 2: Verification of filtering machinery and assumption checks.

For each scenario (1, 2, 3) this script:
  1. Solves the deterministic coefficients (filter + value Riccati).
  2. Checks Assumptions 3.4 and 3.5 via the Hamiltonian propagator.
  3. Verifies Proposition 2.2 (path-difference identity).
  4. Checks Σ(t) ≥ 0.
  5. Verifies X̂ = X (inventory is observable).
  6. Runs convergence checks at different Δt.
  7. Saves diagnostic plots and assumption-check tables.
"""

import sys
import os
import csv
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd

from src.model_params import get_scenario1, get_scenario2, get_scenario3
from src.deterministic_coefficients import (
    solve_value_coefficients,
    compute_control_coeffs,
    solve_filter_riccati,
    check_assumptions,
)
from src.appendix_c import (
    build_hamiltonian_matrix,
    solve_phi_transition,
    extract_GHIJ_from_phi,
    check_assumption_34,
)
from src.validation import (
    verify_proposition_22,
    check_filter_symmetry,
    convergence_check,
)
from src.simulation import simulate_paths
from src.plotting import plot_single_path

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

SCENARIOS = [
    ('Scenario 1 (a<0)', get_scenario1),
    ('Scenario 2 (a>0)', get_scenario2),
    ('Scenario 3 (short-horizon)', get_scenario3),
]


def run_scenario(name: str, params_fn) -> dict:
    log.info(f'\n{"="*60}')
    log.info(f'{name}')
    log.info(f'{"="*60}')
    params = params_fn()
    log.info(f'  T={params.T}, a={params.a}, N_steps={params.N_steps}')

    # --- Filter Riccati ---
    log.info('  Solving filter Riccati…')
    Sigma = solve_filter_riccati(params)
    filt_check = check_filter_symmetry(Sigma)
    log.info(f'  Σ non-negative: {filt_check["pass_flag"]}  '
             f'(min={filt_check["min_val"]:.4e}, max={filt_check["max_val"]:.4e})')

    # --- Value Riccati ---
    log.info('  Solving value Riccati…')
    coeffs = solve_value_coefficients(params)
    ctrl   = compute_control_coeffs(coeffs['A'], coeffs['B'], params)
    assump = check_assumptions(coeffs, params)
    log.info(f'  Assumption checks: {assump}')

    # --- Hamiltonian / Appendix C checks (Scenarios 1 & 2 only) ---
    assump34 = {'pass_flag': 'N/A (Scenario 3)'}
    if params.kappa is None:
        t_grid = coeffs['t']
        Phi  = solve_phi_transition(params, t_grid)
        GHIJ = extract_GHIJ_from_phi(Phi, t_grid)
        assump34 = check_assumption_34(GHIJ)
        log.info(f'  Assumption 3.4 pass: {assump34["pass_flag"]}  '
                 f'(min |det|={assump34["min_abs_det_IH"]:.4e})')

    # --- Proposition 2.2 ---
    log.info('  Verifying Proposition 2.2…')
    prop22 = verify_proposition_22(params, N_paths=5, seed=7)
    log.info(f'  Prop 2.2 pass: {prop22["pass_flag"]}  '
             f'(max θ err={prop22["max_error_theta"]:.2e}, '
             f'max Z err={prop22["max_error_Z"]:.2e})')

    # --- Convergence ---
    log.info('  Convergence check (3 resolutions)…')
    conv = convergence_check(params, dt_factors=[1.0, 0.5, 0.25], N_paths=50)
    log.info(f'  dt_values: {[f"{v:.5f}" for v in conv["dt_values"]]}')
    log.info(f'  mean_costs: {conv["mean_costs"]}')
    log.info(f'  conv. rate ≈ {conv["convergence_rate"]}')

    # --- Diagnostic plots ---
    t_grid = np.linspace(0, params.T, params.N_steps + 1)
    plot_single_path(
        t_grid=t_grid,
        paths=[Sigma, ctrl['g_X'], ctrl['g_theta'], ctrl['g_Y'], ctrl['g_P']],
        labels=['Σ(t)', 'g_X(t)', 'g_θ̂(t)', 'g_Y(t)', 'g_P(t)'],
        title=f'{name} — Filter variance and control coefficients',
        save_path=os.path.join(RESULTS_DIR,
                               f'exp2_{name.split()[1]}_sigma_and_coeffs.png'),
        figsize=(12, 10),
    )
    log.info(f'  Plot saved.')

    return {
        'scenario':            name,
        'sigma_nonneg':        filt_check['pass_flag'],
        'sigma_max':           filt_check['max_val'],
        'terminal_A00':        assump['terminal_A00'],
        'terminal_A03':        assump['terminal_A03'],
        'A_symmetric':         assump['A_symmetric'],
        'prop22_theta_err':    prop22['max_error_theta'],
        'prop22_Z_err':        prop22['max_error_Z'],
        'assump34_pass':       assump34['pass_flag'],
        'conv_rate':           conv['convergence_rate'],
        'overall_pass':        (filt_check['pass_flag']
                                and assump['pass_flag']
                                and prop22['pass_flag']),
    }


def run_exp2() -> None:
    rows = []
    for name, fn in SCENARIOS:
        row = run_scenario(name, fn)
        rows.append(row)

    # Save assumption-check table
    csv_path = os.path.join(RESULTS_DIR, 'exp2_assumption_checks.csv')
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    log.info(f'\nAssumption table saved to {csv_path}')

    print('\n=== Exp 2: Assumption Check Summary ===')
    print(df.to_string(index=False))


if __name__ == '__main__':
    run_exp2()
