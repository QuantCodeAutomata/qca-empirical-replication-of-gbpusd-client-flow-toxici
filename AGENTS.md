# GBPUSD Client-Flow Toxicity Optimal Control — Agent Memory

## Project overview
Quantitative finance research project implementing a partially-observed stochastic
control model for GBPUSD client-flow toxicity.  The goal is optimal execution
(control q_t) in the presence of hidden toxicity θ_t that drives client inflow Z_t.

## Source layout (`src/`)
| File | Purpose |
|------|---------|
| `__init__.py` | Empty package marker |
| `model_params.py` | `ModelParams` dataclass; `get_scenario1/2/3()` constructors |
| `deterministic_coefficients.py` | Backward value-Riccati, forward filter-Riccati, Phi matrix |
| `filter.py` | `KalmanFilter` class; `run_filter()` helper |
| `appendix_c.py` | Hamiltonian matrix L, Φ(t)=expm(Lt), GHIJ extraction |
| `validation.py` | Proposition 2.2 check, hat_X=X, Σ≥0, convergence check |
| `simulation.py` | Monte Carlo engine: `simulate_paths`, `simulate_no_trading_paths`, `simulate_misspecified_desk` |
| `empirical.py` | Synthetic GBPUSD flow data, ADV, toxicity proxy, correlation helpers |
| `plotting.py` | Matplotlib/Agg utilities: single-path, histogram, CDF, scatter |

## Experiment layout (`exp/`)
| File | Purpose |
|------|---------|
| `exp1_empirical.py` | Empirical replication of GBPUSD toxicity stylised facts |
| `exp2_filtering.py` | Riccati/filter verification, Prop 2.2, convergence checks |
| `exp3_partial_vs_full.py` | MC partial vs full info comparison; Table 3 reproduction |
| `exp4_short_horizon.py` | Scenario 3 OU alpha; c-sensitivity analysis; Figure 11 |
| `exp5_risk_mitigation.py` | P&L distribution: optimal vs no-trading; Figure 8 |
| `exp6_misspecification.py` | Naive desk (b=0 belief) vs optimal; Table 4 |

## Test layout (`tests/`)
| File | Tests |
|------|-------|
| `test_model_params.py` | ModelParams construction, all 3 scenarios, dt consistency |
| `test_deterministic_coefficients.py` | Filter Riccati (shape, positivity, IC), value Riccati (terminal cond, symmetry), control coefficients (shape, finiteness, g0=0) |
| `test_simulation.py` | No-trading keys, hat_X=X identity, path shapes, seed reproducibility, cost ordering, terminal inventory |
| `test_empirical.py` | Synthetic data schema, toxicity sign, correlation sign, aggregate/normalize/ADV |

**Total: 55 tests, all pass** (`python -m pytest tests/` from project root).

## Simulation engine notes (`simulation.py`)
- All N_paths simulated simultaneously (vectorised NumPy — no Python loops over paths).
- Pre-generated Gaussian increments: `dW_theta[N_paths, N_steps]`, `dW_Z`, `dW_M`.
- `mode='partial'`: maintains `theta_hat` via Kalman update using Σ(t)/σ² gain.
- `mode='full'`: uses true `theta` directly in control computation.
- CRN: same `seed` for partial and full gives identical Brownian increments.
- `return_paths=True`: returns single representative path (path from first of N_paths).
  Returns keys: `path_t`, `path_theta`, `path_theta_hat`, `path_X`, `path_hat_X`,
  `path_Y`, `path_P`, `path_q`, `path_Z`.
- `path_hat_X == path_X` always (X is fully observable); confirmed by unit test.
- `simulate_misspecified_desk`: runs two independent control laws (optimal/naive) on
  same Brownian shocks; returns `naive_*` and `optimal_*` key groups.
- Return dict always has: `mean_cost`, `std_cost`, `mean_trading_pnl`, `terminal_X`,
  `all_costs`.  No-trading additionally returns `mean_pnl`, `all_pnl`.

## Important terminal-condition identity
`g_P(T) = 0` by construction: terminal condition gives A(T)[0,3] = −0.5, so
  `g_P(T) = -(2*A(T)[0,3] + h[3]) / ε = -(2*(−0.5) + 1)/1 = 0`.
`g_X(T) = -2*alpha/epsilon = -200` for Scenario 1.
This is tested in `test_control_terminal_values`.

## State vector
**z = (X, θ, Y, P)** — indices 0, 1, 2, 3.
- X: desk inventory (observable, X̂ = X always)
- θ: hidden toxicity (filtered via Kalman)
- Y: transient market impact (observable, ODE-driven)
- P: mid-price (observable martingale)

## Key implementation notes

### Value Riccati ODE (`solve_value_coefficients`)
- Solved **backward** from t=T to t=0 using `scipy.integrate.solve_ivp` with
  `method='Radau'` (implicit, handles stiffness from large β=10).
- State vector is 21-dim: [A.ravel() (16), B (4), c (1)].
- Terminal conditions: A(T) = [[α,0,0,-½],[0,0,0,0],[0,0,0,0],[-½,0,0,0]],
  B(T)=0, c(T)=0.
- Output arrays are stored **forward** in time (index 0 = t=0, index N = t=T);
  achieved by reversing `sol.y` columns after backward integration.
- dc/dt formula does NOT include the σ²·A[0,0] term (follows paper convention).

### Filter Riccati (`solve_filter_riccati`)
- Scalar ODE: dΣ/dt = 2aΣ − Σ²/σ² + d², Σ(0)=0.
- Solved forward with `RK45`.
- Kalman gain κ(t) = Σ(t)/σ².
- For Scenario 1 (a=−0.4): Σ(T)≈6.9e-5.  For Scenario 2 (a=+0.4): Σ(T)≈ larger.

### Hamiltonian matrix L (`appendix_c.py`)
- 8×8 matrix for [z; p] system; constant for Scenarios 1&2.
- Φ(t) = expm(L·t), computed via `scipy.linalg.expm`.
- Backward propagator S(t) = Φ(T)·Φ(t)⁻¹ computed via `np.linalg.solve`
  (avoids explicit matrix inversion).
- At t=T: S(T)=I → GHIJ rows are standard basis vectors (verified).
- Semigroup property error: ~2e-13 (machine precision level).
- `check_assumption_34` will report `pass_flag=False` due to boundary
  degeneracy at t=T (det_IH → 0 at terminal time); this is expected.

### Scenario 2 mutability
`get_scenario2()` creates a Scenario 1 object and mutates `p.a = 0.4`.
Dataclasses are NOT frozen, so mutation works directly.

### Validation
- `verify_proposition_22`: errors ≈ 4e-16 (machine precision). ✓
- `check_filter_symmetry`: Σ≥0 always. ✓
- `convergence_check`: uses zero-control paths; reports convergence rate ≈ 2
  (better than theoretical O(Δt) due to MC variance with small N_paths).

## Python environment
- Python 3.12.13, numpy 1.26.4, scipy 1.14.1
- Run tests from `/workspace/project/` with `python3 -c "import sys; sys.path.insert(0,'.')"`
  or add the project root to PYTHONPATH.

## Scenarios
| Scenario | T | a | N_steps | Special |
|----------|---|---|---------|---------|
| 1 | 1.0 | −0.4 | 2000 | mean-reverting θ |
| 2 | 1.0 | +0.4 | 2000 | momentum θ |
| 3 | 0.04 | −0.4 | 1000 | short horizon + OU alpha (kappa=ell=1) |
