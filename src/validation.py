"""Numerical validation routines for the GBPUSD toxicity control model.

Verifies theoretical properties of the model and its numerical discretisation:

  • Proposition 2.2 — the difference (Δθ, ΔZ) between controlled and
    uncontrolled paths satisfies an explicit integral formula.
  • Identity X̂_t = X_t — inventory is observable, so filtered equals true.
  • Non-negativity of the filter Riccati solution Σ(t) ≥ 0.
  • Weak convergence of the Euler–Maruyama cost as Δt → 0.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model_params import ModelParams


# ======================================================================= #
# Internal simulation helpers                                               #
# ======================================================================= #

def _simulate_pair(
    params: ModelParams,
    q_path: np.ndarray,
    rng: np.random.Generator,
    N: int,
) -> dict:
    """Simulate the uncontrolled (q=0) and controlled (q=q_path) paths.

    Both simulations share the *same* Brownian increments so that the
    difference process can be compared against the analytic formula of
    Proposition 2.2.

    Parameters
    ----------
    params : ModelParams
    q_path : np.ndarray, shape (N,)  — control trajectory
    rng : np.random.Generator
    N : int  — number of time steps (may differ from params.N_steps)

    Returns
    -------
    dict with keys:
      'theta0', 'thetaq' : np.ndarray, shape (N+1,)  — uncontrolled / controlled
      'Z0', 'Zq'         : np.ndarray, shape (N+1,)
    """
    dt = params.T / N
    sqrt_dt = np.sqrt(dt)

    dW_theta = rng.standard_normal(N) * sqrt_dt
    dW_Z = rng.standard_normal(N) * sqrt_dt

    theta0 = np.zeros(N + 1)
    thetaq = np.zeros(N + 1)
    Z0 = np.zeros(N + 1)
    Zq = np.zeros(N + 1)

    theta0[0] = thetaq[0] = params.theta0
    Z0[0] = Zq[0] = params.Z0

    for n in range(N):
        # Uncontrolled (q = 0)
        theta0[n + 1] = theta0[n] + params.a * theta0[n] * dt + params.d * dW_theta[n]
        Z0[n + 1] = Z0[n] + theta0[n] * dt + params.sigma * dW_Z[n]

        # Controlled (q = q_path[n]), same noise
        thetaq[n + 1] = (
            thetaq[n]
            + (params.a * thetaq[n] + params.b * q_path[n]) * dt
            + params.d * dW_theta[n]
        )
        Zq[n + 1] = Zq[n] + (thetaq[n] + q_path[n]) * dt + params.sigma * dW_Z[n]

    return {"theta0": theta0, "thetaq": thetaq, "Z0": Z0, "Zq": Zq}


def _delta_theta_formula(q_path: np.ndarray, a: float, b: float, dt: float) -> np.ndarray:
    """Compute Δθ via the discrete propagator formula (Proposition 2.2).

    Discrete integral representation:
      Δθ_{n+1} = (1 + a Δt) Δθ_n + b q_n Δt,   Δθ_0 = 0

    This is the exact discrete-time counterpart of the continuous formula
      Δθ_t = b ∫₀^t e^{a(t−s)} q_s ds.

    Parameters
    ----------
    q_path : np.ndarray, shape (N,)
    a, b, dt : floats

    Returns
    -------
    delta_theta : np.ndarray, shape (N+1,)
    """
    N = len(q_path)
    decay = 1.0 + a * dt
    delta_theta = np.zeros(N + 1)
    for n in range(N):
        delta_theta[n + 1] = decay * delta_theta[n] + b * q_path[n] * dt
    return delta_theta


def _delta_Z_formula(
    delta_theta: np.ndarray, q_path: np.ndarray, dt: float
) -> np.ndarray:
    """Compute ΔZ via the discrete formula (Proposition 2.2).

    ΔZ_{n+1} = ΔZ_n + (Δθ_n + q_n) Δt,   ΔZ_0 = 0.

    Parameters
    ----------
    delta_theta : np.ndarray, shape (N+1,)
    q_path : np.ndarray, shape (N,)
    dt : float

    Returns
    -------
    delta_Z : np.ndarray, shape (N+1,)
    """
    N = len(q_path)
    delta_Z = np.zeros(N + 1)
    for n in range(N):
        delta_Z[n + 1] = delta_Z[n] + (delta_theta[n] + q_path[n]) * dt
    return delta_Z


def _simulate_cost(
    params: ModelParams,
    N: int,
    q_scale: float,
    rng: np.random.Generator,
) -> float:
    """Simulate one path of the uncontrolled model and return the terminal cost.

    Uses q = 0 so the running cost vanishes and only the terminal cost
    α X_T² − P_T X_T remains.  This provides a clean convergence target.

    Parameters
    ----------
    params : ModelParams
    N : int  — time steps
    q_scale : float  — reserved (set to 0 for zero-control paths)
    rng : np.random.Generator

    Returns
    -------
    float — realised terminal cost
    """
    dt = params.T / N
    sqrt_dt = np.sqrt(dt)

    X = params.x0
    theta = params.theta0
    P = params.p0

    for _ in range(N):
        dW_Z = rng.standard_normal() * sqrt_dt
        dW_theta = rng.standard_normal() * sqrt_dt
        dW_M = rng.standard_normal() * sqrt_dt

        X = X + theta * dt + params.sigma * dW_Z
        theta = theta + params.a * theta * dt + params.d * dW_theta
        P = P + params.sigma_M * dW_M

    return float(params.alpha * X**2 - P * X)


# ======================================================================= #
# Public validation functions                                               #
# ======================================================================= #

def verify_proposition_22(
    params: ModelParams,
    N_paths: int = 10,
    N_steps: int | None = None,
    seed: int = 42,
) -> dict:
    """Verify the path-difference formula of Proposition 2.2.

    Proposition 2.2 states that for *any* adapted control q, and with the
    same Brownian drivers:

      Δθ_t := θ^q_t − θ^0_t  satisfies  dΔθ = a Δθ dt + b q dt,  Δθ_0 = 0
      ΔZ_t  := Z^q_t  − Z^0_t  satisfies  dΔZ = (Δθ + q) dt,       ΔZ_0 = 0

    In discrete time these become exact recursions (no approximation error).
    This function verifies that the simulation implements them correctly by
    comparing the path-difference against the formula, expecting machine-
    precision agreement.

    Parameters
    ----------
    params : ModelParams
    N_paths : int  — number of Monte Carlo paths
    N_steps : int or None  — override params.N_steps for a custom resolution
    seed : int

    Returns
    -------
    dict with keys:
      'max_error_theta' : float  — max over paths/time of |Δθ_sim − Δθ_formula|
      'max_error_Z'     : float  — max over paths/time of |ΔZ_sim − ΔZ_formula|
      'pass_flag'       : bool   — True if both errors < 1e-10
    """
    rng = np.random.default_rng(seed)
    N = N_steps if N_steps is not None else params.N_steps
    dt = params.T / N

    max_err_theta = 0.0
    max_err_Z = 0.0

    for _ in range(N_paths):
        q_path = rng.standard_normal(N) * 0.1  # arbitrary adapted control

        pair = _simulate_pair(params, q_path, rng, N)
        delta_theta_sim = pair["thetaq"] - pair["theta0"]
        delta_Z_sim = pair["Zq"] - pair["Z0"]

        delta_theta_formula = _delta_theta_formula(q_path, params.a, params.b, dt)
        delta_Z_formula = _delta_Z_formula(delta_theta_formula, q_path, dt)

        max_err_theta = max(
            max_err_theta,
            float(np.max(np.abs(delta_theta_sim - delta_theta_formula))),
        )
        max_err_Z = max(
            max_err_Z,
            float(np.max(np.abs(delta_Z_sim - delta_Z_formula))),
        )

    tol = 1e-10
    pass_flag = max_err_theta < tol and max_err_Z < tol

    return {
        "max_error_theta": max_err_theta,
        "max_error_Z": max_err_Z,
        "pass_flag": pass_flag,
    }


def verify_hat_X_equals_X(sim_result: dict) -> dict:
    """Verify that the filtered inventory X̂_t equals the true inventory X_t.

    Since desk inventory X_t is *directly observable*, no filtering is needed
    and X̂_t = X_t exactly.  This function checks that a simulation result
    satisfies this identity.

    Parameters
    ----------
    sim_result : dict
        A simulation output dict containing:
          'X'     : np.ndarray, shape (N+1,) — true inventory path
          'hat_X' : np.ndarray, shape (N+1,) — filtered inventory estimate

    Returns
    -------
    dict with keys:
      'max_error' : float  — max_t |X̂_t − X_t|
      'pass_flag' : bool   — True if max_error < 1e-10
    """
    X = np.asarray(sim_result["X"])
    hat_X = np.asarray(sim_result["hat_X"])

    max_err = float(np.max(np.abs(hat_X - X)))
    return {"max_error": max_err, "pass_flag": max_err < 1e-10}


def check_filter_symmetry(Sigma_grid: np.ndarray) -> dict:
    """Check that the filter Riccati solution satisfies Σ(t) ≥ 0 for all t.

    The conditional variance of θ given observations must be non-negative.
    Any negative value indicates a numerical breakdown of the Riccati solver.

    Parameters
    ----------
    Sigma_grid : np.ndarray, shape (N+1,)
        Output of :func:`~deterministic_coefficients.solve_filter_riccati`.

    Returns
    -------
    dict with keys:
      'pass_flag' : bool  — True if min(Σ) ≥ 0
      'min_val'   : float — minimum value of Σ across the grid
      'max_val'   : float — maximum value of Σ across the grid
    """
    min_val = float(np.min(Sigma_grid))
    max_val = float(np.max(Sigma_grid))
    pass_flag = min_val >= 0.0

    return {"pass_flag": pass_flag, "min_val": min_val, "max_val": max_val}


def convergence_check(
    params: ModelParams,
    dt_factors: list[float] | None = None,
    metric: str = "cost",
    N_paths: int = 100,
) -> dict:
    """Check weak convergence of the Euler–Maruyama scheme as Δt → 0.

    Runs the zero-control model at increasing time-step resolutions and
    computes the mean terminal cost at each resolution.  For Euler–Maruyama
    the weak error is O(Δt), so successive cost differences should halve as
    the step size halves.

    Parameters
    ----------
    params : ModelParams
    dt_factors : list of float or None
        Multipliers applied to the base Δt = T / N_steps.
        Default: [1.0, 0.5, 0.25].  A factor of 0.5 means half the base Δt
        (i.e., twice the number of steps), giving a finer grid.
    metric : str
        Currently only 'cost' is supported.
    N_paths : int
        Monte Carlo paths per resolution level.

    Returns
    -------
    dict with keys:
      'dt_values'    : list of float       — Δt at each resolution
      'N_steps_list' : list of int         — N_steps at each resolution
      'mean_costs'   : list of float       — E[cost] at each resolution
      'std_costs'    : list of float       — std(cost) at each resolution
      'cost_diffs'   : list of float       — successive |mean_cost| differences
      'convergence_rate' : float or None   — estimated order p from log-log fit
      'pass_flag'    : bool                — True if costs decrease monotonically
                                             in absolute change with refinement
    """
    if dt_factors is None:
        dt_factors = [1.0, 0.5, 0.25]
    if metric != "cost":
        raise ValueError(f"Unsupported metric '{metric}'; only 'cost' is supported.")

    base_N = params.N_steps
    base_dt = params.dt

    dt_values = []
    N_steps_list = []
    mean_costs = []
    std_costs = []

    for factor in dt_factors:
        # factor < 1.0 → smaller dt → more steps
        N_eff = max(1, round(base_N / factor))
        dt_eff = params.T / N_eff
        dt_values.append(dt_eff)
        N_steps_list.append(N_eff)

        rng = np.random.default_rng(seed=42)  # fixed seed for reproducibility
        costs = np.array(
            [_simulate_cost(params, N_eff, q_scale=0.0, rng=rng) for _ in range(N_paths)]
        )
        mean_costs.append(float(np.mean(costs)))
        std_costs.append(float(np.std(costs)))

    # Successive differences
    cost_diffs = [
        abs(mean_costs[i + 1] - mean_costs[i]) for i in range(len(mean_costs) - 1)
    ]

    # Estimate convergence rate from log-log regression (requires ≥ 3 points)
    convergence_rate = None
    if len(dt_values) >= 3:
        log_dt = np.log(dt_values)
        log_diff = np.log([abs(d) + 1e-30 for d in cost_diffs])
        # Match differences at midpoint dt values
        log_dt_mid = 0.5 * (log_dt[:-1] + log_dt[1:])
        if len(log_dt_mid) >= 2:
            coeffs = np.polyfit(log_dt_mid, log_diff, 1)
            convergence_rate = float(coeffs[0])

    # Pass if successive differences decrease (refinement improves estimate)
    pass_flag = all(cost_diffs[i + 1] <= cost_diffs[i] for i in range(len(cost_diffs) - 1))

    return {
        "dt_values": dt_values,
        "N_steps_list": N_steps_list,
        "mean_costs": mean_costs,
        "std_costs": std_costs,
        "cost_diffs": cost_diffs,
        "convergence_rate": convergence_rate,
        "pass_flag": pass_flag,
    }
