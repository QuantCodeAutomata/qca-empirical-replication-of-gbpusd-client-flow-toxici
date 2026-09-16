"""Monte Carlo simulation engine for the partially-observed FX market-making model.

All simulation functions use vectorised NumPy operations — every path is
simulated simultaneously in a single loop over time steps.

State evolution (Euler–Maruyama):
  θ_{n+1}  = θ_n + (a θ_n + b q_n) Δt + d √Δt ε^θ_n
  Z_{n+1}  = Z_n + θ_n Δt + σ √Δt ε^Z_n
  Q_{n+1}  = Q_n + q_n Δt
  X_{n+1}  = x₀ + Q_{n+1} + Z_{n+1}
  Y_{n+1}  = Y_n + (−β Y_n + λ q_n) Δt
  P_{n+1}  = P_n + σ_M √Δt ε^M_n

Kalman filter update (partial-info):
  κ_n         = Σ_n / σ²
  ΔZ_n        = Z_{n+1} − Z_n
  θ̂_{n+1}    = θ̂_n + (a θ̂_n + b q_n) Δt + κ_n (ΔZ_n − θ̂_n Δt)

Cost (left-endpoint quadrature):
  J = Σ_{n=0}^{N−1} (P_n q_n + Y_n q_n + ε/2 q_n²) Δt − P_T X_T + α X_T²
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .model_params import ModelParams


# ------------------------------------------------------------------ #
# Pathwise cost helpers                                               #
# ------------------------------------------------------------------ #

def compute_pathwise_cost(
    P: np.ndarray, Y: np.ndarray, X: np.ndarray,
    Q: np.ndarray, Z: np.ndarray, q: np.ndarray,
    params: 'ModelParams',
) -> float:
    """Compute total pathwise cost using left-endpoint quadrature.

    Cost = ∫(P q + Y q + ε/2 q²) dt − P_T X_T + α X_T²

    Parameters
    ----------
    P, Y, X, Q, Z : 1-D arrays of length N+1 (state paths).
    q             : 1-D array of length N (control sequence).
    params        : ModelParams

    Returns
    -------
    float : total cost for this path.
    """
    dt = params.dt
    running = float(np.sum((P[:-1] * q + Y[:-1] * q + 0.5 * params.epsilon * q ** 2) * dt))
    terminal = float(-P[-1] * X[-1] + params.alpha * X[-1] ** 2)
    return running + terminal


def compute_trading_pnl(
    P: np.ndarray, Y: np.ndarray, X: np.ndarray,
    Q: np.ndarray, Z: np.ndarray, q: np.ndarray,
    params: 'ModelParams',
) -> float:
    """Trading P&L = P_T X_T − ∫(P_t + Y_t + ε/2 q_t) dQ_t.

    Uses left-endpoint quadrature: dQ_t ≈ q_n Δt.

    Parameters
    ----------
    P, Y, X, Q, Z : 1-D arrays of length N+1.
    q             : 1-D array of length N.
    params        : ModelParams

    Returns
    -------
    float : trading P&L for this path.
    """
    dt = params.dt
    all_in_cost = float(np.sum(
        (P[:-1] + Y[:-1] + 0.5 * params.epsilon * q) * q * dt
    ))
    return float(P[-1] * X[-1]) - all_in_cost


# ------------------------------------------------------------------ #
# Main Monte Carlo engine                                             #
# ------------------------------------------------------------------ #

def simulate_paths(
    params: 'ModelParams',
    N_paths: int,
    g_X: np.ndarray,
    g_theta: np.ndarray,
    g_Y: np.ndarray,
    g_P: np.ndarray,
    g_0: np.ndarray,
    Sigma_grid: np.ndarray,
    mode: str = 'partial',
    seed: int = 42,
    OU_params: Optional[dict] = None,
    g_U: Optional[np.ndarray] = None,
    return_paths: bool = False,
) -> Dict:
    """Simulate N_paths of the controlled system via Euler–Maruyama.

    Parameters
    ----------
    params       : ModelParams
    N_paths      : number of Monte Carlo paths.
    g_X, g_theta, g_Y, g_P, g_0 : control coefficient arrays, shape (N+1,).
    Sigma_grid   : Kalman-filter variance array, shape (N+1,).
    mode         : 'partial' uses filtered θ̂; 'full' uses true θ.
    seed         : random seed for reproducibility.
    OU_params    : dict with keys 'kappa', 'ell', 'U0' for Exp 4 OU signal.
    g_U          : control coefficient for OU signal U, shape (N+1,).
    return_paths : if True, include one representative path in the output.

    Returns
    -------
    dict with keys:
        'mean_cost'       : float
        'std_cost'        : float
        'mean_trading_pnl': float
        'terminal_X'      : np.ndarray (N_paths,)
        'all_costs'       : np.ndarray (N_paths,)
        And if return_paths=True:
        'path_t'          : time grid, shape (N+1,)
        'path_theta'      : true θ path, shape (N+1,)
        'path_theta_hat'  : filter estimate, shape (N+1,)
        'path_X'          : inventory X, shape (N+1,)
        'path_hat_X'      : observed inventory (= X), shape (N+1,)
        'path_Y'          : impact Y, shape (N+1,)
        'path_P'          : price P, shape (N+1,)
        'path_q'          : control q, shape (N,)
        'path_Z'          : inflow Z, shape (N+1,)
    """
    rng = np.random.default_rng(seed)
    N  = params.N_steps
    dt = params.dt
    sqrt_dt = np.sqrt(dt)

    # Pre-generate all random increments — shape (N_paths, N)
    dW_theta = rng.standard_normal((N_paths, N))
    dW_Z     = rng.standard_normal((N_paths, N))
    dW_M     = rng.standard_normal((N_paths, N))
    if OU_params is not None:
        dW_U = rng.standard_normal((N_paths, N))

    # Kalman gains: κ_n = Σ_n / σ²
    kappa = Sigma_grid / params.sigma ** 2  # shape (N+1,)

    # Initialise states — all paths start from the same (known) initial condition
    theta     = np.full(N_paths, params.theta0)
    # Since Σ(0) = 0 the initial θ is known exactly → θ̂₀ = θ₀
    theta_hat = np.full(N_paths, params.theta0)
    Z = np.full(N_paths, params.Z0)
    Q = np.zeros(N_paths)
    X = np.full(N_paths, params.x0 + params.Z0)  # x0 + Q0 + Z0
    Y = np.full(N_paths, params.Y0)
    P = np.full(N_paths, params.p0)

    if OU_params is not None:
        U = np.full(N_paths, float(OU_params.get('U0', params.U0)))
    else:
        U = None

    # Storage for recording costs
    running_cost = np.zeros(N_paths)

    # Optional single-path storage
    if return_paths:
        p_theta     = np.empty(N + 1)
        p_theta_hat = np.empty(N + 1)
        p_X         = np.empty(N + 1)
        p_Y         = np.empty(N + 1)
        p_P         = np.empty(N + 1)
        p_Z         = np.empty(N + 1)
        p_q         = np.empty(N)
        p_theta[0]     = theta[0]
        p_theta_hat[0] = theta_hat[0]
        p_X[0]         = X[0]
        p_Y[0]         = Y[0]
        p_P[0]         = P[0]
        p_Z[0]         = Z[0]

    for n in range(N):
        # ---- compute control ----
        if mode == 'partial':
            q = (g_X[n] * X + g_theta[n] * theta_hat
                 + g_Y[n] * Y + g_P[n] * P + g_0[n])
        else:
            q = (g_X[n] * X + g_theta[n] * theta
                 + g_Y[n] * Y + g_P[n] * P + g_0[n])

        if U is not None and g_U is not None:
            q = q + g_U[n] * U

        # ---- running cost (left-endpoint) ----
        running_cost += (P * q + Y * q + 0.5 * params.epsilon * q ** 2) * dt

        # ---- Euler–Maruyama state update ----
        if OU_params is not None:
            kap_ou = float(OU_params.get('kappa', params.kappa or 1.0))
            ell_ou = float(OU_params.get('ell',   params.ell   or 1.0))
            U_new = U + (-kap_ou * U) * dt + ell_ou * sqrt_dt * dW_U[:, n]
        else:
            U_new = U

        theta_new = (theta
                     + (params.a * theta + params.b * q) * dt
                     + params.d * sqrt_dt * dW_theta[:, n])
        if OU_params is not None:
            # dθ also includes c U dt (OU alpha channel)
            theta_new = theta_new + params.c * U * dt

        Z_new = Z + theta * dt + params.sigma * sqrt_dt * dW_Z[:, n]
        Q_new = Q + q * dt
        X_new = params.x0 + Q_new + Z_new
        Y_new = Y + (-params.beta * Y + params.lam * q) * dt
        P_new = P + params.sigma_M * sqrt_dt * dW_M[:, n]
        if OU_params is not None:
            P_new = P_new + params.c * U * dt  # not double-counted; c enters P via A

        # ---- Kalman filter update ----
        dZ = Z_new - Z
        innovation = dZ - theta_hat * dt
        theta_hat_new = (theta_hat
                         + (params.a * theta_hat + params.b * q) * dt
                         + kappa[n] * innovation)

        # ---- record single path ----
        if return_paths:
            p_q[n]             = float(q[0])
            p_theta[n + 1]     = float(theta_new[0])
            p_theta_hat[n + 1] = float(theta_hat_new[0])
            p_X[n + 1]         = float(X_new[0])
            p_Y[n + 1]         = float(Y_new[0])
            p_P[n + 1]         = float(P_new[0])
            p_Z[n + 1]         = float(Z_new[0])

        # ---- advance ----
        theta     = theta_new
        theta_hat = theta_hat_new
        Z         = Z_new
        Q         = Q_new
        X         = X_new
        Y         = Y_new
        P         = P_new
        if U_new is not None:
            U = U_new

    # Terminal cost
    terminal_cost = -P * X + params.alpha * X ** 2
    total_cost    = running_cost + terminal_cost
    trading_pnl   = P * X - running_cost   # P_T X_T − ∫ all-in cost dQ

    result: Dict = {
        'mean_cost':        float(np.mean(total_cost)),
        'std_cost':         float(np.std(total_cost)),
        'mean_trading_pnl': float(np.mean(trading_pnl)),
        'terminal_X':       X.copy(),
        'all_costs':        total_cost.copy(),
    }

    if return_paths:
        t_grid = np.linspace(0.0, params.T, N + 1)
        result.update({
            'path_t':         t_grid,
            'path_theta':     p_theta,
            'path_theta_hat': p_theta_hat,
            'path_X':         p_X,
            'path_hat_X':     p_X,   # X is fully observable: hat_X = X
            'path_Y':         p_Y,
            'path_P':         p_P,
            'path_Z':         p_Z,
            'path_q':         p_q,
        })

    return result


# ------------------------------------------------------------------ #
# No-trading benchmark                                                #
# ------------------------------------------------------------------ #

def simulate_no_trading_paths(
    params: 'ModelParams',
    N_paths: int,
    seed: int = 42,
) -> Dict:
    """Simulate the no-trading benchmark (q ≡ 0): dealer warehouses all flow.

    The dealer absorbs every unit of client flow without any hedging.
    Terminal inventory equals x₀ + Z_T.

    Cost     = −P_T X_T + α X_T²   (zero running cost since q = 0).
    P&L      = −Σ P_n ΔZ_n          (dealer pays midprice for each unit received).

    Returns
    -------
    dict with keys:
        'mean_cost'       : float
        'std_cost'        : float
        'mean_pnl'        : float   (absorption P&L)
        'terminal_X'      : np.ndarray (N_paths,)
        'all_costs'       : np.ndarray (N_paths,)
        'all_pnl'         : np.ndarray (N_paths,)
    """
    rng = np.random.default_rng(seed)
    N  = params.N_steps
    dt = params.dt
    sqrt_dt = np.sqrt(dt)

    dW_theta = rng.standard_normal((N_paths, N))
    dW_Z     = rng.standard_normal((N_paths, N))
    dW_M     = rng.standard_normal((N_paths, N))

    theta = np.full(N_paths, params.theta0)
    Z     = np.full(N_paths, params.Z0)
    X     = np.full(N_paths, params.x0 + params.Z0)
    P     = np.full(N_paths, params.p0)

    absorption_pnl = np.zeros(N_paths)  # −∫ P_t dZ_t

    for n in range(N):
        dZ    = theta * dt + params.sigma * sqrt_dt * dW_Z[:, n]
        Z_new = Z + dZ
        X_new = params.x0 + Z_new   # Q = 0
        P_new = P + params.sigma_M * sqrt_dt * dW_M[:, n]

        theta_new = (theta
                     + params.a * theta * dt
                     + params.d * sqrt_dt * dW_theta[:, n])

        # Dealer absorbs dZ at price P_n: P&L contribution = −P_n dZ_n
        absorption_pnl -= P * dZ

        theta = theta_new
        Z     = Z_new
        X     = X_new
        P     = P_new

    terminal_cost = -P * X + params.alpha * X ** 2
    total_cost    = terminal_cost  # no running cost when q = 0

    return {
        'mean_cost':  float(np.mean(total_cost)),
        'std_cost':   float(np.std(total_cost)),
        'mean_pnl':   float(np.mean(absorption_pnl)),
        'terminal_X': X.copy(),
        'all_costs':  total_cost.copy(),
        'all_pnl':    absorption_pnl.copy(),
    }


# ------------------------------------------------------------------ #
# Misspecification study                                              #
# ------------------------------------------------------------------ #

def simulate_misspecified_desk(
    params: 'ModelParams',
    N_paths: int,
    g_X_true:    np.ndarray, g_theta_true:  np.ndarray,
    g_Y_true:    np.ndarray, g_P_true:      np.ndarray, g_0_true:    np.ndarray,
    g_X_belief:  np.ndarray, g_theta_belief: np.ndarray,
    g_Y_belief:  np.ndarray, g_P_belief:    np.ndarray, g_0_belief:  np.ndarray,
    Sigma_true:  np.ndarray,
    Sigma_belief: np.ndarray,
    seed: int = 42,
) -> Dict:
    """Simulate optimal desk vs naive desk (b = 0 belief) on identical shocks.

    Both desks share the same Brownian paths (CRN), operate on the true
    dynamics (true b), but differ in their control policy and filter:

    Optimal desk:
      • Kalman gain from Sigma_true (calibrated to true b)
      • Filter update includes b * q term
      • Control from g_X_true, g_theta_true, …

    Naive desk (believes b = 0):
      • Kalman gain from Sigma_belief
      • Filter update omits b * q term  (uses b = 0 in prediction)
      • Control from g_X_belief, g_theta_belief, …

    True state dynamics always use true *b*.

    Parameters
    ----------
    Sigma_true   : Kalman variance for the correctly-specified model.
    Sigma_belief : Kalman variance for the naive (b = 0) model.

    Returns
    -------
    dict with keys:
        'optimal_mean_cost'   : float
        'optimal_std_cost'    : float
        'naive_mean_cost'     : float
        'naive_std_cost'      : float
        'optimal_all_costs'   : np.ndarray (N_paths,)
        'naive_all_costs'     : np.ndarray (N_paths,)
        'optimal_terminal_X'  : np.ndarray (N_paths,)
        'naive_terminal_X'    : np.ndarray (N_paths,)
        'optimal_trading_pnl' : float
        'naive_trading_pnl'   : float
    """
    rng = np.random.default_rng(seed)
    N  = params.N_steps
    dt = params.dt
    sqrt_dt = np.sqrt(dt)

    # Shared noise
    dW_theta = rng.standard_normal((N_paths, N))
    dW_Z     = rng.standard_normal((N_paths, N))
    dW_M     = rng.standard_normal((N_paths, N))

    kappa_true   = Sigma_true   / params.sigma ** 2
    kappa_belief = Sigma_belief / params.sigma ** 2

    # Optimal desk state
    theta_hat_opt = np.full(N_paths, params.theta0)
    Q_opt         = np.zeros(N_paths)
    X_opt         = np.full(N_paths, params.x0 + params.Z0)
    Y_opt         = np.full(N_paths, params.Y0)

    # Naive desk state
    theta_hat_naive = np.full(N_paths, params.theta0)
    Q_naive         = np.zeros(N_paths)
    X_naive         = np.full(N_paths, params.x0 + params.Z0)
    Y_naive         = np.full(N_paths, params.Y0)

    run_opt   = np.zeros(N_paths)
    run_naive = np.zeros(N_paths)

    # Separate true-state paths: each desk has its own (theta, Z) driven by its own q
    theta_opt   = np.full(N_paths, params.theta0)
    Z_opt_path  = np.full(N_paths, params.Z0)
    theta_naive = np.full(N_paths, params.theta0)
    Z_naive_path = np.full(N_paths, params.Z0)
    P = np.full(N_paths, params.p0)

    for n in range(N):
        # ---- Controls ----
        q_opt = (g_X_true[n]    * X_opt   + g_theta_true[n]   * theta_hat_opt
                 + g_Y_true[n]  * Y_opt   + g_P_true[n]       * P + g_0_true[n])
        q_naive = (g_X_belief[n] * X_naive + g_theta_belief[n] * theta_hat_naive
                   + g_Y_belief[n] * Y_naive + g_P_belief[n]   * P + g_0_belief[n])

        # ---- Running costs ----
        run_opt   += (P * q_opt   + Y_opt   * q_opt   + 0.5 * params.epsilon * q_opt   ** 2) * dt
        run_naive += (P * q_naive + Y_naive * q_naive + 0.5 * params.epsilon * q_naive ** 2) * dt

        # ---- True state evolution: each desk has its own (theta, Z) path ----
        # Optimal desk true path (driven by q_opt, true b)
        theta_opt_new = (theta_opt
                         + (params.a * theta_opt + params.b * q_opt) * dt
                         + params.d * sqrt_dt * dW_theta[:, n])
        Z_opt_new = Z_opt_path + theta_opt * dt + params.sigma * sqrt_dt * dW_Z[:, n]

        # Naive desk true path (driven by q_naive, true b)
        theta_naive_new = (theta_naive
                           + (params.a * theta_naive + params.b * q_naive) * dt
                           + params.d * sqrt_dt * dW_theta[:, n])
        Z_naive_new = Z_naive_path + theta_naive * dt + params.sigma * sqrt_dt * dW_Z[:, n]

        # Price (shared)
        P_new = P + params.sigma_M * sqrt_dt * dW_M[:, n]

        # ---- Kalman filter updates (each desk observes its own Z) ----
        dZ_opt   = Z_opt_new   - Z_opt_path
        dZ_naive = Z_naive_new - Z_naive_path

        # Optimal desk: filter with true b
        innovation_opt    = dZ_opt - theta_hat_opt * dt
        theta_hat_opt_new = (theta_hat_opt
                             + (params.a * theta_hat_opt + params.b * q_opt) * dt
                             + kappa_true[n] * innovation_opt)

        Q_opt_new = Q_opt + q_opt * dt
        X_opt_new = params.x0 + Q_opt_new + Z_opt_new
        Y_opt_new = Y_opt + (-params.beta * Y_opt + params.lam * q_opt) * dt

        # Naive desk: filter with b = 0 (no b-term in prediction step)
        innovation_naive    = dZ_naive - theta_hat_naive * dt
        theta_hat_naive_new = (theta_hat_naive
                               + params.a * theta_hat_naive * dt   # b=0 belief
                               + kappa_belief[n] * innovation_naive)

        Q_naive_new = Q_naive + q_naive * dt
        X_naive_new = params.x0 + Q_naive_new + Z_naive_new
        Y_naive_new = Y_naive + (-params.beta * Y_naive + params.lam * q_naive) * dt

        # ---- Advance all states ----
        theta_opt       = theta_opt_new
        Z_opt_path      = Z_opt_new
        theta_naive     = theta_naive_new
        Z_naive_path    = Z_naive_new
        P               = P_new
        theta_hat_opt   = theta_hat_opt_new
        Q_opt           = Q_opt_new
        X_opt           = X_opt_new
        Y_opt           = Y_opt_new
        theta_hat_naive = theta_hat_naive_new
        Q_naive         = Q_naive_new
        X_naive         = X_naive_new
        Y_naive         = Y_naive_new

    term_opt   = -P * X_opt   + params.alpha * X_opt   ** 2
    term_naive = -P * X_naive + params.alpha * X_naive ** 2

    cost_opt   = run_opt   + term_opt
    cost_naive = run_naive + term_naive

    pnl_opt   = P * X_opt   - run_opt
    pnl_naive = P * X_naive - run_naive

    return {
        'optimal_mean_cost':   float(np.mean(cost_opt)),
        'optimal_std_cost':    float(np.std(cost_opt)),
        'naive_mean_cost':     float(np.mean(cost_naive)),
        'naive_std_cost':      float(np.std(cost_naive)),
        'optimal_all_costs':   cost_opt.copy(),
        'naive_all_costs':     cost_naive.copy(),
        'optimal_terminal_X':  X_opt.copy(),
        'naive_terminal_X':    X_naive.copy(),
        'optimal_trading_pnl': float(np.mean(pnl_opt)),
        'naive_trading_pnl':   float(np.mean(pnl_naive)),
    }
