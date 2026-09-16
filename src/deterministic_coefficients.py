"""Deterministic coefficient ODEs for the GBPUSD toxicity optimal control model.

Solves three sets of backward/forward ODEs that together characterise the
full-information optimal control law and the Kalman filter:

1. **Value Riccati** (backward, Theorem 3.1)
   V(t,z) = z^T A(t) z + B(t)^T z + c(t)

2. **Filter Riccati** (forward, Corollary 3.2)
   dΣ/dt = 2 a Σ - Σ²/σ² + d²,  Σ(0) = 0
   κ(t) = Σ(t)/σ²

3. **Hamiltonian / Φ transition matrix** (forward)
   dΦ/dt = L Φ,  Φ(0) = I   (used for Appendix C coefficient chain)

All arrays are indexed *forward* in time: index 0 corresponds to t = 0,
index N corresponds to t = T.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy.integrate import solve_ivp
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model_params import ModelParams


# ---------------------------------------------------------------------- #
# Internal helpers                                                         #
# ---------------------------------------------------------------------- #

def _make_model_matrices(params: ModelParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (G, h, F) — the fundamental model matrices.

    G : control loading vector (4,)
      G = (1, b, λ, 0)
    h : linear running-cost gradient (4,)
      h = (0, 0, 1, 1)   [Y + P term in running cost]
    F : state drift matrix (4, 4)
      F z = drift of (X, θ, Y, P) without control
    """
    G = np.array([1.0, params.b, params.lam, 0.0])
    h = np.array([0.0, 0.0, 1.0, 1.0])
    F = np.array(
        [
            [0.0, 1.0,          0.0, 0.0],
            [0.0, params.a,     0.0, 0.0],
            [0.0, 0.0,  -params.beta, 0.0],
            [0.0, 0.0,          0.0, 0.0],
        ],
        dtype=float,
    )
    return G, h, F


def _riccati_rhs(t: float, state: np.ndarray, params: ModelParams) -> np.ndarray:
    """Right-hand side of the value-function Riccati ODE.

    The ODE system (21-dimensional, flattened):
      state[:16]  → A (4×4 symmetric matrix, row-major)
      state[16:20] → B (4-vector)
      state[20]   → c (scalar)

    The ODE is integrated *backward* in time from t = T to t = 0.
    solve_ivp handles the direction automatically when t_span = (T, 0).

    Equations (HJB optimality, Theorem 3.1):
      dA/dt = outer(K̃, K̃) / (2ε) - A F - F^T A
      dB/dt = (k̃/ε) K̃ - F^T B
      dc/dt = k̃² / (2ε) - d² A[1,1] - σ_M² A[3,3]

    where  K̃ = 2 A G + h  and  k̃ = G^T B.
    """
    G, h, F = _make_model_matrices(params)
    eps = params.epsilon

    A = state[:16].reshape(4, 4)
    B = state[16:20]

    K_tilde = 2.0 * (A @ G) + h            # shape (4,)
    k_tilde = float(G @ B)                  # scalar

    dA = np.outer(K_tilde, K_tilde) / (2.0 * eps) - A @ F - F.T @ A
    dB = (k_tilde / eps) * K_tilde - F.T @ B
    dc = k_tilde**2 / (2.0 * eps) - params.d**2 * A[1, 1] - params.sigma_M**2 * A[3, 3]

    return np.concatenate([dA.ravel(), dB, [dc]])


# ---------------------------------------------------------------------- #
# Public API                                                               #
# ---------------------------------------------------------------------- #

def solve_value_coefficients(params: ModelParams) -> dict:
    """Solve the backward value-function Riccati ODE.

    Integrates from t = T (terminal condition) to t = 0, then stores
    results on the forward time grid t ∈ [0, T].

    Terminal conditions (Proposition 3.1):
      A(T) = [[α,  0, 0, -½],
              [0,  0, 0,  0],
              [0,  0, 0,  0],
              [-½, 0, 0,  0]]
      B(T) = 0,  c(T) = 0

    Parameters
    ----------
    params : ModelParams

    Returns
    -------
    dict with keys:
      't' : np.ndarray, shape (N+1,)   forward time grid
      'A' : np.ndarray, shape (N+1, 4, 4)
      'B' : np.ndarray, shape (N+1, 4)
      'c' : np.ndarray, shape (N+1,)
    """
    N = params.N_steps
    t_grid = np.linspace(0.0, params.T, N + 1)

    # Terminal conditions
    A_T = np.array(
        [
            [params.alpha, 0.0, 0.0, -0.5],
            [0.0,          0.0, 0.0,  0.0],
            [0.0,          0.0, 0.0,  0.0],
            [-0.5,         0.0, 0.0,  0.0],
        ],
        dtype=float,
    )
    y0 = np.concatenate([A_T.ravel(), np.zeros(4), [0.0]])  # [A(T), B(T), c(T)]

    # Integrate backward: t_span = (T, 0), t_eval in decreasing order
    t_eval_back = t_grid[::-1]  # [T, T-dt, ..., 0]
    sol = solve_ivp(
        _riccati_rhs,
        t_span=(params.T, 0.0),
        y0=y0,
        method="Radau",          # implicit solver — handles stiffness from large β
        t_eval=t_eval_back,
        args=(params,),
        rtol=1e-9,
        atol=1e-11,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(f"Value Riccati solve failed: {sol.message}")

    # sol.y has shape (21, N+1); columns are in backward order (T → 0).
    # Reverse columns so index 0 ↔ t=0, index N ↔ t=T.
    y_fwd = sol.y[:, ::-1]

    A_grid = y_fwd[:16].T.reshape(N + 1, 4, 4)
    B_grid = y_fwd[16:20].T
    c_grid = y_fwd[20]

    return {"t": t_grid, "A": A_grid, "B": B_grid, "c": c_grid}


def compute_control_coeffs(A: np.ndarray, B: np.ndarray, params: ModelParams) -> dict:
    """Compute the linear-feedback control coefficients from A(t) and B(t).

    The optimal control in state-feedback form is:
      q*(t) = g_X(t) X + g_θ(t) θ + g_Y(t) Y + g_P(t) P + g_0(t)

    Derived from q* = -1/ε (∂V/∂X + b ∂V/∂θ + λ ∂V/∂Y + P + Y)
    with V = z^T A z + B^T z + c.

    Parameters
    ----------
    A : np.ndarray, shape (N+1, 4, 4)
    B : np.ndarray, shape (N+1, 4)
    params : ModelParams

    Returns
    -------
    dict with keys 'g_X', 'g_theta', 'g_Y', 'g_P', 'g_0', each shape (N+1,).
    """
    b = params.b
    lam = params.lam
    eps = params.epsilon

    # Row sums weighted by (1, b, λ) along axis 1 of A
    row_combo = A[:, 0, :] + b * A[:, 1, :] + lam * A[:, 2, :]  # (N+1, 4)

    g_X = -2.0 * row_combo[:, 0] / eps
    g_theta = -2.0 * row_combo[:, 1] / eps
    g_Y = -(2.0 * row_combo[:, 2] + 1.0) / eps
    g_P = -(2.0 * row_combo[:, 3] + 1.0) / eps
    g_0 = -(B[:, 0] + b * B[:, 1] + lam * B[:, 2]) / eps

    return {
        "g_X": g_X,
        "g_theta": g_theta,
        "g_Y": g_Y,
        "g_P": g_P,
        "g_0": g_0,
    }


def solve_filter_riccati(params: ModelParams) -> np.ndarray:
    """Solve the scalar Kalman–Bucy filter Riccati ODE (forward in time).

    The hidden toxicity θ_t is observed indirectly through
      dZ = θ dt + σ dW^Z.
    The conditional variance Σ(t) = Var(θ_t | F_t^Z) satisfies:

      dΣ/dt = 2 a Σ - Σ²/σ² + d²,   Σ(0) = 0.

    The Kalman gain is κ(t) = Σ(t) / σ².

    Parameters
    ----------
    params : ModelParams

    Returns
    -------
    Sigma : np.ndarray, shape (N+1,)
        Conditional variance on the forward time grid.
    """
    N = params.N_steps
    t_grid = np.linspace(0.0, params.T, N + 1)
    sigma_sq = params.sigma**2

    def _filter_rhs(t: float, y: np.ndarray) -> list[float]:
        Sigma = y[0]
        return [2.0 * params.a * Sigma - Sigma**2 / sigma_sq + params.d**2]

    sol = solve_ivp(
        _filter_rhs,
        t_span=(0.0, params.T),
        y0=[0.0],
        method="RK45",
        t_eval=t_grid,
        rtol=1e-9,
        atol=1e-11,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(f"Filter Riccati solve failed: {sol.message}")

    return sol.y[0]


def _build_hamiltonian_L(params: ModelParams) -> np.ndarray:
    """Construct the 8×8 Hamiltonian system matrix L.

    The augmented system [z; p] (state + costate) evolves as:
      d/dt [z; p] = L [z; p]

    With:
      G = (1, b, λ, 0)^T
      h = (0, 0, 1, 1)^T

      L = [[ F - outer(G,h)/ε,  -outer(G,G)/ε      ],
           [ -outer(h,h)/ε,      -(F-outer(h,G)/ε)^T ]]

    Returns
    -------
    L : np.ndarray, shape (8, 8)
    """
    G, h, F = _make_model_matrices(params)
    eps = params.epsilon

    upper_left  = F - np.outer(G, h) / eps
    upper_right = -np.outer(G, G) / eps
    lower_left  = -np.outer(h, h) / eps
    lower_right = -(F - np.outer(h, G) / eps).T

    return np.block([[upper_left, upper_right], [lower_left, lower_right]])


def build_phi_matrix(params: ModelParams) -> np.ndarray:
    """Build the 8×8 Hamiltonian transition matrix Φ(t) = expm(L t).

    Because L is constant (time-invariant model), the propagator is
    simply the matrix exponential:  Φ(t) = e^{L t}.

    Used to extract the Appendix C coefficient chain via
      S(t) = Φ(T) Φ(t)^{-1}.

    Parameters
    ----------
    params : ModelParams

    Returns
    -------
    Phi : np.ndarray, shape (N+1, 8, 8)
        Transition matrices on the forward time grid; Phi[0] = I,
        Phi[N] = expm(L T).
    """
    L = _build_hamiltonian_L(params)
    N = params.N_steps
    t_grid = np.linspace(0.0, params.T, N + 1)

    Phi = np.zeros((N + 1, 8, 8))
    for i, t in enumerate(t_grid):
        Phi[i] = scipy.linalg.expm(L * t)

    return Phi


def check_assumptions(coeffs: dict, params: ModelParams) -> dict:
    """Check positivity / feasibility conditions (Assumptions 3.4 & 3.5).

    Inspects the solution of the value Riccati to confirm that:
      • ε > 0  (non-degenerate running cost)
      • α > 0  (non-degenerate terminal cost)
      • A[0,0](t) ≥ 0  for all t  (inventory part of value stays non-negative)
      • A is symmetric at every grid point  (sanity check on ODE solution)
      • Terminal boundary conditions are recovered correctly

    Parameters
    ----------
    coeffs : dict
        Output of :func:`solve_value_coefficients`.
    params : ModelParams

    Returns
    -------
    dict with keys:
      'epsilon_positive'   : bool
      'alpha_positive'     : bool
      'A00_nonneg'         : bool — A[0,0] ≥ 0 throughout
      'A_symmetric'        : bool — max symmetry error < 1e-8
      'terminal_A00'       : float — A[0,0] at t = T (should equal α)
      'terminal_A03'       : float — A[0,3] at t = T (should equal -0.5)
      'terminal_B_norm'    : float — ‖B(T)‖  (should be ≈ 0)
      'pass_flag'          : bool — True if all checks pass
    """
    A = coeffs["A"]  # (N+1, 4, 4)
    B = coeffs["B"]  # (N+1, 4)

    eps_ok = params.epsilon > 0.0
    alpha_ok = params.alpha > 0.0
    A00_ok = bool(np.all(A[:, 0, 0] >= -1e-10))

    # Symmetry: A should remain symmetric throughout integration
    sym_err = float(np.max(np.abs(A - A.transpose(0, 2, 1))))
    sym_ok = sym_err < 1e-8

    A_T = A[-1]
    B_T = B[-1]
    term_A00 = float(A_T[0, 0])
    term_A03 = float(A_T[0, 3])
    term_B_norm = float(np.linalg.norm(B_T))

    terminal_ok = (
        abs(term_A00 - params.alpha) < 1e-6
        and abs(term_A03 - (-0.5)) < 1e-6
        and term_B_norm < 1e-6
    )

    pass_flag = eps_ok and alpha_ok and A00_ok and sym_ok and terminal_ok

    return {
        "epsilon_positive": eps_ok,
        "alpha_positive": alpha_ok,
        "A00_nonneg": A00_ok,
        "A_symmetric": sym_ok,
        "symmetry_max_err": sym_err,
        "terminal_A00": term_A00,
        "terminal_A03": term_A03,
        "terminal_B_norm": term_B_norm,
        "pass_flag": pass_flag,
    }
