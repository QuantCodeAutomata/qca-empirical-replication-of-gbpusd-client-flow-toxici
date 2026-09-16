"""Appendix C coefficient chain via the Hamiltonian system (Scenarios 1 & 2).

# Custom — paper Appendix C not fully specified; using Hamiltonian system approach.
#
# The paper's Appendix C derives explicit coefficient formulas for the
# partial-information optimal control via a shooting method on the
# Pontryagin Hamiltonian system.  Since the exact closed-form expressions
# are not available to us, we replicate the approach using the matrix
# propagator of the 8-dimensional Hamiltonian ODE:
#
#   d/dt [z; p] = L [z; p],   L ∈ ℝ^{8×8} (constant for Scenarios 1 & 2)
#
# The transition matrix Φ(t) = e^{L t} satisfies Φ(0) = I.
# The "backward propagator" S(t) = Φ(T) Φ(t)^{-1} = e^{L(T-t)} encodes
# how the terminal boundary condition maps back to time t.
# Rows 0–3 of S(t) give the G, H, I, J row-vectors used in the coefficient
# chain.

State indexing (same as main model):
  z[0] = X   (inventory)
  z[1] = θ   (toxicity)
  z[2] = Y   (transient impact)
  z[3] = P   (mid-price)
  p[4..7]    (costates, paper ordering: p_X, p_θ, p_Y, p_P)
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model_params import ModelParams


# ---------------------------------------------------------------------- #
# Hamiltonian matrix                                                       #
# ---------------------------------------------------------------------- #

def build_hamiltonian_matrix(params: ModelParams) -> np.ndarray:
    """Construct the 8×8 Hamiltonian system matrix L.

    The augmented (state, costate) pair [z; p] evolves as d/dt[z;p] = L[z;p]
    under the optimally controlled dynamics.

    Model vectors:
      G = (1, b, λ, 0)^T   — control loading on each state
      h = (0, 0, 1, 1)^T   — linear running-cost gradient (Y + P)
      F ∈ ℝ^{4×4}           — uncontrolled drift matrix

    Block structure:
      L = [[ F − outer(G,h)/ε,   −outer(G,G)/ε       ],
           [ −outer(h,h)/ε,       −(F − outer(h,G)/ε)^T ]]

    Parameters
    ----------
    params : ModelParams

    Returns
    -------
    L : np.ndarray, shape (8, 8)
    """
    G = np.array([1.0, params.b, params.lam, 0.0])
    h = np.array([0.0, 0.0, 1.0, 1.0])
    F = np.array(
        [
            [0.0, 1.0,           0.0, 0.0],
            [0.0, params.a,      0.0, 0.0],
            [0.0, 0.0,  -params.beta, 0.0],
            [0.0, 0.0,           0.0, 0.0],
        ],
        dtype=float,
    )
    eps = params.epsilon

    upper_left  = F - np.outer(G, h) / eps
    upper_right = -np.outer(G, G) / eps
    lower_left  = -np.outer(h, h) / eps
    lower_right = -(F - np.outer(h, G) / eps).T

    return np.block([[upper_left, upper_right], [lower_left, lower_right]])


# ---------------------------------------------------------------------- #
# Transition matrix Φ(t)                                                  #
# ---------------------------------------------------------------------- #

def solve_phi_transition(params: ModelParams, t_grid: np.ndarray) -> np.ndarray:
    """Compute the Hamiltonian transition matrix Φ(t) = e^{L t}.

    For constant-coefficient scenarios (Scenarios 1 & 2) L is time-invariant,
    so the matrix exponential gives the exact propagator.

    Parameters
    ----------
    params : ModelParams
    t_grid : np.ndarray, shape (N+1,)
        Forward time grid on which to evaluate Φ.

    Returns
    -------
    Phi : np.ndarray, shape (N+1, 8, 8)
        Phi[i] = e^{L t_i};  Phi[0] = I,  Phi[N] = e^{L T}.
    """
    L = build_hamiltonian_matrix(params)
    N = len(t_grid) - 1
    Phi = np.zeros((N + 1, 8, 8))
    for i, t in enumerate(t_grid):
        Phi[i] = scipy.linalg.expm(L * t)
    return Phi


# ---------------------------------------------------------------------- #
# Backward propagator S(t) and coefficient-chain extraction               #
# ---------------------------------------------------------------------- #

def extract_GHIJ_from_phi(Phi: np.ndarray, t_grid: np.ndarray) -> dict:
    """Extract the Appendix C row-vectors G, H, I, J from the propagator.

    Define the backward propagator:
      S(t) = Φ(T) Φ(t)^{-1} = e^{L(T−t)}

    Because L commutes with itself (scalings), this is equivalent to
    computing the matrix exponential of L at time (T − t), which avoids
    explicit matrix inversion and is numerically preferable.

    S(t) encodes how each boundary-value component at t = T propagates
    back to time t.  Its rows 0–3 (indexed by state component) give the
    vectors conventionally labelled G, H, I, J in the paper's Appendix C.

    At t = T:  S(T) = I  ⟹  rows are the standard basis vectors.
    At t = 0:  S(0) = Φ(T) = e^{L T}.

    Parameters
    ----------
    Phi : np.ndarray, shape (N+1, 8, 8)
        Output of :func:`solve_phi_transition`.
    t_grid : np.ndarray, shape (N+1,)
        Forward time grid used to build ``Phi``.

    Returns
    -------
    dict with keys:
      'G' : np.ndarray, shape (N+1, 8) — row 0 of S(t) at each time
      'H' : np.ndarray, shape (N+1, 8) — row 1 of S(t)
      'I' : np.ndarray, shape (N+1, 8) — row 2 of S(t)
      'J' : np.ndarray, shape (N+1, 8) — row 3 of S(t)
    """
    N = len(t_grid) - 1
    T = t_grid[-1]

    # Retrieve L from the first-order Taylor approximation of Phi
    # (or recompute — but we only need expm(L*(T-t))).
    # Reconstruct L from Phi: L ≈ logm(Phi[1]) / t_grid[1]  (small t step).
    # More robustly: recompute expm(L*(T - t_grid[i])) via Phi[N-i].
    # Since Phi[i] = expm(L * t_grid[i]) and Phi[j] = expm(L * t_grid[j]),
    # expm(L*(T-t)) = expm(L*T) @ expm(-L*t) = Phi[N] @ expm(-L*t_grid[i])
    # = Phi[N] @ Phi[i]^{-1}.
    # But we exploit the commutativity shortcut: e^{L(T-t)} = Phi[N-i]
    # only when t_grid is uniform and t_grid[N-i] = T - t_grid[i].
    # For a *uniform* grid this identity holds exactly.

    G_arr = np.zeros((N + 1, 8))
    H_arr = np.zeros((N + 1, 8))
    I_arr = np.zeros((N + 1, 8))
    J_arr = np.zeros((N + 1, 8))

    Phi_T = Phi[N]  # e^{L T}

    for i in range(N + 1):
        # S(t_i) = Phi_T @ inv(Phi[i]) = e^{L(T - t_i)}
        # Use np.linalg.solve for numerical stability instead of explicit inv.
        # Phi[i] x = Phi_T^T  →  S(t_i)^T = solve(Phi[i]^T, Phi_T^T)
        try:
            S = np.linalg.solve(Phi[i].T, Phi_T.T).T
        except np.linalg.LinAlgError:
            # Fallback to pseudoinverse at singular points (t_i = 0 edge)
            S = Phi_T @ np.linalg.pinv(Phi[i])

        G_arr[i] = S[0]
        H_arr[i] = S[1]
        I_arr[i] = S[2]
        J_arr[i] = S[3]

    return {"G": G_arr, "H": H_arr, "I": I_arr, "J": J_arr}


# ---------------------------------------------------------------------- #
# Assumption checks                                                        #
# ---------------------------------------------------------------------- #

def check_assumption_34(GHIJ: dict) -> dict:
    """Check the non-degeneracy condition from Assumption 3.4.

    The condition (using 1-indexed paper notation) is:
      I_6(t) H_5(t) − I_5(t) H_6(t) ≠ 0   for all t ∈ [0, T]

    where the subscripts denote components of the row vectors extracted from
    S(t).  In 0-indexed Python:
      component 5 (1-indexed 6) → index 5
      component 4 (1-indexed 5) → index 4

    A non-zero determinant ensures the coefficient system can be solved
    uniquely for the partial-information control gains.

    Parameters
    ----------
    GHIJ : dict
        Output of :func:`extract_GHIJ_from_phi`.

    Returns
    -------
    dict with keys:
      'det_IH'         : np.ndarray, shape (N+1,)   I[5]*H[4] − I[4]*H[5]
      'min_abs_det_IH' : float                       minimum of |det_IH|
      'pass_flag'      : bool                        True if always non-zero
    """
    H = GHIJ["H"]  # (N+1, 8)
    I = GHIJ["I"]  # (N+1, 8)

    # 1-indexed I_6, H_5 → 0-indexed I[:,5], H[:,4]
    # 1-indexed I_5, H_6 → 0-indexed I[:,4], H[:,5]
    det_IH = I[:, 5] * H[:, 4] - I[:, 4] * H[:, 5]
    min_abs = float(np.min(np.abs(det_IH)))
    pass_flag = min_abs > 1e-10

    return {
        "det_IH": det_IH,
        "min_abs_det_IH": min_abs,
        "pass_flag": pass_flag,
    }
