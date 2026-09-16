"""Kalman filter for partially-observed toxicity control (Corollary 3.2).

Since the toxicity θ_t is hidden, the desk observes only the cumulative
inflow Z_t and forms the filtered estimate θ̂_t = E[θ_t | F_t^Z].

Filtering dynamics (continuous time):
  dθ̂ = (a θ̂ + b q) dt + κ(t) (dZ - θ̂ dt)

where κ(t) = Σ(t) / σ² is the time-varying Kalman gain and Σ(t) is the
conditional variance solved by the filter Riccati ODE.

In discrete time (Euler–Maruyama with step Δt):
  θ̂_{n+1} = θ̂_n + (a θ̂_n + b q_n) Δt + κ_n (ΔZ_n - θ̂_n Δt)

The desk inventory X is *directly observable*, so X̂_t = X_t always.
The partial-information optimal control therefore uses the state
ẑ = (X, θ̂, Y, P) in place of the true z = (X, θ, Y, P).
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model_params import ModelParams


class KalmanFilter:
    """Discrete-time Kalman filter for the hidden toxicity θ_t.

    Parameters
    ----------
    params : ModelParams
    Sigma_grid : np.ndarray, shape (N+1,)
        Conditional variance Σ(t) on the forward time grid, as returned by
        :func:`~deterministic_coefficients.solve_filter_riccati`.
    t_grid : np.ndarray, shape (N+1,)
        Forward time grid matching ``Sigma_grid``.
    """

    def __init__(
        self,
        params: ModelParams,
        Sigma_grid: np.ndarray,
        t_grid: np.ndarray,
    ) -> None:
        self.params = params
        self.Sigma_grid = Sigma_grid
        self.t_grid = t_grid

    def get_kappa(self, step_idx: int) -> float:
        """Return the Kalman gain κ(t_n) = Σ(t_n) / σ² at step n.

        Parameters
        ----------
        step_idx : int
            Index n into the time grid (0 ≤ n ≤ N).

        Returns
        -------
        float
        """
        return float(self.Sigma_grid[step_idx] / self.params.sigma**2)

    def step(self, theta_hat: float, q: float, dZ: float, step_idx: int) -> float:
        """One-step Kalman filter update.

        Updates the filtered estimate θ̂ using the observed inflow increment
        ΔZ_n = θ_n Δt + σ ΔW_n^Z.

        Discrete update rule:
          θ̂_{n+1} = θ̂_n + (a θ̂_n + b q_n) Δt + κ_n (ΔZ_n - θ̂_n Δt)

        Parameters
        ----------
        theta_hat : float
            Current filtered estimate θ̂_n.
        q : float
            Control q_n applied over the step.
        dZ : float
            Observed inflow increment ΔZ_n over the step.
        step_idx : int
            Time-grid index n (used to look up κ_n).

        Returns
        -------
        float
            Updated estimate θ̂_{n+1}.
        """
        p = self.params
        dt = p.dt
        kappa = self.get_kappa(step_idx)
        innovation = dZ - theta_hat * dt                                 # ΔZ - θ̂ Δt
        theta_hat_new = (
            theta_hat
            + (p.a * theta_hat + p.b * q) * dt
            + kappa * innovation
        )
        return float(theta_hat_new)


def run_filter(
    Z_path: np.ndarray,
    q_path: np.ndarray,
    params: ModelParams,
    Sigma_grid: np.ndarray,
) -> np.ndarray:
    """Run the Kalman filter over a complete sample path.

    Parameters
    ----------
    Z_path : np.ndarray, shape (N+1,)
        Observed cumulative inflow Z_0, Z_1, …, Z_N.
    q_path : np.ndarray, shape (N,)
        Applied control sequence q_0, …, q_{N-1}.
    params : ModelParams
    Sigma_grid : np.ndarray, shape (N+1,)
        Precomputed conditional variance from :func:`solve_filter_riccati`.

    Returns
    -------
    theta_hat : np.ndarray, shape (N+1,)
        Filtered toxicity estimates θ̂_0, θ̂_1, …, θ̂_N.
        Initialised at θ̂_0 = 0 (Σ(0) = 0 ⟹ perfect ignorance; prior mean
        assumed zero).

    Notes
    -----
    The inventory X is fully observable, so X̂_n = X_n exactly.  Only the
    toxicity θ requires filtering.
    """
    N = params.N_steps
    if len(Z_path) != N + 1:
        raise ValueError(
            f"Z_path must have length N+1={N + 1}, got {len(Z_path)}."
        )
    if len(q_path) != N:
        raise ValueError(
            f"q_path must have length N={N}, got {len(q_path)}."
        )

    t_grid = np.linspace(0.0, params.T, N + 1)
    kf = KalmanFilter(params, Sigma_grid, t_grid)

    theta_hat = np.zeros(N + 1)
    # θ̂_0 = 0: prior mean (Σ(0) = 0 means no observation yet)
    for n in range(N):
        dZ = Z_path[n + 1] - Z_path[n]
        theta_hat[n + 1] = kf.step(theta_hat[n], q_path[n], dZ, n)

    return theta_hat
