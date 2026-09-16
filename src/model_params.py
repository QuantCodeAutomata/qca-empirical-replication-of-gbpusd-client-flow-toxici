"""Model parameters for the GBPUSD client-flow toxicity optimal control problem.

State vector z = (X, θ, Y, P) with indices 0, 1, 2, 3:
  X  - desk inventory (observable)
  θ  - hidden toxicity (drives client inflow direction)
  Y  - transient market impact (observable, ODE-driven)
  P  - mid-price (observable martingale)
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelParams:
    """Parameters for the partially-observed stochastic control model."""

    # ------------------------------------------------------------------ #
    # Time horizon                                                         #
    # ------------------------------------------------------------------ #
    T: float

    # ------------------------------------------------------------------ #
    # Execution / impact parameters                                        #
    # ------------------------------------------------------------------ #
    epsilon: float   # ε — temporary (quadratic) execution cost
    beta: float      # β — transient impact decay rate
    lam: float       # λ — impact loading coefficient
    alpha: float     # α — terminal inventory penalty

    # ------------------------------------------------------------------ #
    # Hidden toxicity dynamics:  dθ = (a θ + b q) dt + c dA + d dW^θ    #
    # ------------------------------------------------------------------ #
    a: float         # mean-reversion speed of θ (< 0: reverting, > 0: momentum)
    b: float         # execution feedback on θ
    c: float         # signal sensitivity of θ (OU alpha channel, Exp 4)
    d: float         # diffusion coefficient of θ

    # ------------------------------------------------------------------ #
    # Observable inflow:  dZ = θ dt + σ dW^Z                             #
    # ------------------------------------------------------------------ #
    sigma: float     # σ — noise on Z (and on X)

    # ------------------------------------------------------------------ #
    # Mid-price:  dP = σ_M dW^M  (+ dA in Exp 4)                        #
    # ------------------------------------------------------------------ #
    sigma_M: float   # σ_M — mid-price diffusion

    # ------------------------------------------------------------------ #
    # Initial conditions                                                   #
    # ------------------------------------------------------------------ #
    x0: float = 0.0        # initial desk inventory
    theta0: float = 0.1    # initial (true) toxicity
    p0: float = 1.34       # initial mid-price
    Z0: float = 0.0        # initial cumulative inflow
    Y0: float = 0.0        # initial transient impact

    # ------------------------------------------------------------------ #
    # Optional OU alpha signal (Experiment 4)                             #
    # dU = -κ U dt + ℓ dW^U;  A_t = ∫₀^t U_s ds                        #
    # ------------------------------------------------------------------ #
    kappa: Optional[float] = None   # OU mean-reversion for alpha signal
    ell: Optional[float] = None     # OU diffusion for alpha signal
    U0: float = 0.0                 # initial OU signal value

    # ------------------------------------------------------------------ #
    # Simulation grid                                                      #
    # ------------------------------------------------------------------ #
    N_steps: int = 2000    # number of Euler–Maruyama time steps

    @property
    def dt(self) -> float:
        """Uniform time-step size Δt = T / N_steps."""
        return self.T / self.N_steps


# ---------------------------------------------------------------------- #
# Named scenario constructors                                              #
# ---------------------------------------------------------------------- #

def get_scenario1() -> ModelParams:
    """Scenario 1: mean-reverting toxicity (a < 0).

    The desk faces client flow whose toxicity decays back to zero.  The
    optimal strategy partially offsets the incoming flow and lets impact
    decay naturally.
    """
    return ModelParams(
        T=1.0,
        epsilon=1.0,
        beta=10.0,
        lam=0.1,
        alpha=100.0,
        a=-0.4,
        b=-0.25,
        c=-10.0,
        d=0.01,
        sigma=0.1,
        sigma_M=6.3e-3,
        x0=0.0,
        theta0=0.1,
        p0=1.34,
        Z0=0.0,
        Y0=0.0,
        N_steps=2000,
    )


def get_scenario2() -> ModelParams:
    """Scenario 2: momentum toxicity (a > 0).

    Same calibration as Scenario 1 except the toxicity is self-exciting
    (mean-reversion flipped to momentum).  The desk must act more
    aggressively to contain inventory risk.
    """
    p = get_scenario1()
    p.a = 0.4
    return p


def get_scenario3() -> ModelParams:
    """Scenario 3: short-horizon with an OU alpha signal (Experiment 4).

    A short trading window (T = 0.04) with an additional Ornstein–Uhlenbeck
    signal U_t feeding into the mid-price via A_t = ∫₀^t U_s ds.
    """
    return ModelParams(
        T=0.04,
        epsilon=1.0,
        beta=10.0,
        lam=0.1,
        alpha=100.0,
        a=-0.4,
        b=-0.25,
        c=-10.0,
        d=0.01,
        sigma=0.1,
        sigma_M=6.3e-3,
        x0=0.0,
        theta0=0.1,
        p0=1.34,
        Z0=0.0,
        Y0=0.0,
        kappa=1.0,
        ell=1.0,
        U0=0.0,
        N_steps=1000,
    )
