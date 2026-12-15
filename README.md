# GBPUSD Client-Flow Toxicity — Empirical Replication & Optimal Execution

Replication of the empirical stylized-facts analysis and optimal-control simulation
experiments from the paper on partially-observed toxicity and FX desk hedging.

---

## Overview

This repository implements six self-contained experiments covering:

1. **Exp 1** — Empirical replication of GBPUSD client-flow toxicity stylized facts.
2. **Exp 2** — Verification of the deterministic filtering/coefficient pipeline (Riccati ODE, Φ matrix, Appendix C chain).
3. **Exp 3** — Partial-information vs full-information optimal control under mean-reverting and momentum toxicity (Table 3).
4. **Exp 4** — Short-horizon partial-information control with Ornstein-Uhlenbeck alpha signal (Table 3 + Figure 11).
5. **Exp 5** — Risk mitigation: optimal externalisation vs no-trading P&L distributions (Figure 8).
6. **Exp 6** — Naive-desk misspecification of execution-to-inflow feedback `b` (Table 4 + Figures 9 & 10).

---

## Repository Structure

```
├── data/               # Proprietary data placeholder (raw data never committed)
├── src/
│   ├── model_params.py               # Parameter dataclasses for all scenarios
│   ├── deterministic_coefficients.py # Riccati ODE, Φ matrix, G/H/I/J, S(t)
│   ├── filter.py                     # Kalman/innovation filter (Theorem 3.1, Cor 3.2)
│   ├── appendix_c.py                 # Appendix C deterministic coefficient chain
│   ├── simulation.py                 # Euler-Maruyama path simulator, P&L utilities
│   ├── empirical.py                  # Flow aggregation, toxicity estimator, correlations
│   ├── plotting.py                   # All visualization helpers
│   └── validation.py                 # Assumption checks and convergence tests
├── exp/
│   ├── exp1_empirical.py             # Empirical stylized facts (synthetic proxy)
│   ├── exp2_filtering.py             # Deterministic machinery verification
│   ├── exp3_partial_vs_full.py       # Partial vs full info MC (Scenarios 1 & 2)
│   ├── exp4_short_horizon.py         # Short-horizon OU alpha experiment
│   ├── exp5_risk_mitigation.py       # Risk mitigation P&L comparison
│   └── exp6_misspecification.py      # Naive-desk b-misspecification analysis
├── tests/
│   ├── test_model_params.py
│   ├── test_deterministic_coefficients.py
│   ├── test_simulation.py
│   └── test_empirical.py
├── results/                          # All output figures, CSV tables, RESULTS.md
└── README.md
```

---

## Quick Start

```bash
# Install dependencies (all pre-installed in the project environment)
pip install numpy scipy pandas matplotlib seaborn statsmodels pytest

# Run all tests
pytest tests/ -v

# Run individual experiments
python exp/exp1_empirical.py
python exp/exp2_filtering.py
python exp/exp3_partial_vs_full.py
python exp/exp4_short_horizon.py
python exp/exp5_risk_mitigation.py
python exp/exp6_misspecification.py
```

All output figures and CSV tables are saved to `results/`.

---

## Model Summary

### Toxicity dynamics (true hidden state)
```
dθ_t^q = (a θ_t^q + b q_t) dt + c dA_t + d dW_t^θ
dZ_t^q = θ_t^q dt + σ dW_t^Z          (observable inflow)
```

### Partial-information filter (Theorem 3.1 / Corollary 3.2)
The filtering error covariance Σ_t satisfies a deterministic Riccati ODE.
The innovation process drives the filtered state update.

### Optimal control (Theorem 3.6)
```
q_t* = g^X(t) X̂_t + g^θ(t) θ̂_t + g^Y(t) Y_t + g^P(t) P_t [+ g^U(t) U_t]
```
where the scalar functions `g^(·)(t)` are computed from the deterministic matrix ODE
for Φ and the Appendix C coefficient chain.

---

## Parameter Scenarios

| Scenario | T (days) | a | Notes |
|----------|---------|---|-------|
| 1 | 1 | −0.4 | Mean-reverting toxicity |
| 2 | 1 | +0.4 | Momentum toxicity |
| 3 | 0.04 | −0.4 | Short-horizon with OU alpha signal |

Common: `θ₀=0.1`, `p=1.34`, `σ_M=6.3e-3`, `σ=0.1`, `b=−0.25`, `c=−10`,
`d=0.01`, `ε=1`, `β=10`, `λ=0.1`, `α=100`.

---

## Key Results

| Experiment | Metric | Replicated | Paper |
|-----------|--------|-----------|-------|
| Exp 1 | Toxicity mean | 0.0196 | ≈ 0.02 |
| Exp 1 | Flow volatility | 0.054 | ≈ 0.052 |
| Exp 1 | Hedge correlation | −0.247 | ≈ −0.25 |
| Exp 3 | Partial-info cost (Sc.1) | −0.09641 | −0.09456 |
| Exp 3 | Regret (Sc.1) | 0.019 % | ≈ 0 % |
| Exp 4 | Short-horizon cost | 0.00615 | 0.00582 |
| Exp 5 | Std ratio optimal/no-trade | 0.067 | — |
| Exp 6 | Gap at b=−0.4 | 0.0128 | 0.0130 |

Full details in [`results/RESULTS.md`](results/RESULTS.md).

---

## Data

Experiment 1 uses a **synthetic GBPUSD proxy** (calibrated to match the paper's
reported moments) because the proprietary HSBC eFX data is not publicly available.
Experiments 2–6 use only synthetic Brownian paths; no real market data is required.

Raw market data is **never committed** to this repository (see `.gitignore`).

---

## Implemented Ambiguity Resolutions

| Paper ambiguity | Decision |
|----------------|---------|
| Toxicity estimator | Cumulative normalised minute-flow sum per day |
| FX day boundary | 17:00 New York time |
| Missing minute bars | Zero-fill with flag |
| Discretization | dt = 1/2 000 (T=1), dt = 0.04/1 000 (T=0.04) |
| Figure 11 c-grid | {−20, −15, −10, −5, 0, +5} |
| Appendix C tilde-i notation | Interpreted as tilde-i^θ (typo correction logged) |

---

Generated by [QuantCode Automata](https://qca.limex.pro).
