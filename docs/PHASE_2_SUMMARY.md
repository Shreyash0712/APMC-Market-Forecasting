# Phase 2: Game-Theoretic Routing Engine

This document summarizes the mathematical formulation, empirical constants, and verified benchmarks of Phase 2: the Wardrop User Equilibrium Routing Engine.

## 1. Architectural Setup
To resolve the *Performative Prediction* paradox (Herding Dilemma), the routing engine computes a mixed-strategy Wardrop equilibrium so no farmer can unilaterally improve net realized profit by switching mandis.

**Key Files & Components:**
- [src/routing/payoff_functions.py](../src/routing/payoff_functions.py): Computes net spatial realization per shipped tonne, incorporating bounded transit perishability, diesel-pegged haulage, ad-valorem APMC fees, piecewise-exponential inverse demand, and the analytical concave Beckmann potential $\Phi(v)$.
- [src/routing/frank_wolfe.py](../src/routing/frank_wolfe.py): Implements **Pairwise Frank-Wolfe (PFW)** with exact 1D scalar root-finding line search and support for `background_volumes` (anticipatory rogue-herder buffering against unmodified capacities).
- [src/routing/router.py](../src/routing/router.py): Primary API wrapping TimescaleDB fee lookup (with deterministic state fallbacks), two-pass cartel sanitization, road disruption impedance scaling ($d_{\text{eff}} = d / \max(0.05, R_{\text{access}})$), and normalized percentage formatting summing to `100.00%`.
- [scripts/init_tax_db.py](../scripts/init_tax_db.py): Creates and seeds the `state_apmc_taxes` PostgreSQL table (`Maharashtra: 0.0200`, `Punjab: 0.0850`, `Haryana: 0.0650`, `Madhya Pradesh: 0.0350`, `Gujarat: 0.0150`, `DEFAULT: 0.0300`).

## 2. Empirical Variables & Equations
- **Inverse Demand Curve (`ELASTICITY_COEFFICIENT = 0.721`):** Uses piecewise-exponential congestion decay calibrated to RBI tomato elasticity studies:
  $$P_j(V_j) = \begin{cases} P_{0,j} & \text{if } V_j \le C_j \\ P_{0,j} \exp\!\left(-\gamma \left(\frac{V_j}{C_j} - 1\right)\right) & \text{if } V_j > C_j \end{cases}, \quad \gamma = 0.721$$
- **Transit Spoilage (`SPOILAGE_RATE_PER_HOUR = 0.001`):** `0.10%/hr` bounded in $[0, 1]$ via $\max(0, 1 - \delta \tau)$ at `AVERAGE_TRUCK_SPEED_KMPH = 40.0`.
- **Diesel Freight Logistics:** `CURRENT_DIESEL_PRICE = 90.0` INR/L, `TRUCK_MILEAGE_KMPL = 15.0` km/L (`6.0 INR/km`), `BASE_LOADING_CHARGE = 500.0` INR/load.
- **Net Realized Payoff:** $\Pi_j = (1 - \tau_{\text{state}}) \cdot \text{spoilage}_j \cdot P_j(V_j) - (500 + \kappa d_j)$.

## 3. Equilibrium Testing (`scripts/test_routing.py`)
Scenario: 500 tonnes across `['Market A (Premium)', 'Market B (Standard)', 'Market C (Low)']` with caller-supplied distances `[120, 40, 10]` km, baseline prices `[25000, 15000, 10000]` INR/t, and capacities `[200, 150, 100]` t (Maharashtra `2.0%` fee).

- **Wardrop Equilibrium Split:**
  - `Market A (Premium)`: **68.45%** (`342.2 tonnes`)
  - `Market B (Standard)`: **31.55%** (`157.8 tonnes`)
  - `Market C (Low)`: **0.00%** (`0.0 tonnes`)
- **Equalized Marginal Payoffs:**
  - `Market A`: **INR 13,406.83 / tonne**
  - `Market B`: **INR 13,408.31 / tonne** (Equilibrium spread: **INR 1.48 / tonne**)
- **Optimization Latency:** **4.15 ms** (measured via `time.perf_counter()`, well within the `< 50 ms` budget).
