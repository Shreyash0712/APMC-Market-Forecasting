# Phase 6B Summary: Closed-Loop Coupling, Optimization Baselines & Non-Circular Validation

This document summarizes the verified Phase 6B implementation and empirical benchmarks (`scripts/benchmark_phase6b.py`), closing the predict-then-optimize loop from calibrated `ST_GNN v2` + `BayesianExogenousGate` posteriors into Pairwise Frank-Wolfe routing, adding critical optimization baselines (`StatusQuo`, `HerdingApp`, `StandardFW`, `SocialOptimum` / Price of Anarchy), and breaking circular validation via simulator–planner model misspecification. All existing `v1`/`v2` weights and Phase 1–6A benchmarks remain intact and passing.

**Artifacts Created / Extended (Serialized, Non-Destructive):**
- [`src/routing/forecast_coupling.py`](../src/routing/forecast_coupling.py): `ClosedLoopForecastCoupler` mapping calibrated `ST_GNN v2` + `BayesianExogenousGate` posteriors `[P(Stable), P(Crash), P(Spike)]` into expected pre-congestion baseline prices $\hat{P}_{0,j}$ and downside CVaR/semi-deviation crash-risk penalties $R_j$.
- [`src/routing/frank_wolfe.py`](../src/routing/frank_wolfe.py): Added `risk_penalties` & `return_diagnostics` to `compute_wardrop_equilibrium`, plus `compute_standard_frank_wolfe` ($2/(k+2)$ open-loop baseline), `compute_social_optimum` (centralized welfare maximization with Pigouvian congestion externality), and `compute_price_of_anarchy`.
- [`src/routing/router.py`](../src/routing/router.py) & [`src/routing/multi_origin_router.py`](../src/routing/multi_origin_router.py) & [`src/routing/multi_origin_frank_wolfe.py`](../src/routing/multi_origin_frank_wolfe.py): Integrated closed-loop forecast coupling and solver dispatch (`pairwise_fw`, `standard_fw`, `social_optimum`).
- [`src/simulation/model.py`](../src/simulation/model.py), [`src/simulation/agents.py`](../src/simulation/agents.py), [`src/simulation/metrics.py`](../src/simulation/metrics.py): Added `StatusQuo`, `HerdingApp`, `StandardFW`, `SocialOptimum`, `Total_Welfare`, regional `catchment_weights`, and isolated `misspecification` real-world parameter clearing.
- [`scripts/benchmark_phase6b.py`](../scripts/benchmark_phase6b.py) & `data/processed/phase6b/phase6b_benchmark_results.json`: End-to-end Phase 6B benchmark suite and serialized metrics.

---

## 1. Closed-Loop Forecast-to-Routing Coupling on Held-Out Real Tomato Data (`68` Episodes)

Using training-split empirical median 7-day relative price shifts `(-0.0141, -0.3136, +0.4400)` and Phase 6A validation-fit calibration (`T = 2.060`, `b = [0.0, -1.506, -0.854]`) across `68` embargoed held-out state-day dispatch episodes (`Maharashtra`, `Karnataka`, `Gujarat`, `Uttar Pradesh`):

| Routing Policy | Realized Profit (INR/t) | Crash Exposure (%) | Spike Capture (%) | Realized PDI |
| :--- | :---: | :---: | :---: | :---: |
| **Herding (Max SMA)** | `-1,053.24` | `16.18%` | `27.94%` | `0.4299` |
| **Static PFW (Uninformed)** | `13,700.13` | `10.28%` | `14.44%` | `0.1718` |
| **Uncalibrated ST-GNN + PFW** | `13,785.23` | `9.78%` | `14.84%` | `0.2015` |
| **Calibrated ST-GNN + PFW** | **`13,822.53`** | `10.14%` | `14.64%` | `0.1781` |

- **Key Finding:** Calibrated closed-loop coupling outperforms Static PFW by **`+INR 122.40/t`** and Naive Herding by **`+INR 14,875.77/t`**, while avoiding the spatial volatility spike induced by uncalibrated probabilities (`PDI 0.1781` vs. `0.2015`).
- **Exogenous Gate Coupling:** Under a verified flood shock (`S = 0.85, R = 0.25`), the calibrated `BayesianExogenousGate` flips Nashik's posterior from `[0.5554, 0.2678, 0.1768]` to `[0.0449, 0.0013, 0.9538]` (boosting `E[P0]` from `INR 21,691.40` to `INR 31,209.89` and lowering crash-risk penalty from `INR 1,840.34/t` to `INR 737.87/t`).

---

## 2. Standard $2/(k+2)$ FW vs. Pairwise FW & Price of Anarchy (PoA)

### A. Convergence Speed (`V = 1,200t`, `Cap = 1,000t`)
- **Pairwise Frank-Wolfe:** Converges to `FW Gap = 0.0011 INR/t` within **`10` iterations (`0.72 ms`)**.
- **Standard $2/(k+2)$ Frank-Wolfe:** Oscillates across the exponential congestion boundary with `FW Gap = 811.92` at `25` iterations and **`120.82 INR/t`** even at `200` iterations.

### B. Price of Anarchy (`W_SO / W_UE`) Across Congestion Load Factors ($\rho = V / \sum C_j$)
| Load Factor ($\rho$) | Wardrop UE Welfare (INR) | Social Optimum Welfare (INR) | Price of Anarchy (PoA) | Welfare Gap (%) | PDI (UE vs. SO) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.6` (`600t`) | `11,955,826.43` | `12,997,780.00` | `1.0872` | `8.02%` | `0.3067` vs. `0.3742` |
| `0.8` (`800t`) | `11,702,720.76` | `15,504,375.00` | **`1.3249`** | `24.52%` | `0.1959` vs. `0.3742` |
| `1.0` (`1,000t`) | `13,945,300.33` | `17,634,350.00` | `1.2645` | `20.92%` | `0.1843` vs. `0.3742` |
| `1.2` (`1,200t`) | `15,643,645.01` | `18,175,508.18` | `1.1618` | `13.93%` | `0.1593` vs. `0.3472` |
| `1.5` (`1,500t`) | `14,553,966.54` | `18,042,751.99` | `1.2397` | `19.34%` | `0.0455` vs. `0.4333` |
| `1.8` (`1,800t`) | `15,968,152.96` | `17,271,767.47` | `1.0816` | `7.55%` | `0.0299` vs. `0.5673` |

- **Scientific Insight:** Wardrop User Equilibrium equalizes marginal payoffs across mandis (`PDI = 0.03–0.31`), whereas Centralized Social Optimum preserves premium prices via a Pigouvian congestion externality (`8%–25%` higher aggregate welfare, `PoA = 1.08–1.32`, with higher spatial price dispersion `PDI = 0.35–0.57`).

---

## 3. Mesa ABM Policy Comparison & Non-Circular Misspecification (`5` Seeds × `30` Days × `1,000` Farmers)

In a consistent regional surplus catchment (`10% / 25% / 65%` local distribution across `A / B / C` with `~3,000t` supply vs. `2,200t` capacity):

| Scenario | Oracle PDI | Oracle Profit (INR/day) | Severe Misspec PDI | Severe Misspec Profit (INR/day) |
| :--- | :---: | :---: | :---: | :---: |
| **`StatusQuo` (100% Local)** | `0.7142 ± 0.0051` | `19,509.84 ± 620.98` | `0.7377 ± 0.0278` | `19,046.36 ± 1,761.51` |
| **`HerdingApp` (Greedy Price-Chaser)** | `0.3556 ± 0.0058` | `14,845.62 ± 202.94` | `0.4078 ± 0.0669` | `14,242.15 ± 4,752.85` |
| **`Baseline` (Cobweb Herding)** | `0.5786 ± 0.0040` | `8,911.80 ± 144.62` | — | — |
| **`Intervention` (Wardrop UE)** | **`0.1066 ± 0.0054`** | **`32,624.19 ± 118.88`** | **`0.2551 ± 0.0086`** | **`31,508.01 ± 2,956.74`** |
| **`SocialOptimum` (Centralized)** | `0.3858 ± 0.0023` | `39,759.14 ± 6.70` | `0.4186 ± 0.0321` | `37,614.70 ± 1,775.50` |

- **Empirical Performative Prediction Proof:** Broadcasting prices via `HerdingApp` (`INR 14,845.62`) or `Baseline` cobweb (`INR 8,911.80`) **destroys `-23.9%` to `-54.3%` of farmer profit relative to doing nothing (`StatusQuo`: `INR 19,509.84`)**.
- **Misspecification Robustness:** Under **Severe Misspecification** (`±25%` daily capacity shocks, `±0.20` mandi / `±0.10` daily elasticity heterogeneity, `±15%` baseline price shocks, `±12%` observation noise, stochastic spoilage), Wardrop UE still delivers **`+65.43%` higher farmer profit** and **`-65.42%` PDI reduction** vs. `StatusQuo` (and `+121.23%` profit vs. `HerdingApp`).
