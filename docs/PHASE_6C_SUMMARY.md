# Phase 6C Summary: Formal Theoretical Results & Systematic Stress Sweeps

This document summarizes the verified Phase 6C theoretical proofs ([THEOREMS_PHASE_6C.md](THEOREMS_PHASE_6C.md)) and systematic parameter sweeps (`scripts/benchmark_phase6c.py`, serialized to `data/processed/phase6c/phase6c_benchmark_results.json`). All existing `v1`/`v2` weights and Phase 1–6B tests remain intact and passing.

**Artifacts Created / Extended (Serialized, Non-Destructive):**
- [`docs/THEOREMS_PHASE_6C.md`](THEOREMS_PHASE_6C.md): Full formal statements and proofs for **Theorems 1–3**, including exact monotonicity/hypomonotonicity spectral conditions, weighted-median Byzantine breakdown bounds, and Prospect-Theoretic trust phase boundaries.
- [`src/routing/payoff_functions.py`](../src/routing/payoff_functions.py), [`src/routing/frank_wolfe.py`](../src/routing/frank_wolfe.py), [`src/routing/router.py`](../src/routing/router.py), [`src/routing/multi_origin_router.py`](../src/routing/multi_origin_router.py): Threaded optional `spoilage_rate=None` across all single- and multi-origin solvers without altering default behavior.
- [`src/routing/multi_origin_frank_wolfe.py`](../src/routing/multi_origin_frank_wolfe.py): Upgraded to Gauss-Seidel origin-block Pairwise Frank-Wolfe with `best_X` VI-gap tracking and optional `return_diagnostics=True` (eliminating a 2-cycle oscillation on `test_multi_origin_routing.py`, dropping solve iterations from `250` to `21` and latency from `328.79 ms` to `20.99 ms` with `0.000409 INR/t` VI gap).
- [`src/simulation/model.py`](../src/simulation/model.py) & [`src/simulation/agents.py`](../src/simulation/agents.py): Added optional `elasticity`, `spoilage_rate`, and `dynamic_trust_config` (EWMA Prospect Theory compliance evolution with `home_mandi` fallback upon abandonment).
- [`scripts/benchmark_phase6c.py`](../scripts/benchmark_phase6c.py) & `data/processed/phase6c/phase6c_benchmark_results.json`: End-to-end Phase 6C verification and sweep suite.

---

## 1. Theorem 1: Multi-Origin VI Existence, Monotonicity Dichotomy & PFW Convergence

- **Single-Origin Conditioning (`frank_wolfe.py`):** Under congested loads ($V \in \{800, 1200, 1800\}\text{t}$, condition number $\kappa = L/\mu \in [8.70, 319.90]$), Pairwise Frank-Wolfe reaches `FW Gap <= 0.001404 INR/t` within `2–50` iterations (`3.36–15.83 ms`), whereas Standard $2/(k+2)$ Frank-Wolfe stalls at `120.82 INR/t` (`V=1200t`) and `79.95 INR/t` (`V=1800t`) after `200` iterations.
- **Multi-Origin VI & Spectral Hypomonotonicity (`30` random instances across $O \in \{2,3,5,8\}$, $M \in \{4,6,10\}$):**
  - **Uniform Spoilage ($\delta = 0.000$):** Exact potential reduction holds ($\lambda_{\min} = 0.00$), `mean VI gap = 0.00348 INR/t`, `71.7` mean iters, `84.83 ms`.
  - **NABCONS Baseline ($\delta = 0.001\text{/hr}$):** `mean VI gap = 0.26099 INR/t`, `76.4` mean iters, `90.40 ms`, $\lambda_{\min} = -7.10 \times 10^{-4}$ (formula error $\le 5.24 \times 10^{-14}$).
  - **Extreme Spoilage ($\delta = 0.003\text{/hr}$):** `mean VI gap = 0.13756 INR/t`, `108.7` mean iters, `122.66 ms`, $\lambda_{\min} = -8.97 \times 10^{-3}$ (formula error $\le 2.91 \times 10^{-14}$).

---

## 2. Theorem 2: Byzantine Breakdown Point & `10%–60%` Collusion Sweep

Evaluated on both a controlled 20-mandi regional network and a real 20-mandi Maharashtra subgraph extracted from `market_spatial_graph_v2.pt` ($\sigma = 180\text{ km}$, `5` random permutations per collusion fraction):

| Colluding Mandis | Global Collusion (%) | Controlled $\alpha_c$ | Controlled TPR / FPR | Controlled Cons. MAPE | Real MH Graph $\max \alpha_c$ | Real MH TPR / FPR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2 / 20` | `10%` | `0.0538` | `1.00 / 0.00` | `0.00%` | `0.0541` | `1.00 / 0.00` |
| `4 / 20` | `20%` | `0.1613` | `1.00 / 0.00` | `0.00%` | `0.1636` | `1.00 / 0.00` |
| `6 / 20` | `30%` | `0.2684` | `1.00 / 0.00` | `0.00%` | `0.2672` | `1.00 / 0.00` |
| `8 / 20` | `40%` | `0.3748` | `1.00 / 0.00` | `0.00%` | `0.3723` | `1.00 / 0.00` |
| `10 / 20` | `50%` | `0.4805` | `1.00 / 0.00` | `0.00%` | `0.4834` | `1.00 / 0.00` |
| **`11 / 20`** | **`55%`** | **`0.5332`** | **`0.00 / 0.00`** | **`38.24%`** | **`0.5360`** | **`0.00 / 0.00`** |
| `12 / 20` | `60%` | `0.5856` | `0.00 / 0.00` | `41.18%` | `0.5951` | `0.00 / 0.00` |

- **Exact Theoretical Match:** Across every regime up to `50%` collusion ($\alpha_c \le 0.4834 < 0.5$), `CartelAnomalyDetector` isolates **100% of manipulators with 0% false positives and 0.00% Pass-2 consensus contamination** (protecting up to `+INR 7,914/t` net margin at `25%` collusion vs. Naive routing). Immediately past $\alpha_c > 0.5$ (`55%`), detection collapses sharply to `0.00` TPR, confirming Theorem 2.

---

## 3. Theorem 3A: Prospect Theory Stability Sweep ($\lambda \in [1.0, 3.0] \times q \in [0.25, 0.80]$)

Calibrated against `Accurate = INR 13,650.08/t` ($g = 0.517$) and `FalseAlarm = INR 5,207.56/t` ($\ell = 0.421$) relative to reference `INR 9,000/t` (`200` agents × `35` days × `3` seeds):

- **Theory-vs-Mesa Agreement (`|q - q*(lambda)| >= 0.03`):** **`38 / 38` (`100.0%`)**!
- At $\lambda = 1.00$ ($q^* = 0.455$), farmers sustain stable high compliance (`0.83–0.98`) once precision reaches `q >= 0.55`.
- At canonical Prospect Theory loss aversion $\lambda = 2.25$ ($q^* = 0.653$), farmers **abandon** routing (`0.17–0.18`) for `q <= 0.55`, sit on the separatrix at `q = 0.65` (`0.35`), and achieve **stable compliance (`0.65–0.92`)** only at `q >= 0.72`.
- At extreme loss aversion $\lambda = 3.00$ ($q^* = 0.715$), even `q = 0.72` collapses (`0.32`) and only `q = 0.80` sustains stable adherence (`0.72`).

---

## 4. Theorem 3B: RBI Elasticity ($\gamma \in [0.40, 1.20]$) & NABCONS Spoilage ($\delta \in [0.0005, 0.003]\text{/hr}$) Sweeps

- **Routing & PoA Surface (`36` grid points):**
  - Raising RBI congestion sensitivity $\gamma$ from `0.40` to `1.20` monotonically compresses Wardrop equilibrium dispersion (`PDI_UE` drops from `0.184–0.185` down to `0.058–0.059`) while expanding the Price of Anarchy (`PoA` rises from `1.174–1.181` to `1.390`).
  - Raising NABCONS spoilage $\delta$ from `0.0005` to `0.0030/hr` systematically lowers the diesel bifurcation tipping point $D^*$ from **`INR 105.0/L`** to **`INR 100.0/L`** across all tested elasticities.
- **Mesa ABM Policy Dominance (`5` corner/midpoint regimes × `3` seeds):**
  - Across every $(\gamma, \delta)$ combination, Wardrop UE (`Intervention`) consistently dominates both `StatusQuo` (**`+73.5%` to `+88.4%`** higher daily farmer profit) and `HerdingApp` (**`+39.5%` to `+694.2%`** higher profit), while keeping `PDI_UE` in `[0.1092, 0.1816]`.
