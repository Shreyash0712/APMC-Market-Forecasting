# Phase 6: Research Paper Roadmap, Baselines, Closed-Loop Coupling & Proofs

> **Current Project Status:** **Phases 1–5 are COMPLETE and VERIFIED.**  
> **You are starting Phase 6** (Research Paper Upgrades & Publication Preparation).  
> **Deferred Scope (Optional / Future):** **Phase 7** covers Multi-Year / Multi-Crop expansion and Historical Event Backtesting if additional data is acquired later.

This document is the actionable blueprint for elevating the verified APMC Market Forecasting & Congestion-Aware Routing codebase into a peer-reviewed research paper (targeting **KDD Applied Data Science**, **AAAI AI for Social Impact**, or **ACM COMPASS**).

---

## Project Phase Status Overview

| Phase | Scope & Focus | Status | Primary Reference |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Data Engineering, Canonical Graph (`v2`), Leak-Free `ST_GNN v2` | **DONE** | [PHASE_1_SUMMARY.md](PHASE_1_SUMMARY.md) |
| **Phase 2** | Game-Theoretic Routing Engine (Pairwise Frank-Wolfe, Wardrop Equilibrium) | **DONE** | [PHASE_2_SUMMARY.md](PHASE_2_SUMMARY.md) |
| **Phase 3** | Behavioral Agent-Based Simulation (`Mesa 3.5`, Prospect Theory $\lambda=2.25$) | **DONE** | [PHASE_3_SUMMARY.md](PHASE_3_SUMMARY.md) |
| **Phase 4** | Neuro-Symbolic Explainability (`GATv2` Saliency, Tavily/Groq, Bayesian Gate) | **DONE** | [PHASE_4_SUMMARY.md](PHASE_4_SUMMARY.md) |
| **Phase 5** | ONNX Portability (`v2`), Multi-Origin VI Routing & Cartel/Diesel Stress Tests | **DONE** | [PHASE_5_SUMMARY.md](PHASE_5_SUMMARY.md) |
| **Phase 6** | **Baselines, Closed-Loop Coupling, Non-Circular Simulator, Proofs & Manuscript** | **DONE (6A–6E)** | [PHASE_6_SUMMARY.md](PHASE_6_SUMMARY.md) |
| **Phase 7** | Multi-Year / Multi-Crop Dataset & Historical Shock Case Studies | **DEFERRED (Optional)** | Section 7 below |

---

## Updated Engineering & Scope Guardrails (Author Decisions)

1. **Latency Budget Relaxed to `150–200 ms`:** The earlier `sub-50ms` constraint is deprecated. Observed CPU latencies (`38.06–46.55 ms` PyTorch ST-GNN idle, `125.77 ms` ONNX Runtime CPU, `4.15–45.64 ms` Pairwise Frank-Wolfe routing) already operate comfortably inside a **`150–200 ms`** interactive decision budget. Report component timings transparently rather than over-optimizing ONNX operators.
2. **Literature Parameter Provenance (`Research Papers/`):** Economic defaults ($\varepsilon_d = -0.721$, spoilage rate $\delta = 0.001\text{/hr}$, post-harvest loss benchmarks, statutory cess rules) originate from the primary studies stored in [`Research Papers/`](../Research%20Papers/)—notably RBI's [`tomato, onion and potato.pdf`](../Research%20Papers/tomato%2C%20onion%20and%20potato.pdf), [`Estimation_of_Demand_Elasticity_for_Food_Commoditi.pdf`](../Research%20Papers/Estimation_of_Demand_Elasticity_for_Food_Commoditi.pdf), [`NABCONS Post Harvest Losses Study.pdf`](../Research%20Papers/NABCONS%20Post%20Harvest%20Losses%20Study.pdf), [`1-P-Kumar.pdf`](../Research%20Papers/1-P-Kumar.pdf), and [`MPRA_paper_101979.pdf`](../Research%20Papers/MPRA_paper_101979.pdf). Phase 6 will formalize a **Parameter Provenance Table** and surround those point estimates with sensitivity sweeps.
3. **Dataset & Historical Replay Scope Boundary:** Current empirical evaluation remains scoped to the existing `217`-day `1,054`-node Tomato dataset and controlled stress scenarios. Multi-year seasonal generalization and real historical shock backtesting are cleanly deferred to **Phase 7**.

---

## Detailed Phase 6 Execution Plan

Execute sub-phases **6A -> 6E** sequentially (each sub-phase is designed to fit cleanly in one focused session):

### Phase 6A: Forecasting Baselines, Probability Calibration & Spatial Ablations *(DONE — [PHASE_6A_SUMMARY.md](PHASE_6A_SUMMARY.md))*
*Goal: Prove whether `ST_GNN v2` (`0.2663` Crash PR-AUC, `0.4422` Spike PR-AUC) genuinely outperforms classical and non-graph baselines, verify probability calibration for downstream Bayesian gating, and diagnose the `MODERATE` spatial `Fidelity+ = +0.1566` score.*

- [x] **Implement Forecasting Baselines (`scripts/benchmark_forecasting_baselines.py`):** Evaluate all models on the exact same embargoed chronological split (`101 / 25 / 17` windows) and valid-target mask (`IGNORE_INDEX = -100`):
  - **Prior / Historical Class Frequency** (random calibrated baseline)
  - **Persistence Baseline** (`t-1` observed shift carried forward) & **7-Day Seasonal Naive**
  - **Tabular GBDT (`HistGradientBoostingClassifier`, LightGBM-style histogram GBDT)** using 14-day local price/volume lags + top-k spatial neighbor lags
  - **Temporal-Only `Causal TCN`** (exact `ST_GNN` architecture with `GATv2Conv` removed — spatial ablation)
  - **Alternative GNN Backbones** (`GCNConv` + Causal TCN, `GraphSAGE` + Causal TCN) vs. **`ST_GNN v2` (`GATv2Conv` + Causal TCN)**
- [x] **Add Calibration & Uncertainty Metrics:** Report **Expected Calibration Error (ECE)** and **Brier Score** alongside Crash PR-AUC, Spike PR-AUC, and Macro-F1 (calibrated probabilities are required because `BayesianExogenousGate` updates log-odds directly on them).
- [x] **Diagnose Spatial Attribution (`Fidelity+` Investigation):** Measure PR-AUC delta between `Causal TCN` (`No-Graph`) and `ST_GNN v2`, and break down `Fidelity+` by cluster density / state to quantify how much signal comes from temporal persistence vs. spatial highway contagion.

---

### Phase 6B: Closed-Loop Coupling, Herding Baseline & Non-Circular Evaluation *(DONE — [PHASE_6B_SUMMARY.md](PHASE_6B_SUMMARY.md))*
*Goal: Close the predict-then-optimize loop mathematically and remove circular validation where `APMCMesaModel` evaluates the router on the exact deterministic curve it optimizes.*

- [x] **Closed-Loop Forecast-to-Routing Coupling (`src/routing/`):**
  - Formally couple ST-GNN + `BayesianExogenousGate` posteriors `[P(Stable), P(Crash), P(Spike)]` into routing payoffs—e.g., adjusting destination expected baseline prices $P_{0,j}$ and introducing a downside crash-risk variance/CVaR penalty weighted by $P(\text{Crash}_j)$ prior to solving Pairwise Frank-Wolfe.
  - Benchmark **Closed-Loop Forecast-Coupled Routing** vs. **Uninformed Static-Baseline Routing**.
- [x] **Add Critical Optimization Baselines Inside `APMCMesaModel` (`src/simulation/model.py`):**
  - **Uncoordinated Status Quo:** 100% local mandi dispatch.
  - **Naive Greedy Price-Chaser ("Herding App" Baseline):** Farmers chase the highest *predicted/observed* price mandi deterministically—crucial to empirically prove the core paper thesis that broadcasting forecasts without congestion routing triggers worse gluts than doing nothing.
  - **Standard $2/(k+2)$ Frank-Wolfe vs. Pairwise Frank-Wolfe** (convergence gap & iterations).
  - **Centralized Social Optimum Baseline:** Solve system-wide total welfare / PDI minimization to measure the **Price of Anarchy (PoA)** between Wardrop User Equilibrium and a benevolent social planner.
- [x] **Break Circular Simulation Validation:**
  - Separate the simulator's "Real World" market clearing parameters (`APMCMesaModel`) from the optimizer's "Estimated" parameters (`GameTheoreticRouter`): inject stochastic shocks to true destination capacities $C_j$, heterogeneous noisy demand elasticities $\varepsilon_{d,j} \sim \mathcal{N}(-0.721, \sigma_\varepsilon^2)$, and imperfect observation noise so policy gains hold under realistic **model misspecification**.

---

### Phase 6C: Formal Theoretical Results & Systematic Stress Sweeps *(DONE — [PHASE_6C_SUMMARY.md](PHASE_6C_SUMMARY.md))*
*Goal: Replace single-scenario unit benchmarks with formal mathematical guarantees and full parameter sensitivity surfaces.*

- [x] **Theorem 1 — Multi-Origin Equilibrium Existence & Pairwise FW Convergence:**
  - Formalize [multi_origin_frank_wolfe.py](../src/routing/multi_origin_frank_wolfe.py) as a **Variational Inequality (VI)** problem (necessary because origin-specific transit spoilage and freight break potential-function symmetry across heterogeneous origins).
  - Prove strict monotonicity of the congestion operator under piecewise exponential inverse demand (when spoilage is uniform and destinations congested) and derive the exact symmetric-Jacobian hypomonotonicity spectral bound under heterogeneous origin spoilage, plus document the Pairwise Frank-Wolfe descent / Gauss-Seidel directional-VI convergence guarantee ([THEOREMS_PHASE_6C.md](THEOREMS_PHASE_6C.md)).
- [x] **Theorem 2 — Byzantine Breakdown Point & Collusion Sweep (`src/routing/adversarial_defense.py`):**
  - Derive the formal breakdown bound ($\alpha_i \le 0.5$ corrupted neighbor weight fraction in Pass 1 + clean-neighbor exclusion in Pass 2) for `CartelAnomalyDetector`.
  - Run empirical collusion sweeps increasing the fraction of colluding neighbor mandis from **`10%` to `60%`** across both a 20-mandi controlled network and a real 20-mandi Maharashtra subgraph from `market_spatial_graph_v2.pt` to verify the sharp theoretical phase transition.
- [x] **Theorem 3 — Behavioral Stability Under Prospect Theory & RBI Sensitivity Sweeps:**
  - Sweep **Prospect Theory Loss Aversion** ($\lambda \in [1.0, 3.0]$) crossed with **Forecast Precision / False-Alarm Rates** (`0.25` to `0.80`) inside `APMCMesaModel` to map regimes where loss-averse farmers abandon routing recommendations vs. achieve stable compliance.
  - Sweep **RBI Elasticity** ($\gamma \in [0.40, 1.20]$) and **NABCONS Spoilage** ($\delta \in [0.0005, 0.003]\text{/hr}$) across routing & Mesa benchmarks.

---

### Phase 6D: Literature Parameter Provenance & Consolidated Benchmark Artifacts *(DONE — [PHASE_6D_SUMMARY.md](PHASE_6D_SUMMARY.md))*
*Goal: Ensure every constant, equation, and metric in the codebase is traceable to published literature or reproducible scripts.*

- [x] **Audit & Extract Primary Citations from `Research Papers/`:** Document exact page/table/equation references from:
  - [`tomato, onion and potato.pdf`](../Research%20Papers/tomato%2C%20onion%20and%20potato.pdf) (RBI TOP inflation/elasticity dynamics)
  - [`Estimation_of_Demand_Elasticity_for_Food_Commoditi.pdf`](../Research%20Papers/Estimation_of_Demand_Elasticity_for_Food_Commoditi.pdf)
  - [`NABCONS Post Harvest Losses Study.pdf`](../Research%20Papers/NABCONS%20Post%20Harvest%20Losses%20Study.pdf) (horticultural spoilage rates)
  - [`1-P-Kumar.pdf`](../Research%20Papers/1-P-Kumar.pdf) & [`MPRA_paper_101979.pdf`](../Research%20Papers/MPRA_paper_101979.pdf)
- [x] **Produce Paper-Ready LaTeX Tables & Figures:** Update visualization scripts in `src/visualization/` to generate high-DPI multi-panel figures for: (1) Forecasting Baseline & Calibration Comparison, (2) Equilibrium vs. Naive Herding vs. Social Optimum (Price of Anarchy), (3) Mismatch-Robust Mesa Trajectories, (4) Cartel Collusion Breakdown (`10%–60%`), and (5) Prospect Theory / RBI Sensitivity Heatmaps.
- [x] **Sync Documentation:** Update [`docs/BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md), [`docs/KNOWLEDGE_CHART.md`](KNOWLEDGE_CHART.md), and serialize `docs/PHASE_6_SUMMARY.md` upon completion.

---

### Phase 6E: Manuscript Structuring & LaTeX Writing *(DONE — [PHASE_6E_SUMMARY.md](PHASE_6E_SUMMARY.md))*
*Working Title:* **"Closing the Loop from Spatial Forecasting to Equilibrium Routing: Mitigating Herding-Induced Price Crashes in Perishable Agricultural Markets"**

- [x] **Abstract (~200 words):** Frame the Performative Prediction / Goodhart's Law paradox -> 4-layer architecture -> closed-loop Price of Anarchy, resilience, and behavioral trust gains (`docs/paper/sections/00_abstract.tex`).
- [x] **1. Introduction:** Motivate simultaneous regional gluts & deficits in Indian APMCs; explain why naive price-forecast apps induce herding crashes; summarize 4 challenges and 4 contributions (`docs/paper/sections/01_introduction.tex`).
- [x] **2. Preliminaries & Data Model:** Canonical `(state, district, market)` graph $G=(\mathcal{V},\mathcal{E},\mathbf{W})$, `IGNORE_INDEX` missingness handling, RBI/NABCONS-grounded payoff & inverse-demand model, and multi-origin Wardrop VI formulation (`docs/paper/sections/02_preliminaries.tex`).
- [x] **3. Methodology:**
  - *3.1 Causal Dilated TCN + `GATv2` Volatility Forecasting*
  - *3.2 Calibrated Bayesian Exogenous Gate & Saliency Attribution* (frame LLM advisory synthesis concisely as grounded natural-language delivery, not core ML contribution)
  - *3.3 Byzantine-Resilient Multi-Origin Pairwise Frank-Wolfe Routing*
  - *3.4 Prospect-Theoretic Behavioral Simulator (`Mesa 3.5`)* (`docs/paper/sections/03_methodology.tex`)
- [x] **4. Theoretical Analysis:** Theorems 1–3 (VI monotonicity & convergence, cartel breakdown point, behavioral stability) (`docs/paper/sections/04_theoretical_analysis.tex`).
- [x] **5. Experiments (RQ1–RQ4):**
  - *RQ1 (Forecasting & Calibration):* `ST_GNN v2` vs. LightGBM / Temporal-TCN / Persistence + ECE + Spatial Fidelity analysis.
  - *RQ2 (Equilibrium vs. Herding & Price of Anarchy):* Wardrop vs. Greedy Herding vs. Social Optimum under simulator–planner mismatch.
  - *RQ3 (Adversarial & Macroeconomic Stress):* `10%–60%` cartel collusion sweeps, exogenous disruption overrides, diesel tipping point $D^*$.
  - *RQ4 (Human-in-the-Loop & Systems Latency):* Compliance spectrum, Prospect Theory regimes, and transparent component latency breakdown within the `150–200 ms` budget (`docs/paper/sections/05_experiments.tex`).
- [x] **6. Deployment, Limitations & Ethics:** Offline template fallback reliability, strategic gaming risks by large intermediaries, reporting delays in Agmarknet, and explicit acknowledgement of single-season scope (cross-reference Phase 7) (`docs/paper/sections/06_deployment_ethics.tex`).

---

## Phase 7: Deferred / Optional Future Scope (Pending Additional Data)

> **Explicitly kept out of Phase 6** unless multi-year and historical shock datasets are sourced later:

- **Phase 7A — Multi-Year, Multi-Commodity Expansion:** Extend Agmarknet ingestion from `217` days of Tomato to `2–3+` full annual Kharif/Rabi cycles across **Tomato, Onion, and Potato**; test cross-season out-of-distribution generalization and econometrically estimate crop/tier-specific elasticities via 2SLS / IV regression.
- **Phase 7B — Historical Shock Case-Study Backtesting:** Replay 2–3 real historical Indian market collapses or supply shocks (e.g., documented Nashik/Kolar gluts, highway blockades, monsoon crop failures) aligned with archival weather/news timestamps to validate `BayesianExogenousGate` and counterfactual PDI reduction against ground-truth historical disruptions.

---

## Prompt Starter for Your Next Chat

When opening a new chat to begin implementation, paste or reference:
> *"Read `docs/PHASE_6_RESEARCH_PAPER_PLAN.md` and `GEMINI.md`. Let's begin with **Phase 6A** (forecasting baselines, ECE/Brier calibration, and `Causal TCN` spatial ablation) without modifying existing v1/v2 artifacts."*
