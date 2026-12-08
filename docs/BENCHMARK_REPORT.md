# Agricultural AI Benchmark Report: Model Fidelity, Trust & Disruption Overrides

This document details the quantitative results of the master verification benchmark suite (`scripts/run_all_benchmarks.py`), executing deterministically with **0 API credits consumed**:
1. **Mathematical XAI Fidelity** (`scripts/test_fidelity.py` on active observed APMC nodes)
2. **Behavioral Trust & Flood Rerouting** (`scripts/test_trust_simulation.py` using `APMCMesaModel`)
3. **Exogenous Disruption Overrides** (`scripts/test_exogenous_override.py` using `BayesianExogenousGate`)

---

## 1. Test 1: Mathematical Faithfulness & Fidelity (XAI Benchmark)
*Executed on 10 active observed APMC market nodes from `market_spatial_graph_v2.pt` and `st_gnn_weights_v2.pt` using neutral 14-day mean baseline masking.*

- **Average Fidelity+ (Comprehensiveness):** **`+0.1566`** (Target: `> 0.20` -> **MODERATE**)
- **Average Fidelity- (Sufficiency):** **`0.0459`** (Target: `< 0.30` -> **PASSED**)
- **Scientific Finding:** Masking the top-3 salient days and top-3 `GATv2` neighbor edges reduces target class confidence positively (`+0.1566`), while retaining only the attributed subgraph and salient days preserves prediction confidence within `0.0459` (`< 0.30` sufficiency threshold). Because `Fidelity+` (`0.1566`) sits slightly below `0.20`, overall comprehensiveness is classified as **MODERATE** (partial causal attribution).

---

## 2. Test 2: Farmer Trust & Behavioral Adherence (Mesa Simulation)
*Simulated across 800 synthetic farmers over 25 days (`seed=42`, `Maharashtra` `2.0%` statutory fee, Kahneman-Tversky Prospect Theory $\lambda = 2.25$).*

### A. The Compliance Trust Spectrum (25-Day Mean Metrics):
| Compliance Regime | Price Dispersion Index (PDI) | 25-Day Mean Daily Farmer Profit | Macroeconomic Outcome |
| :--- | :--- | :--- | :--- |
| **0% Compliance (Herding)** | **0.7420** | **+INR 689.56** | Severe boom-and-bust cobweb swings collapse margins near break-even. |
| **35% Compliance (Black-Box AI)** | **0.5789** | **+INR 9,588.33** | Partial Wardrop buffering reduces volatility by 22% and restores margins. |
| **85% Compliance (Explainable AI)** | **0.1883** | **+INR 17,785.28** | **Peak farmer profit & -74.6% volatility drop** under high XAI trust. |
| **100% Full Equilibrium** | **0.1466** | **+INR 17,724.18** | **80.24% Volatility Collapse!** Optimal regional spatial integration. |

### B. Severe Flood Stress Test (July 2023 Shock):
When a catastrophic monsoon flood hits Market A's highway corridor ($R_{\text{access}} = 0.15$, causing a 4x physical transit penalty):
- **Naive Router (No Disruption Awareness):** Average 25-day farmer profit = **INR 14,128.50**
- **Disruption-Aware Router (Dynamic Rerouting):** Scales Market A's routing impedance and diverts compliant trucks to Markets B and C. Average 25-day farmer profit = **INR 15,234.86**
- **Economic Protection:** **+7.83% Mean Daily Farmer Profit Protected by AI Rerouting**

---

## 3. Test 3: Exogenous Disruption Override (Bayesian Log-Odds Gate)
*Tested across [`data/fixtures/exogenous_shocks.json`](../data/fixtures/exogenous_shocks.json) using `BayesianExogenousGate(sensitivity=1.5)`.*

$$\mathbf{p}^* = \text{softmax}\!\left(\log \mathbf{p}_{\text{gnn}} + \beta \cdot S_{\text{eff}} \cdot \mathbf{L}(S_{\text{eff}})\right)$$

| Scenario | Historical GNN Prior | Injected Real-World Signal | Bayesian Gate Output | Result |
| :--- | :--- | :--- | :--- | :--- |
| **Catastrophic Monsoon Flood (Real 2023 Case)** | Crash (85.0%) | 4,000 ha submerged; Nashik corridor paralyzed ($S=+0.85, R=0.30$) | **Spike (95.7%) / Stable (2.9%)** | **OVERRULED** |
| **Statewide Transporters Strike** | Crash (85.0%) | Truck drivers strike; interstate dispatches halted ($S=+0.65, R=0.15$) | **Spike (95.5%) / Stable (3.0%)** | **OVERRULED** |
| **Favorable Climate / Bumper Crop Influx** | Crash (85.0%) | Unseasonal early ripening; +140% arrivals ($S=-0.60, R=1.00$) | **Crash (98.6%)** | **CONFIRMED** |
| **Standard Equilibrium Trading** | Crash (85.0%) | Regular auctions ($S=0.00, R=1.00$) | **Crash (85.0%)** | **CONFIRMED** |

---

## 4. Consolidated Phase 6 Benchmarks (Publication Suite)

All Phase 6 forecasting, closed-loop optimization, non-circular misspecification, and theoretical sweep benchmarks are serialized and cross-referenced in [`docs/PHASE_6_SUMMARY.md`](PHASE_6_SUMMARY.md), [`docs/PARAMETER_PROVENANCE.md`](PARAMETER_PROVENANCE.md), and [`docs/tables/phase6_latex_tables.tex`](tables/phase6_latex_tables.tex):

- **Phase 6A (`scripts/benchmark_forecasting_baselines.py`):** `ST_GNN v2` achieves peak `Spike AP = 0.4427` (`+0.0257` vs `Causal TCN`) and `+0.0443` `Crash AP` gain over `Causal TCN`; validation-fit Temperature + Class-Bias calibration ($T=2.060$) cuts `Crash ECE` by `-80.1%` (`0.2448 -> 0.0487`). See [PHASE_6A_SUMMARY.md](PHASE_6A_SUMMARY.md).
- **Phase 6B (`scripts/benchmark_phase6b.py`):** Calibrated closed-loop dispatch delivers `+INR 122.40/t` over static PFW and `+INR 14,875.77/t` over greedy herding across `68` real Tomato episodes; under **Severe Misspecification**, Wardrop UE still achieves `+65.43%` profit and `-65.42%` PDI vs `StatusQuo`. See [PHASE_6B_SUMMARY.md](PHASE_6B_SUMMARY.md).
- **Phase 6C (`scripts/benchmark_phase6c.py`):** Verifies **Theorems 1–3** ([THEOREMS_PHASE_6C.md](THEOREMS_PHASE_6C.md)), including spectral hypomonotonicity formula parity ($\le 1.03\times 10^{-13}$), exact `1.00 TPR / 0.00 FPR` cartel isolation up to $\alpha_c \le 0.4834 < 0.50$, and `38/38` (`100%`) Prospect-Theoretic phase-boundary agreement. See [PHASE_6C_SUMMARY.md](PHASE_6C_SUMMARY.md).
- **Phase 6D (`scripts/generate_phase6d_artifacts.py`):** Traces all constants to primary PDFs in `Research Papers/` ([PARAMETER_PROVENANCE.md](PARAMETER_PROVENANCE.md)) and generates Figures `08`–`12` plus consolidated LaTeX tables ([phase6_latex_tables.tex](tables/phase6_latex_tables.tex)).
