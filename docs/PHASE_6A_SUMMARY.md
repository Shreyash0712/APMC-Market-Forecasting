# Phase 6A Summary: Forecasting Baselines, Calibration & Spatial Ablations

This document summarizes the verified empirical benchmarks from Phase 6A (`scripts/benchmark_forecasting_baselines.py`), evaluating all classical, tabular, and neural architectures on the exact embargoed chronological Tomato split (`101 / 25 / 17` windows, `7`-day embargo, `IGNORE_INDEX = -100`, `6,233` valid held-out test targets) while keeping all existing `v1`/`v2` weights and artifacts untouched.

**Artifacts Created (Serialized, Non-Destructive):**
- [`src/models/calibration.py`](../src/models/calibration.py): Confidence ECE, per-class one-vs-rest ECE, multiclass Brier Score, NLL, and validation-fit Temperature / Temperature+Bias calibration.
- [`src/models/baselines.py`](../src/models/baselines.py): `TemporalCausalTCN` (no-graph spatial ablation), `GCN_TCN`, `GraphSAGE_TCN`, leak-free 104-feature tabular dataset builder, and classical naive baselines.
- [`scripts/benchmark_forecasting_baselines.py`](../scripts/benchmark_forecasting_baselines.py): End-to-end Phase 6A evaluation & spatial diagnostic script.
- `data/processed/phase6a/`: Serialized ablation checkpoints (`temporal_causal_tcn.pt`, `gcn_tcn.pt`, `graphsage_tcn.pt`) and complete JSON output (`phase6a_benchmark_results.json`).

---

## 1. Held-Out Embargoed Test Benchmark (`6,233` Valid Targets)

Test-set class prevalence: `Stable = 66.45%` (`4,142`), `Crash = 10.64%` (`663`), `Spike = 22.91%` (`1,428`) vs. Train prevalence `Stable = 54.60%`, `Crash = 27.79%`, `Spike = 17.61%`.

> **Methodological Audit Note (`AP` vs. Trapezoidal `PR-AUC`):** `src/models/trainer.py` computes `auc(recall, precision)`, which linearly interpolates tied predictions to `(0, 1)` and inflates the constant `Prior (Train Frequency)` baseline to `0.5532` Crash / `0.6146` Spike. We therefore report tie-safe `average_precision_score` (`AP`) alongside `PR-AUC (trapz)` for backward traceability to `st_gnn_v2_meta.json` (`0.2663` / `0.4422`).

| Model | Crash AP | Spike AP | Crash PR (trapz) | Spike PR (trapz) | Macro-F1 | ECE | Crash ECE | Brier | NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prior (Train Frequency)** | 0.1064 | 0.2291 | 0.5532* | 0.6146* | 0.2662 | 0.1110 | 0.1552 | 0.5329 | 0.9224 |
| **Persistence (Latest Realized Shift)** | 0.3623 | 0.4377 | 0.3620 | 0.4370 | 0.5330 | 0.1024 | 0.1142 | 0.5445 | 1.1310 |
| **7-Day Seasonal Naive (`P_t -> P_{t+7}`)** | **0.3863** | 0.4221 | **0.3859** | 0.4217 | **0.5380** | **0.0301** | **0.0683** | **0.4598** | **0.8805** |
| **GBDT (Weighted, Local-Only, 49f)** | 0.2857 | 0.3889 | 0.2851 | 0.3883 | 0.4674 | 0.0648 | 0.1379 | 0.5641 | 0.9392 |
| **GBDT (Weighted, Local+Spatial, 104f)** | 0.1792 | 0.3522 | 0.1783 | 0.3515 | 0.4356 | 0.0915 | 0.0963 | 0.5848 | 0.9697 |
| **GBDT (Unweighted, Local+Spatial, 104f)** | 0.1816 | 0.3422 | 0.1811 | 0.3416 | 0.4224 | 0.0961 | 0.0679 | 0.5504 | 0.9241 |
| **Causal TCN (No-Graph Ablation)** | 0.2229 | 0.4170 | 0.2216 | 0.4163 | 0.4670 | 0.0970 | 0.1818 | 0.5658 | 0.9323 |
| **GraphSAGE + Causal TCN** | 0.2433 | 0.4114 | 0.2424 | 0.4109 | 0.4794 | 0.1278 | 0.1901 | 0.5742 | 0.9481 |
| **GCN + Causal TCN** | 0.2444 | 0.4343 | 0.2431 | 0.4340 | 0.4821 | 0.1555 | 0.1984 | 0.5719 | 0.9426 |
| **`ST_GNN v2` (`GATv2` + Causal TCN)** | 0.2672 | **0.4427** | 0.2663 | **0.4422** | 0.4749 | 0.1396 | 0.2448 | 0.5841 | 0.9694 |

*\*Constant-prediction trapezoidal `auc(recall, precision)` artifact.*

### Key Scientific Findings
1. **ST-GNN v2 Beats Every Neural & Spatial-Tabular Model:** Relative to the identical `Causal TCN (No-Graph)` backbone, adding `GATv2Conv` raises held-out **Crash AP by `+0.0443`** (`0.2229 -> 0.2672`) and **Spike AP by `+0.0257`** (`0.4170 -> 0.4427`), also outperforming `GCN + Causal TCN` (`0.2444 / 0.4343`), `GraphSAGE + Causal TCN` (`0.2433 / 0.4114`), and `GBDT (Local+Spatial)` (`0.1792 / 0.3522`).
2. **ST-GNN v2 Leads on Spikes & Emergent Spikes, But Classical Seasonal Naive Leads on Crashes:**
   - `ST_GNN v2` achieves the **highest Spike AP overall (`0.4427`)** and excels on **Emergent Spikes** (when a market is currently Stable at day $t$, `n=5,007`: `0.3165` vs. `0.2578` for `7-Day Seasonal Naive`, `+0.0587` AP).
   - However, `7-Day Seasonal Naive` (`(P_t - SMA_14(t)) / SMA_14(t)`) beats `ST_GNN v2` on **Crash AP (`0.3863` vs. `0.2672`)** and **Macro-F1 (`0.5380` vs. `0.4749`)**. Regime-transition stratification shows this gap is concentrated in **Ongoing Extreme regimes** (`n=1,226`, `0.6270` vs. `0.5415` Crash AP) where prices at $t$ are *already* $\ge 20\%$ below `SMA_14(t)`, compounded by `ST_GNN v2` receiving globally normalized `log(1+p)` rather than explicit local `(P_t - SMA_14(t))/SMA_14(t)` deviations.

---

## 2. Calibration & `BayesianExogenousGate` Impact

Raw `ST_GNN v2` probabilities are heavily miscalibrated for Crash (`ECE = 0.1396`, `CrashECE = 0.2448`, `Brier = 0.5841`) because `train.py` uses `1.25x`-upweighted inverse-frequency loss on a training slice with `27.79%` Crash prevalence vs. `10.64%` on Test.

- **Scalar Temperature Scaling (`T = 1.224` fit on Val)** is insufficient (`ECE = 0.1411`, `CrashECE = 0.2458`) because class-weighting shifts per-class log-odds intercepts.
- **Validation-Fit Temperature + Class-Bias Calibration (`T = 2.060`, `b = [0.0, -1.506, -0.854]`):**
  - **ECE:** `0.1396 -> 0.0466` (**-66.6%**)
  - **Crash ECE:** `0.2448 -> 0.0487` (**-80.1%**)
  - **Spike ECE:** `0.0375 -> 0.0420` (well-calibrated)
  - **Brier Score:** `0.5841 -> 0.4697` (**-19.6%**) | **NLL:** `0.9694 -> 0.8000`
  - **Ranking Preserved:** Crash AP `0.2672 -> 0.2686`, Spike AP `0.4427 -> 0.4391`.
- **Impact on `BayesianExogenousGate(sensitivity=1.5)`:** Under a Bumper Harvest Glut (`-0.60`), raw uncalibrated priors inflate mean posterior Crash probability (`0.8544` vs. calibrated `0.6326`); under Moderate Supply Disruption (`+0.50, R=0.70`), raw priors suppress override sensitivity (`0.8086` vs. `0.9997` calibrated override rate).

---

## 3. Spatial Ablation & `Fidelity+` Attribution Diagnosis

### A. `ST_GNN v2` vs. `Causal TCN` by Spatial Coupling Strength Tertiles ($\sum_{j \neq i} W_{ij}$)
| Spatial Coupling Tertile | Valid Targets (Crashes) | `Causal TCN` Crash -> `ST_GNN v2` | Delta Crash AP | `Causal TCN` Spike -> `ST_GNN v2` | Delta Spike AP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low Coupling ($\le 11.34$)** | `2,091` (`250`) | `0.2659 -> 0.3060` | **`+0.0401`** | `0.3642 -> 0.3721` | `+0.0079` |
| **Med Coupling (`11.34–13.25`)** | `2,066` (`152`) | `0.1963 -> 0.2440` | **`+0.0477`** | `0.5450 -> 0.5612` | `+0.0162` |
| **High Coupling ($> 13.25$)** | `2,076` (`261`) | `0.2112 -> 0.2543` | **`+0.0431`** | `0.3005 -> 0.3428` | **`+0.0424`** |

### B. Decomposed `Fidelity+` Across `45` State-Diverse Active Test Nodes
- **Overall (`n=45`):** `Combined Fidelity+ = +0.0977` (`Fidelity- = 0.0272`), decomposing into:
  - **Temporal-Only Masking (top-3 salient days):** **`+0.0830`** (`85.0%` of combined drop)
  - **Spatial-Top3 Edge Removal:** **`+0.0124`**
  - **Spatial-All-Neighbors Removal (all non-self edges):** **`+0.0012`** (rising to **`+0.0182`** in `High Coupling` clusters)
- **Root Cause of `MODERATE` `Fidelity+` (`+0.1566` in `test_fidelity.py`):** `ST_GNN` concatenates `temporal_emb` directly with `spatial_emb` via a skip connection (`cat([temporal_emb, spatial_emb])`) and retains explicit `W_ii = 1.0` self-loops inside `GATv2Conv`. Meanwhile, top-3 neighbors carry only `~39.6%` of incoming attention mass across `16`-edge neighborhoods, so local temporal features dominate individual confidence perturbations even though `GATv2` message passing delivers consistent `+0.04` AP generalization gains across dense market clusters.
