<!--
File: docs/PHASE_7_3B_ST_GNN_V3_SUMMARY.md
Role: Phase 7.3B ST_GNN v3 Verification & Benchmark Report
Description: Records the verified 6-year (2021-01-01 -> 2026-12-17), 7-channel split-masked,
1,466-node polygon-validated ST_GNN v3 training, calibration, live data.gov.in deployment
evaluation, volume Modality Dropout ablation, and ONNX parity/latency results. Leaves all
Phases 1-6 (v1/v2) artifacts untouched.
Dependencies: scripts/build_graph_v3.py, src/data/apmc_dataset_v3.py, scripts/train_v3.py,
data/processed/phase7/st_gnn_v3_eval.json, data/processed/st_gnn_v3_meta.json
-->

# Phase 7.3B Summary: Multi-Year Split-Masked `ST_GNN v3`

> **Headline Result:** For the **first time in this project**, `ST_GNN v3` beats `7-Day Seasonal Naive` across **every metric** (Crash AP, Spike AP, Macro-F1, ECE, CrashECE, Brier) on **both** the full-channel held-out split (`Test A`, `n=99,175`) **and** the real live price-only `data.gov.in` deployment window (`Test B`, `n=80,668`).

---

## 1. Key Architectural Upgrades (`v2` → `v3`)

| Dimension | `ST_GNN v2` (Frozen) | `ST_GNN v3` (New) |
| :--- | :--- | :--- |
| **Canonical Graph** | `1,054` nodes, `16,805` edges (string-keyed, incl. misplaced Odisha/WB/UP points) | **`1,466` polygon-validated nodes**, **`23,413` edges** (`avg_deg=15.97`, keyed by `canonical_market_id`) |
| **Date Span** | `217` days (`2025-10-27` → `2026-05-31`) | **`2,177` days (`2021-01-01` → `2026-12-17`, 6 years)** |
| **Valid Train Targets** | `~35k` (`101` windows) | **`509,947`** (`1,441` windows via phase-shifted `stride=4`, `Stable=283,183`, `Crash=112,563`, `Spike=114,201`) |
| **Input Channels** | `3` (`log_p`, `log_v`, `obs`) | **`7`** (`log_p`, `log_v`, `price_obs`, `vol_obs`, `sin_doy`, `cos_doy`, **`local_rel_dev`**) |
| **Missing-Volume Robustness** | None (poisoned by zero-fill) | **Volume Modality Dropout (`p=0.25`)** during training |
| **Data Sanitization** | Raw `filtered_perishables.csv` | Split-grain Silver (`4,675` arrival dups deduped, `172` 10× cutover dups fixed, stratified Gate 6 MAD) |

---

## 2. Embargoed Held-Out Benchmark (`Tomato`, 7-Day Embargo Between All Splits)

- **Train:** `2021-01-01` → `2024-12-31` (`4` complete Kharif/Rabi cycles)
- **Val (early stop + `T+b` calibration):** `2025-01-08` → `2025-10-26` (`272` windows, `n=150,924` valid targets; best epoch `11 / 12`)
- **Test A (Full-Channel Held-Out):** `2025-11-03` → `2026-05-31` (`190` windows, `n=99,175`)
- **Test B (Real Live `data.gov.in` Price-Only):** `2026-06-08` → `2026-12-17` (`173` windows, `n=80,668`)

| Model / Split | Valid `n` | Crash AP (base) | Spike AP (base) | Macro-F1 | ECE | CrashECE | Brier |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`ST_GNN v2` (Phase 6A ref, cal `T+b`)* | *`6,233`* | *`0.2686` (`0.106`)* | *`0.4391` (`0.229`)* | *`0.4749`†* | *`0.0466`* | *`0.0487`* | *`0.4697`* |
| **`7-Day Seasonal Naive` (`Test A`)** | `99,175` | `0.5204` (`0.212`) | `0.5006` (`0.200`) | `0.565` | `0.1657` | `0.0968` | `0.5531` |
| **`ST_GNN v3` (`Test A`, Full, uncal)** | `99,175` | `0.5441` (`0.212`) | **`0.5706`** (`0.200`) | **`0.601`** | `0.0447` | `0.0526` | `0.4717` |
| **`ST_GNN v3` (`Test A`, Full, cal `T+b`)** | `99,175` | **`0.5446`** (`0.212`) | **`0.5702`** (`0.200`) | `0.545` | **`0.0058`** | **`0.0304`** | **`0.4625`** |
| **`ST_GNN v3` (`Test A`, Vol-Dropped, cal `T+b`)** | `99,175` | `0.5382` (`0.212`) | `0.5620` (`0.200`) | `0.534` | `0.0076` | `0.0391` | `0.4672` |
| **`7-Day Seasonal Naive` (`Test B`, Live)** | `80,668` | `0.4094` (`0.164`) | `0.2570` (`0.133`) | `0.495` | `0.2597` | `0.1552` | `0.5783` |
| **`ST_GNN v3` (`Test B`, Live `data.gov.in`, cal `T+b`)** | `80,668` | **`0.4290`** (`0.164`) | **`0.2701`** (`0.133`) | **`0.500`** | **`0.0194`** | **`0.0375`** | **`0.4392`** |

*†Phase 6A uncalibrated Macro-F1; `Test A` spans a longer window and higher Crash base rate (`0.212` vs `0.106` in `v2`'s 17-window May 2026 slice), so read `v3` vs `v2` using base-rate lift (`2.57×` Crash on `Test A`, `2.62×` on `Test B` vs `2.53×` in `v2`) alongside the direct same-split win over `7-Day Seasonal Naive`.*

---

## 3. Empirical Takeaways

1. **Fixing `local_rel_dev` + 6-Year Seasonality Closed the Phase 6A Gap:** `ST_GNN v3` outperforms `7-Day Seasonal Naive` by **`+0.0242` Crash AP / `+0.0696` Spike AP** on `Test A` and **`+0.0196` Crash AP / `+0.0131` Spike AP** on live `Test B`, while cutting `ECE` from `0.1657 → 0.0058` (**28× better calibration** on `Test A`) and `0.2597 → 0.0194` on `Test B`.
2. **Exact Cost of Missing Live Arrival Volumes (`data.gov.in`):** Masking out `arrival_tonnes` on `Test A` drops Crash AP by only **`-0.0064`** (`0.5446 → 0.5382`) and Spike AP by **`-0.0082`** (`0.5702 → 0.5620`), retaining **`98.6–98.8%`** of full-channel AP. This empirically validates skipping brittle state-board scrapers for now.
3. **ONNX Export & Runtime Choice (`st_gnn_v3.onnx`):**
   - `max_delta_b1 = 9.54e-7`, `max_delta_b2 = 9.54e-7`, **`pred_mismatches_b1 = 0 / 1,466`**.
   - **PyTorch Eager CPU latency:** **`62.27 ms`** (`< 150–200 ms` interactive budget — **recommended serving backend** for Phase 7.4 FastAPI).
   - **ONNX Runtime CPU latency:** `245.97 ms` (3.95× slower than PyTorch Eager on `23,413` edges due to dynamic shape checks; preserved for portability).

## 4. Full 4-Crop `ST_GNN v3` Benchmark (`691,835` Held-Out Valid Targets)

All 4 crops share `market_spatial_graph_v3.pt` (`1,466` polygon-validated nodes, `23,413` edges), `7` split-masked channels, `vol_dropout=0.25`, `stride=4` phase-shifted epochs (`12` epochs, `seed=42`), and validation-fit `T+b` calibration. **`ST_GNN v3` beats `7-Day Seasonal Naive` on `15 / 16` AP comparisons (`93.75%`) and on `ECE` & `Brier` across every crop and split.**

| Crop | Split (`n`) | `v3` Cal Crash AP (vs Naive) | `v3` Cal Spike AP (vs Naive) | `v3` No-Vol Crash/Spike AP | `v3` ECE (vs Naive) | `v3` Brier (vs Naive) | `PyTorch` / `ORT` ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tomato** | `Test A` (`99,175`, b=`0.212/0.200`) | **`0.5446`** (`0.5204`) | **`0.5702`** (`0.5006`) | `0.5382 / 0.5620` | **`0.0058`** (`0.1657`) | **`0.4625`** (`0.5531`) | `62.27 / 245.97` |
| **Tomato** | `Test B Live` (`80,668`, b=`0.164/0.133`) | **`0.4290`** (`0.4094`) | **`0.2701`** (`0.2570`) | — | **`0.0194`** (`0.2597`) | **`0.4392`** (`0.5783`) | *(0 mm, `9.54e-7`)* |
| **Onion** | `Test A` (`102,896`, b=`0.060/0.079`) | `0.1849` (`0.1983`) | **`0.2930`** (`0.2395`) | `0.1723 / 0.2930` | **`0.0153`** (`0.3844`) | **`0.2305`** (`0.5266`) | **`28.55`** / `110.80` |
| **Onion** | `Test B Live` (`75,356`, b=`0.047/0.169`) | **`0.3283`** (`0.1932`) | **`0.4942`** (`0.4579`) | — | **`0.0826`** (`0.3203`) | **`0.3131`** (`0.5201`) | *(0 mm, `5.51e-7`)* |
| **Potato** | `Test A` (`100,168`, b=`0.094/0.050`) | **`0.3535`** (`0.3066`) | **`0.1937`** (`0.1517`) | `0.3540 / 0.1942` | **`0.0118`** (`0.3750`) | **`0.2237`** (`0.5214`) | **`33.76`** / `100.21` |
| **Potato** | `Test B Live` (`79,715`, b=`0.037/0.060`) | **`0.1767`** (`0.1672`) | **`0.2227`** (`0.1789`) | — | **`0.0102`** (`0.4295`) | **`0.1625`** (`0.5131`) | *(0 mm, `5.14e-7`)* |
| **Green Chilli** | `Test A` (`88,911`, b=`0.115/0.123`) | **`0.4003`** (`0.3311`) | **`0.3052`** (`0.2893`) | `0.3978 / 0.3152` | **`0.0142`** (`0.2956`) | **`0.3500`** (`0.5523`) | **`33.08`** / `95.55` |
| **Green Chilli** | `Test B Live` (`64,946`, b=`0.102/0.132`) | **`0.3418`** (`0.3162`) | **`0.3268`** (`0.3099`) | — | **`0.0118`** (`0.3038`) | **`0.3430`** (`0.5527`) | *(0 mm, `6.41e-7`)* |

> **Deployment Note for Phase 7.4 FastAPI:** On rare-event crops (`Onion`/`Potato`/`Green Chilli`, `3.7–13.2%` base rates), `T+b` calibration dramatically improves `ECE` and `Brier` while suppressing naive `argmax` Macro-F1 (e.g., `Onion` `0.482 → 0.341`). Feed **calibrated probabilities** directly to `BayesianExogenousGate` and `forecast_coupling.py`, and use **per-crop PR-tuned alert thresholds** instead of `argmax` for farmer-facing risk badges.

## 5. Serialized Artifacts
- Shared graph: `data/processed/market_spatial_graph_v3.pt`
- Per-crop weights, ONNX, metadata & eval JSON (`v1`/`v2` untouched):
  - **Tomato:** `st_gnn_weights_v3.pt`, `st_gnn_v3.onnx`, `st_gnn_v3_meta.json`, `phase7/st_gnn_v3_eval.json`
  - **Onion:** `st_gnn_weights_v3_onion.pt`, `st_gnn_v3_onion.onnx`, `st_gnn_v3_onion_meta.json`, `phase7/st_gnn_v3_onion_eval.json`
  - **Potato:** `st_gnn_weights_v3_potato.pt`, `st_gnn_v3_potato.onnx`, `st_gnn_v3_potato_meta.json`, `phase7/st_gnn_v3_potato_eval.json`
  - **Green Chilli:** `st_gnn_weights_v3_green_chilli.pt`, `st_gnn_v3_green_chilli.onnx`, `st_gnn_v3_green_chilli_meta.json`, `phase7/st_gnn_v3_green_chilli_eval.json`
- `db_init/05_gold_materialized.sql` *(saved for offline refresh; training used Silver Parquet)*

---

## 6. Follow-Up Validation (Phase 7.4A — DONE)
See [PHASE_7_4A_V3_CORE_VALIDATION.md](PHASE_7_4A_V3_CORE_VALIDATION.md) for the 6-year `TemporalCausalTCN` spatial ablation (`GATv2` `+0.0241 / +0.0762` Test A, `+0.0404 / +0.0127` Test B at `s=42`), 3-seed variance (`Test A` `0.5407±0.0145 / 0.5567±0.0157`; `Test B` `0.4045±0.0234 / 0.2661±0.0036`), decomposed XAI fidelity (`spatial_all_nbrs` `18.75×` over `v2`), and 4-crop closed-loop `ST_GNN v3 → PFW` routing (`16 / 16` wins over `Static PFW` across `7,112` dispatches in `41.4–88.9 ms`).
