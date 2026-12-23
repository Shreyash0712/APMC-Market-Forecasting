<!--
File: docs/PHASE_7_4A_V3_CORE_VALIDATION.md
Role: Phase 7.4A Core ST_GNN v3 Scientific Validation Report
Description: Records the four core ST_GNN v3 proofs: (1) 6-year 7-channel TemporalCausalTCN
(no-graph) spatial ablation, (2) 3-seed {42, 123, 2026} variance check, (3) decomposed XAI
Fidelity+ / Fidelity- with per-class diagnosis, and (4) 4-crop closed-loop ST_GNN v3 ->
Pairwise Frank-Wolfe routing across Test A (full-channel) and live Test B (price-only
data.gov.in). Leaves all v1/v2/Phase 6 artifacts and st_gnn_weights_v3.pt untouched.
Dependencies: scripts/benchmark_v3_ablation_and_seeds.py,
scripts/benchmark_v3_xai_and_closed_loop.py,
data/processed/phase7/v3_ablation_and_seeds.json,
data/processed/phase7/v3_xai_and_closed_loop.json
-->

# Phase 7.4A Report: Core Scientific Validation of `ST_GNN v3`

> **Why we ran this before building the API:** `ST_GNN v3` beat `7-Day Seasonal Naive` on `15 / 16` single-seed AP comparisons, but three core research questions remained unproven on the 6-year, 1,466-node dataset: **(1)** does the `GATv2` spatial graph actually drive the gain over a matched no-graph temporal network, **(2)** do the gains hold across random seeds, and **(3)** do `v3` forecasts improve real-world closed-loop **Pairwise Frank-Wolfe (PFW)** routing net profit and crash exposure across all 4 perishable crops—especially on **live price-only `data.gov.in`** data?

---

## 1. 6-Year Spatial Ablation (`GATv2` vs. `TemporalCausalTCN`) & 3-Seed Variance (`Tomato`)

Matched architecture, splits, 7-channel input (incl. `sin`/`cos` seasonality & `local_rel_dev`), `vol_dropout_p=0.25`, `stride=4`, `epochs=12`, and validation-fit `T+b` calibration (`v3` `seed=42` checkpoint `st_gnn_weights_v3.pt` reused untouched).

| Model / Seed | Split | Crash AP | Spike AP | ECE | Brier | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `7-Day Seasonal Naive` | `Test A` (`n=99,175`) | `0.5204` | `0.5006` | `0.1657` | `0.5531` | `0.5654` |
| `TemporalCausalTCN` (no graph, `s=42`) | `Test A` | `0.5205` | `0.4940` | `0.0187` | `0.4821` | `0.5120` |
| `ST_GNN v3` (`s=42`, ep `11`) | `Test A` | `0.5446` | **`0.5702`** | **`0.0058`** | **`0.4625`** | `0.5448` |
| `ST_GNN v3` (`s=123`, ep `7`) | `Test A` | `0.5247` | `0.5604` | `0.0199` | `0.4725` | `0.5220` |
| `ST_GNN v3` (`s=2026`, ep `6`) | `Test A` | **`0.5528`** | `0.5394` | `0.0116` | `0.4705` | `0.5326` |
| **`ST_GNN v3` (3-seed mean ± std)** | **`Test A`** | **`0.5407 ± 0.0145`** | **`0.5567 ± 0.0157`** | **`0.0124 ± 0.0071`** | **`0.4685 ± 0.0053`** | — |
| `7-Day Seasonal Naive` | `Test B Live` (`n=80,668`) | `0.4094` | `0.2570` | `0.2597` | `0.5783` | `0.4949` |
| `TemporalCausalTCN` (no graph, `s=42`) | `Test B Live` | `0.3886` | `0.2574` | `0.0219` | `0.4410` | `0.4714` |
| `ST_GNN v3` (`s=42`, ep `11`) | `Test B Live` | **`0.4290`** | **`0.2701`** | `0.0194` | `0.4392` | `0.5003` |
| `ST_GNN v3` (`s=123`, ep `7`) | `Test B Live` | `0.4020` | `0.2651` | **`0.0088`** | **`0.4376`** | `0.4759` |
| `ST_GNN v3` (`s=2026`, ep `6`) | `Test B Live` | `0.3824` | `0.2630` | `0.0298` | `0.4492` | `0.4867` |
| **`ST_GNN v3` (3-seed mean ± std)** | **`Test B Live`** | `0.4045 ± 0.0234` | **`0.2661 ± 0.0036`** | **`0.0194 ± 0.0105`** | **`0.4420 ± 0.0063`** | — |

### Key Findings & Honest Caveat
1. **The `GATv2` spatial graph is genuinely responsible for the win over Naive:** Without the graph, `TemporalCausalTCN` merely ties `7-Day Seasonal Naive` on `Test A` (`0.5205 / 0.4940` vs `0.5204 / 0.5006`) and **loses** on live `Test B` Crash AP (`0.3886` vs `0.4094`). With `GATv2`, **same-seed `s=42` gains `+0.0241` Crash / `+0.0762` Spike AP on `Test A` and `+0.0404` Crash / `+0.0127` Spike AP on `Test B`** (3-seed mean gain vs `CausalTCN`: **`+0.0202 / +0.0627`** on `Test A`, **`+0.0159 / +0.0087`** on `Test B`).
2. **All 3 seeds beat Naive on `Test A` (both metrics) and `Test B` Spike AP, BUT `Test B` Crash AP shows real seed variance:** `0.4045 ± 0.0234` (`[0.4290, 0.4020, 0.3824]`) vs Naive `0.4094`—only `seed=42` (which also had the strongest **validation** AP, `0.5085 / 0.5028`) beat Naive on live `Test B` Crash AP. Keep `st_gnn_weights_v3.pt` (`s=42`) as the primary checkpoint, and treat **live price-only Crash AP** as a priority target for exogenous weather/festival signals and prospective multi-seed ensembling.

---

## 2. Decomposed XAI Fidelity (`45` Active `Test A` Tomato Nodes, `22` States)

| Metric | `ST_GNN v2` (Phase 6A) | `ST_GNN v3` (Cal `T+b`) | `ST_GNN v3` (Uncal) | Diagnosis |
| :--- | :---: | :---: | :---: | :--- |
| `Fidelity+` Spatial (All Non-Self Edges) | `0.0012` | **`0.0225`** (`abs=0.0417`) | **`0.0304`** | **`18.75×` stronger spatial reliance** (polygon-cleaned graph!) |
| `Fidelity+` Spatial (Top-3 Neighbors) | `0.0124` | `0.0104` | `0.0090` | Distributed across neighborhood (not single-edge brittle) |
| `Fidelity+` Temporal (Top-3 Salient Days) | `0.0830` | `-0.0038` (`abs=0.0400`) | `-0.0066` | **Class-composition artifact** — see below |
| `Fidelity+` Temporal (All 14 Days) | — | `-0.0298` | — | Replacing deviations with mean pushes `Stable` *higher* |
| `Fidelity+` Combined (Top-3 Days + Top-3 Nbrs) | `0.0977` | `0.0057` | `0.0021` | Dominated by `44 / 45` `Stable` predictions |
| `Fidelity-` Sufficiency (Lower = Better) | `0.0272` | **`0.0412`** | **`0.0532`** | Strong sufficiency (`< 0.30`) |

> **Why `temporal_top3` flipped slightly negative (`-0.0038`):** Uncalibrated `argmax` predicted **`44 Stable, 1 Crash, 0 Spike`** across the 45 random active nodes. For the **`44 Stable` nodes**, masking salient deviating days to the global `mean_baseline` moves the node *toward* average, **increasing** `P(Stable)` (`mean Δ = -0.0099`, `spatial_all = +0.0276`). For the **`1 Crash` node**, masking top-3 salient days dropped `P(Crash)` by **`+0.2606`** (`spatial_all = -0.1999`). A future XAI pass should stratify equally across `Stable / Crash / Spike` predictions.

---

## 3. Four-Crop Closed-Loop `ST_GNN v3 → Pairwise Frank-Wolfe` Routing

Evaluated **`3,556` unique regional hub-day episodes × `2` load factors (`7,112` dispatches)** across **`16` hubs in `8` states** (`Maharashtra`, `Karnataka`, `Gujarat`, `Madhya Pradesh`, `Uttar Pradesh`, `Andhra Pradesh`, `Telangana`, `Rajasthan`). Forecast coupler reference prices are aligned strictly to causal **`SMA_14(t)`** (matching `ST_GNN v3`'s target denominator) with train-only (`2021–2024`) empirical regime shifts and median capacity priors (zero leakage).

| Crop | Split (`ep`) | LF | Herding (Spot) | Static PFW (Spot) | Static PFW (`SMA_14`) | Uncal `v3`+PFW | Cal `v3`+PFW | `Δ` Cal vs `StSMA` (`StSpot`) | Crash Exp: `StSMA` → Cal | Latency (`GNN+PFW`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Tomato** | `Test A` (`510`) | `0.65` | `5,280.0` | `16,079.3` | `16,258.4` | `16,506.9` | **`16,458.7`** | **`+200.4`** (`+379.4`) | `26.3%` → **`25.2%`** | `71.6 ms` |
| **Tomato** | `Test A` (`510`) | `1.05` | `1,362.8` | `13,338.8` | `13,511.1` | `13,916.7` | **`13,875.2`** | **`+364.1`** (`+536.3`) | `26.3%` → **`25.4%`** | `71.7 ms` |
| **Tomato** | `Test B Live` (`540`) | `0.65` | `3,849.4` | `14,155.1` | `14,441.6` | `14,864.5` | **`14,842.1`** | **`+400.5`** (`+687.0`) | `28.6%` → **`27.1%`** | `73.2 ms` |
| **Tomato** | `Test B Live` (`540`) | `1.05` | `563.8` | `12,080.6` | `12,111.6` | `12,597.4` | **`12,556.1`** | **`+444.5`** (`+475.5`) | `26.7%` → **`25.1%`** | `74.2 ms` |
| **Onion** | `Test A` (`430`) | `0.65` | `2,147.3` | `9,453.7` | `9,631.1` | `9,650.6` | **`9,657.4`** | **`+26.3`** (`+203.7`) | `10.2%` → **`9.9%`** | `75.7 ms` |
| **Onion** | `Test A` (`430`) | `1.05` | `423.7` | `8,235.8` | `8,363.0` | `8,414.7` | **`8,379.4`** | **`+16.4`** (`+143.6`) | `10.0%` → **`9.7%`** | `71.9 ms` |
| **Onion** | `Test B Live` (`384`) | `0.65` | `4,461.8` | `24,013.5` | `24,495.0` | `24,538.7` | **`24,495.6`** | **`+0.6`** (`+482.1`) | `8.2%` → **`8.0%`** | `72.6 ms` |
| **Onion** | `Test B Live` (`384`) | `1.05` | `1,398.2` | `21,431.5` | `21,723.9` | `21,881.7` | **`21,793.2`** | **`+69.3`** (`+361.8`) | `9.2%` → **`9.1%`** | `81.1 ms` |
| **Potato** | `Test A` (`429`) | `0.65` | `382.4` | `8,112.0` | `8,189.9` | `8,300.3` | **`8,266.7`** | **`+76.8`** (`+154.7`) | `10.2%` → **`9.0%`** | `70.8 ms` |
| **Potato** | `Test A` (`429`) | `1.05` | `-894.8` | `7,034.5` | `7,141.6` | `7,229.4` | **`7,188.6`** | **`+47.0`** (`+154.1`) | `9.5%` → **`8.9%`** | `88.9 ms` |
| **Potato** | `Test B Live` (`411`) | `0.65` | `203.1` | `8,309.9` | `8,366.4` | `8,506.1` | **`8,451.5`** | **`+85.2`** (`+141.6`) | `5.7%` → **`5.3%`** | `58.9 ms` |
| **Potato** | `Test B Live` (`411`) | `1.05` | `-956.2` | `7,292.1` | `7,384.7` | `7,540.1` | **`7,477.1`** | **`+92.4`** (`+185.0`) | `4.8%` → **`4.6%`** | `41.4 ms` |
| **Green Chilli** | `Test A` (`421`) | `0.65` | `8,920.0` | `30,423.2` | `31,056.8` | `31,663.2` | **`31,581.4`** | **`+524.6`** (`+1,158.2`) | `15.1%` → **`14.0%`** | `77.1 ms` |
| **Green Chilli** | `Test A` (`421`) | `1.05` | `2,135.8` | `25,790.5` | `26,807.8` | `27,188.0` | **`27,136.3`** | **`+328.6`** (`+1,345.9`) | `15.1%` → **`14.5%`** | `87.2 ms` |
| **Green Chilli** | `Test B Live` (`431`) | `0.65` | `7,689.4` | `26,882.7` | `27,044.2` | `27,774.5` | **`27,623.4`** | **`+579.1`** (`+740.7`) | `18.0%` → **`16.5%`** | `83.2 ms` |
| **Green Chilli** | `Test B Live` (`431`) | `1.05` | `1,295.2` | `22,172.5` | `22,416.3` | `23,108.9` | **`22,951.3`** | **`+534.9`** (`+778.8`) | `18.1%` → **`17.2%`** | `81.5 ms` |

*(Units: mean net profit in **INR / tonne**, `PDI` reduced from `0.4009–0.5241` under Herding to `0.1153–0.2091` under `Cal v3+PFW`. Compare against Phase 6B `v2` Tomato: `+122.4 INR/t` over Static PFW on 68 May 2026 episodes vs `v3` **`+200.4` to `+444.5 INR/t`** on `510–540` episodes across both full-channel and live price-only periods!)*

### Decision-Focused Finding (`Uncal v3` vs. `Cal v3` Inside PFW)
- **`Cal v3+PFW` wins `16 / 16` regimes** over `Static PFW (SMA_14)` (both net profit AND lower Crash Exposure), **`16 / 16`** over `Static PFW (Spot)`, and **`16 / 16`** over `Naive Herding` (`+7,510` to `+25,001 INR/t`), within **`41.4 – 88.9 ms`** end-to-end (`< 150–200 ms` target).
- **Important scientific nuance:** `Uncal v3+PFW` slightly outperformed `Cal v3+PFW` on mean INR/t profit in **`15 / 16`** regimes (by `+22.4` to `+157.6 INR/t`, losing only on Onion `Test A` `LF=0.65` by `-6.87 INR/t`). Unlike `v2` (severely overconfident, `T=2.06`, `b=-1.51/-0.85`), `v3` was trained on 510k examples with `sqrt`-inverse class weights and already had low uncalibrated ECE (`0.0447` on Tomato). `T+b` calibration's negative class biases (`b_crash < 0`, `b_spike < 0`) slash probability ECE for honest **farmer risk display**, but slightly damp downside risk penalties inside `ClosedLoopForecastCoupler` (`cvar_weight=0.35`). **Phase 7.4B recommendation:** display **`T+b` calibrated probabilities** to users/chatbots, and validate `cvar_weight` (or temperature-only scaling `b=0`) strictly on the **validation split** for routing risk-aversion.

---

## 4. Serialized Artifacts
- `data/processed/phase7/temporal_causal_tcn_v3.pt` *(6-year no-graph ablation checkpoint)*
- `data/processed/phase7/v3_ablation_and_seeds.json`
- `data/processed/phase7/v3_xai_and_closed_loop.json`
- `scripts/benchmark_v3_ablation_and_seeds.py`
- `scripts/benchmark_v3_xai_and_closed_loop.py`
