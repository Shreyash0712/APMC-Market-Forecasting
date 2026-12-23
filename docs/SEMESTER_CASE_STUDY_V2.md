<!--
File: docs/SEMESTER_CASE_STUDY_V2.md
Role: Concise, Bullet-Point Semester Research Case Study (Questions 1-4)
Description: Serialized, ultra-short, point-by-point condensation of
docs/SEMESTER_CASE_STUDY.md retaining only core facts, numbers, architecture,
results, patent gaps, and IPR strategy for quick writing/reference.
Dependencies: Grounded in docs/SEMESTER_CASE_STUDY.md.
-->

# Semester Research Case Study (Concise Points)

- **Title:** Smart Market Forecasting & Crowd-Balanced Routing for Indian Farm Markets
- **Author:** Shreyash Arvindbhai Swami
- **Domain:** Agricultural Price Forecasting, Congestion-Aware Routing & Decision Support

---

## 1. Research Problem & Gap Identification

- **Core Problem:** Extreme daily tomato price swings in APMC mandis + rapid spoilage (`11.62%` total post-harvest loss; `3.25%` in transit/market — NABCONS) force daily morning dispatch choices under tight capacities and diesel costs.
- **Investigation Scope:** Reviewed farm economics, GNN forecasting/calibration, performative prediction/routing, and behavioral economics alongside `481,123` daily Agmarknet records.
- **4 Research Gaps Found:**
  1. **Blank Holidays & Overconfident Alerts:** Zero-filling closed days creates fake price crashes; uncalibrated models give false alarms (calibration cuts Crash error `80.1%`: `0.2448 -> 0.0487`).
  2. **Flood Surprises & Trust Loss:** Price history misses floods/strikes; loss-averse farmers abandon apps after costly wrong alerts (live flood news flips `85%` Crash prior to `95.7%` Spike).
  3. **Herding Trap & Fake Quotes:** Single "best market" alerts send all trucks to one mandi and crash prices (`INR 14,242` vs `19,046/day` local); dishonest traders post fake high bait prices.
  4. **Unrealistic Testing:** Existing routers assume fixed capacities and exact prices instead of noisy daily shocks.
- **Problem Statement:** Build a fast (`<100 ms`), crowd-safe system that cleanly forecasts price swings, overrides for floods/strikes, filters fake quotes, and splits truck dispatches fairly.

---

## 2. Comparative Analysis of 7 Key Papers

- **Roy et al. (2024, RBI Working Paper):** Excess arrivals steepen tomato price drops (`-0.721` log slope); farmers get `33.5%` of retail value. *Missing:* Daily village dispatch guidance.
- **NABCONS (2022, MoFPI):** Tomato losses are `8.37%` on-farm + `3.25%` market/channel (`11.62%` total). *Missing:* Trip-level transit spoilage.
- **Kumar et al. (2011, Agric. Econ. Res. Rev.):** Household vegetable demand elasticity is `-0.515` (FCDS) to `-0.917` (QUAIDS). *Missing:* Wholesale mandi arrival crowding.
- **Perdomo et al. (2020, ICML):** *Performative Prediction*—publishing forecasts alters behavior and breaks static models. *Missing:* Spatial road networks and crop decay.
- **Brody et al. (2022, ICLR):** `GATv2` dynamic graph attention weights relevant neighbors flexibly. *Missing:* Time-series memory and missing-day masking.
- **Guo et al. (2017, ICML):** Temperature scaling calibrates probabilities without hurting accuracy. *Missing:* Fails under train/test crash-rate shifts (`27.79% -> 10.64%`).
- **Lacoste-Julien & Jaggi (2015, NeurIPS):** Pairwise Frank–Wolfe splits flows faster than basic updates. *Missing:* Assumes symmetric costs (broken by multi-town spoilage).
- **Key Takeaways:**
  - Wholesale crashes stem from mandi crowding (`-0.721`), not household elasticity.
  - Calibration needs a class-offset fix for shifted crash rates (`27.79% -> 10.64%`).
  - Perdomo explains herding failure; Pairwise Frank–Wolfe provides fast flow splitting.

---

## 3. Research Proposal to Technical Research Paper

### Part A: Mini Research Proposal
- **Proposed Title:** *Closing the Loop from Spatial Forecasting to Equilibrium Routing: Preventing Herding-Induced Price Crashes in Perishable Agricultural Markets*
- **Objective:** Crowd-safe market dispatch inside a `<100 ms` interactive budget.
- **Research Questions:**
  1. Do holiday-masked GNNs + calibration improve 7-day spike/crash alerts?
  2. Does balanced route-splitting prevent price crashes on real data and noisy village sims?
  3. Can neighbor checks block fake quotes and live news override stale flood forecasts?
  4. What accuracy threshold keeps loss-averse farmers trusting the app?
- **Workplan:** Clean `481,123` records (`1,054` mandis) -> build RBI/NABCONS-grounded router -> test `1,000`-farmer `Mesa` village -> add flood/strike gates -> add fake-quote filter & multi-town routing -> stress-test shocks.

### Part B: System Architecture & Verified Results
- **4-Layer Architecture:**
  1. **`ST_GNN v2` Forecaster:** `1,054` mandis, `217`-day tomato panel (`119,983` quotes); masks holidays; 14-day temporal + `GATv2` predicts 7-day `Stable`/`Crash`/`Spike`.
  2. **`BayesianExogenousGate`:** Calibrates probabilities on held-out slice + blends live flood/strike alerts.
  3. **`CartelAnomalyDetector` + Pairwise Frank–Wolfe:** Two-pass neighbor check clamps fake bait quotes; equalizes net profit (after diesel, spoilage, mandi fees).
  4. **`Mesa 3.5` Virtual Village:** `1,000` farmers × `30` days, Prospect Theory (`λ = 2.25`), `±25%` capacity/demand shocks.
- **Key Verified Results:**
  - **Forecasting (`6,233` targets):** Best Spike AP (`0.4427`), `+0.0443` Crash AP over TCN; calibration cuts Crash error `80.1%` (`0.2448 -> 0.0487`).
  - **Real Tomato Dispatch (`68` episodes):** Balanced routing earned `INR 13,822.53/t` vs `-INR 1,053.24/t` chasing top price (`+INR 14,875.77/t` gain).
  - **Virtual Village (`1,000` farmers × `30`d × `5` seeds):** Balanced routing earned `INR 31,508/day` (`+65.4%` vs `19,046/day` local; top-price chasing fell to `14,242/day`) and cut price swings `65.4%`.
  - **Flood & Cartel Defense:** Flood news flipped `85%` Crash prior to `95.7%` Spike; cartel filter caught `100%` fake quotes (`0%` false alarms) up to `50%` colluding neighbors.
  - **Trust & Latency:** Matched analytical trust cutoff on `38/38` regimes; `38.06 ms` forecast + `20.99 ms` multi-town routing.
- **Limitations & Inclusion:** Tested on one 217-day tomato season (`1–3` day public feed lag); deliver via FPOs + SMS/voice for non-smartphone farmers.

---

## 4. Innovation, Patent Search & IPR Analysis

- **Core Innovation:** Sub-`50 ms` end-to-end agricultural dispatch combining holiday-masked GNN forecasting, live flood/strike overrides, neighbor fake-quote filtering, and congestion-balanced routing.
- **Prior Patents (USPTO / WIPO):**
  - **`US10699185B2` (The Climate Corp., 2020):** Neural crop yield prediction. *Gap:* No mandi prices or truck routing.
  - **`US10467444B2` (Infratab, Inc., 2019):** RFID freshness logging. *Gap:* Passive hardware only; no price/dispatch logic.
  - **`WO2017155925A1` (Carrier Corp., 2017):** Cold-chain spoilage routing. *Gap:* Assumes fixed destination prices; ignores herding crashes.
  - **`US11704541B2` (DeepMind Tech., 2023):** GNN pathing on traffic/data graphs. *Gap:* Lacks inverse-demand clearing, spoilage, and cartel defense.
  - **`US11423775B2` (IBM Corp., 2022):** Road congestion traffic balancing. *Gap:* Road-only; no crop decay, mandi fees, flood gates, or farmer trust.
- **White Space:** No patent integrates spatial mandi forecasting, exogenous disruption gates, fake-quote filtering, and crowd-balanced farm dispatch.
- **IPR Strategy (Indian Patents Act 1970, Sec 3(k)):** Patent the integrated technical workflow (not bare math), paired with:
  - **Patent:** End-to-end technical system (forecast + flood gate + cartel filter + balanced router).
  - **Copyright:** Original Python (`src/`), TypeScript/React (`web/src/`), SQL (`db_init/`), and docs.
  - **Trade Secret:** Live capacity baselines, anomaly thresholds, server heuristics.
  - **Trademark:** Platform name, logo, verified SMS/voice identity.
  - **Open-Source/Data Compliance:** Attribution for PyTorch, PyG, Mesa, ONNX Runtime, and Agmarknet data.
