---
marp: true
theme: default
paginate: true
---

<!--
File: docs/PRESENTATION_DECK_V2.md
Role: Updated Presentation Slide Deck (v2)
Description: Extends docs/PRESENTATION_DECK.md by adding Slide 3 (Prior Research & The Research Gap
with verified academic links), aligning Slide 7 bullets to the severe misspecification chart,
updating Slide 9 Multi-Origin metrics/Cartel results, and fixing minor spacing/overlap notes.
-->

# APMC Market Forecasting & Congestion-Aware Farmer Routing

**Machine Learning (ME01000631)**

- **Presented by:** Shreyash Arvindbhai Swami
- **Submitted to:** Professor Tushar Champaneria

---

# The Problem — Price Crashes & The Herding Dilemma

- **Real-World Crisis Across Indian Mandis:**
  - *"Onion prices crash by 55% in a month; Bhujbal seeks Centre's intervention"*
  - *"Tomato price crash forces farmers to dump produce"*
  - *"Not just onion: Bumper harvest, low prices for veggies force Maharashtra's farmers to destroy crops"*
- **Why Naive Prediction Apps Make It Worse (*The Herding Dilemma*):**
  - Broadcasting *"Pune pays highest tomorrow!"* causes all trucks to rush there at once.
  - Oversupply crashes local prices $\rightarrow$ **farmers lose money and sink deeper into debt**.
- **Our Goal:** Predict market instability early **and** coordinate truck dispatches so farmers earn stable profits without crashing any mandi.

<!-- Tip: Place the 3 news headline screenshots side-by-side or neatly staggered without overlapping text -->

---

# Prior Research & The Research Gap

- **What Existing Research Showed:**
  - **Agri-Information (India):** [Jensen (2007)](https://doi.org/10.1162/qjec.122.3.879) showed mobile prices cut waste in fisheries, **but** [Fafchamps & Minten (2012)](https://doi.org/10.1093/wber/lhr056) proved SMS price alerts alone gave **no significant profit gain** to Maharashtra farmers.
  - **TOP Crop Volatility:** RBI Working Paper 08/2024 (*Roy et al., 2024*) quantified sharp Tomato/Onion/Potato price sensitivity to local supply gluts.
  - **ML & Routing Foundations:** Dynamic Graph Attention (`GATv2`, [Brody et al., 2022](https://arxiv.org/abs/2105.14491)), [Performative Prediction (Perdomo et al., 2020)](https://proceedings.mlr.press/v119/perdomo20a.html), Pairwise Frank-Wolfe ([Lacoste-Julien & Jaggi, 2015](https://arxiv.org/abs/1511.05932)), and Prospect Theory ([Tversky & Kahneman, 1992](https://doi.org/10.1007/BF00122574)).
- **The Research Gap We Solve:**
  1. **Forecasting Ignores Reflexivity:** Agri-ML stops at predicting prices—ignoring that telling everyone the "best" mandi causes herding crashes.
  2. **Alerts Ignore Physical Constraints:** Price SMS systems ignore mandi capacity limits, diesel costs, perishability spoilage, and flooded highways.
  3. **No Unified Defense:** Existing routing tools lack real-time disaster overrides and protection against cartel price-spoofing traps.

---

# Data Pipeline & Storage

- **Source Data:** India Data Portal (Agmarknet daily mandi arrival & price logs).
- **Focused on Volatile Perishables:** Filtered raw logs down to **4 acute-volatility crops** (`Tomato`, `Onion`, `Green Chilli`, `Potato` — **`481,123` records**).
- **Sanitization & Disambiguation:**
  - Cleaned missing (`NaN`) entries to SQL `NULL` and deduplicated daily variety records.
  - Filtered invalid GPS coordinates outside India and separated same-named markets across states (`Market | District, State`).
- **Why TimescaleDB + PostGIS:**
  - Date-partitioned **Hypertable** enables fast multi-week **range queries** (instantly fetching 14-day sliding windows across `1,054` mandis).
  - **PostGIS spatial indexing** + continuous daily aggregates speed up proximity and momentum lookups.

---

# Forecasting Market Risk (ST-GNN + Calibration)

- **Spatial Mandi Network:** Connected **`1,054` APMC mandis** across **`16,805` proximity links**.
- **The Model:** **Spatio-Temporal Graph Neural Network (`ST-GNN`)** — reads 14 days of trends + neighbor signals to classify 7-day risk (`Stable`, `Crash`, `Spike`) in **`38 ms`**.
- **Mistakes We Caught & Fixed:**
  - **Missing-Data Mirage:** Filling closed market days with `0` fooled `v1` into calling holidays "Crashes" (`0.89` fake score, `0.13` real). Adding observation masking & embargoed splits doubled real performance (`0.266` Crash / `0.442` Spike PR-AUC).
  - **False Alarms:** Heavy Crash training weights skewed raw probabilities. Validation **Temperature + Class-Bias Calibration** cut Crash probability error by **`80.1%`**.

![bg right:44% fit](visuals/07_spatial_mandi_network.png)

---

# Game-Theoretic Routing

- **In Our Testing:** Naive price broadcasting (`HerdingApp`) destroyed **`23.9%` of farmer profit** vs. doing nothing.
- **Solution — Wardrop Equilibrium via Pairwise Frank-Wolfe:**
  - Splits village harvest across multiple mandis in **`~4 ms`** so every utilized mandi yields equal net profit per tonne.
  - Factors in real logistics: **highway distance, diesel fuel cost, transit spoilage, state APMC taxes, and arrival congestion**.
- **Closed-Loop Real-Data Results (`68` Tomato Episodes):**
  - Outperforms static routing (**`+INR 122 / tonne`**) and greedy herding (**`+INR 14,876 / tonne`**).

![bg right:46% fit](visuals/01_simulation_herding_vs_wardrop.png)

---

# Testing on Simulated Humans (Non-Circular Validation)

- **Virtual Market Lab:** Simulated **`1,000` autonomous farmers** over **`30` days** (`5` seeds) using **Mesa** and **Prospect Theory** loss aversion.
- **No "God-Mode" Cheating:** Tested under **Severe Misspecification** (`±25%` capacity shocks, `±15%` price shocks, noisy price observations).
- **Verified Impact vs. Doing Nothing (`StatusQuo`):**
  - **Ideal World (`Oracle`):** `+67.2%` higher profit, `-85.1%` price chaos (`PDI`).
  - **Severe Uncertainty:** Still delivers **`+65.4%` higher profit** (`INR 31,508` vs. `19,046/day`) and **`-65.4%` lower PDI**—while naive price broadcasting (`HerdingApp`) drops to `INR 14,242/day`.

![bg right:48% fit](visuals/10_misspecification_mesa_trajectories.png)

---

# Explainability, Farmer Trust & Flood Shield

- **Why Explanations Matter:** Black-box advice gets ignored (`35%` adherence); clear explanations lift trust (`85%` adherence $\rightarrow$ peak **`INR 17,785 / day`** profit).
- **3-Tier Neuro-Symbolic Advisory:** Extracts top neighbor mandis and salient days from the GNN, pulls live **Tavily news**, and writes 2–3 sentence SMS/WhatsApp advisories via **Groq LLM**.
- **Bayesian Exogenous Gate:** Historical data alone misses sudden floods or trucker strikes—our Bayesian gate overrides stale `Crash (85%)` priors to **`Spike (95.7%)`** and reroutes trucks, **protecting `+7.83%` profit** during flood shocks.

![bg right:45% fit](visuals/03_flood_disruption_rerouting.png)

---

# Scaling Up & Cartel Protection

- **Multi-Origin Coordination (`Nashik + Sangli + Satara`):**
  - Prevents multi-region Vashi pileups (`288.2%` $\rightarrow$ `137.0%` load), recovering **`+197.3%` Vashi price** (`INR 7,726 -> 22,968/t`) and collapsing regional volatility **`-78.7%`**.
- **Two-Pass Cartel Defense:**
  - Filters fake `+60%` cartel price-bait quotes via spatial neighbor medians—achieving **`100%` detection with `0%` false alarms** up to `50%` collusion.
- **Deployment Ready:** Zero-loss **ONNX** export (**`0 / 1,054`** mismatches) + interactive React portal.

![bg right:46% fit](visuals/04_multi_origin_dispatch_equilibrium.png)

---

# Future Scope

- **The Continuous Data Challenge:**
  - GNN requires an unbroken 14-day feed of mandi prices & arrivals across India.
  - Government portals publish daily numbers, **but** formatting is inconsistent (unlike IDP's clean export) and there is **no official open public API**.
- **Next Engineering Milestones:**
  - **Automated Ingestion & Sanitization Pipeline:** Build resilient daily fetchers, schema normalizers, and TimescaleDB ingestion jobs.
  - **Evaluating [`agmarknet` (PyPI)](https://pypi.org/project/agmarknet/):** Leverage this community Python SDK (pandas wrapper over AGMARKNET endpoints) to avoid brittle HTML scraping, paired with strict validation checks.
  - **Continuous Retraining & FPO Pilot:** Scheduled rolling retraining across `Tomato`, `Onion`, `Potato`, and `Green Chilli`, delivered via low-bandwidth WhatsApp/SMS alerts.

---

# Conclusion

- **Forecasting Without Coordination Fails:** Telling farmers where prices are highest triggers herding and guarantees secondary market crashes.
- **What We Built:** A complete pipeline combining **TimescaleDB**, **calibrated Spatio-Temporal GNNs**, **Pairwise Frank-Wolfe routing**, **Bayesian disaster overrides**, and **cartel defense**.
- **Core Takeaway:** Shifting from *"predict and broadcast"* to congestion-aware, explainable routing collapses regional price volatility (**`-79%` PDI**), protects farmers from shocks and cartels, and turns systemic losses into sustainable profits.
