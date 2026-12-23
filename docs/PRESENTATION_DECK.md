---
marp: true
theme: default
paginate: true
---

<!--
File: docs/PRESENTATION_DECK.md
Role: Project Presentation Slide Deck (Markdown-to-PDF / PPT Ready)
Description: Clean, bullet-point presentation covering Problem & Herding Dilemma,
IDP Data & TimescaleDB, ST-GNN Forecasting & Calibration fixes, Game-Theoretic
Routing, Mesa Simulation, Explainability & Shock Overrides, Multi-Origin & Cartel
Defense, Future Scope (including PyPI agmarknet), and Conclusion.
-->

# Slide 1: The Problem — Price Crashes & The Herding Dilemma
**APMC Market Forecasting & Congestion-Aware Farmer Routing**

- **Real-World Crisis Across Indian Mandis:**
  - *"No Buyers Even at ₹1/Kg: Tomato Price Crash Forces Farmers to Throw Harvest on Mandi Roads"*
  - *"Unable to Cover Transport or Labor Costs, Farmers Dump Tomatoes on Highway"*
  - *"From ₹100 to Under ₹10: Sudden Tomato Price Crash Leaves Growers Facing Massive Losses"*
- **Why Naive Price Apps Make It Worse (*The Herding Dilemma*):**
  - If an app broadcasts *"Pune is paying the highest price tomorrow!"*, thousands of trucks rush to Pune at once.
  - Supply overwhelms local demand $\rightarrow$ prices collapse $\rightarrow$ **farmers lose money and sink deeper into debt**.
- **Our Goal:** Predict market instability early **and** coordinate truck dispatches so farmers earn stable profits without crashing any single mandi.

<!-- Visual tip: Pair with web/public/visuals/nashik_farmer_dawn.jpg as background/side photo -->

---

# Slide 2: Data Pipeline & TimescaleDB Storage

- **Source Data:** India Data Portal (Agmarknet daily mandi arrival & price logs).
- **Focused on Volatile Perishables:** Filtered massive raw logs down to **4 acute-volatility crops** (`Tomato`, `Onion`, `Green Chilli`, `Potato` — **`481,123` records**).
- **Sanitization & Disambiguation:**
  - Cleaned missing (`NaN`) entries to SQL `NULL` and deduplicated daily variety records.
  - Filtered invalid GPS coordinates outside India and separated same-named markets across states (`Market | District, State`).
- **Why TimescaleDB + PostGIS:**
  - Converts arrival logs into a **date-partitioned Hypertable** for fast multi-week **range queries** (instantly fetching 14-day sliding windows across 1,054 mandis).
  - Combines **PostGIS spatial indexing** (for highway radius lookups) and **continuous aggregates** for daily mandi summaries.

---

# Slide 3: Forecasting Market Risk (ST-GNN + Calibration)

- **The Spatial Mandi Network:** Connected **`1,054` APMC mandis** across **`16,805` proximity links** (nearby markets influence each other).
- **The Model:** **Spatio-Temporal Graph Neural Network (`ST-GNN`)** — reads 14 days of price/volume trends + neighbor signals to classify 7-day risk (`Stable`, `Crash`, `Spike`) in **`38 ms`**.
- **Two Honest Mistakes We Caught & Fixed:**
  1. **Missing-Data Mirage (`v1` $\rightarrow$ `v2`):** Filling closed market days with `0` fooled `v1` into calling holidays "Crashes" (`0.89` fake score, `0.13` real). Adding **observation masks** and **embargoed time splits** doubled real performance (`0.266` Crash / `0.442` Spike PR-AUC).
  2. **Overconfident "Cry-Wolf" Alarms:** Heavy Crash training weights skewed raw probabilities. Validation **Temperature + Class-Bias Calibration** cut Crash probability error by **`80.1%`**.

![bg right:42% fit](visuals/07_spatial_mandi_network.png)

---

# Slide 4: Smart Traffic Splitting (Game-Theoretic Routing)

- **Why Forecasting Alone Fails:** Even with accurate predictions, telling every farmer to go to the #1 mandi causes a crash (**naive price broadcasting destroyed `23.9%` of farmer profit** vs. doing nothing).
- **Our Solution — Wardrop Equilibrium via Pairwise Frank-Wolfe:**
  - Splits village harvest across multiple mandis in **`~4 ms`** so **every utilized mandi yields equal net profit per tonne**.
  - Factors in real logistics: **highway distance, diesel fuel cost, transit spoilage, state APMC taxes, and arrival congestion**.
- **Closed-Loop Real-Data Results (`68` Tomato Episodes):**
  - Outperforms static routing (**`+INR 122 / tonne`**) and greedy herding (**`+INR 14,876 / tonne`**).

![bg right:45% fit](visuals/01_simulation_herding_vs_wardrop.png)

---

# Slide 5: Testing on Simulated Humans (Mesa ABM)

- **Virtual Market Lab:** Simulated **`1,000` autonomous farmers** over **`30` days** using **Mesa** and **Prospect Theory** (real human loss aversion).
- **Shock-Tested Against Real-World Messiness (No "God-Mode" Cheating):**
  - Tested under **Severe Uncertainty**: surprise `±25%` capacity swings, `±15%` price shocks, and noisy price readings.
- **Impact:**
  - **Price Chaos (`PDI`) Collapsed:** Dropped **`-79.5%`** (and **`-65.4%`** even under severe uncertainty).
  - **Farmer Profit Transformed:** Flipped 30-day average from **`-INR 892` daily loss** to **`+INR 10,835` profit** (`+65.4%` higher profit than staying local under severe noise).

![bg right:45% fit](visuals/10_misspecification_mesa_trajectories.png)

---

# Slide 6: Explainability, Farmer Trust & Flood Shield

- **Why Explanations Matter:** Black-box advice gets ignored (`35%` adherence). Adding clear explanations lifts trust (`85%` adherence $\rightarrow$ **peak `INR 17,785 / day`** profit).
- **3-Tier Neuro-Symbolic Advisory:**
  - Extracts top influencing **neighbor mandis** and **recent days** from the GNN, pulls live **Tavily news**, and writes 2–3 sentence SMS/WhatsApp advisories via **Groq LLM**.
- **Handling Disasters (Bayesian Exogenous Gate):**
  - Historical data alone misses sudden monsoon floods or trucker strikes.
  - Our Bayesian gate overrides stale `Crash (85%)` priors to `Spike (95.7%)` and reroutes trucks away from flooded highways—**protecting `+7.83%` of farmer profit** during flood shocks.

![bg right:45% fit](visuals/03_flood_disruption_rerouting.png)

---

# Slide 7: Scaling Up & Defending Against Cartels

- **Multi-Origin Coordination (`Nashik + Sangli + Satara`):**
  - Uncoordinated regions all pile into Mumbai (Vashi at `288%` overload).
  - Joint **Multi-Origin Routing** balances `2,700` tonnes in **`21–46 ms`**, recovering **`+197%` clearing price** at Vashi and cutting regional price swings **`-78.7%`**.
- **Two-Pass Cartel Defense:**
  - Blocks fake `+60%` cartel price-bait quotes using spatial neighbor medians—achieving **`100%` detection with `0%` false alarms** up to `50%` collusion.
- **Deployment Ready:** Zero-loss **ONNX** export (`0 / 1,054` mismatches) + interactive **React simulation portal**.

![bg right:45% fit](visuals/04_multi_origin_dispatch_equilibrium.png)

---

# Slide 8: Future Scope — Going Live in the Real World

- **The Continuous Data Challenge:**
  - The GNN requires an unbroken daily feed of recent mandi prices & arrivals across India.
  - Government portals publish daily numbers, **but** formatting is inconsistent (unlike India Data Portal's clean historical export) and **there is no official open public API**.
- **Next Engineering Milestones:**
  1. **Automated Ingestion & Sanitization Pipeline:** Build resilient daily fetchers, schema normalizers, and TimescaleDB ingestion jobs.
  2. **Evaluating [`agmarknet` (PyPI)](https://pypi.org/project/agmarknet/):** Leverage this community Python SDK (pandas wrapper over AGMARKNET endpoints) to avoid brittle HTML scraping, paired with strict validation checks.
  3. **Continuous Retraining & FPO Pilot:** Scheduled rolling retraining across `Tomato`, `Onion`, `Potato`, and `Green Chilli`, delivered via low-bandwidth WhatsApp/SMS alerts.

---

# Slide 9: Conclusion

- **Forecasting Without Coordination Fails:** Telling farmers where prices are highest triggers herding and guarantees secondary market crashes.
- **What We Built:** A complete pipeline combining **TimescaleDB**, **calibrated Spatio-Temporal GNNs**, **Pairwise Frank-Wolfe routing**, **Bayesian disaster overrides**, and **cartel defense**.
- **Core Takeaway:** Shifting from *"predict and broadcast"* to **congestion-aware, explainable routing** collapses regional price volatility (**`-79%` PDI**), protects farmers from shocks and cartels, and turns systemic losses into sustainable profits.
