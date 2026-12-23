<!--
File: docs/SEMESTER_CASE_STUDY.md
Role: Semester Research Case Study Dossier (Questions 1-4)
Description: Plain-language, structured case study walking through problem & gap
identification, comparative literature review (7 papers), research proposal to
research paper outcomes, and patent search & IPR analysis (5 verified patents).
Dependencies: Grounded in docs/paper/, docs/PARAMETER_PROVENANCE.md, and verified
benchmark results in data/processed/phase6a/ and phase6b/.
-->

# Semester Research Case Study: Smart Market Forecasting & Crowd-Balanced Routing for Indian Farm Markets

**Author:** Shreyash Arvindbhai Swami  
**Project Domain:** Agricultural Market Price Forecasting, Congestion-Aware Routing, and Decision Support  

---

## 1. Identification of Research Problem and Research Gap

### Choosing the Research Area
For my M.E. work in intelligent data systems and optimization, I chose a problem that affects millions of Indian smallholder farmers every harvest season: extreme price swings in wholesale agricultural markets (**APMC mandis**). Perishable vegetables like tomatoes cannot wait in storage for better prices—national studies by NABCONS show roughly **11.62%** of tomatoes are lost after harvest, including **3.25%** during market handling and transport. Because produce spoils quickly, farmers must pick a market every morning under uncertain prices, strict daily mandi capacities, and high diesel costs.

### How I Investigated the Literature
To understand why existing price apps fail farmers in practice, I reviewed work across four areas alongside **481,123** real daily Agmarknet market records:
1. **Indian Farm Economics & Post-Harvest Reports:** RBI working papers on Tomato, Onion, and Potato (TOP) prices, NABCONS crop-loss surveys, and Indian food demand studies.
2. **Market Forecasting Models:** Graph Neural Networks (GNNs) that look at connected regional markets, plus neural confidence calibration methods.
3. **Crowd Feedback & Routing:** Research on *Performative Prediction* (how publishing a forecast changes what people do next) and congestion-aware routing.
4. **Farmer Decision Behavior:** Behavioral economics (Prospect Theory) and agent-based simulations showing why farmers trust—or quit—advisory apps.

### Research Gaps Found
Looking at existing tools and real APMC data side by side revealed **four clear gaps**:

| Gap | What Goes Wrong Today | Evidence Found in Our Data & Literature |
| :--- | :--- | :--- |
| **1. Blank Holidays & Overconfident Alerts** | Mandis close on holidays, leaving missing price days. Filling blanks with zeros creates fake "zero-price crashes," and unadjusted models trigger too many false crash alarms. | Ignoring closed days avoids fake crashes; adjusting confidence scores cuts crash-alert error by **80.1%** (`0.2448` to `0.0487`). |
| **2. Flood Surprises & Loss of Farmer Trust** | Price history cannot foresee sudden monsoon floods or truck strikes. Under loss aversion, farmers quit an app if wrong alerts cost them money—even when average returns look positive. | Live flood signals flip an outdated `85%` Crash warning to a `95.7%` Spike warning; farmers stay loyal only above a clear accuracy threshold. |
| **3. The Rush-Hour Trap & Fake Quotes** | Telling every farmer *"Market A pays best tomorrow"* sends all trucks to Market A at once, crashing its price. Dishonest traders can also post fake high prices to lure trucks. | Chasing the single highest price earns less than staying at a local mandi (`INR 14,242` vs. `19,046/day` in stormy tests). |
| **4. Unrealistic Testing** | Many routing models are tested in clean, predictable simulations that assume fixed capacities and exact prices. | Real mandis face daily capacity swings, unexpected roadblocks, and noisy prices—so routing must survive messy surprises. |

**Problem Statement:** Build and test a fast, practical system that forecasts mandi price swings cleanly, adjusts for real-world floods or strikes, filters out fake trader quotes, and spreads truck dispatches fairly across nearby markets so farmers avoid crowd-induced price crashes.

---

## 2. Comparative Analysis of Research Papers

I selected **seven key papers** that each tackle one piece of this puzzle—measuring farm price drops and spoilage, improving AI forecasts, or managing crowd behavior and route splitting.

| Paper (Year) | Focus Area | Main Contribution | What Is Missing for Our Problem |
| :--- | :--- | :--- | :--- |
| **Roy et al. (2024)** *RBI Working Paper* | Tomato, onion, and potato inflation in India | Shows excess arrivals push tomato prices down steeply (`-0.721` log price slope) and farmers receive only `33.5%` of retail value. | Monthly national inflation view; does not guide daily village truck dispatches. |
| **NABCONS (2022)** *MoFPI Study* | Post-harvest losses across 54 crops | Quantifies tomato losses at `8.37%` on-farm and `3.25%` at the market/channel level (`11.62%` total). | Static national averages; does not model trip-by-trip transit decay. |
| **Kumar et al. (2011)** *Agric. Econ. Res. Rev.* | Indian household food demand | Estimates vegetable demand responsiveness at `-0.515` (FCDS) to `-0.917` (QUAIDS). | Measures household buying behavior, not wholesale mandi arrival gluts. |
| **Perdomo et al. (2020)** *ICML* | Performative Prediction | Proves that publishing predictions changes user behavior and breaks static models unless feedback is built in. | General statistical framework; does not model spatial road networks or spoilage. |
| **Brody et al. (2022)** *ICLR* | Dynamic Graph Attention (`GATv2`) | Fixes static attention limits so graph models weigh the most relevant neighboring nodes dynamically. | Spatial layer only; needs time-series memory and missing-day handling. |
| **Guo et al. (2017)** *ICML* | Confidence Calibration | Shows simple temperature scaling makes neural probabilities match real-world odds without hurting accuracy. | A single scale factor cannot fix shifts when training has more crashes than live weeks. |
| **Lacoste-Julien & Jaggi (2015)** *NeurIPS* | Pairwise Frank–Wolfe Optimization | Splits flows smoothly across options much faster than basic routing updates. | Assumes symmetric costs; multi-town crop spoilage breaks simple symmetry. |

### Key Takeaways From Comparing These Papers
1. **Separating Wholesale Drops from Retail Demand:** Comparing RBI (2024) and Kumar et al. (2011) clarified that wholesale mandi prices drop based on arrival-to-capacity crowding (`-0.721`), not household grocery elasticity.
2. **Fixing Confidence Under Imbalanced Weeks:** Guo et al.'s temperature scaling needed an extra class-offset adjustment because our training weeks had more crashes (`27.79%`) than held-out test weeks (`10.64%`).
3. **Why Balanced Splitting Matters:** Perdomo et al. (2020) explain *why* "best market" apps fail, while Lacoste-Julien & Jaggi (2015) provide the fast math to spread trucks across mandis before prices collapse.

---

## 3. Research Proposal to Technical Research Paper

### Part A: Mini Research Proposal
- **Proposed Title:** *Closing the Loop from Spatial Forecasting to Equilibrium Routing: Preventing Herding-Induced Price Crashes in Perishable Agricultural Markets*
- **Objective:** Turn passive price alerts into a crowd-safe dispatch helper running inside a sub-`100 ms` interactive budget.
- **Core Research Questions:**
  1. Does linking nearby mandis in a graph forecaster improve 7-day spike/crash prediction, and does calibration make probabilities trustworthy?
  2. Does balanced route-splitting prevent price crashes in both real tomato data and noisy agent-based village tests?
  3. Can a neighborhood check block fake trader quotes, and can live news alerts override outdated price trends during floods?
  4. How accurate must forecasts be for loss-averse farmers to keep trusting the app?
- **Workplan:** (1) Clean `481,123` Agmarknet records into a `1,054`-mandi map and train the forecaster; (2) build the RBI/NABCONS-grounded route splitter; (3) test farmer trust in a `1,000`-farmer `Mesa` virtual village; (4) add live flood/strike overrides and human-readable explanations; (5) add fake-quote protection and multi-town coordination; (6) stress-test under messy real-world surprises.

### Part B: Developed Research Paper (Architecture & Key Findings)

#### System Architecture
To move from a proposal to a working paper, I built and tested a four-layer pipeline:
1. **Clean Spatial Forecaster (`ST_GNN v2`):** Maps **1,054** unique Indian mandis across a **217-day** tomato panel (`119,983` quotes), skips closed holiday days instead of faking zero prices, and combines 14-day time trends with neighbor attention (`GATv2`) to predict 7-day `Stable`, `Crash`, or `Spike` regimes.
2. **Honest Confidence & Live News Check (`BayesianExogenousGate`):** Adjusts raw AI probabilities on a held-out validation slice so alerts aren't overconfident, then blends live flood or transport-strike reports when roads are blocked.
3. **Fake-Quote Filter & Balanced Truck Splitter (`CartelAnomalyDetector` + Pairwise Frank–Wolfe):** Compares each mandi's quoted price against nearby neighbors in two passes to clamp fake high bait prices, then splits truck dispatches across markets so net profit (after diesel, spoilage, and mandi fees) equalizes without overcrowding any single hub.
4. **Virtual Village Stress Test (`Mesa 3.5`):** Tests the whole system on **1,000 simulated farmers** over 30 days using Prospect Theory (`lambda = 2.25`, where losses hurt roughly twice as much as gains) while injecting realistic surprises (`±25%` daily mandi capacity swings, noisy demand, and price shocks).

#### Summary of Verified Results

| Experiment | What Was Tested | Key Result |
| :--- | :--- | :--- |
| **Forecasting & Calibration** (`6,233` held-out targets) | `ST_GNN v2` vs. 9 baselines (seasonal naive, GBDTs, TCN, GCN, GraphSAGE) | Best Spike AP (**0.4427**) and **+0.0443** Crash AP over no-graph TCN; calibration cuts Crash error by **80.1%** (`0.2448 -> 0.0487`). |
| **Real Tomato Dispatch** (`68` test episodes) | Balanced tuned router vs. chasing the highest price | Balanced routing earned **INR 13,822.53/t** vs. **-INR 1,053.24/t** for chasing one top price (**+INR 14,875.77/t** gain). |
| **Virtual Village Under Surprises** (`1,000` farmers × `30` days × `5` seeds) | Quiet market vs. Severe surprises (`±25%` capacity shocks) | Chasing the top price lost money vs. staying local (`INR 14,242` vs. `19,046/day`), while balanced routing earned **INR 31,508/day** (**+65.4%**) and cut price swings by **65.4%**. |
| **Flood & Fake-Quote Protection** | Monsoon flood override & `10%–60%` fake cartel sweep | Flood news flipped `85%` Crash priors to `95.7%` Spike; cartel filter caught **100%** of fake quotes (`0%` false alarms) up to **50%** colluding neighbors. |
| **Farmer Trust & Speed** | Trust dynamics & CPU runtime | Matched analytical trust cutoff on **38/38** test regimes; forecasting took **38.06 ms** and multi-town routing took **20.99 ms**. |

**Limitations & Responsible Use:** Real-data evaluation currently covers one 217-day tomato season, and public mandi feeds can lag by 1–3 days. To keep small farmers without smartphones included, balanced dispatch tips should be shared through Farmer Producer Organizations (FPOs) and simple SMS or voice alerts.

---

## 4. Technology Innovation, Patent Search and IPR Analysis

### Selected Technology Innovation
The core innovation is an **end-to-end, crowd-safe agricultural dispatch system** that connects four capabilities inside a single sub-50 ms workflow: (1) holiday-masked graph price forecasting, (2) live flood/strike belief overrides, (3) neighbor-based fake-quote sanitization, and (4) congestion-balanced truck routing.

### Related Patent Search & Comparison
Searching USPTO and WIPO patent databases surfaced **five relevant prior patents** across farm AI, perishable tracking, graph pathing, and traffic routing:

| Patent Number | Owner & Year | What It Does | Gap Compared to Our System |
| :--- | :--- | :--- | :--- |
| **US10699185B2** | The Climate Corp. (2020) | Uses neural networks to predict field-level crop yield from agronomic data. | Stops at harvest yield; does not forecast mandi prices or route trucks. |
| **US10467444B2** | Infratab, Inc. (2019) | Uses RFID tags and condition sensors to log perishable item freshness. | Passive tracking hardware only; no price prediction or market splitting. |
| **WO2017155925A1** | Carrier Corp. (2017) | Processes cold-chain sensor data at handoffs to assess spoilage and shipping options. | Assumes destination prices stay fixed; ignores arrival herding crashes. |
| **US11704541B2** | DeepMind Tech. (2023) | Uses Graph Neural Networks to generate routing paths on traffic or data graphs. | Generic pathing; lacks inverse-demand clearing prices, crop decay, and cartel defense. |
| **US11423775B2** | IBM Corp. (2022) | Predicts road congestion to balance vehicle traffic across routes. | Built for road traffic; lacks farm spoilage, mandi fees, flood news gates, and trust modeling. |

**White-Space Conclusion:** Existing patents solve farm yield, cold-chain sensors, or generic road traffic separately. None connect spatial mandi price prediction, exogenous disruption overrides, cartel protection, and crowd-balanced dispatch together.

### Relevant Forms of Intellectual Property Rights (IPR)
Under the **Indian Patents Act (1970, Section 3(k))**, pure mathematical formulas cannot be patented on their own, so patent protection should be framed around the **complete technical system and computer-implemented workflow** that reduces physical produce spoilage, filters tampered price feeds, and optimizes truck routing in real time. To protect the whole project effectively, a combination of IPR tools applies:

| IPR Form | What It Protects in This Project | Why It Is Useful |
| :--- | :--- | :--- |
| **Patent** | The integrated system connecting graph forecasting, flood/strike overrides, two-pass fake-quote filtering, and balanced truck routing. | Protects the unique end-to-end technical workflow against direct imitation. |
| **Copyright** | All original Python modules (`src/`), TypeScript/React web portal (`web/src/`), SQL database schemas (`db_init/`), and documentation. | Automatically protects exact source code, UI layout, and written reports. |
| **Trade Secret** | Live mandi capacity baselines, tuned anomaly thresholds, and server-side operational heuristics. | Keeps sensitive tuning parameters private instead of exposing them in public filings. |
| **Trademark** | The farmer-facing platform name, logo, and verified SMS/voice advisory identity. | Builds farmer trust and stops look-alike apps or brokers from impersonating the service. |
| **Open-Source & Data Compliance** | Proper attribution for open libraries (PyTorch, PyG, Mesa, ONNX Runtime) and public Agmarknet data. | Keeps the software legally clean for commercial or FPO deployment without licensing conflicts. |
