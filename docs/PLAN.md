# Comprehensive Research Plan: APMC Price Volatility Forecasting and Congestion-Aware Routing System

## Executive Summary and Theoretical Foundation

Agricultural markets in India, specifically the Agricultural Produce Market Committee (APMC) mandis, experience acute and highly localized price volatility. This phenomenon is especially devastating for perishable horticultural crops such as tomatoes, onions, and green chillies. When harvest seasons reach their peak, massive volumes of produce arrive simultaneously at local markets. This sudden, uncoordinated surge in supply overwhelms local demand absorption capacity, causing clearing prices to crash well below the cost of transportation and production. The result is distress sales, massive economic losses for farmers, and high volumes of physical wastage.

Prior empirical research into spatial market integration in India reveals a complex landscape. Studies examining major APMCs utilizing Vector Error Correction Models (VECM) have demonstrated that while wholesale grain markets exhibit reasonable integration, perishable commodities face asymmetric price transmission and extreme spatial friction. This friction persists due to the rapid decay of perishable goods and high transport costs, preventing natural market equilibrium without active, system-level coordination. Historical attempts to solve this purely through information dissemination have yielded mixed results. The introduction of mobile phones in the Kerala sardine fishery famously eliminated price dispersion, but purely informational SMS interventions in Maharashtra had muted impacts because they failed to account for liquidity constraints, pre-committed intermediary relationships, and institutional frictions.

Contemporary predictive approaches typically focus solely on historical price regression or localized anomaly classification. However, deploying a standard predictive model or a deterministic routing advisory system in the real world creates a dangerous phenomenon known as a reflexive feedback loop. If a mobile application broadcasts a deterministic recommendation—advising thousands of farmers to divert their produce to a neighboring market where prices are temporarily higher—the underlying data distribution changes the moment the farmers act on that advice. The destination market will immediately experience an artificial glut, causing its prices to crash, while the origin market may experience a sudden shortage.

This dynamic is dictated by the theory of Performative Prediction, which proves that models deployed in social environments must optimize for performative stability rather than empirical risk minimization. Furthermore, it mirrors the Herding Dilemma, or the El Farol Bar Problem in game theory: a shared resource is only profitable when the total arriving volume does not exceed its capacity. Therefore, a deterministic "best mandi" recommendation system is mathematically guaranteed to fail in practice.

To resolve this, this project implements a hybrid architecture combining a **Spatio-Temporal Graph Neural Network (ST-GNN)** designed to forecast price volatility states seven days in advance with a **Game-Theoretic Congestion-Aware Routing Engine**. Instead of pointing all farmers to one market, the system computes a stochastic routing allocation based on the **Wardrop User Equilibrium** via **Pairwise Frank-Wolfe**, ensuring recommended allocations stabilize regional prices and prevent secondary market collapses.

---

## Core Economic and Mathematical Framework

To build a functional spatial arbitrage system, the underlying economics of a farmer transporting goods between markets must be mathematically formalized. Spatial arbitrage profitability depends strictly on net realized revenue after accounting for transit perishability, diesel-pegged haulage costs, and statutory APMC charges.

### The Spatial Arbitrage Payoff Equation
For a farmer deciding between local and alternative destination mandis, net realized payoff per tonne $\Pi_j(V_j)$ is:

$$\Pi_j(V_j) = (1 - \gamma_j) \cdot \max(0,\, 1 - \delta \cdot \tau_j) \cdot P_j(V_j) - \left(\frac{F_0}{q} + \kappa \cdot d_j\right)$$

where $P_j(V_j)$ is the clearing modal price upon arrival, $\delta$ is the hourly perishability spoilage rate (`0.001`/hr), $\tau_j$ is road transit time, $F_0 + \kappa d_j q$ is loading plus diesel-pegged freight cost, and $\gamma_j$ is the destination state statutory APMC fee rate.

### Understanding Statutory Market Costs and Fees
Because agricultural marketing is a State subject under the Constitution of India, statutory deductions vary significantly across states:

| State | Primary Market Fee | Rural Development Cess | Typical Commission (Arhat) | Total Approximate Deduction |
| :--- | :--- | :--- | :--- | :--- |
| **Punjab** | 3.0% | 3.0% | 2.5% | 8.5% |
| **Haryana** | 2.0% | 2.0% | 2.5% | 6.5% |
| **Madhya Pradesh** | 1.5% | None | 2.0% | 3.5% |
| **Maharashtra** | 1.0% | None | Variable (1.0%–2.0%) | 2.0%–3.0% (`2.0%` DB default) |
| **Gujarat** | 0% (Deregulated) | None | Variable | 0.8%–2.0% |

### Endogenous Arrival Volume and Inverse Demand
Destination clearing prices react dynamically to arriving volume $V_j(t)$ using a piecewise-exponential inverse demand function calibrated to RBI and allied agricultural economics benchmarks in [`Research Papers/`](../Research%20Papers/) ($\gamma = 0.721$ from `tomato, onion and potato.pdf`, cross-checked against post-harvest loss and food elasticity studies):

$$P_j(V_j) = \begin{cases} P_{0,j} & \text{if } V_j \le C_j \\ P_{0,j} \exp\!\left(-\gamma \left(\frac{V_j}{C_j} - 1\right)\right) & \text{if } V_j > C_j \end{cases}$$

---

## Step 1: Dataset Acquisition and Data Engineering

| API / Data Layer | Primary Function | Update Frequency | System Utility |
| :--- | :--- | :--- | :--- |
| **Agmarknet / CEDA** | Daily modal, min, and max prices + arrival quantities. | Daily | Historical baseline for ST-GNN training and capacity estimation. |
| **IMD / Tavily Context** | Localized severe weather alerts and transport disruption news. | Real-time | Exogenous shock inputs for Bayesian gate & road impedance scaling. |
| **PostGIS / Haversine** | Geodesic distance matrix between canonical `(state, district, market)` hubs. | Static | Transit duration, spoilage decay, and freight haulage costs. |
| **TimescaleDB Continuous Aggregates** | Incremental materialized views (`daily_mandi_commodity_agg`). | Scheduled | Rapid rolling momentum queries. |

---

## Step 2: Spatio-Temporal Graph Neural Network (ST-GNN)

- **Canonical Graph Representation:** $G = (\mathcal{V}, \mathcal{E}, \mathbf{W})$ across `1,054` canonical `(state, district, market)` nodes (`market_spatial_graph_v2.pt`) with Gaussian kernel weights $W_{ij} = \exp(-d_{ij}^2 / (2\sigma^2))$ ($\sigma = 100\text{ km}$), top-16 neighbor pruning, and explicit self-loops ($W_{ii} = 1.0$).
- **Neural Network Architecture (`src/models/st_gnn.py`):** Causal Dilated 1D Temporal Convolutions (`dilations = 1, 2, 4`) + `GATv2Conv(heads=2, add_self_loops=False)` with block-diagonal batched `edge_index` across arbitrary batch sizes.
- **Multi-Horizon Target Classification (`horizon = 7` days):** Classifies `Crash` ($\le -20\%$), `Spike` ($\ge +20\%$), and `Stable` relative to 14-day observed SMA, masking missing observations with `IGNORE_INDEX = -100` and normalizing $\log(1+x)$ features strictly from training-slice statistics.

---

## Step 3: Game-Theoretic Routing and Pairwise Frank-Wolfe

- **Wardrop User Equilibrium:** Balances arrivals across candidate mandis until all utilized mandis yield identical net marginal payoff.
- **Pairwise Frank-Wolfe (`src/routing/frank_wolfe.py`, `src/routing/multi_origin_frank_wolfe.py`):** Shifts flow directly from the worst active destination to the best destination (`S_best - S_away`) with exact 1D scalar root-finding / directional-VI bisection, remaining projection-free inside the feasible simplex and converging in **4–46 ms** (well within the **150–200 ms** operational latency budget).
- **Anticipatory Rogue Buffering & Adversarial Defense:** Pre-accounts for non-compliant rogue volume (`background_volumes`) targeting raw spoofed prices while sanitizing reported quotes via two-pass spatial neighbor consensus (`CartelAnomalyDetector`).

---

## Step 4: Inference Portability & Runtime Tuning

- Compiled `ST_GNN` into `data/processed/st_gnn_v2.onnx` (`scripts/export_to_onnx.py`) with verified `7.2e-7` `B=1` logit parity and `5.96e-8` `B=2` equivariance across all `1,054` nodes.
- CPU inference runs in **38–47 ms** natively in PyTorch Eager (`STGNNInferenceEngine(backend="pytorch")`) and **125.77 ms** in tuned ONNX Runtime (`ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `allow_spinning=0`), satisfying the **150–200 ms** practical budget across both backends.

---

## Step 5: Rigorous Evaluation Protocol and Agent-Based Simulation

- **Metric 1 — Precision-Recall AUC:** Evaluates imbalanced Crash/Spike detection on embargoed held-out observed targets.
- **Metric 2 — Agent-Based Modeling (`Mesa 3.5`):** Instantiates `1,000` (30-day) and `800` (25-day compliance/flood) autonomous `FarmerAgent`s with Kahneman-Tversky Prospect Theory loss aversion ($\lambda = 2.25$), using `DataCollector` and `AgentSet.shuffle_do`.
- **Metric 3 — Price Dispersion Index ($\text{CV}_t = \sigma_{P,t} / \mu_{P,t}$):** Quantifies macroeconomic spatial price convergence across all regional mandis.

---

## Project Phase Status & Remaining Roadmap

- **Phases 1–5 (Complete):** Core data pipeline (`PHASE_1_SUMMARY.md`), Wardrop routing (`PHASE_2_SUMMARY.md`), Mesa behavioral simulation (`PHASE_3_SUMMARY.md`), Neuro-Symbolic explainability (`PHASE_4_SUMMARY.md`), and ONNX / multi-origin / cartel & diesel stress testing (`PHASE_5_SUMMARY.md`) are implemented and verified.
- **Phase 6 (Active Next — Research Paper Upgrades):** See [`docs/PHASE_6_RESEARCH_PAPER_PLAN.md`](PHASE_6_RESEARCH_PAPER_PLAN.md) for the structured **6A–6E** checklist covering forecasting baselines & calibration, closed-loop forecast-to-routing coupling, naive herding & Price of Anarchy baselines, non-circular simulator–planner evaluation, formal proofs (VI convergence, cartel breakdown point, behavioral stability), `Research Papers/` provenance auditing, and manuscript drafting.
- **Phase 7 (Deferred / Optional Future Scope):** Multi-year (`2–3+` seasonal cycles), multi-crop (`Tomato, Onion, Potato`) dataset expansion and real historical crash/shock replay pending additional Agmarknet data acquisition.

---

## Works Cited
1. APMC Price Volatility & Congestion-Aware Routing System.pdf
2. Analysing price volatility in agricultural value chains using systems, https://www.researchgate.net/publication/351894519_Analysing_price_volatility_in_agricultural_value_chains_using_systems_thinking_A_case_study_of_the_Indonesian_chilli_value_chain
3. Daily Price and Arrival Report - Agmarknet, https://agmarknet.gov.in/daily-price-and-arrival-report
4. ST-GNN: Spatio-Temporal Graph Neural Networks - Emergent Mind, https://www.emergentmind.com/topics/spatio-temporal-graph-neural-network-st-gnn
5. Frank–Wolfe algorithm - Wikipedia, https://en.wikipedia.org/wiki/Frank%E2%80%93Wolfe_algorithm
6. Agricultural Produce Market Committee (APMC), https://ies.gov.in/arthapedia/concept/agricultural-produce-market-committee-apmc
7. Mandi Market Fee & Cess by State in India: Rates, Who Pays, and, https://www.mandigrow.com/blog/mandi-market-fee-cess-by-state-india
8. APMC Mandi Fee & Market Cess Rates — State-Wise, https://www.mandigrow.com/blog/apmc-mandi-fee-calculation-india-2026
9. How APMC Mandi Works in India, https://www.mandigrow.com/blog/how-apmc-mandi-works-india-complete-guide
10. APMC and Mandi Cess Reconciliation Across Indian States, https://www.terra-insight.com/insights/apmc-mandi-cess-reconciliation-india/
11. The Gujarat Government Gazette, https://prsindia.org/files/bills_acts/bills_states/gujarat/2020/Gujarat%20APMC%20Ordinance%202020.pdf
12. AGMARKNET: Enhancing Market Information for Indian Farmers, https://agriculture.institute/institutional-support/agmarknet-market-information-indian-farmers/
13. Swagger UI - CEDA Data Portal API, https://api.ceda.ashoka.edu.in/documentation/
14. agmarknetAPI - GitHub, https://github.com/Prajwal-Shrimali/agmarknetAPI
15. eNam | Home, https://enam.gov.in/
16. IMD API Management, https://api.imd.gov.in/
17. India Weather Forecast Bulletin - IMD, https://mausam.imd.gov.in/imd_latest/contents/all_india_forcast_bulletin.php
18. Continuous Aggregates - TimescaleDB, https://www.tigerdata.com/learn/continuous-aggregates-timescaledb
19. PyTorch Geometric Temporal Documentation, https://pytorch-geometric-temporal.readthedocs.io/
20. `GATv2Conv` - PyTorch Geometric, https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.nn.conv.GATv2Conv.html
21. Linearly Convergent Frank-Wolfe Made Practical, https://opt-ml.org/papers/2019/paper_7.pdf
22. Thread management | ONNX Runtime, https://onnxruntime.ai/docs/performance/tune-performance/threading.html
23. Mesa: Agent-based modeling in Python, https://mesa.readthedocs.io/
24. Prospect Theory: An Analysis of Decision under Risk - Kahneman & Tversky (1979), https://web.mit.edu/curhan/www/docs/Articles/15341_Readings/Behavioral_Decision_Theory/Kahneman_Tversky_1979_Prospect_theory.pdf
