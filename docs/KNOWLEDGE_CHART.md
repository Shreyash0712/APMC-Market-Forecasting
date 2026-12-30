# APMC Project Knowledge Chart

This document maps the technologies, mathematical algorithms, and economic theories used across the APMC Market Forecasting & Game-Theoretic Routing architecture.

---

## 1. Technologies & Infrastructure

### TimescaleDB
- **What it is:** A time-series database extension on PostgreSQL optimizing temporal partitioning and incremental materialized aggregations.
- **Where we use it:** `db_init/02_schema.sql` (`market_arrivals` hypertable) and `db_init/03_constraints_and_cagg.sql` (`daily_mandi_commodity_agg` Continuous Aggregate + natural-key unique index).

### PostGIS
- **What it is:** A spatial database extender for PostgreSQL supporting `GEOMETRY`/`GEOGRAPHY` spatial columns and GiST indexing.
- **Where we use it:** `db_init/02_schema.sql` (`geom GEOMETRY(Point, 4326)` + `ix_spatial_market_arrivals` GiST index) and `scripts/ingest_to_db.py`.

### uv
- **What it is:** An ultra-fast Rust-based Python package manager and environment resolver.
- **Where we use it:** Manages `.venv` dependencies (PyTorch 2.5, PyG 2.8, ONNX Runtime 1.31, Mesa 3.5, Plotly 7.1, Matplotlib 3.11).

### PyTorch Geometric (PyG) & Causal Dilated TCN
- **What it is:** Deep learning graph framework (`GATv2Conv`) paired with Causal Dilated 1D Convolutions (`CausalConv1dBlock`).
- **Where we use it:** `src/models/st_gnn.py`. Processes normalized log-price, log-volume, and observation-mask channels without future leakage across batched block-diagonal graph topologies.

### Mesa 3.5 (Agent-Based Modeling)
- **What it is:** An open-source Python ABM framework providing `Model`, `Agent`, `AgentSet.shuffle_do`, isolated per-model `rng`, and `DataCollector`.
- **Where we use it:** `src/simulation/model.py` and `src/simulation/agents.py` (`1,000` autonomous farmers in `run_simulation.py`; `800` farmers across compliance/flood regimes in `scripts/test_trust_simulation.py`).

### Tavily Search API
- **What it is:** A real-time web retrieval API optimized for structured news and disruption evidence.
- **Where we use it:** `src/explainability/news_retriever.py`. Queries live localized monsoon flood, transport strike, and harvest news around target APMC clusters (gracefully returning `[]` offline).

### Groq Cloud (LPUs & Qwen3.8-27b)
- **What it is:** Deterministic Language Processing Units running `qwen/qwen3.8-27b` (`reasoning_effort="none"`, `max_completion_tokens=250`).
- **Where we use it:** `src/explainability/advisory_generator.py`. Verbalizes graph attributions and verified news snippets into 2–3 sentence farmer advisories, with deterministic template fallback offline.

### Plotly, Matplotlib & NetworkX
- **What it is:** Scientific static (300-DPI PNG) and interactive browser (HTML/Sankey) visualization stack.
- **Where we use it:** `src/visualization/` and `scripts/generate_all_visuals.py`. Generates all 7 figures strictly from live engine runs and syncs PNGs to `web/public/visuals/`.

### React 19, TypeScript 6, Vite 8 & KaTeX (Archival Interactive Paper Portal)
- **What it is:** Minimalistic research-paper-style Single-Page Application powered by `oxlint`, Vite 8, KaTeX mathematical typesetting (`MathBlock.tsx`), `booktabs`-style empirical tables, Theorem/Proof blocks, sticky margin TOC, and browser-native TypeScript optimization/simulation solvers covering Phases 1–6E.
- **Where we use it:** `web/src/components/paper/` (`PaperFrontmatter.tsx`, `PaperLayout.tsx`, `Section1Introduction.tsx`–`Section8DeploymentReferences.tsx`), `web/src/data/paperData.ts`, `web/src/styles/paper.css`, and `web/src/services/` (`frankWolfeSolver.ts`, `mesaSimulationEngine.ts`, `cartelDetector.ts`, `bayesianGate.ts`) (historical v1 layout components remain preserved under `web/src/components/sections/`).

---

## 2. Mathematical & ML Concepts

### Haversine Geodesic Math & Canonical Market Disambiguation
- **What it is:** Great-circle sphere distance over `(lat, lon)` coordinates keyed canonically by `(state_name, district_name, market_center_name)` to prevent cross-state market-name collisions.
- **Where we use it:** `scripts/build_graph.py` (`1,054` canonical nodes in `market_spatial_graph_v2.pt`).

### Gaussian Kernel Adjacency Matrix ($W_{ij}$) & Top-K Sparsification
- **What it is:** Distance-decayed spatial affinity $W_{ij} = \exp(-d_{ij}^2 / (2\sigma^2))$ pruned by threshold (`>= 0.05`) and top-$k$ (`k = 16`, preserving explicit self-loops $W_{ii} = 1.0$).
- **Where we use it:** `scripts/build_graph.py` ($\sigma = 100\text{ km}$, `16,805` edges) and `src/routing/adversarial_defense.py` / `web/src/services/cartelDetector.ts` ($\sigma = 180\text{ km}$).

### Graph Attention Network v2 (`GATv2Conv`) & Causal Dilated TCN
- **What it is:** Dynamic query-conditioned spatial attention paired with left-padded causal dilated 1D convolutions (`dilations = 1, 2, 4`).
- **Where we use it:** `src/models/st_gnn.py` (`add_self_loops=False` to preserve explicit $W_{ii} = 1.0$ weights, achieving `38–47 ms` CPU latency).

### Precision-Recall AUC, Tie-Safe Average Precision & Valid-Observation Masking (`IGNORE_INDEX = -100`)
- **What it is:** Imbalanced event evaluation focused on Crash/Spike precision-recall while masking unobserved trading days (`-100`) to prevent missing-data zero-price Crash artifacts, paired with tie-safe step-function `average_precision_score` (avoiding linear trapezoidal inflation on constant/tied baselines).
- **Where we use it:** `src/data/apmc_dataset.py`, `src/models/trainer.py`, `scripts/train.py`, `scripts/benchmark_forecasting_baselines.py`.

### Expected Calibration Error (ECE), Classwise ECE & Multiclass Brier Score
- **What it is:** Proper scoring and reliability metrics measuring alignment between predicted class probabilities and observed empirical frequencies (top-label ECE, one-vs-rest per-class ECE, and multiclass Brier Score $\frac{1}{N}\sum_{i,c}(p_{ic}-y_{ic})^2 \in [0, 2]$).
- **Where we use it:** `src/models/calibration.py` and `scripts/benchmark_forecasting_baselines.py`.

### Post-Hoc Temperature & Class-Bias Calibration ($z/T + \mathbf{b}$)
- **What it is:** Validation-fit logit scaling and class-prior offset calibration correcting both neural overconfidence ($T$) and class-weight / base-rate distribution shift ($\mathbf{b}$) prior to `BayesianExogenousGate` log-odds updates.
- **Where we use it:** `src/models/calibration.py` and `scripts/benchmark_forecasting_baselines.py` (reducing `ST_GNN v2` `CrashECE` from `0.2448` to `0.0487`).

### Causal TCN Spatial Ablation & Perturbation-Decomposed Fidelity+
- **What it is:** Controlled architectural ablation (`TemporalCausalTCN`, `GCN_TCN`, `GraphSAGE_TCN`) alongside decomposed `Fidelity+` (separating temporal lag masking, top-3 edge removal, and full non-self neighbor removal) stratified by spatial coupling weight tertiles.
- **Where we use it:** `src/models/baselines.py` and `scripts/benchmark_forecasting_baselines.py`.

### ONNX Runtime & Thread Tuning
- **What it is:** Cross-platform graph compilation (`st_gnn_v2.onnx`) configured with `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, and `allow_spinning=0`.
- **Where we use it:** `scripts/export_to_onnx.py` and `src/models/onnx_inference.py` (`7.2e-7` max `B=1` logit delta, `5.96e-8` `B=2` equivariance, `0%` mismatch across `1,054` nodes).

### Pairwise Frank-Wolfe & Analytical Beckmann Potential
- **What it is:** Projection-free conditional gradient optimization shifting mass directly between the best and worst active destinations (`S_best - S_away`) with exact 1D scalar root-finding / directional-VI bisection.
- **Where we use it:** `src/routing/frank_wolfe.py` (~`4.15 ms`), `src/routing/multi_origin_frank_wolfe.py` (~`45.64 ms`), and `web/src/services/frankWolfeSolver.ts`.

### Anticipatory Capacity Buffering (Background Rogue Volume)
- **What it is:** Evaluating compliant flows against `background_volumes + x * V_compliant` on unmodified `baseline_capacities`, where rogue volume targets the highest *unsanitized* raw price.
- **Where we use it:** `src/routing/router.py`, `src/routing/multi_origin_router.py`, `web/src/services/mesaSimulationEngine.ts`.

### Real-Time Disruption Impedance Scaling
- **What it is:** Scaling effective corridor distance by $d_{\text{eff}} = d / \max(0.05, R_{\text{access}})$ during verified highway blockades or floods.
- **Where we use it:** `src/routing/router.py`, `src/routing/multi_origin_router.py`, `src/simulation/model.py`.

### GATv2 Attention Attribution, Temporal Saliency & XAI Fidelity (`Fidelity+` / `Fidelity-`)
- **What it is:** Extracting `GATv2Conv` $\alpha_{ij}$ and multi-channel `autograd.grad` temporal saliency, evaluated via neutral mean-baseline comprehensiveness (`Fidelity+`) and retained-subgraph sufficiency (`Fidelity-`).
- **Where we use it:** `src/explainability/graph_explainer.py` and `scripts/test_fidelity.py` (`Fidelity+ = +0.1566`, `Fidelity- = 0.0459`).

### Bayesian Log-Odds Residual Disruption Gate
- **What it is:** Updating ST-GNN prior probabilities in log-odds space ($\log P(c) + \beta S_{\text{eff}} L_c$) normalized via softmax.
- **Where we use it:** `src/explainability/exogenous_gate.py`, `scripts/test_exogenous_override.py`, `web/src/services/bayesianGate.ts`.

### Closed-Loop Forecast-to-Routing Coupling (Expected Price + Downside Semi-Deviation / CVaR Penalty)
- **What it is:** Mapping calibrated `ST_GNN v2` + `BayesianExogenousGate` regime posteriors `[P(Stable), P(Crash), P(Spike)]` and empirical training-split conditional returns into risk-adjusted expected baseline prices $\hat{P}_{0,j}$ and additive downside crash-tail penalties $R_j$ inside the routing objective.
- **Where we use it:** `src/routing/forecast_coupling.py`, `src/routing/router.py`, `src/routing/multi_origin_router.py`, `scripts/benchmark_phase6b.py`.

### Standard $2/(k+2)$ Frank-Wolfe vs. Pairwise Frank-Wolfe & Centralized Social Optimum (Price of Anarchy)
- **What it is:** Comparing open-loop $O(1/k)$ Frank-Wolfe against linear-convergent Pairwise Frank-Wolfe on the Beckmann potential, and solving Centralized Social Optimum via Marginal Social Payoff (including the Pigouvian congestion externality $-\gamma (v_j / C_j) m_j P_j$) to quantify the Price of Anarchy ($\text{PoA} = W^{\text{SO}} / W^{\text{UE}}$).
- **Where we use it:** `src/routing/frank_wolfe.py`, `src/simulation/model.py`, `scripts/benchmark_phase6b.py`.

### Simulator–Planner Misspecification (Non-Circular Evaluation)
- **What it is:** Decoupling unobserved "Real World" clearing parameters (stochastic capacity shocks, heterogeneous noisy demand elasticities $\gamma_{j,t}$, price shocks, and observation noise) from the optimizer's static estimated parameters.
- **Where we use it:** `src/simulation/model.py`, `scripts/benchmark_phase6b.py`.

### Multi-Origin Variational Inequality (VI) & Spectral Hypomonotonicity Bound
- **What it is:** Asymmetric multi-origin equilibrium formulation $\langle F(X^*), X - X^* \rangle \ge 0$ solved via Gauss-Seidel origin-block Pairwise Frank-Wolfe, together with the exact symmetric Jacobian minimum eigenvalue $\lambda_{\min}(\frac{J_j + J_j^\top}{2}) = \frac{O\kappa_j\bar{m}_j}{2}(1 - \sqrt{1 + \mathrm{CV}_j^2}) \le 0$ characterizing when origin-specific spoilage breaks potential symmetry.
- **Where we use it:** `src/routing/multi_origin_frank_wolfe.py`, `docs/THEOREMS_PHASE_6C.md`, `scripts/benchmark_phase6c.py`.

### Weighted-Median Byzantine Breakdown Point ($\alpha_i \le 0.5$)
- **What it is:** Exact graph-theoretic corruption threshold showing Pass-1 weighted median immunity holds whenever a node's corrupted neighbor weight fraction satisfies $\alpha_i \le 0.5$ (inducing exact zero-contamination Pass-2 recovery and a sharp phase transition above $0.5$).
- **Where we use it:** `src/routing/adversarial_defense.py`, `docs/THEOREMS_PHASE_6C.md`, `scripts/benchmark_phase6c.py`.

### Prospect-Theoretic Adaptive Trust & Phase Boundary ($q^*(\lambda)$)
- **What it is:** Dynamic compliance evolution driven by EWMA Kahneman–Tversky Prospect Theory value ($-\lambda L^{0.88}$ vs. $G^{0.88}$) and `home_mandi` fallback upon abandonment, governed by the critical precision threshold $q^*(\lambda) = \frac{\lambda(\ell/g)^{0.88}}{1 + \lambda(\ell/g)^{0.88}}$.
- **Where we use it:** `src/simulation/model.py`, `src/simulation/agents.py`, `docs/THEOREMS_PHASE_6C.md`, `scripts/benchmark_phase6c.py`.

### Literature Parameter Provenance & Price-Flexibility Mapping ($\gamma$ vs. $\varepsilon_d$)
- **What it is:** Formal distinction between inverse log-price flexibility with respect to availability-to-usage ratio ($\partial \ln P / \partial \ln \text{AVU} = -0.721$ from RBI TOP ARDL Table 6) and uncompensated consumer quantity demand elasticity ($\varepsilon_d = -0.515$ FCDS / $-0.917$ QUAIDS from Kumar et al. 2011), paired with NABCONS (2022) market-level vs. farm-operation horticultural loss decomposition (`3.25%` vs. `8.37%`).
- **Where we use it:** `docs/PARAMETER_PROVENANCE.md`, `docs/references.bib`, `src/routing/payoff_functions.py`.

### Automated Booktabs LaTeX Serialization & Multi-Panel Publication Figures
- **What it is:** Reproducible artifact pipeline generating 300-DPI multi-panel figures (`08`–`12`, including live $\pm 1\sigma$ multi-seed misspecification envelopes) and `booktabs` LaTeX tables directly from verified JSON benchmark payloads without manual transcription.
- **Where we use it:** `src/visualization/paper_figures.py`, `src/visualization/latex_tables.py`, `scripts/generate_phase6d_artifacts.py`, `docs/tables/phase6_latex_tables.tex`.

---

## 3. Economic Theories

### Performative Prediction & Cobweb Sawtooth Dynamics
- **What it is:** Reflexive distribution shift where deterministic "best mandi" advice induces 2-day cobweb boom-and-bust price oscillations across markets.
- **Where we use it:** `src/simulation/model.py` and `web/src/services/mesaSimulationEngine.ts`.

### Wardrop User Equilibrium
- **What it is:** Mixed-strategy equilibrium where no farmer can unilaterally improve net realized profit by switching routes.
- **Where we use it:** `src/routing/frank_wolfe.py`, `src/routing/multi_origin_frank_wolfe.py`, `web/src/services/frankWolfeSolver.ts`.

### Prospect Theory (Loss Aversion, $\lambda = 2.25$)
- **What it is:** Kahneman & Tversky's asymmetric value weighting ($-\lambda L^{0.88}$) penalizing downside crash risk in routing decisions.
- **Where we use it:** `src/simulation/agents.py` and `web/src/services/mesaSimulationEngine.ts`.

### Piecewise-Exponential Inverse Demand Function
- **What it is:** Congestion price-clearing model $P_j(V_j) = P_0 \exp(-\gamma \max(0, V_j/C_j - 1))$ with $\gamma = 0.721$ calibrated from RBI tomato ARDL elasticity benchmarks (distinguishing demand elasticity $\varepsilon_d$ from exponential congestion sensitivity $\gamma$).
- **Where we use it:** `src/routing/payoff_functions.py` and `web/src/services/frankWolfeSolver.ts`.

### Two-Pass Spatial Consensus Anomaly Detection (Cartel Defense)
- **What it is:** Pass 1 isolates price manipulators using a robust weighted median (50% breakdown point); Pass 2 recomputes neighbor consensus excluding flagged nodes before clamping spoofed prices.
- **Where we use it:** `src/routing/adversarial_defense.py`, `web/src/services/cartelDetector.ts`.

### Diesel Fuel Bifurcation Tipping Point ($D^*$) & Price Dispersion Index (PDI)
- **What it is:** Parametric sweep identifying $D^* = \text{INR } 110/\text{L}$ where long-haul arbitrage collapses into local lock-in, and regional $\text{PDI} = \sigma / \mu$ measuring macroeconomic spatial integration.
- **Where we use it:** `scripts/test_adversarial_and_diesel_stress.py`, `src/simulation/metrics.py`, `web/src/components/sections/Step5StressTestingSection.tsx`.

---

## 4. Phase 7 Live Data Pipeline & Future Phase 8 Stack

*Phase 7.1–7.2 ingestion, entity resolution, coordinate hygiene, and sanitization modules are implemented and unit-tested; Phase 8 (farmer PWA) remains prospective per [`docs/PHASE_7_LIVE_DATA_AND_FARMER_PORTAL_PLAN.md`](PHASE_7_LIVE_DATA_AND_FARMER_PORTAL_PLAN.md).*

### Sanctioned Live & Historical Mandi APIs (`data.gov.in` OGD & CEDA Ashoka) vs. AGMARKNET 2.0 Gate
- **What it is:** Verified CAPTCHA-free REST adapters: `data.gov.in` resource `35985678-0d79-46b4-9ed6-6f13308a1d24` (`83.79M+` live variety-wise daily **prices** through `2026-12-17/18`, no arrival quantities) and CEDA Ashoka `api.ceda.ashoka.edu.in/v1/agmarknet/{prices,quantities}` (split-grain historical **prices + arrivals**, `2005-01` → `2025-10-30`). Direct `api.agmarknet.gov.in/v1` reports require `TOKEN_OR_CAPTCHA_REQUIRED` and break `agmarknet==0.2.2`.
- **Where used:** `src/data/providers/` (`datagov_provider.py`, `ceda_provider.py`, `agmarknet_token_provider.py`), `scripts/sync_live_data.py`.

### Medallion Architecture, Split-Grain Fact Modeling & Quarantine Table
- **What it is:** Bronze (immutable SHA-256 raw JSON archive under `data/raw/`) → Silver (separate `market_prices_daily` at variety grain and `market_arrivals_daily` at commodity grain to prevent multi-variety `SUM(arrival_quantity)` double-counting, plus `quarantine_records` for rejected/flagged rows) → Gold (`gold_mandi_commodity_daily` view with explicit `price_observed` / `volume_observed` masks and source-rank deduplication).
- **Where used:** `db_init/04_live_pipeline_schema.sql`, `src/data/sanitizer.py`, `scripts/sync_live_data.py`.

### Scoped Canonical Entity Resolution (`rapidfuzz`) & 6-Tier Coordinate Hygiene (`shapely`)
- **What it is:** Deterministic state/district alias mapping (`Keralam`, `Chattisgarh`, `NCT of Delhi`, `Ahilyanagar`, `Chittor`, `Banaskanth`) paired with parenthetical-preserving normalization and intra-district `rapidfuzz` matching guarded by `top1 - top2 >= 10` margin checks; plus coordinate auto-repair (swapped `(lat, lon)`, packed `DDMMSS.ss`), duplicate-centroid cluster quarantine (`cluster_size >= 3`), OSM Nominatim fallback, and `shapely` State-polygon containment validation (**`1,466 / 1,466` (`100%`) validated** in `canonical_market_coords_v2.parquet`).
- **Where used:** `src/data/entity_resolution.py`, `src/data/coord_registry.py`, `scripts/build_canonical_registry.py`, `scripts/geocode_review_queue.py`, `scripts/migrate_local_archives_to_silver.py`, `scripts/backfill_datagov.py`, `scripts/load_silver_to_timescaledb.py`.

### Volume Modality Dropout, Causal Local Relative Deviation & Phase-Shifted Striding (`ST_GNN v3`)
- **What it is:** 7-channel split-masked input representation (`log_p`, `log_v`, `price_obs`, `vol_obs`, `sin_doy`, `cos_doy`, `local_rel_dev = clip((P_t - SMA_14(t))/SMA_14(t), -2, 2)`) trained with `p=0.25` random volume-channel masking so one model serves both full-channel historical data and price-only live `data.gov.in` feeds (`98.6–98.8%` AP retained), paired with epoch-rotated stride (`phase = (ep-1) % stride`) sweeping all `1,441` windows every `4` epochs (`4×` faster CPU training).
- **Where used:** `src/data/apmc_dataset_v3.py`, `scripts/build_graph_v3.py`, `scripts/train_v3.py`, `data/processed/st_gnn_v3_meta.json`, `docs/PHASE_7_3B_ST_GNN_V3_SUMMARY.md`.

### Probability Calibration (`T+b`) vs. Decision-Focused Risk Penalty Coupling & Multi-Seed Variance
- **What it is:** Empirical separation between *probability quality* (minimizing NLL/ECE via negative class-bias logits `b_crash, b_spike < 0` for honest rare-event risk display) and *decision payoff* (where those same negative biases shrink CVaR downside penalties inside `ClosedLoopForecastCoupler`, allowing lightly tilted uncalibrated posteriors to edge calibrated ones in `15/16` routing regimes). Paired with multi-seed variance reporting (`mean ± std`) and matched-backbone no-graph ablation (`TemporalCausalTCN`).
- **Where used:** `scripts/benchmark_v3_ablation_and_seeds.py`, `scripts/benchmark_v3_xai_and_closed_loop.py`, `docs/PHASE_7_4A_V3_CORE_VALIDATION.md`.

### FastAPI Serving Layer, Seasonal Capacity Priors & Slot-Protected Advisories (`Phase 7.4B`)
- **What it is:** Stateless Pydantic v2 serving layer running all 4 `ST_GNN v3` checkpoints on **PyTorch Eager CPU** (`38.79–55.95 ms` warm) with `1.41 s` startup via offline-cached 35-day serving snapshots and month-matched `2021–May 2026` median capacity priors (`capacity_mode="seasonal_prior"` when live arrivals are absent). Exposes strict deterministic routing (`MultiOriginRouter` + `CartelAnomalyDetector` + `BayesianExogenousGate`, `4.41 ms` solve / `8.79 ms` HTTP) and **slot-protected advisory payloads** separating verified numbers (`AdvisorySlots`) from natural-language prose so future Phase 8 translation (`IndicTrans2`) never hallucinates prices or splits.
- **Where used:** `src/api/` (`schemas.py`, `model_store.py`, `service.py`, `app.py`), `scripts/build_serving_priors.py`, `scripts/test_phase7_4b_api.py`.

### Zero-Leakage Prospective Forecast Audit Log & Population Stability Index (PSI) Drift (`Phase 7.4C`)
- **What it is:** Immutable daily prediction log (`ON CONFLICT DO NOTHING` in TimescaleDB + partitioned Parquet) freezing `sma_14_inr_q`, logits, and calibrated probabilities at issuance time (`target_date = forecast_date + 7`), auto-scored 7 real days later with tie-safe step-function `AP`, `ECE`, `CrashECE`, `Brier`, and quantile-binned **Population Stability Index** ($\text{PSI} = \sum_b (q_b - p_b)\ln(q_b/p_b)$; `<0.10` OK, `0.10–0.25` moderate, `≥0.25` significant drift).
- **Where used:** `db_init/06_forecast_audit_log.sql`, `src/monitoring/` (`drift.py`, `audit_store.py`), `scripts/daily_pipeline_7_4c.py`, `scripts/test_phase7_4c.py`, `data/reports/prospective_scorecard.json`.

### BHASHINI & AI4Bharat (`IndicConformer`, `IndicTrans2`, `Indic-TTS`)
- **What it is:** India's open Digital Public Good multilingual speech/translation stack covering all 22 constitutionally scheduled Indian languages (`ASR → NMT → TTS`), paired with slot-protected deterministic templating so numeric prices and Wardrop allocations are never hallucinated by an LLM.
- **Where planned:** Accessible mobile-first farmer PWA (`farmer-web/`, Phase 8).
