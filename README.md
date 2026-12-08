# APMC Market Forecasting & Game-Theoretic Routing

An operations research and machine learning platform designed to forecast agricultural price volatility and prevent the **Herding Dilemma** (Performative Prediction) using **Pairwise Frank-Wolfe** convex optimization, **Mesa Agent-Based Modeling**, and **Neuro-Symbolic Explainability**.

## The Problem: The Performative Prediction Paradox
If an AI simply broadcasts that "Tomatoes will be profitable in Pune tomorrow," thousands of farmers simultaneously divert trucks to Pune. That uncoordinated supply glut mathematically guarantees the local clearing price will crash, invalidating the forecast and destroying farmer margins.

## Architecture Overview
```mermaid
flowchart LR
    A["TimescaleDB / PostGIS"] --> B["Canonical Spatial Graph (W_ij)"]
    B --> C["ST-GNN v2 (Causal TCN + GATv2)"]
    C -->|Volatility Forecast| D["Pairwise Frank-Wolfe Optimizer"]
    D -->|Wardrop Equilibrium| E["Farmer Routing Engine"]
    C -.->|Attention & Saliency| F["Neuro-Symbolic Explainer"]
    G["Tavily Real-Time Context"] --> F
    F --> H["Grounded Advisories (Groq / Fallback)"]
    G -.->|Disruption Signals| I["Bayesian Log-Odds Gate"]
    I -.-> D
```

---

## Verified Project Milestones & Metrics

### Phase 1: Spatio-Temporal GNN (`v2` Leak-Free Pipeline)
- **Canonical Graph (`build_graph.py`):** Disambiguated `(state, district, market)` nodes (`1,054` canonical nodes, `16,805` top-16 Gaussian highway edges in `market_spatial_graph_v2.pt`).
- **Leak-Free Dataset (`apmc_dataset.py`):** Contiguous daily panels, train-only $\log(1+x)$ normalization, and `IGNORE_INDEX = -100` target masking (eliminating missing-data zero-price Crash artifacts).
- **Performance:** Embargoed held-out Test Crash PR-AUC = **0.2663** (Spike PR-AUC = **0.4422**; >2x improvement over v1's real-node `0.1308` PR-AUC), executing CPU forward passes in **38.06–46.55 ms** (`< 50 ms` target).

### Phase 2: Game-Theoretic Routing Engine
- **Pairwise Frank-Wolfe (`frank_wolfe.py`):** Exact 1D scalar root-finding on the concave Beckmann potential with anticipatory background rogue buffering (`background_volumes`).
- **Empirical Realism (`payoff_functions.py`):** RBI-calibrated congestion sensitivity ($\gamma = 0.721$), bounded transit spoilage (`0.001/hr`), diesel freight (`90.0 INR/L`, `15.0 km/L`), and PostgreSQL statutory taxes (`2.0%` Maharashtra fallback).
- **Performance:** Converges single-origin Wardrop equilibrium (`68.45% / 31.55%`, spread `INR 1.48/t`) in **4.15 ms**.

### Phase 3: Agent-Based Simulation (Mesa 3.5)
- **Behavioral Realism:** `1,000` autonomous `FarmerAgent`s over `30` days (`seed=42`) with Kahneman-Tversky Prospect Theory ($\lambda = 2.25$).
- **Result (`run_simulation.py`):** PDI collapses from **0.7858** to **0.1611** (**-79.50% volatility reduction**), turning mean daily farmer profit from **-INR 891.63** to **+INR 10,834.55**.

### Phase 4: Neuro-Symbolic Explainability & Disruption Overrides
- **XAI Fidelity (`test_fidelity.py`):** `Fidelity- (Sufficiency) = 0.0459` (**PASSED** `< 0.30`), `Fidelity+ (Comprehensiveness) = +0.1566` (**MODERATE** vs `> 0.20`).
- **Compliance Trust Spectrum (`test_trust_simulation.py`, 800 farmers, 25-day mean):** PDI drops from **0.7420** (0% herding) to **0.1466** (100% equilibrium, **-80.24% collapse**); peak mean profit **INR 17,785.28/day** at 85% explainable trust.
- **Flood Disruption Shield:** Protects farmer mean profit by **+7.83%** (`INR 14,128.50 -> INR 15,234.86`) during highway floods.
- **Bayesian Log-Odds Gate (`exogenous_gate.py`):** Overrules false `Crash (85.0%)` priors to `Spike (95.7%)` under severe monsoon floods and `Spike (95.5%)` under transport strikes.

### Phase 5: ONNX Portability, Multi-Origin Routing & Adversarial Defense
- **Zero-Loss ONNX Export (`st_gnn_v2.onnx`):** Max `B=1` logit discrepancy **`7.2e-7`**, `B=2` equivariance **`5.96e-8`**, **`0 / 1,054`** prediction mismatches.
- **Multi-Origin Coordination (`multi_origin_router.py`):** Solves `2,700t` across Nashik, Sangli, and Satara in **45.64 ms** (`< 50 ms`), cutting Vashi overload from `288.2%` (`INR 7,725.79`) to `137.0%` (`INR 22,967.98`) and collapsing regional PDI by **78.71%** (`0.3637 -> 0.0774`).
- **Two-Pass Cartel Defense (`adversarial_defense.py`):** Flags `+60%` Pune bait (`+70.2%` divergence), preventing a **-30.3%** crash (`INR 17,433.19 -> INR 25,000.00`). Sweeping diesel tariffs identifies **$D^* = \text{INR } 110/\text{L}$** lock-in.

---

## Quick Start

### 1. Requirements
- **Python 3.12+** with [uv](https://github.com/astral-sh/uv)
- **Node.js 22+ & pnpm** (for the React 19 web portal)
- **PostgreSQL 15+** with **TimescaleDB** & **PostGIS** (optional; all routing/simulation benchmarks run offline with deterministic fallbacks)

### 2. Environment & Installation
```bash
cp .env.example .env
uv venv
.\.venv\Scripts\activate
pnpm --dir web install
```

### 3. Running Pipelines & Verification Suites
```bash
# Web Portal
uv run python scripts/launch_web_portal.py

# Live Publication Visuals (syncs PNGs to web/public/visuals/)
uv run python scripts/generate_all_visuals.py

# Phase 1-5 Benchmarks & Tests
uv run python scripts/test_st_gnn.py
uv run python scripts/export_to_onnx.py
uv run python scripts/test_routing.py
uv run python scripts/run_simulation.py
uv run python scripts/test_explainability.py
uv run python scripts/run_all_benchmarks.py
uv run python scripts/test_multi_origin_routing.py
uv run python scripts/test_adversarial_and_diesel_stress.py
```

---

## Documentation
- [docs/VISUALIZATION_SUITE.md](docs/VISUALIZATION_SUITE.md)
- [docs/KNOWLEDGE_CHART.md](docs/KNOWLEDGE_CHART.md)
- [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)
- [docs/PROJECT.md](docs/PROJECT.md)
- [docs/PLAN.md](docs/PLAN.md)
- [docs/PHASE_1_SUMMARY.md](docs/PHASE_1_SUMMARY.md)
- [docs/PHASE_2_SUMMARY.md](docs/PHASE_2_SUMMARY.md)
- [docs/PHASE_3_SUMMARY.md](docs/PHASE_3_SUMMARY.md)
- [docs/PHASE_4_SUMMARY.md](docs/PHASE_4_SUMMARY.md)
- [docs/PHASE_5_SUMMARY.md](docs/PHASE_5_SUMMARY.md)
