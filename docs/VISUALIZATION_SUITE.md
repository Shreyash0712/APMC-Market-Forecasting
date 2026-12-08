# Visual Analytics Suite: Simulation, Multi-Origin Equilibrium & Stress Testing

This document details the live-computed visual suite and React 19 interactive web portal for the APMC Market Forecasting and Game-Theoretic Routing platform.

---

## 1. Generated Visual Assets (`docs/visuals/` & `web/public/visuals/`)

All static figures are computed live from the underlying Mesa simulation, Pairwise Frank-Wolfe solvers, and v2 ST-GNN attention weights at **300 DPI** in `docs/visuals/`, with all PNGs automatically synced to `web/public/visuals/`, alongside standalone interactive **Plotly HTML** charts in `docs/visuals/`.

| Asset | Type | Source Engine | Verified Highlight |
| :--- | :--- | :--- | :--- |
| **`01_simulation_herding_vs_wardrop.png`** / `.html` | 4-Panel Plot | `APMCMesaModel` (`1,000` agents, `30` days, `seed=42`) | **-79.50% PDI Reduction** (`0.7858 -> 0.1611`); profit `-INR 892 -> +INR 10,835`. |
| **`02_compliance_trust_spectrum.png`** | Dual-Axis Bar | `run_trust_benchmark()` (`800` agents, `25` days) | PDI drops `0.7420 -> 0.1466` (`-80.24%`); profit rises `INR 690 -> INR 17,785/day`. |
| **`03_flood_disruption_rerouting.png`** | Comparative Bar | `run_trust_benchmark()` Flood Stress Test | **+7.83% Farmer Profit Protected** (`INR 14,129 -> INR 15,235/day`). |
| **`04_multi_origin_dispatch_equilibrium.png`** / `.html` | 4-Panel + Sankey | `MultiOriginRouter` (`2,700t`, `3` origins -> `4` mandis) | Vashi recovery **+197.3%**; Regional PDI drops **78.71%** (`0.3637 -> 0.0774`). |
| **`05_adversarial_cartel_defense.png`** | Dual-Panel Bar | `GameTheoreticRouter` + `CartelAnomalyDetector` | Two-pass defense flags `+70.2%` anomaly; shields Pune clearing at `INR 25,000/t` vs `-30.3%` crash. |
| **`06_diesel_bifurcation_phase_transition.png`** / `.html` | Phase Diagram | `GameTheoreticRouter` sweep (`4.0 km/L`, $\gamma \in [0.40, 0.721, 1.20]$) | Identifies **$D^* = \text{INR } 110/\text{L}$** lock-in threshold and surge safety valve. |
| **`07_spatial_mandi_network.png`** | 2D Graph Map | `ST_GNN` (`v2`) + `market_spatial_graph_v2.pt` | Plots 18 active Maharashtra hubs with real `GATv2Conv` attention weights and crash probabilities. |
| **`08_forecasting_baselines_calibration.png`** | 4-Panel Paper Fig | `phase6a_benchmark_results.json` | 10-model PR-AUC benchmark, Emergent vs Ongoing regimes, `-80.1%` Crash ECE calibration, spatial tertiles. |
| **`09_equilibrium_herding_poa.png`** | 4-Panel Paper Fig | `phase6b_benchmark_results.json` | Closed-loop dispatch (`68` episodes), PFW vs `2/(k+2)` FW, PoA (`1.08–1.32`), Mesa baseline comparison. |
| **`10_misspecification_mesa_trajectories.png`** | 4-Panel Paper Fig | Live `APMCMesaModel` (`5` seeds $\times$ `30`d) | Daily PDI & profit $\pm 1\sigma$ trajectories under Oracle vs Severe Misspecification (`+65.4%` profit, `-65.4%` PDI). |
| **`11_cartel_collusion_breakdown.png`** | 4-Panel Paper Fig | `phase6c_benchmark_results.json` | `10%–60%` collusion sweep across controlled & Maharashtra subgraphs; verifies Theorem 2 $\alpha_c \le 0.50$ cutoff. |
| **`12_prospect_rbi_sensitivity_heatmaps.png`** | 4-Panel Paper Fig | `phase6c_benchmark_results.json` | $(\lambda, q)$ compliance/PDI heatmaps with exact $q^*(\lambda)$ boundary (`100%` match) + RBI/NABCONS $(\gamma,\delta)$ PoA surface. |

---

## 2. Interactive Research Web Portal (React 19 + TypeScript)

The interactive single-page web application lives in `web/` and launches via [`scripts/launch_web_portal.py`](../scripts/launch_web_portal.py).

- **Framework & Tooling:** React 19, TypeScript 6, Vite 8, Oxlint, and pnpm.
- **Client-Side Mathematical Engines (`web/src/services/`):**
  - `frankWolfeSolver.ts`: Exact Golden-Section single-origin & 1D directional-VI multi-origin Frank-Wolfe solvers.
  - `mesaSimulationEngine.ts`: Seeded ABM with heterogeneous agent volumes, Bernoulli adherence, and Prospect Theory ($\lambda = 2.25$).
  - `cartelDetector.ts`: Two-pass outlier-masked Gaussian spatial consensus & clearing price simulator.
  - `bayesianGate.ts`: Live log-odds Bayesian disruption updater.
- **Mathematical Typography:** Synchronous LaTeX rendering via KaTeX (`MathBlock.tsx`).

### Running the Web Portal
```bash
pnpm --dir web install
uv run python scripts/launch_web_portal.py
# or:
pnpm --dir web dev
```

---

## 3. Regenerating All Visuals & Paper Tables
```bash
# Regenerate all 12 static figures + interactive HTML (and sync PNGs to web/public/visuals/)
uv run python scripts/generate_all_visuals.py

# Or regenerate only Phase 6D paper figures (08-12) and booktabs LaTeX tables
uv run python scripts/generate_phase6d_artifacts.py
```
