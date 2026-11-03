# Visual Analytics Suite: Simulation, Multi-Origin Equilibrium & Stress Testing

This document details the visual suite developed for the APMC Market Forecasting and Game-Theoretic Routing platform. It bridges theoretical operations research with publication-grade empirical visuals, interactive HTML dashboards, and a high-performance React 19 Single-Page Research Web Portal.

---

## 1. Quick Overview: Generated Visual Assets

All static visual artifacts are exported at **300 DPI** in `docs/visuals/`, alongside standalone interactive **Plotly HTML** figures.

| Asset | Type | Description | Key Metric / Insight |
| :--- | :--- | :--- | :--- |
| **`01_simulation_herding_vs_wardrop.png`** / `.html` | 4-Panel Plot | 30-Day ABM price dynamics, PDI volatility trajectory, daily arrival volume vs capacity, and farmer daily profits. | **-56.3% Volatility Reduction**; Eliminates negative distress dumpings. |
| **`02_compliance_trust_spectrum.png`** | Dual-Axis Bar | Farmer adherence trust spectrum (0% Herding, 35% Black-Box AI, 85% Explainable AI, 100% Equilibrium). | Farmer income surges from -INR 2,338 to **+INR 8,692/day** under explainability. |
| **`03_flood_disruption_rerouting.png`** | Comparative Bar | Naive vs Disruption-Aware routing during catastrophic highway floods (July 2023 case). | **+53.67% Farmer Profit Protected** by dynamic impedance routing. |
| **`04_multi_origin_dispatch_equilibrium.png`** / `.html` | 4-Panel + Sankey | Joint Beckmann Multi-Origin Routing: Nashik, Sangli, and Satara dispatching 2,700t across 4 mandis. | Vashi clearing price recovered by **+203.8%**; Regional PDI collapses by **77.49%** in 7.35ms. |
| **`05_adversarial_cartel_defense.png`** | Dual-Panel Bar | Cartel price spoofing (+60% pump at Pune APMC) vs Spatial Neighbor Consensus Defense. | Cartel trap neutralized; Prevents **-30.3% post-arrival crash**. |
| **`06_diesel_bifurcation_phase_transition.png`** / `.html` | Phase Diagram | Parametric diesel fuel tariff sweep (INR 70 to 150/L) across demand elasticities ($\gamma \in [0.4, 0.721, 1.2]$). | Identifies critical tipping point **$D^* = \text{INR } 110/\text{L}$** for localized lock-in. |
| **`07_spatial_mandi_network.png`** | 2D Graph Map | Maharashtra APMC spatial highway topology, physical distances, mandi capacities, and GATv2 attention weights ($\alpha_{ij}$). | Visualizes price shock contagion corridors across Maharashtra. |

---

## 2. Interactive Research Web Portal (React 19 + TypeScript)

A full-featured live web application has been provided in `web/` and can be launched via `scripts/launch_web_portal.py`.

### Architecture & Design System:
- **Framework & Tooling:** Powered by React 19, TypeScript, Vite 8, and pnpm.
- **Client-Side Optimization Solvers:** Implements in-browser Frank-Wolfe Wardrop equilibrium calculations (`frankWolfeSolver.ts`) and macroeconomic Mesa simulation engines (`mesaSimulationEngine.ts`) with sub-millisecond recalculation latency.
- **Mathematical Typography:** Seamless LaTeX rendering via Khan Academy's KaTeX (`MathBlock.tsx`) with zero layout shift.
- **Modern Dark & Light Aesthetics:** Clean Inter typography, responsive card layouts, and semantic status indicators:
  - Green (`#34D399`): Optimal equilibrium, protected margins, pass states.
  - Red (`#F87171`): Market crash, uncoordinated herding, cartel anomaly.
  - Amber (`#FBBF24`): Sub-optimal compliance, diesel lock-in regime.
- **Interactive Visualizers:** Interactive parameter sliders, scenario selectors, and real-time comparative charts.

### How to Run:
Using the launcher script:
```bash
uv run python scripts/launch_web_portal.py
```
Or directly from the web directory using pnpm:
```bash
cd web
pnpm dev
```

### Web Portal Modules:
1. **Interactive Simulation Explorer:** Adjust farmer population (100–1,500), simulation duration, and compliance trust rates with real-time browser-based Mesa dynamics.
2. **Multi-Origin Spatial Arbitrage:** Interactive sliders for harvest supply (Nashik, Sangli, Satara) and destination capacities with instant Frank-Wolfe convergence.
3. **Adversarial Cartel & Disruption Shield:** Interactive inspection of cartel price spoofing, spatial neighbor consensus defense, and highway flood rerouting.
4. **Mathematical Theory & KaTeX Formulations:** Complete academic formulation of Performative Prediction, Inverse Demand Elasticity, and the Joint Beckmann Congestion integral.

---

## 3. How to Regenerate All Visuals

To re-run the underlying models and refresh all PNG and HTML visual assets, run:

```bash
uv run python scripts/generate_all_visuals.py
```
Total generation pipeline runs in **~25–30 seconds**.
