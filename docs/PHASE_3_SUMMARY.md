# Phase 3: Agent-Based Simulation (Mesa)

This document summarizes the architecture and verified macroeconomic results of Phase 3 using Mesa 3.5.1.

## 1. Simulation Architecture
- **[src/simulation/agents.py](../src/simulation/agents.py):** Defines `FarmerAgent`. In `Baseline`, agents herd toward yesterday's highest nominal price. In `Intervention`, compliant agents draw from the Wardrop probability vector modulated by **Kahneman-Tversky Prospect Theory loss aversion** ($\lambda = 2.25$) against each mandi's rolling downside crash risk, while non-compliant (`1 - compliance_rate`) rogue agents herd.
- **[src/simulation/model.py](../src/simulation/model.py):** Defines `APMCMesaModel` with deterministic Mesa RNG (`rng=seed`), heterogeneous per-agent harvest loads (`1.0–5.0` tonnes, ~3,000t/day total across 1,000 agents against `[500, 300, 200]`t regional capacities), pre-congestion `baseline_price` routing queries (preventing double inverse-demand decay), `DataCollector`, and native support for `compliance_rate` and `flood_active` / `disruption_aware` regimes.
- **[src/simulation/metrics.py](../src/simulation/metrics.py):** Implements `compute_price_dispersion_index` ($\text{CV} = \sigma / \mu$) and `compute_avg_farmer_profit`.

## 2. Experimental Design ([scripts/run_simulation.py](../scripts/run_simulation.py))
Both regimes execute deterministically (`seed=42`, `num_agents=1000`, `days=30`, `state="Maharashtra"`) with identical harvest endowments:
1. **Baseline (Herding):** Uncoordinated farmers chase yesterday's highest clearing price, creating 2-day cobweb boom-and-bust oscillations between Markets A and B while starving Market C.
2. **Intervention (Wardrop + Prospect Theory):** `GameTheoreticRouter` allocates across `[Market A, Market B, Market C]` using pre-congestion baseline prices, balancing marginal payoffs across all three terminals (note that with ~3,000t regional supply vs 1,000t total regional capacity, every mandi operates above baseline capacity, but Wardrop equalizes congestion across all three rather than collapsing one market at a time).

## 3. Verified Efficacy Metrics (30-Day Deterministic Run, `seed=42`)

| Metric | Baseline (Herding) | Intervention (Wardrop + Prospect Theory) | Impact |
| :--- | :--- | :--- | :--- |
| **Market A Avg Price** | INR 12,845.42 | INR 4,900.06 | Balanced clearing |
| **Market B Avg Price** | INR 7,511.71 | INR 3,883.98 | Crash oscillations eliminated |
| **Market C Avg Price** | INR 10,000.00 (0t starved) | INR 3,512.04 | Absorbs regional overflow |
| **Price Dispersion Index (PDI)** | **0.7858** | **0.1611** | **-79.50% Volatility Collapse** |
| **Avg Daily Farmer Profit** | **-INR 891.63** | **+INR 10,834.55** | **Turns severe loss into strong profit** |
