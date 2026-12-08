# Phase 6D Summary: Literature Parameter Provenance & Consolidated Benchmark Artifacts

This document summarizes the verified Phase 6D deliverables, completing primary-literature parameter provenance, 300-DPI multi-panel paper figures (`08`–`12`), consolidated `booktabs` LaTeX tables, and documentation synchronization prior to Phase 6E manuscript writing.

**Artifacts Created / Extended (Serialized, Non-Destructive):**
- [`docs/PARAMETER_PROVENANCE.md`](PARAMETER_PROVENANCE.md): Complete provenance matrix tracing every economic, behavioral, statutory, and ML parameter in the codebase to primary studies in `Research Papers/` or reproducible calibration/training scripts.
- [`docs/references.bib`](references.bib): Clean BibTeX bibliography covering RBI TOP (Roy et al., 2024), NABCONS (2022), Kumar et al. (2011), Motkuri (2020), Tversky & Kahneman (1992), Lacoste-Julien & Jaggi (2015), and Brody et al. (2022).
- [`src/visualization/paper_figures.py`](../src/visualization/paper_figures.py): Multi-panel 300-DPI publication visualizer (`PaperFigureVisualizer`) generating Figures `08`–`12` directly from verified Phase 6A–6C JSON payloads and live 5-seed Mesa misspecification trajectories.
- [`src/visualization/latex_tables.py`](../src/visualization/latex_tables.py) & [`docs/tables/phase6_latex_tables.tex`](tables/phase6_latex_tables.tex): Automated `booktabs` LaTeX table generator producing 6 camera-ready tables (`tab:parameter_provenance`, `tab:forecasting_baselines`, `tab:spatial_ablation`, `tab:closed_loop_poa`, `tab:mesa_misspecification`, `tab:collusion_and_latency`).
- [`scripts/generate_phase6d_artifacts.py`](../scripts/generate_phase6d_artifacts.py) & [`scripts/generate_all_visuals.py`](../scripts/generate_all_visuals.py): Reproducible generation & `web/public/visuals/` sync pipeline.

---

## 1. Primary Literature Audit (`Research Papers/`)

1. **RBI TOP Working Paper (`tomato, onion and potato.pdf`, Roy et al., Oct 2024, WPS (DEPR): 08/2024):**
   - **Table 6 (p. 38):** `ARDL(2,2,0,0)` long-run coefficient on `Log AVU` for Tomato CPI is **`-0.721**`** (SE `0.364`, $p<0.05$, $N=112$, Jul 2012–Jun 2022).
   - **Provenance Distinction:** `-0.721` is an *inverse price flexibility* ($\partial \ln \text{CPI}/\partial \ln \text{AVU}$) rather than a consumer quantity demand elasticity. In `payoff_functions.py`, $P_j(V_j) = P_{0,j}\exp(-\gamma \max(0, V_j/C_j - 1))$ yields right-derivative $\partial \ln P_j / \partial \ln(V_j/C_j)\big|_{1^+} = -\gamma = -0.721$, matching RBI's local flexibility at capacity saturation.
   - **Value-Chain & Fees (pp. 21–26, Chart 18):** Tomato farmer share = `33.5%` (trader markup `21.3%`, wholesaler `16.1%`, retailer `29.1%`); empirical loading/unloading = `INR 9.02/q` (`~INR 500` for a 5.5t load); CIPHET (2015) tomato storage/channel loss = `3.03%` (`~12%` total, p. 33).
2. **NABCONS Post-Harvest Losses Study (`NABCONS Post Harvest Losses Study.pdf`, NABCONS/MoFPI 2022, PIB Release ID 2151371):**
   - **Annexure-II, Table 2 (p. 9):** Tomato post-harvest loss decomposes into **`8.37%` farm-operation loss** and **`3.25%` market-level loss** (`11.62%` combined).
   - **Code Alignment:** `SPOILAGE_RATE_PER_HOUR = 0.001` (`0.1%/hr` at `40 km/h`) produces `1.0%–3.0%` transit shrinkage over `400–1,200 km` interstate corridors (`0.23%–0.98%` over `90–390 km` regional corridors), modeling post-farm market transit shrinkage while `8.37%` farm losses occur prior to dispatch.
3. **Kumar et al. (2011) (`1-P-Kumar.pdf` & identical SHA-256 `Estimation_of_Demand_Elasticity_for_Food_Commoditi.pdf`, *Ag. Econ. Research Review*, Vol. 24, pp. 1–14):**
   - **Table 8 (p. 12) & Table 6 (p. 11):** Uncompensated own-price demand elasticity for Indian vegetables is **`-0.515`** (FCDS, All households; `-0.769` very poor to `-0.453` non-poor higher) and **`-0.917`** (QUAIDS, Vegetables & fruits).
4. **Motkuri (2020) (`MPRA_paper_101979.pdf`, MPRA Paper No. 101979, pp. 1–6):**
   - **Tables 5–6 (p. 5):** Documents `7.4%` vegetable price-effect inflation (`2011-12` to `2017-18`), reproduces FCDS vegetable elasticities (`-0.515`), and details intermediary wastage pass-through.

---

## 2. Publication Figures (`08`–`12`) & LaTeX Tables

| Artifact | Content Summary | Source Data |
| :--- | :--- | :--- |
| `08_forecasting_baselines_calibration.png` | 10-model PR-AUC benchmark, Emergent vs Ongoing regimes, `-80.1%` Crash ECE calibration, spatial tertile ablation & Fidelity+ | `phase6a_benchmark_results.json` |
| `09_equilibrium_herding_poa.png` | Real-data closed-loop dispatch (`68` episodes), PFW vs `2/(k+2)` FW, PoA (`1.08–1.32`), Mesa 6-policy comparison | `phase6b_benchmark_results.json` |
| `10_misspecification_mesa_trajectories.png` | Live 5-seed $\times$ 30-day $\times$ 1,000-farmer PDI & profit $\pm 1\sigma$ trajectories (Oracle vs Severe Misspecification) | Live `APMCMesaModel` + `phase6b_benchmark_results.json` |
| `11_cartel_collusion_breakdown.png` | `10%–60%` collusion sweep across controlled & real Maharashtra subgraphs (`1.00 TPR` up to $\alpha_c \le 0.483 < 0.50$) | `phase6c_benchmark_results.json` |
| `12_prospect_rbi_sensitivity_heatmaps.png` | $(\lambda, q)$ compliance/PDI heatmaps with exact $q^*(\lambda)$ boundary (`38/38` match) + $(\gamma, \delta)$ PoA & Mesa dominance | `phase6c_benchmark_results.json` |
| `docs/tables/phase6_latex_tables.tex` | 6 `booktabs` LaTeX tables (`tab:parameter_provenance` through `tab:collusion_and_latency`) | Live Phase 6A–6C JSONs + `PARAMETER_PROVENANCE.md` |
