# Phase 6 Consolidated Summary: Research Upgrades (6A–6E Complete)

This master summary consolidates all verified **Phase 6A–6E** engineering, empirical, theoretical, literature-provenance, and LaTeX manuscript deliverables. All historical `v1`/`v2` weights (`st_gnn_weights_v2.pt`, `st_gnn_v2.onnx`, `market_spatial_graph_v2.pt`) and Phase 1–5 verification suites remain untouched and intact.

| Sub-Phase | Focus & Key Outcome | Status | Summary Reference |
| :--- | :--- | :---: | :--- |
| **Phase 6A** | Forecasting baselines (`10` models), Temp+Bias calibration (`CrashECE -80.1%`), `Causal TCN` spatial ablation | **DONE** | [PHASE_6A_SUMMARY.md](PHASE_6A_SUMMARY.md) |
| **Phase 6B** | Closed-loop coupling (`+INR 122.40/t` vs static PFW), `HerdingApp` & `SocialOptimum` (`PoA 1.08–1.32`), non-circular misspecification | **DONE** | [PHASE_6B_SUMMARY.md](PHASE_6B_SUMMARY.md) |
| **Phase 6C** | Theorems 1–3 proofs & sweeps: VI hypomonotonicity ($\le 1.03\times 10^{-13}$), `10%–60%` cartel breakdown ($\alpha_c \le 0.5$), PT $q^*(\lambda)$ (`38/38`), RBI/NABCONS grid | **DONE** | [PHASE_6C_SUMMARY.md](PHASE_6C_SUMMARY.md) |
| **Phase 6D** | Primary PDF parameter provenance (`Research Papers/`), BibTeX, 5 multi-panel 300-DPI figures (`08`–`12`), 6 `booktabs` LaTeX tables | **DONE** | [PHASE_6D_SUMMARY.md](PHASE_6D_SUMMARY.md) |
| **Phase 6E** | Modular LaTeX manuscript (`docs/paper/main.tex`, 7 section files, 6 table wrappers, 14-entry BibTeX, automated consistency audit) | **DONE** | [PHASE_6E_SUMMARY.md](PHASE_6E_SUMMARY.md) |

---

## Key Consolidated Claims Verified Across Code, JSONs & Literature

1. **Forecasting & Calibration (RQ1):** On `6,233` held-out embargoed Tomato targets (`101/25/17` windows), `ST_GNN v2` achieves peak `Spike AP = 0.4427` (`+0.0257` vs `Causal TCN`) and improves `Crash AP` by `+0.0443` over `Causal TCN` (`0.2229 -> 0.2672`), excelling on **Emergent Spikes** (`0.3165` vs `0.2578` for `7-Day Seasonal Naive`), while validation-fit Temperature + Class-Bias calibration ($T=2.060$, $\mathbf{b}=[0.0, -1.506, -0.854]$) lowers `Crash ECE` by **`-80.1%`** (`0.2448 -> 0.0487`) and improves `BayesianExogenousGate` override sensitivity (`0.8086 -> 0.9997`).
2. **Closing the Loop & Mitigating Herding (RQ2):** Across `68` real Tomato dispatch episodes, Calibrated `ST_GNN v2 + PFW` delivers **`+INR 13,822.53/t`** (`+INR 122.40/t` vs static PFW; `+INR 14,875.77/t` vs greedy `Herding` at `-INR 1,053.24/t`). In Mesa (`1,000` farmers $\times$ `30` days $\times$ `5` seeds), broadcasting prices via `HerdingApp` destroys **`-23.9%`** of `StatusQuo` profit, whereas **Wardrop UE** raises profit **`+67.22%`** (`-85.07%` PDI) under Oracle clearing and **`+65.43%`** (`-65.42%` PDI) under **Severe Misspecification** (`±25%` capacity shocks, heterogeneous noisy elasticities, `±15%` price shocks, `±12%` observation noise).
3. **Theoretical Guarantees & Stress Resilience (RQ3–RQ4):**
   - **Theorem 1 (Multi-Origin VI):** Gauss-Seidel Pairwise FW solves `30` randomized multi-origin VI instances (`mean VI gap 0.003–0.261 INR/t`, `84.8–122.7 ms`), matching the exact symmetric-Jacobian hypomonotonicity spectral bound within `1.03e-13`.
   - **Theorem 2 (Byzantine Cartel Defense):** Achieves **`1.00 TPR / 0.00 FPR`** and **`0.00%`** consensus contamination across both controlled and real Maharashtra 20-mandi subgraphs up to `50%` collusion ($\alpha_c \le 0.4834 < 0.50$), breaking down sharply at `55%` ($\alpha_c > 0.50$).
   - **Theorem 3 (Prospect Theory & Economic Sweeps):** Analytical boundary $q^*(\lambda)$ matches Mesa trust dynamics on **`38/38` (`100%`)** non-boundary grid points; Wardrop UE dominates `StatusQuo` (`+73.5%` to `+88.4%`) and `HerdingApp` (`+39.5%` to `+694.2%`) across all $(\gamma, \delta)$ regimes.
4. **Literature Grounding & Interactive Latency:** Every core economic parameter traces to `Research Papers/` ([PARAMETER_PROVENANCE.md](PARAMETER_PROVENANCE.md)), and all runtime components (`38.06 ms` PyTorch ST-GNN, `125.77 ms` tuned ONNX CPU, `0.72–15.83 ms` single-origin PFW, `20.99 ms` `3x4` Multi-Origin VI) operate comfortably within the **`150–200 ms`** decision budget.
