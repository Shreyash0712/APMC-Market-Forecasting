# Phase 5: ONNX Zero-Loss Compilation, Multi-Origin Game Theory & Stress Testing

This document details the architecture, mathematical formulations, and verified benchmarks of Phase 5.

---

## 1. Option 1: Zero-Accuracy-Loss ONNX Runtime Compilation (`v2`)
*Exported and verified via [`scripts/export_to_onnx.py`](../scripts/export_to_onnx.py) and [`src/models/onnx_inference.py`](../src/models/onnx_inference.py).*

### Mathematical Equivalence & Dynamic-Batch Verification
Compiled `ST_GNN` (`1,054` canonical nodes, `16,805` edges, `in_channels=3`, `hidden_channels=32`, `heads=2`) into `data/processed/st_gnn_v2.onnx` (preserving `st_gnn.onnx` as historical v1):
- **Max Absolute Logit Discrepancy (`batch_size=1`):** **`7.2e-7`** (`0.00000072`, threshold `< 1e-4`)
- **Class Prediction Mismatch:** **`0 / 1,054`** nodes (**0.00% error**)
- **Dynamic `batch_size=2` Equivariance (`[x, x]`):** PyTorch `2.38e-7`, ONNX Runtime `5.96e-8` (verifies block-diagonal batched `edge_index` parity across batch items).

### CPU Latency Findings
- **PyTorch Eager CPU Latency:** **38.06 ms** (passes `< 50 ms` target on CPU)
- **Tuned ONNX Runtime CPU Latency** (`ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `allow_spinning=0`): **125.77 ms** (10.3x faster than untuned v1 ORT `1,292 ms`, though PyTorch native remains recommended on CPU while ONNX targets cross-platform / GPU execution providers).

---

## 2. Option 2: Multi-Origin Distributed Game Theory
*Implemented in [`src/routing/multi_origin_frank_wolfe.py`](../src/routing/multi_origin_frank_wolfe.py) and [`src/routing/multi_origin_router.py`](../src/routing/multi_origin_router.py); benchmarked via [`scripts/test_multi_origin_routing.py`](../scripts/test_multi_origin_routing.py).*

### Joint Multi-Origin Wardrop Equilibrium
Nashik (`1,200t`), Sangli (`900t`), and Satara (`600t`) dispatch `2,700t` simultaneously across Pune (`1,100t`), Vashi (`900t`), Kolhapur (`500t`), and Solapur (`400t`) using **Pairwise Frank-Wolfe** with 1D directional-VI bisection line search, incorporating origin-specific transit spoilage, diesel haulage, and Maharashtra `2.0%` statutory fees:
$$\min_{\mathbf{X}} \sum_{m \in \mathcal{D}} \int_0^{y_m} -(1 - \tau)(1 - \delta \bar{\tau}) P_m(w)\,dw + \sum_{o \in \mathcal{O}} \sum_{m \in \mathcal{D}} X_{o, m} \cdot \text{TransportCost}(o, m)$$

### Benchmark Comparison (3 Origins, 4 Shared Mandis):
| Metric | Independent Single-Origin Routing | Coordinated Joint Multi-Origin Routing | Impact |
| :--- | :--- | :--- | :--- |
| **Vashi APMC Influx** | 2,593.4t (`288.2%` util) | 1,233.4t (`137.0%` util) | **Severe overload neutralized** |
| **Vashi Clearing Price** | INR 7,725.79 | INR 22,967.98 | **+197.3% Price Recovery** |
| **Pune Clearing Price** | INR 26,000.00 (`106.6t`) | INR 23,270.70 (`1,269.2t`) | **Balanced absorption** |
| **Kolhapur Clearing Price** | INR 22,000.00 (`0.0t`) | INR 22,000.00 (`197.4t`) | **Active regional absorption** |
| **Price Dispersion Index (PDI)** | **0.3637** | **0.0774** | **78.71% Volatility Collapse!** |
| **Optimization Latency** | — | **45.64 ms** | **Within `< 50 ms` target** |

---

## 3. Option 3: Adversarial Cartel Defense & Macro Diesel Stress Testing
*Implemented in [`src/routing/adversarial_defense.py`](../src/routing/adversarial_defense.py) and benchmarked via [`scripts/test_adversarial_and_diesel_stress.py`](../scripts/test_adversarial_and_diesel_stress.py).*

### Test 3A: Two-Pass Spatial Consensus Defense
- **Threat Model:** Pune cartel spoofs price by `+60%` (`INR 25,000 -> INR 40,000/t`).
- **Two-Pass Defense:** Pass 1 isolates outliers via weighted median (50% breakdown point); Pass 2 excludes flagged nodes when computing neighbors' consensus so Vashi/Kolhapur/Solapur are not poisoned upward.
- **Empirical Results:**
  - Pune flagged at `+70.2%` vs neighbor consensus (`INR 23,508`) and sanitized to `INR 24,742`.
  - **Naive Router:** Sends `100.0%` (`900t / 600t` cap) to Pune -> clearing price crashes **-30.3%** to **`INR 17,433.19/t`**.
  - **Defended Router:** Splits **`40.9%` (`368.4t`) to Pune** (safe clearing at **`INR 25,000.00/t`**) and **`59.1%` (`531.6t`) to Vashi** (`INR 25,318.47/t`), completely neutralizing the baiting trap.

### Test 3B: Macro Diesel Sensitivity Sweep (`4.0 km/L`)
- **Standard Harvest (`400t <= 500t` local cap):** `100%` Vashi from INR 70–100/L; sharp bifurcation at **$D^* = \text{INR } 110/\text{L}$** to `100%` Pune local lock-in.
- **Surge Harvest (`600t > 500t` local cap):** At INR 110–150/L across $\gamma \in [0.40, 0.721, 1.20]$, the equilibrium retains a `6.0%–15.2%` distant safety valve (and `1.1%–5.2%` mid-range Nashik spillover) to shield Pune from catastrophic local oversupply.
