"""
File: docs/research_practicals/code/practical_03_closed_loop_verify.py
Role: Practical 3 Closed-Loop Pipeline Live Verification Script
Description: Executes live BayesianExogenousGate flood override, two-pass
CartelAnomalyDetector sanitization, and Pairwise Frank-Wolfe Wardrop equilibrium
solver from src/ to verify end-to-end technical paper correctness and latency.
Dependencies: sys, pathlib, numpy, src.explainability, src.routing
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explainability.exogenous_gate import BayesianExogenousGate  # noqa: E402
from src.routing.adversarial_defense import CartelAnomalyDetector  # noqa: E402
from src.routing.frank_wolfe import compute_wardrop_equilibrium  # noqa: E402


def run_pipeline() -> tuple:
    gate = BayesianExogenousGate(sensitivity=1.5)
    g_res = gate.update_probabilities(
        {"Stable": 0.10, "Crash": 0.85, "Spike": 0.05},
        supply_disruption_index=0.85,
        road_accessibility=0.30,
    )
    print(f"Gate Override  : {g_res['original_prediction']} -> "
          f"{g_res['updated_prediction']} "
          f"(Spike={g_res['updated_probabilities']['Spike']})")

    w = np.full((4, 4), 0.8)
    np.fill_diagonal(w, 0.0)
    c_res = CartelAnomalyDetector(0.35).evaluate_spatial_consensus(
        [20000.0, 20500.0, 19800.0, 32000.0], w
    )
    print(f"Cartel Flagged : {c_res['manipulation_flagged'].tolist()}")
    print(f"Sanitized Quote: {c_res['sanitized_prices'].tolist()} INR/t")

    x, diag = compute_wardrop_equilibrium(
        predicted_prices=c_res["sanitized_prices"],
        distances=[90.0, 160.0, 140.0, 210.0],
        total_village_volume=1200.0,
        baseline_capacities=[400.0, 350.0, 250.0, 200.0],
        apmc_fee_rate=0.02,
        return_diagnostics=True,
    )
    splits = [round(float(val) * 100.0, 2) for val in x]
    print(f"PFW Allocation : {splits} %")
    print(f"PFW Metrics    : Iters={diag['iterations']} | "
          f"Gap={diag['final_fw_gap']:.4f} INR/t | {diag['elapsed_ms']:.2f} ms")
    return g_res, c_res, x, diag


def verify(g_res: dict, c_res: dict, x: np.ndarray, diag: dict) -> None:
    assert g_res["updated_prediction"] == "Spike"
    assert c_res["manipulation_flagged"].tolist() == [False, False, False, True]
    assert abs(float(np.sum(x)) - 1.0) < 1e-6
    assert diag["final_fw_gap"] < 0.05
    assert diag["elapsed_ms"] < 50.0
    print("CHECK: Closed-loop gate, cartel & PFW assertions PASSED.")


if __name__ == "__main__":
    verify(*run_pipeline())
