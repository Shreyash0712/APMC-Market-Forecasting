"""
File: docs/research_practicals/code/practical_03_closed_loop_verify.py
Role: Practical 3 Simple End-to-End Pipeline Check
Description: Runs live flood override, fake-quote filter, and balanced routing.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.explainability.exogenous_gate import BayesianExogenousGate  # noqa: E402
from src.routing.adversarial_defense import CartelAnomalyDetector  # noqa: E402
from src.routing.frank_wolfe import compute_wardrop_equilibrium  # noqa: E402
g = BayesianExogenousGate().update_probabilities(
    {"Stable": 0.10, "Crash": 0.85, "Spike": 0.05}, 0.85, 0.30
)
print(f"Flood check : {g['original_prediction']} -> {g['updated_prediction']}")
w = np.full((4, 4), 0.8)
np.fill_diagonal(w, 0.0)
c = CartelAnomalyDetector(0.35).evaluate_spatial_consensus(
    [20000.0, 20500.0, 19800.0, 32000.0], w
)
print(f"Fake quotes : {c['manipulation_flagged'].tolist()}")
x, diag = compute_wardrop_equilibrium(
    c["sanitized_prices"], [90, 160, 140, 210], 1200.0,
    [400, 350, 250, 200], 0.02, return_diagnostics=True,
)
pct = [round(float(v) * 100, 1) for v in x]
print(f"Truck split : {pct}% in {diag['elapsed_ms']:.2f} ms")
assert diag["elapsed_ms"] < 50.0 and abs(sum(x) - 1.0) < 1e-6
print("Result: Live end-to-end checks PASSED.")
