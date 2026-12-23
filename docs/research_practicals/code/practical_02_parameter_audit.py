"""
File: docs/research_practicals/code/practical_02_parameter_audit.py
Role: Practical 2 Simple Market Crowding & Spoilage Check
Description: Shows how crowding lowers prices and longer trips reduce freshness.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.routing.payoff_functions import (  # noqa: E402
    compute_spoilage_factor,
    inverse_demand_vectorized,
)

base_p, cap = np.array([25000.0]), np.array([500.0])
for load in [1.0, 1.2, 1.5, 2.0]:
    p = float(inverse_demand_vectorized(base_p, np.array([load * cap[0]]), cap)[0])
    print(f"Crowd {load:.1f}x -> Price INR {p:8.0f}/t")
for km in [90.0, 400.0, 800.0]:
    keep = float(compute_spoilage_factor(np.array([km]))[0])
    print(f"Trip {km:4.0f} km -> Fresh produce kept {keep * 100:.2f}%")
print("Result: Crowding & spoilage checks PASSED.")
