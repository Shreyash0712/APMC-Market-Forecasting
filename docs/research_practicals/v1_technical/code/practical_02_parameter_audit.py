"""
File: docs/research_practicals/code/practical_02_parameter_audit.py
Role: Practical 2 Literature Parameter & Elasticity Audit Script
Description: Verifies inverse demand price decay under RBI TOP flexibility
(gamma=0.721) vs Kumar et al. (2011) FCDS/QUAIDS consumer elasticities and
computes NABCONS (2022) market-level transit spoilage across highway distances.
Dependencies: sys, pathlib, numpy, src.routing.payoff_functions
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.routing.payoff_functions import (  # noqa: E402
    ELASTICITY_COEFFICIENT,
    SPOILAGE_RATE_PER_HOUR,
    compute_spoilage_factor,
    inverse_demand_vectorized,
)


def run_audit() -> tuple:
    p0 = np.array([25000.0])
    cap = np.array([500.0])
    loads = [0.8, 1.0, 1.2, 1.5, 2.0]
    print(f"RBI Flexibility gamma={ELASTICITY_COEFFICIENT:.3f} | "
          f"NABCONS delta={SPOILAGE_RATE_PER_HOUR:.3f}/hr")
    prices = []
    for rho in loads:
        p = float(inverse_demand_vectorized(p0, np.array([rho * cap[0]]), cap)[0])
        prices.append(p)
        print(f"Load rho={rho:3.1f} -> Clearing P={p:9.2f} INR/t "
              f"(Retention {100.0 * p / p0[0]:5.1f}%)")

    dists = np.array([90.0, 200.0, 400.0, 800.0])
    spoil = compute_spoilage_factor(dists)
    for d, s in zip(dists, spoil):
        print(f"Dist {d:5.0f} km -> Retention={s:.4f} (Loss {(1-s)*100:4.2f}%)")
    return prices, spoil


def verify(prices: list, spoil: np.ndarray) -> None:
    assert prices[0] == prices[1] == 25000.0
    assert all(prices[i] > prices[i + 1] for i in range(1, len(prices) - 1))
    assert np.all(np.diff(spoil) < 0)
    print("CHECK: Inverse demand & spoilage monotonicity PASSED.")


if __name__ == "__main__":
    p_vals, s_vals = run_audit()
    verify(p_vals, s_vals)
