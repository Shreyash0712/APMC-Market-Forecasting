"""
File: scripts/test_routing.py
Role: Validation Script
Description: Validates the Game-Theoretic Routing Engine (Frank-Wolfe with exact
Beckmann line search) to ensure Wardrop User Equilibrium equalizes marginal net payoffs
across utilized mandis and meets the sub-50ms latency target.
Dependencies: sys, os, time, numpy, src.routing.router, src.routing.payoff_functions
"""

import os
import sys
import time
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.routing.payoff_functions import compute_net_payoff
from src.routing.router import GameTheoreticRouter


def test_routing_equilibrium():
    print("Initializing Wardrop Routing Engine (State: Maharashtra)...")
    router = GameTheoreticRouter(state="Maharashtra")

    mandis = ["Market A (Premium)", "Market B (Standard)", "Market C (Low)"]
    predicted_prices = [25000.0, 15000.0, 10000.0]
    distances = [120.0, 40.0, 10.0]
    capacities = [200.0, 150.0, 100.0]
    total_volume = 500.0

    print("\n--- Test Scenario ---")
    print(f"Total Volume to Route: {total_volume} tonnes")
    print(f"Candidate Mandis: {mandis}")
    print(f"Base Predicted Prices: {predicted_prices}")

    # Warmup + perf_counter benchmark
    _ = router.generate_recommendation(mandis, predicted_prices, distances, total_volume, capacities)
    t0 = time.perf_counter()
    allocation = router.generate_recommendation(
        mandi_names=mandis,
        predicted_prices=predicted_prices,
        distances=distances,
        total_village_volume=total_volume,
        baseline_capacities=capacities,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    print("\n--- Wardrop Equilibrium Results ---")
    for mandi, pct in allocation.items():
        vol = (pct / 100.0) * total_volume
        print(f"{mandi}: {pct:.2f}% ({vol:.1f} tonnes)")

    print(f"\nOptimization Latency: {latency_ms:.2f} ms")
    assert abs(sum(allocation.values()) - 100.0) < 0.05, f"Allocations do not sum to 100%: {allocation}"
    assert len(allocation) > 1, "Router failed to split traffic and caused herding!"
    assert latency_ms < 50.0, f"Routing latency {latency_ms:.2f} ms exceeded 50 ms budget!"

    print("\n--- Verifying Equilibrium (Checking Marginal Payoffs) ---")
    active_payoffs = []
    for idx, name in enumerate(mandis):
        if name in allocation:
            vol = (allocation[name] / 100.0) * total_volume
            payoff = compute_net_payoff(
                predicted_prices[idx], distances[idx], 1.0, vol, capacities[idx], router.state_fee_rate
            )
            active_payoffs.append(payoff)
            print(f"Net Marginal Payoff at {name}: INR {payoff:.2f} / tonne")

    payoff_spread = max(active_payoffs) - min(active_payoffs)
    print(f"Equilibrium Payoff Spread: INR {payoff_spread:.2f} / tonne")
    assert payoff_spread < 5.0, f"Wardrop equilibrium not converged: spread={payoff_spread:.2f}"

    # Edge case verification: Anticipatory Rogue Herder Buffering when rogue volume >= capacity
    buffered_alloc = router.generate_recommendation(
        mandi_names=mandis,
        predicted_prices=predicted_prices,
        distances=distances,
        total_village_volume=700.0,
        baseline_capacities=[300.0, 300.0, 100.0],
        adherence_rate=0.5,  # 350t rogue goes to Market A (>300t capacity!)
    )
    assert abs(sum(buffered_alloc.values()) - 100.0) < 0.05
    assert buffered_alloc.get("Market A (Premium)", 0.0) < 50.0, (
        f"Compliant volume should divert away from rogue-flooded Market A: {buffered_alloc}"
    )

    print("\nSUCCESS: Exact Wardrop Equilibrium & Rogue Capacity Buffering verified!")


if __name__ == "__main__":
    test_routing_equilibrium()
