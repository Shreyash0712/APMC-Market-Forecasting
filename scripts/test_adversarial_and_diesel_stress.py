"""
File: scripts/test_adversarial_and_diesel_stress.py
Role: Phase 5 Option 3 Adversarial & Macro-Stress Testing Suite
Description: Evaluates system resilience under:
  1. Adversarial Cartel Spoofing: Two-pass spatial consensus defense vs naive baiting trap.
  2. Diesel Price Sensitivity Sweep: Sweeps diesel tariffs (INR 70/L to 150/L) and
     congestion elasticities (0.40, 0.721, 1.20), computing true allocation-weighted
     net farmer margin across all candidate mandis.
Dependencies: numpy, src.routing.router, src.routing.payoff_functions
"""

import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.routing.payoff_functions import compute_net_payoff, inverse_demand_function
from src.routing.router import GameTheoreticRouter


def _weighted_avg_net_margin(alloc: dict, mandis, base_prices, distances, capacities, total_volume, apmc_fee_rate, gamma, diesel_price, mileage):
    total_margin = 0.0
    for idx, m_name in enumerate(mandis):
        pct = alloc.get(m_name, 0.0)
        if pct <= 0.0:
            continue
        vol_i = (pct / 100.0) * total_volume
        payoff_i = compute_net_payoff(
            predicted_price_per_tonne=base_prices[idx],
            distance_km=distances[idx],
            volume_tonnes=1.0,
            allocated_volume=vol_i,
            baseline_capacity=capacities[idx],
            apmc_fee_rate=apmc_fee_rate,
            elasticity=gamma,
            diesel_price=diesel_price,
            truck_mileage=mileage,
        )
        total_margin += (pct / 100.0) * payoff_i
    return float(total_margin)


def run_adversarial_cartel_benchmark():
    print("=" * 78)
    print("   TEST 3A: ADVERSARIAL CARTEL SPOOFING & SPATIAL CONSENSUS DEFENSE   ")
    print("=" * 78)

    mandis = ["Pune APMC", "Vashi (Mumbai) APMC", "Kolhapur APMC", "Solapur APMC"]
    authentic_prices = np.array([25000.0, 26500.0, 22000.0, 19500.0])
    capacities = np.array([600.0, 500.0, 350.0, 300.0])
    distances_from_origin = np.array([90.0, 175.0, 240.0, 260.0])
    total_volume = 900.0

    inter_mandi_distances = np.array([
        [0.0, 148.0, 233.0, 254.0],
        [148.0, 0.0, 375.0, 395.0],
        [233.0, 375.0, 0.0, 234.0],
        [254.0, 395.0, 234.0, 0.0],
    ])
    sigma = 180.0
    spatial_weights = np.exp(-(inter_mandi_distances ** 2) / (2.0 * (sigma ** 2)))

    attacked_prices = authentic_prices.copy()
    attacked_prices[0] = 40000.0

    print(f"Origin Dispatch Volume   : {total_volume:.1f} tonnes (Junnar Tomato Belt)")
    print(f"Target Mandis            : {mandis}")
    print(f"Baseline Capacities      : {capacities.tolist()} tonnes")
    print(f"Authentic Baseline Prices: {authentic_prices.tolist()} INR/t")
    print(f"Cartel Spoofed Prices    : {attacked_prices.tolist()} INR/t (Pune pumped +60%)")
    print("-" * 78)

    naive_router = GameTheoreticRouter(state="Maharashtra", enable_adversarial_defense=False)
    naive_alloc = naive_router.generate_recommendation(
        mandi_names=mandis,
        predicted_prices=attacked_prices,
        distances=distances_from_origin,
        total_village_volume=total_volume,
        baseline_capacities=capacities,
    )

    defended_router = GameTheoreticRouter(
        state="Maharashtra", enable_adversarial_defense=True, divergence_threshold=0.35
    )
    defended_alloc, diagnostics = defended_router.generate_recommendation(
        mandi_names=mandis,
        predicted_prices=attacked_prices,
        distances=distances_from_origin,
        total_village_volume=total_volume,
        baseline_capacities=capacities,
        spatial_weights=spatial_weights,
        return_defense_diagnostics=True,
    )

    print("\n--- Diagnostic Telemetry: Two-Pass Spatial Consensus Anomaly Detection ---")
    for i, name in enumerate(mandis):
        flag = "FLAGGED (MANIPULATION)" if diagnostics["manipulation_flagged"][i] else "NORMAL"
        div = diagnostics["divergence_pct"][i]
        cons_p = diagnostics["spatial_consensus_prices"][i]
        san_p = diagnostics["sanitized_prices"][i]
        print(
            f"  * {name:<20}: Reported: INR {attacked_prices[i]:.0f} | "
            f"Consensus: INR {cons_p:.0f} | Div: {div:+.1f}% | [{flag}] -> Sanitized: INR {san_p:.0f}"
        )

    naive_pune_vol = (naive_alloc.get("Pune APMC", 0.0) / 100.0) * total_volume
    realized_price_naive = inverse_demand_function(authentic_prices[0], naive_pune_vol, capacities[0])

    defended_pune_vol = (defended_alloc.get("Pune APMC", 0.0) / 100.0) * total_volume
    defended_vashi_vol = (defended_alloc.get("Vashi (Mumbai) APMC", 0.0) / 100.0) * total_volume
    realized_price_defended = inverse_demand_function(authentic_prices[0], defended_pune_vol, capacities[0])
    realized_vashi_defended = inverse_demand_function(authentic_prices[1], defended_vashi_vol, capacities[1])

    print("\n--- Impact on Farmer Distribution & Physical Realization ---")
    print("Case 1: Naive System (Vulnerable to Predatory Baiting)")
    print(f"  * Allocation to Pune  : {naive_alloc.get('Pune APMC', 0.0):.1f}% ({naive_pune_vol:.1f}t / {capacities[0]:.0f}t)")
    print(f"  * Realized Crash Price: INR {realized_price_naive:.2f}/tonne (Crash of {((realized_price_naive - authentic_prices[0]) / authentic_prices[0]) * 100:.1f}%)")

    print("\nCase 2: Defended System (Two-Pass Spatial Consensus Sanitization)")
    print(f"  * Allocation to Pune  : {defended_alloc.get('Pune APMC', 0.0):.1f}% ({defended_pune_vol:.1f}t / {capacities[0]:.0f}t)")
    print(f"  * Realized Safe Price : INR {realized_price_defended:.2f}/tonne")
    print(f"  * Allocation to Vashi : {defended_alloc.get('Vashi (Mumbai) APMC', 0.0):.1f}% ({defended_vashi_vol:.1f}t / {capacities[1]:.0f}t)")
    print(f"  * Realized Vashi Price: INR {realized_vashi_defended:.2f}/tonne")

    assert diagnostics["manipulation_flagged"][0], "Pune spoofed quote must be flagged!"
    assert not any(diagnostics["manipulation_flagged"][1:]), "Authentic neighbors must not be falsely flagged!"
    assert realized_price_defended > realized_price_naive, "Defense must preserve Pune clearing price!"
    print("\n" + "=" * 78)


def run_diesel_price_stress_sweep():
    print("   TEST 3B: DIESEL PRICE SENSITIVITY & ELASTICITY BIFURCATION SWEEP    ")
    print("=" * 78)

    mandis = ["Pune APMC (Local)", "Nashik APMC (Mid)", "Vashi Mumbai (Distant)"]
    distances = np.array([90.0, 135.0, 175.0])
    base_prices = np.array([24500.0, 25200.0, 26800.0])
    capacities = np.array([500.0, 400.0, 600.0])
    commercial_mileage = 4.0

    diesel_prices = np.arange(70.0, 155.0, 10.0)
    elasticities = [0.40, 0.721, 1.20]
    router = GameTheoreticRouter(state="DEFAULT", enable_adversarial_defense=False)

    print("\n[SCENARIO 1: Standard Harvest Volume (400 tonnes <= Local Mandi Capacity)]")
    volume_std = 400.0
    for gamma in [0.721]:
        print(f"\nCongestion Price Sensitivity gamma = {gamma}:")
        print(f"{'Diesel (INR/L)':<14} | {'Pune (Local)':<14} | {'Nashik (Mid)':<14} | {'Vashi (Distant)':<16} | {'Weighted Margin (INR/t)':<24}")
        print("-" * 94)
        cutoff_d = None
        for dp in diesel_prices:
            alloc = router.generate_recommendation(
                mandi_names=mandis,
                predicted_prices=base_prices,
                distances=distances,
                total_village_volume=volume_std,
                baseline_capacities=capacities,
                diesel_price=dp,
                elasticity=gamma,
                truck_mileage=commercial_mileage,
            )
            p_pune, p_nash, p_vashi = alloc.get(mandis[0], 0.0), alloc.get(mandis[1], 0.0), alloc.get(mandis[2], 0.0)
            if p_vashi < 0.01 and cutoff_d is None:
                cutoff_d = dp
            avg_margin = _weighted_avg_net_margin(
                alloc, mandis, base_prices, distances, capacities, volume_std,
                router.state_fee_rate, gamma, dp, commercial_mileage,
            )
            print(f"INR {dp:<10.1f} | {p_pune:11.1f}%  | {p_nash:11.1f}%  | {p_vashi:13.1f}%  | INR {avg_margin:14.2f}")
        if cutoff_d:
            print(f"  --> Tipping Point D*: At INR {cutoff_d:.1f}/L, distant arbitrage to Vashi hits 0.0%.")

    print("\n[SCENARIO 2: Surge Harvest Volume (600 tonnes > Local Mandi Capacity 500t)]")
    volume_surge = 600.0
    for gamma in elasticities:
        print(f"\n>>> Sweep with Congestion Sensitivity gamma = {gamma}")
        print(f"{'Diesel (INR/L)':<14} | {'Pune (Local)':<14} | {'Nashik (Mid)':<14} | {'Vashi (Distant)':<16} | {'Weighted Margin (INR/t)':<24}")
        print("-" * 94)
        for dp in diesel_prices:
            alloc = router.generate_recommendation(
                mandi_names=mandis,
                predicted_prices=base_prices,
                distances=distances,
                total_village_volume=volume_surge,
                baseline_capacities=capacities,
                diesel_price=dp,
                elasticity=gamma,
                truck_mileage=commercial_mileage,
            )
            p_pune, p_nash, p_vashi = alloc.get(mandis[0], 0.0), alloc.get(mandis[1], 0.0), alloc.get(mandis[2], 0.0)
            avg_margin = _weighted_avg_net_margin(
                alloc, mandis, base_prices, distances, capacities, volume_surge,
                router.state_fee_rate, gamma, dp, commercial_mileage,
            )
            print(f"INR {dp:<10.1f} | {p_pune:11.1f}%  | {p_nash:11.1f}%  | {p_vashi:13.1f}%  | INR {avg_margin:14.2f}")


if __name__ == "__main__":
    run_adversarial_cartel_benchmark()
    run_diesel_price_stress_sweep()
