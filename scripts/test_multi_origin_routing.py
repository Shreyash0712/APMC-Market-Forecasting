"""
File: scripts/test_multi_origin_routing.py
Role: Multi-Origin Coordination Benchmark (Option 2)
Description: Evaluates the macroeconomic impact of coordinating multiple farming origins
(Nashik, Sangli, Satara) dispatching 2,700 tonnes simultaneously across 4 shared APMC terminals.
Compares Independent Single-Hub Routing vs Joint Multi-Origin Wardrop Equilibrium.
Dependencies: numpy, time, src.routing.multi_origin_router, src.routing.router, src.routing.payoff_functions
"""

import os
import sys
import time
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.routing.multi_origin_router import MultiOriginRouter
from src.routing.payoff_functions import inverse_demand_function
from src.routing.router import GameTheoreticRouter


def run_multi_origin_benchmark():
    print("==================================================================")
    print("      MULTI-ORIGIN DISTRIBUTED GAME THEORY BENCHMARK (OPTION 2)")
    print("  Coordinating Simultaneous Dispatches Across Multiple Farming Hubs")
    print("==================================================================\n")

    origins = [
        {"name": "Nashik Belt", "volume_tonnes": 1200.0},
        {"name": "Sangli Belt", "volume_tonnes": 900.0},
        {"name": "Satara Belt", "volume_tonnes": 600.0},
    ]
    total_volume = sum(o["volume_tonnes"] for o in origins)

    destinations = [
        {"name": "Pune APMC", "base_price": 26000.0, "capacity": 1100.0},
        {"name": "Vashi (Mumbai) APMC", "base_price": 30000.0, "capacity": 900.0},
        {"name": "Kolhapur APMC", "base_price": 22000.0, "capacity": 500.0},
        {"name": "Solapur APMC", "base_price": 19000.0, "capacity": 400.0},
    ]
    total_capacity = sum(d["capacity"] for d in destinations)

    distance_matrix_km = np.array([
        [210.0, 165.0, 390.0, 340.0],
        [230.0, 375.0, 50.0, 210.0],
        [110.0, 260.0, 120.0, 220.0],
    ])

    print(f"Total Regional Harvest Supply   : {total_volume:.1f} tonnes across 3 Farming Hubs")
    print(f"Total Regional Terminal Capacity: {total_capacity:.1f} tonnes across 4 APMC Mandis\n")

    # CASE A: Independent Single-Origin Routing
    print("--- Case A: Independent Single-Origin Routing (Uncoordinated) ---")
    single_router = GameTheoreticRouter(state="Maharashtra")
    dest_names = [d["name"] for d in destinations]
    dest_prices = [d["base_price"] for d in destinations]
    dest_caps = [d["capacity"] for d in destinations]
    independent_arrivals = np.zeros(len(destinations))

    for o_idx, o in enumerate(origins):
        recs = single_router.generate_recommendation(
            mandi_names=dest_names,
            predicted_prices=dest_prices,
            distances=distance_matrix_km[o_idx, :],
            total_village_volume=o["volume_tonnes"],
            baseline_capacities=dest_caps,
        )
        for d_idx, d_name in enumerate(dest_names):
            independent_arrivals[d_idx] += (recs.get(d_name, 0.0) / 100.0) * o["volume_tonnes"]

    independent_clearing = [
        inverse_demand_function(dest_prices[i], independent_arrivals[i], dest_caps[i])
        for i in range(len(destinations))
    ]
    pdi_independent = float(np.std(independent_clearing) / np.mean(independent_clearing))

    for d_idx, d in enumerate(destinations):
        util = (independent_arrivals[d_idx] / d["capacity"]) * 100.0
        print(
            f"  * {d['name']:20s}: Arrived {independent_arrivals[d_idx]:6.1f}t / {d['capacity']:5.1f}t "
            f"({util:5.1f}% util) -> Price: INR {independent_clearing[d_idx]:8.2f}"
        )
    print(f"  Price Dispersion Index (PDI): {pdi_independent:.4f}\n")

    # CASE B: Joint Multi-Origin Wardrop Equilibrium
    print("--- Case B: Joint Multi-Origin Wardrop Equilibrium (Coordinated) ---")
    multi_router = MultiOriginRouter(state="Maharashtra")
    _ = multi_router.route_multiple_origins(origins, destinations, distance_matrix_km)
    t0 = time.perf_counter()
    joint_result = multi_router.route_multiple_origins(
        origins=origins,
        destinations=destinations,
        distance_matrix_km=distance_matrix_km,
    )
    solve_time_ms = (time.perf_counter() - t0) * 1000.0

    joint_clearing = [
        joint_result["destination_market_states"][d_name]["clearing_price_per_tonne"]
        for d_name in dest_names
    ]
    pdi_joint = float(np.std(joint_clearing) / np.mean(joint_clearing))

    for d_name, d_state in joint_result["destination_market_states"].items():
        print(
            f"  * {d_name:20s}: Arrived {d_state['total_arriving_tonnes']:6.1f}t / "
            f"{d_state['capacity_tonnes']:5.1f}t ({d_state['utilization_pct']:5.1f}% util) "
            f"-> Price: INR {d_state['clearing_price_per_tonne']:8.2f}"
        )
    print(f"  Price Dispersion Index (PDI): {pdi_joint:.4f}")
    print(f"  Joint Optimization Solved in: {solve_time_ms:.2f} ms ({joint_result['optimization_iterations']} iterations)\n")

    pdi_improvement = ((pdi_independent - pdi_joint) / pdi_independent) * 100.0
    latency_status = "Well within sub-50ms constraint" if solve_time_ms < 50.0 else "Above 50ms target"

    print("==================================================================")
    print("                 MULTI-ORIGIN VERIFICATION SUMMARY")
    print("==================================================================")
    print(f"  * Uncoordinated PDI            : {pdi_independent:.4f}")
    print(f"  * Coordinated Joint PDI        : {pdi_joint:.4f}")
    print(f"  * Regional Volatility Drop     : {pdi_improvement:.2f}% improvement over independent routing!")
    print(f"  * Optimization Latency         : {solve_time_ms:.2f} ms ({latency_status})")
    print("==================================================================\n")

    assert pdi_joint < pdi_independent, "Joint multi-origin routing should reduce PDI."
    assert solve_time_ms < 50.0, f"Multi-origin solve time {solve_time_ms:.2f} ms exceeded 50ms budget!"

    return {
        "pdi_independent": round(pdi_independent, 4),
        "pdi_joint": round(pdi_joint, 4),
        "pdi_improvement": round(pdi_improvement, 2),
        "solve_time_ms": round(solve_time_ms, 2),
        "joint_result": joint_result,
        "independent_arrivals": independent_arrivals.tolist(),
        "independent_clearing": independent_clearing,
    }


if __name__ == "__main__":
    run_multi_origin_benchmark()
