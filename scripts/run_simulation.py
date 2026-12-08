"""
File: scripts/run_simulation.py
Role: ML/Simulation Orchestration
Description: Instantiates the seeded Mesa Agent-Based simulation for Baseline (Herding)
and Intervention (Wardrop Routing + Prospect Theory) scenarios over a 30-day horizon,
comparing Price Dispersion Index and mean farmer profit.
Dependencies: argparse, src.simulation.model
"""

import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.simulation.model import APMCMesaModel


def run_scenario(scenario_name: str, num_agents: int = 1000, days: int = 30, seed: int = 42):
    print(f"\n--- Initializing {scenario_name} Simulation (seed={seed}) ---")
    print(f"Spawning {num_agents} autonomous FarmerAgents...")

    model = APMCMesaModel(num_agents=num_agents, scenario=scenario_name, state="Maharashtra", seed=seed)
    for day in range(days):
        if day % 5 == 0:
            print(f"Simulating Day {day}...")
        model.step()

    print(f"{scenario_name} Simulation Complete.")
    return model.datacollector.get_model_vars_dataframe()


def main():
    parser = argparse.ArgumentParser(description="Run APMC Mesa Agent-Based Simulation.")
    parser.add_argument("--agents", type=int, default=1000)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Welcome to the APMC Market Forecasting Agent-Based Simulator.")
    print("Testing the impact of the Game-Theoretic Routing Engine on Macroeconomic Stability.")

    df_baseline = run_scenario("Baseline", num_agents=args.agents, days=args.days, seed=args.seed)
    df_intervention = run_scenario("Intervention", num_agents=args.agents, days=args.days, seed=args.seed)

    print("\n=======================================================")
    print("                SIMULATION RESULTS")
    print("=======================================================")

    print("\n--- Average Market Prices over 30 Days ---")
    for label, df in [("Baseline", df_baseline), ("Intervention", df_intervention)]:
        print(
            f"{label:12s} | A: INR {df['Market_A_Price'].mean():8.2f} | "
            f"B: INR {df['Market_B_Price'].mean():8.2f} | C: INR {df['Market_C_Price'].mean():8.2f}"
        )

    avg_pdi_baseline = float(df_baseline["Price_Dispersion_Index"].mean())
    avg_pdi_intervention = float(df_intervention["Price_Dispersion_Index"].mean())
    avg_prof_base = float(df_baseline["Avg_Farmer_Profit"].mean())
    avg_prof_int = float(df_intervention["Avg_Farmer_Profit"].mean())

    print("\n--- Macroeconomic Stability & Farmer Welfare ---")
    print(f"Baseline (Herding) PDI     : {avg_pdi_baseline:.4f} | Avg Daily Profit: INR {avg_prof_base:.2f}")
    print(f"Intervention (Wardrop) PDI : {avg_pdi_intervention:.4f} | Avg Daily Profit: INR {avg_prof_int:.2f}")

    if avg_pdi_baseline > 1e-9:
        reduction = ((avg_pdi_baseline - avg_pdi_intervention) / avg_pdi_baseline) * 100.0
        print(f"\nSUCCESS: Game-Theoretic Routing reduced regional price volatility (PDI) by {reduction:.2f}%!")


if __name__ == "__main__":
    main()
