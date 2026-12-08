"""
File: scripts/test_trust_simulation.py
Role: Behavioral Adherence & Disruption Routing Benchmark (Test 2)
Description: Evaluates how farmer compliance (driven by explainability trust) and
real-time exogenous disruption awareness impact macroeconomic stability and 25-day mean
farmer profit using the unified APMCMesaModel. Consumes 0 API credits.
Dependencies: numpy, src.simulation.model
"""

import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.simulation.model import APMCMesaModel


def run_compliance_regime(
    name: str,
    compliance_rate: float,
    days: int = 25,
    num_agents: int = 800,
    flood_active: bool = False,
    disruption_aware: bool = True,
    seed: int = 42,
):
    print(f"Simulating: {name} (Compliance: {compliance_rate*100:.0f}%, Disruption Aware: {disruption_aware})...")
    model = APMCMesaModel(
        num_agents=num_agents,
        scenario="Intervention",
        state="Maharashtra",
        compliance_rate=compliance_rate,
        flood_active=flood_active,
        disruption_aware=disruption_aware,
        seed=seed,
    )
    for _ in range(days):
        model.step()

    df = model.datacollector.get_model_vars_dataframe()
    avg_pdi = float(df["Price_Dispersion_Index"].mean())
    avg_profit = float(df["Avg_Farmer_Profit"].mean())
    return avg_pdi, avg_profit


def run_trust_benchmark():
    print("=== [TEST 2] Running Farmer Trust & Disruption-Aware Mesa Simulation ===")

    print("\n--- Part A: The Compliance Trust Spectrum ---")
    pdi_zero, prof_zero = run_compliance_regime("1. Zero Compliance (Pure Herding)", compliance_rate=0.0)
    pdi_blackbox, prof_blackbox = run_compliance_regime("2. Black-Box AI (Low Trust / 35% Adherence)", compliance_rate=0.35)
    pdi_explainable, prof_explainable = run_compliance_regime("3. Explainable AI (High Trust / 85% Adherence)", compliance_rate=0.85)
    pdi_full, prof_full = run_compliance_regime("4. Optimal Full Equilibrium (100% Adherence)", compliance_rate=1.0)

    volatility_drop_full = ((pdi_zero - pdi_full) / pdi_zero) * 100.0

    print("\n--- Part B: Severe Flood Stress Test (July 2023 Shock) ---")
    pdi_flood_naive, prof_flood_naive = run_compliance_regime(
        "Naive Router (Unaware of Flood)", compliance_rate=0.85, flood_active=True, disruption_aware=False
    )
    pdi_flood_aware, prof_flood_aware = run_compliance_regime(
        "Disruption-Aware Router (Reroutes Traffic)", compliance_rate=0.85, flood_active=True, disruption_aware=True
    )
    profit_preservation = ((prof_flood_aware - prof_flood_naive) / max(1.0, abs(prof_flood_naive))) * 100.0

    print("\n=======================================================")
    print("           BENCHMARK RESULTS & COMPARISONS")
    print("=======================================================")
    print("Normal Conditions Spectrum (25-day mean across 800 farmers):")
    print(f"  * 0% Compliance (Herding)     : PDI = {pdi_zero:.4f} | Avg Profit = INR {prof_zero:.2f}")
    print(f"  * 35% Compliance (Black-Box)  : PDI = {pdi_blackbox:.4f} | Avg Profit = INR {prof_blackbox:.2f}")
    print(f"  * 85% Compliance (Explainable): PDI = {pdi_explainable:.4f} | Avg Profit = INR {prof_explainable:.2f}")
    print(f"  * 100% Full Equilibrium       : PDI = {pdi_full:.4f} | Avg Profit = INR {prof_full:.2f} (PDI down {volatility_drop_full:.2f}%!)")
    print()
    print("Severe Flood Stress Test (July 2023 Shock):")
    print(f"  * Naive Router (No Disruption Intel) : Avg Profit = INR {prof_flood_naive:.2f}")
    print(f"  * Disruption-Aware Router (Rerouted) : Avg Profit = INR {prof_flood_aware:.2f}")
    print(f"  * Farmer Profit Protected By AI      : +{profit_preservation:.2f}% gain (Shielded from flood spoilage!)")

    return {
        "pdi_zero": round(pdi_zero, 4),
        "pdi_blackbox": round(pdi_blackbox, 4),
        "pdi_explainable": round(pdi_explainable, 4),
        "pdi_full": round(pdi_full, 4),
        "prof_zero": round(prof_zero, 2),
        "prof_blackbox": round(prof_blackbox, 2),
        "prof_explainable": round(prof_explainable, 2),
        "prof_full": round(prof_full, 2),
        "volatility_drop_full": round(volatility_drop_full, 2),
        "pdi_flood_naive": round(pdi_flood_naive, 4),
        "pdi_flood_aware": round(pdi_flood_aware, 4),
        "prof_flood_naive": round(prof_flood_naive, 2),
        "prof_flood_aware": round(prof_flood_aware, 2),
        "profit_preservation": round(profit_preservation, 2),
    }


if __name__ == "__main__":
    run_trust_benchmark()
