"""
File: scripts/generate_all_visuals.py
Role: Master Visual Generator
Description: Orchestrates the generation of all publication-grade scientific figures (PNG) 
and interactive HTML visual charts for the APMC Market Forecasting and Game-Theoretic Routing platform. 
Outputs saved to docs/visuals/.
Dependencies: matplotlib, plotly, pandas, numpy, mesa
"""

import os
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.simulation.model import APMCMesaModel
from src.visualization.sim_visualizer import SimulationVisualizer
from src.visualization.multi_origin_visualizer import MultiOriginVisualizer
from src.visualization.stress_test_visualizer import StressTestVisualizer
from src.visualization.spatial_network_visualizer import SpatialNetworkVisualizer

def run_simulation_scenario(scenario_name: str, num_agents: int = 500, days: int = 30):
    """Executes a simulation scenario and returns the collected metrics dataframe."""
    print(f"  * Running {scenario_name} simulation ({num_agents} agents, {days} days)...")
    model = APMCMesaModel(num_agents=num_agents, scenario=scenario_name, state="Maharashtra")
    for _ in range(days):
        model.step()
    return model.datacollector.get_model_vars_dataframe()

def main():
    print("==================================================================")
    print("      APMC MARKET FORECASTING & ROUTING VISUALIZATION SUITE")
    print("       Generating Publication Figures & Interactive Charts")
    print("==================================================================\n")
    
    output_dir = os.path.join(BASE_DIR, "docs", "visuals")
    os.makedirs(output_dir, exist_ok=True)
    t0 = time.time()
    
    # -----------------------------------------------------------------
    # 1. Agent-Based Simulation (Herding vs Wardrop Intervention)
    # -----------------------------------------------------------------
    print("[1/5] Simulating and rendering Agent-Based Modeling dynamics...")
    df_baseline = run_simulation_scenario("Baseline", num_agents=500, days=30)
    df_intervention = run_simulation_scenario("Intervention", num_agents=500, days=30)
    
    p1_png = os.path.join(output_dir, "01_simulation_herding_vs_wardrop.png")
    p1_html = os.path.join(output_dir, "01_simulation_herding_vs_wardrop.html")
    SimulationVisualizer.plot_herding_vs_wardrop(df_baseline, df_intervention, p1_png, p1_html)
    
    # -----------------------------------------------------------------
    # 2. Compliance Trust Spectrum & Flood Disruption
    # -----------------------------------------------------------------
    print("[2/5] Rendering Farmer Compliance Trust Spectrum & Flood Rerouting...")
    trust_data = {
        "pdi_zero": 0.7428,
        "pdi_blackbox": 0.7541,
        "pdi_explainable": 0.7402,
        "pdi_full": 0.2901
    }
    p2_png = os.path.join(output_dir, "02_compliance_trust_spectrum.png")
    SimulationVisualizer.plot_compliance_trust_spectrum(trust_data, p2_png)
    
    p3_png = os.path.join(output_dir, "03_flood_disruption_rerouting.png")
    SimulationVisualizer.plot_flood_rerouting(naive_profit=6233.02, defended_profit=9578.58, save_png_path=p3_png)
    
    # -----------------------------------------------------------------
    # 3. Multi-Origin Game Theory (Nashik, Sangli, Satara)
    # -----------------------------------------------------------------
    print("[3/5] Rendering Multi-Origin Distributed Game Theory flows...")
    p4_png = os.path.join(output_dir, "04_multi_origin_dispatch_equilibrium.png")
    p4_html = os.path.join(output_dir, "04_multi_origin_dispatch_equilibrium.html")
    MultiOriginVisualizer.plot_multi_origin_comparison(p4_png, p4_html)
    
    # -----------------------------------------------------------------
    # 4. Adversarial Cartel Defense & Diesel Bifurcation
    # -----------------------------------------------------------------
    print("[4/5] Rendering Cartel Defense & Diesel Bifurcation tipping point...")
    p5_png = os.path.join(output_dir, "05_adversarial_cartel_defense.png")
    StressTestVisualizer.plot_cartel_defense(p5_png)
    
    p6_png = os.path.join(output_dir, "06_diesel_bifurcation_phase_transition.png")
    p6_html = os.path.join(output_dir, "06_diesel_bifurcation_phase_transition.html")
    StressTestVisualizer.plot_diesel_bifurcation(p6_png, p6_html)
    
    # -----------------------------------------------------------------
    # 5. Spatial Mandi Highway Network & GATv2 Attention
    # -----------------------------------------------------------------
    print("[5/5] Rendering Spatial Mandi Highway Topology & Attention...")
    p7_png = os.path.join(output_dir, "07_spatial_mandi_network.png")
    SpatialNetworkVisualizer.plot_spatial_mandi_network(p7_png)
    
    total_time = time.time() - t0
    print("\n==================================================================")
    print(f"SUCCESS: All visuals generated in {total_time:.2f}s!")
    print(f"Output files stored in: {output_dir}")
    print("==================================================================")

if __name__ == "__main__":
    main()
