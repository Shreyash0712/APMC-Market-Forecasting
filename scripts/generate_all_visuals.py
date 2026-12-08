"""
File: scripts/generate_all_visuals.py
Role: Master Visual Generator
Description: Orchestrates the generation of all publication-grade scientific figures (PNG)
and interactive HTML charts strictly from live simulation, routing, stress-test, and
ST-GNN model runs. Syncs regenerated PNGs from docs/visuals/ to web/public/visuals/.
Dependencies: matplotlib, plotly, pandas, numpy, mesa, shutil
"""

import os
import shutil
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from scripts.test_trust_simulation import run_trust_benchmark
from src.simulation.model import APMCMesaModel
from src.visualization.multi_origin_visualizer import MultiOriginVisualizer
from src.visualization.paper_figures import PaperFigureVisualizer
from src.visualization.sim_visualizer import SimulationVisualizer
from src.visualization.spatial_network_visualizer import SpatialNetworkVisualizer
from src.visualization.stress_test_visualizer import StressTestVisualizer


def run_simulation_scenario(scenario_name: str, num_agents: int = 1000, days: int = 30, seed: int = 42):
    print(f"  * Running {scenario_name} simulation ({num_agents} agents, {days} days, seed={seed})...")
    model = APMCMesaModel(num_agents=num_agents, scenario=scenario_name, state="Maharashtra", seed=seed)
    for _ in range(days):
        model.step()
    return model.datacollector.get_model_vars_dataframe()


def main():
    print("==================================================================")
    print("      APMC MARKET FORECASTING & ROUTING VISUALIZATION SUITE")
    print("       Generating Live-Computed Publication Figures & HTML")
    print("==================================================================\n")

    output_dir = os.path.join(BASE_DIR, "docs", "visuals")
    web_visuals_dir = os.path.join(BASE_DIR, "web", "public", "visuals")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(web_visuals_dir, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Agent-Based Simulation (Herding vs Wardrop)
    print("[1/6] Simulating and rendering Agent-Based Modeling dynamics...")
    df_baseline = run_simulation_scenario("Baseline", num_agents=1000, days=30, seed=42)
    df_intervention = run_simulation_scenario("Intervention", num_agents=1000, days=30, seed=42)
    SimulationVisualizer.plot_herding_vs_wardrop(
        df_baseline,
        df_intervention,
        os.path.join(output_dir, "01_simulation_herding_vs_wardrop.png"),
        os.path.join(output_dir, "01_simulation_herding_vs_wardrop.html"),
    )

    # 2. Compliance Trust Spectrum & Flood Disruption (live from Test 2 benchmark)
    print("[2/6] Running live Trust Spectrum & Flood Rerouting benchmark...")
    trust_results = run_trust_benchmark()
    SimulationVisualizer.plot_compliance_trust_spectrum(
        trust_results, os.path.join(output_dir, "02_compliance_trust_spectrum.png")
    )
    SimulationVisualizer.plot_flood_rerouting(
        naive_profit=trust_results["prof_flood_naive"],
        defended_profit=trust_results["prof_flood_aware"],
        save_png_path=os.path.join(output_dir, "03_flood_disruption_rerouting.png"),
    )

    # 3. Multi-Origin Game Theory (Nashik, Sangli, Satara)
    print("[3/6] Computing and rendering Multi-Origin Distributed Game Theory flows...")
    MultiOriginVisualizer.plot_multi_origin_comparison(
        os.path.join(output_dir, "04_multi_origin_dispatch_equilibrium.png"),
        os.path.join(output_dir, "04_multi_origin_dispatch_equilibrium.html"),
    )

    # 4. Adversarial Cartel Defense & Diesel Bifurcation
    print("[4/6] Computing and rendering Cartel Defense & Diesel Bifurcation...")
    StressTestVisualizer.plot_cartel_defense(os.path.join(output_dir, "05_adversarial_cartel_defense.png"))
    StressTestVisualizer.plot_diesel_bifurcation(
        os.path.join(output_dir, "06_diesel_bifurcation_phase_transition.png"),
        os.path.join(output_dir, "06_diesel_bifurcation_phase_transition.html"),
    )

    # 5. Spatial Mandi Highway Network & GATv2 Attention (live from v2 ST-GNN)
    print("[5/6] Rendering Spatial Mandi Highway Topology & GATv2 Attention...")
    SpatialNetworkVisualizer.plot_spatial_mandi_network(
        os.path.join(output_dir, "07_spatial_mandi_network.png")
    )

    # 6. Phase 6D Multi-Panel Paper Figures (if Phase 6A-6C JSONs exist)
    p6a_json = os.path.join(BASE_DIR, "data", "processed", "phase6a", "phase6a_benchmark_results.json")
    p6b_json = os.path.join(BASE_DIR, "data", "processed", "phase6b", "phase6b_benchmark_results.json")
    p6c_json = os.path.join(BASE_DIR, "data", "processed", "phase6c", "phase6c_benchmark_results.json")
    if all(os.path.exists(p) for p in (p6a_json, p6b_json, p6c_json)):
        print("[6/6] Rendering Phase 6D Publication Multi-Panel Figures (08-12)...")
        PaperFigureVisualizer.plot_forecasting_baselines_and_calibration(
            p6a_json, os.path.join(output_dir, "08_forecasting_baselines_calibration.png")
        )
        PaperFigureVisualizer.plot_equilibrium_herding_poa(
            p6b_json, os.path.join(output_dir, "09_equilibrium_herding_poa.png")
        )
        PaperFigureVisualizer.plot_misspecification_trajectories(
            p6b_json, os.path.join(output_dir, "10_misspecification_mesa_trajectories.png")
        )
        PaperFigureVisualizer.plot_cartel_collusion_breakdown(
            p6c_json, os.path.join(output_dir, "11_cartel_collusion_breakdown.png")
        )
        PaperFigureVisualizer.plot_prospect_rbi_sensitivity_heatmaps(
            p6c_json, os.path.join(output_dir, "12_prospect_rbi_sensitivity_heatmaps.png")
        )

    # Sync PNGs to web/public/visuals/
    for fname in sorted(os.listdir(output_dir)):
        if fname.endswith(".png"):
            shutil.copy2(os.path.join(output_dir, fname), os.path.join(web_visuals_dir, fname))

    elapsed = time.perf_counter() - t0
    print(f"\nSUCCESS: All live-computed visuals generated & synced to web/public/visuals in {elapsed:.2f}s!")


if __name__ == "__main__":
    main()
