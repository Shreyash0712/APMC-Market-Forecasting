"""
File: scripts/generate_phase6d_artifacts.py
Role: Phase 6D Master Artifact Generator
Description: Generates the five multi-panel 300-DPI paper figures (08 through 12) in
docs/visuals/ (synced to web/public/visuals/) and the consolidated booktabs LaTeX
tables in docs/tables/phase6_latex_tables.tex strictly from verified Phase 6A-6C JSONs
and live multi-seed Mesa misspecification trajectories.
Dependencies: os, sys, time, shutil, src.visualization.paper_figures, src.visualization.latex_tables
"""

import os
import shutil
import sys
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.visualization.latex_tables import generate_all_latex_tables
from src.visualization.paper_figures import PaperFigureVisualizer


def main():
    t0 = time.perf_counter()
    print("==================================================================")
    print("     PHASE 6D: PAPER FIGURES & LATEX TABLE ARTIFACT GENERATOR")
    print("==================================================================\n")

    p6a_json = os.path.join(BASE_DIR, "data", "processed", "phase6a", "phase6a_benchmark_results.json")
    p6b_json = os.path.join(BASE_DIR, "data", "processed", "phase6b", "phase6b_benchmark_results.json")
    p6c_json = os.path.join(BASE_DIR, "data", "processed", "phase6c", "phase6c_benchmark_results.json")

    for req_path in (p6a_json, p6b_json, p6c_json):
        if not os.path.exists(req_path):
            raise FileNotFoundError(f"Missing required benchmark JSON: {req_path}")

    visuals_dir = os.path.join(BASE_DIR, "docs", "visuals")
    web_visuals_dir = os.path.join(BASE_DIR, "web", "public", "visuals")
    tables_path = os.path.join(BASE_DIR, "docs", "tables", "phase6_latex_tables.tex")
    os.makedirs(visuals_dir, exist_ok=True)
    os.makedirs(web_visuals_dir, exist_ok=True)

    print("[1/6] Generating Figure 08: Forecasting Baselines & Calibration...")
    PaperFigureVisualizer.plot_forecasting_baselines_and_calibration(
        p6a_json, os.path.join(visuals_dir, "08_forecasting_baselines_calibration.png")
    )

    print("[2/6] Generating Figure 09: Equilibrium vs. Herding & Price of Anarchy...")
    PaperFigureVisualizer.plot_equilibrium_herding_poa(
        p6b_json, os.path.join(visuals_dir, "09_equilibrium_herding_poa.png")
    )

    print("[3/6] Generating Figure 10: Live Mismatch-Robust Mesa Trajectories...")
    PaperFigureVisualizer.plot_misspecification_trajectories(
        p6b_json, os.path.join(visuals_dir, "10_misspecification_mesa_trajectories.png")
    )

    print("[4/6] Generating Figure 11: Cartel Collusion Breakdown (10%-60%)...")
    PaperFigureVisualizer.plot_cartel_collusion_breakdown(
        p6c_json, os.path.join(visuals_dir, "11_cartel_collusion_breakdown.png")
    )

    print("[5/6] Generating Figure 12: Prospect Theory & RBI Sensitivity Heatmaps...")
    PaperFigureVisualizer.plot_prospect_rbi_sensitivity_heatmaps(
        p6c_json, os.path.join(visuals_dir, "12_prospect_rbi_sensitivity_heatmaps.png")
    )

    print("[6/6] Generating consolidated booktabs LaTeX tables...")
    generate_all_latex_tables(p6a_json, p6b_json, p6c_json, tables_path)

    for fname in sorted(os.listdir(visuals_dir)):
        if fname.endswith(".png"):
            shutil.copy2(os.path.join(visuals_dir, fname), os.path.join(web_visuals_dir, fname))

    elapsed = time.perf_counter() - t0
    print(f"\nSUCCESS: Phase 6D figures & LaTeX tables generated and synced in {elapsed:.2f}s!")


if __name__ == "__main__":
    main()
