"""
File: src/visualization/stress_test_visualizer.py
Role: Adversarial & Macro-Stress Visualizer
Description: Visualizes live system resilience from GameTheoreticRouter under:
  1. Adversarial Cartel Spoofing (+60% Pune bait) vs two-pass spatial consensus defense.
  2. Diesel Tariff Inflation & Congestion Elasticity Bifurcation (INR 70-150/L across
     gamma in [0.40, 0.721, 1.20]).
Dependencies: matplotlib, plotly, numpy, src.routing.*, src.visualization.utils
"""

import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import plotly.graph_objects as go

from src.routing.payoff_functions import inverse_demand_function
from src.routing.router import GameTheoreticRouter
from src.visualization.utils import safe_savefig


class StressTestVisualizer:
    """Renders live scientific visualizations for Cartel Defense and Diesel Stress Tests."""

    @staticmethod
    def plot_cartel_defense(save_png_path: str = None, save_html_path: str = None):
        mandis = ["Pune APMC", "Vashi (Mumbai) APMC", "Kolhapur APMC", "Solapur APMC"]
        labels = ["Pune APMC\n(Targeted)", "Vashi APMC", "Kolhapur APMC", "Solapur APMC"]
        authentic_prices = np.array([25000.0, 26500.0, 22000.0, 19500.0])
        capacities = np.array([600.0, 500.0, 350.0, 300.0])
        distances = np.array([90.0, 175.0, 240.0, 260.0])
        total_volume = 900.0

        inter_dists = np.array([
            [0.0, 148.0, 233.0, 254.0],
            [148.0, 0.0, 375.0, 395.0],
            [233.0, 375.0, 0.0, 234.0],
            [254.0, 395.0, 234.0, 0.0],
        ])
        spatial_weights = np.exp(-(inter_dists ** 2) / (2.0 * (180.0 ** 2)))

        spoofed_prices = authentic_prices.copy()
        spoofed_prices[0] = 40000.0

        naive_router = GameTheoreticRouter(state="Maharashtra", enable_adversarial_defense=False)
        naive_alloc = naive_router.generate_recommendation(
            mandis, spoofed_prices, distances, total_volume, capacities
        )
        defended_router = GameTheoreticRouter(state="Maharashtra", enable_adversarial_defense=True, divergence_threshold=0.35)
        defended_alloc, diag = defended_router.generate_recommendation(
            mandis, spoofed_prices, distances, total_volume, capacities,
            spatial_weights=spatial_weights, return_defense_diagnostics=True,
        )

        sanitized_prices = diag["sanitized_prices"]
        naive_clearing = [
            inverse_demand_function(authentic_prices[i], (naive_alloc.get(mandis[i], 0.0) / 100.0) * total_volume, capacities[i])
            for i in range(4)
        ]
        defended_clearing = [
            inverse_demand_function(authentic_prices[i], (defended_alloc.get(mandis[i], 0.0) / 100.0) * total_volume, capacities[i])
            for i in range(4)
        ]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
        x = np.arange(len(labels))
        width = 0.26

        ax1 = axes[0]
        ax1.bar(x - width, authentic_prices, width, label="Authentic Baseline Price", color="#4daf4a", alpha=0.85)
        ax1.bar(x, spoofed_prices, width, label="Cartel Spoofed Price (+60% Pump)", color="#e41a1c", alpha=0.85)
        ax1.bar(x + width, sanitized_prices, width, label="Two-Pass Consensus Sanitized", color="#377eb8", alpha=0.85)
        ax1.set_title("(A) Two-Pass Spatial Neighbor Consensus Defense", fontweight="bold", pad=15)
        ax1.set_ylabel("Reported Price (INR / tonne)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontweight="bold")
        ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax1.set_ylim(0, 48000)
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.annotate(
            f"Flagged Anomaly!\n(+{diag['divergence_pct'][0]:.1f}% vs Consensus)",
            xy=(0, spoofed_prices[0]),
            xytext=(0.25, 42000),
            arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
            fontweight="bold",
            color="crimson",
        )

        ax2 = axes[1]
        width2 = 0.35
        ax2.bar(x - width2 / 2, naive_clearing, width2, label="Naive Router Clearing", color="#fb8072", alpha=0.9)
        ax2.bar(x + width2 / 2, defended_clearing, width2, label="Defended Router Clearing", color="#2ca02c", alpha=0.9)
        ax2.set_title("(B) Post-Arrival Clearing Price Recovery", fontweight="bold", pad=15)
        ax2.set_ylabel("Realized Price (INR / tonne)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax2.set_ylim(0, 32000)
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, linestyle=":", alpha=0.6)

        crash_pct = ((naive_clearing[0] - authentic_prices[0]) / authentic_prices[0]) * 100.0
        recovery_pct = ((defended_clearing[0] - naive_clearing[0]) / naive_clearing[0]) * 100.0
        ax2.annotate(
            f"{crash_pct:.1f}% Severe Crash!",
            xy=(0 - width2 / 2, naive_clearing[0]),
            xytext=(-0.35, 11500),
            arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
            fontweight="bold",
            color="crimson",
        )
        ax2.annotate(
            f"Trap Neutralized!\n(+{recovery_pct:.1f}% Clearing Recovery)",
            xy=(0 + width2 / 2, defended_clearing[0]),
            xytext=(0.15, 28000),
            arrowprops=dict(arrowstyle="->", color="darkgreen", lw=1.5),
            fontweight="bold",
            color="darkgreen",
        )

        plt.suptitle("Adversarial Cartel Defense: Neutralizing Predatory Price-Pump Traps", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved cartel defense figure to: {save_png_path}")
        plt.close(fig)

    @staticmethod
    def plot_diesel_bifurcation(save_png_path: str = None, save_html_path: str = None):
        """Computes live diesel tariff bifurcation curves directly from GameTheoreticRouter."""
        mandis = ["Pune APMC (Local)", "Nashik APMC (Mid)", "Vashi Mumbai (Distant)"]
        distances = np.array([90.0, 135.0, 175.0])
        base_prices = np.array([24500.0, 25200.0, 26800.0])
        capacities = np.array([500.0, 400.0, 600.0])
        commercial_mileage = 4.0
        diesel_prices = np.arange(70.0, 155.0, 10.0)

        router = GameTheoreticRouter(state="DEFAULT", enable_adversarial_defense=False)

        def _sweep(volume: float, gamma: float):
            shares = []
            for dp in diesel_prices:
                alloc = router.generate_recommendation(
                    mandis, base_prices, distances, volume, capacities,
                    diesel_price=float(dp), elasticity=gamma, truck_mileage=commercial_mileage,
                )
                shares.append(alloc.get(mandis[2], 0.0))
            return np.array(shares, dtype=np.float64)

        vashi_std = _sweep(400.0, 0.721)
        vashi_surge_04 = _sweep(600.0, 0.40)
        vashi_surge_072 = _sweep(600.0, 0.721)
        vashi_surge_12 = _sweep(600.0, 1.20)

        fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
        ax.plot(diesel_prices, vashi_std, "o-", color="#d95f02", lw=2.5, ms=7, label="Standard Harvest (V=400t, γ=0.721)")
        ax.plot(diesel_prices, vashi_surge_04, "d-.", color="#377eb8", lw=2.0, ms=6, label="Surge Harvest (V=600t, γ=0.40 Low Sensitivity)")
        ax.plot(diesel_prices, vashi_surge_072, "s--", color="#1b9e77", lw=2.2, ms=6, label="Surge Harvest (V=600t, γ=0.721 Baseline)")
        ax.plot(diesel_prices, vashi_surge_12, "^:", color="#7570b3", lw=2.0, ms=6, label="Surge Harvest (V=600t, γ=1.20 High Sensitivity)")

        ax.axvline(110.0, color="crimson", ls="--", lw=1.8, alpha=0.8)
        ax.annotate(
            "Critical Tipping Point D* = INR 110/L\n(Phase Transition to Localized Lock-in)",
            xy=(110, 50),
            xytext=(115, 65),
            arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
            fontweight="bold",
            color="crimson",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fee0d2", edgecolor="crimson"),
        )
        ax.set_title("Diesel Price Sensitivity & Economic Bifurcation (Commercial Freight: 4.0 km/L)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Diesel Tariff (INR / Liter)", fontweight="bold")
        ax.set_ylabel("Long-Haul Allocation to Vashi Metro (%)", fontweight="bold")
        ax.set_xticks(diesel_prices)
        ax.set_ylim(-5, 110)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
        ax.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()

        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved diesel bifurcation figure to: {save_png_path}")
        plt.close(fig)

        if save_html_path:
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_std, mode="lines+markers", name="Standard Harvest (V=400t, γ=0.721)", line=dict(color="#d95f02", width=3)))
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_surge_04, mode="lines+markers", name="Surge (V=600t, γ=0.40)", line=dict(color="#377eb8", width=2, dash="dashdot")))
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_surge_072, mode="lines+markers", name="Surge (V=600t, γ=0.721)", line=dict(color="#1b9e77", width=2.5, dash="dash")))
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_surge_12, mode="lines+markers", name="Surge (V=600t, γ=1.20)", line=dict(color="#7570b3", width=2, dash="dot")))
            fig_p.add_vline(x=110, line_dash="dash", line_color="crimson", annotation_text="Tipping Point D*=110")
            fig_p.update_layout(
                title="Diesel Tariff Sensitivity & Bifurcation (Live Computed)",
                xaxis_title="Diesel Tariff (INR / L)",
                yaxis_title="Long-Haul Dispatch Share (%)",
                template="plotly_white",
                height=500,
            )
            os.makedirs(os.path.dirname(os.path.abspath(save_html_path)), exist_ok=True)
            fig_p.write_html(save_html_path)
            print(f"Saved diesel bifurcation HTML to: {save_html_path}")
