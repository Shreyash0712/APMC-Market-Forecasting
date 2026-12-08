"""
File: src/visualization/multi_origin_visualizer.py
Role: Multi-Origin Routing Visualizer
Description: Computes and visualizes the live Joint Multi-Origin Wardrop Equilibrium
vs Independent Single-Origin Routing across Nashik, Sangli, and Satara dispatching to
Pune, Vashi, Kolhapur, and Solapur. No hardcoded outputs.
Dependencies: matplotlib, plotly, numpy, src.routing.*, src.visualization.utils
"""

import os
import time
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import plotly.graph_objects as go

from src.routing.multi_origin_router import MultiOriginRouter
from src.routing.payoff_functions import inverse_demand_function
from src.routing.router import GameTheoreticRouter
from src.visualization.utils import safe_savefig


class MultiOriginVisualizer:
    """Renders live visual analytics for Multi-Origin Joint Beckmann Congestion Routing."""

    @staticmethod
    def plot_multi_origin_comparison(save_png_path: str = None, save_html_path: str = None):
        origins = [
            {"name": "Nashik Belt", "volume_tonnes": 1200.0},
            {"name": "Sangli Belt", "volume_tonnes": 900.0},
            {"name": "Satara Belt", "volume_tonnes": 600.0},
        ]
        destinations = [
            {"name": "Pune APMC", "base_price": 26000.0, "capacity": 1100.0},
            {"name": "Vashi (Mumbai) APMC", "base_price": 30000.0, "capacity": 900.0},
            {"name": "Kolhapur APMC", "base_price": 22000.0, "capacity": 500.0},
            {"name": "Solapur APMC", "base_price": 19000.0, "capacity": 400.0},
        ]
        distance_matrix_km = np.array([
            [210.0, 165.0, 390.0, 340.0],
            [230.0, 375.0, 50.0, 210.0],
            [110.0, 260.0, 120.0, 220.0],
        ])

        dest_names = [d["name"] for d in destinations]
        dest_prices = [d["base_price"] for d in destinations]
        capacities = [d["capacity"] for d in destinations]

        # 1. Independent Single-Origin Baseline
        single_router = GameTheoreticRouter(state="Maharashtra")
        uncoord_influx = np.zeros(len(destinations))
        for o_idx, o in enumerate(origins):
            recs = single_router.generate_recommendation(
                mandi_names=dest_names,
                predicted_prices=dest_prices,
                distances=distance_matrix_km[o_idx, :],
                total_village_volume=o["volume_tonnes"],
                baseline_capacities=capacities,
            )
            for d_idx, d_name in enumerate(dest_names):
                uncoord_influx[d_idx] += (recs.get(d_name, 0.0) / 100.0) * o["volume_tonnes"]

        uncoord_prices = [
            inverse_demand_function(dest_prices[i], uncoord_influx[i], capacities[i])
            for i in range(len(destinations))
        ]
        pdi_uncoord = float(np.std(uncoord_prices) / np.mean(uncoord_prices))

        # 2. Joint Multi-Origin Equilibrium
        multi_router = MultiOriginRouter(state="Maharashtra")
        _ = multi_router.route_multiple_origins(origins, destinations, distance_matrix_km)
        t0 = time.perf_counter()
        joint = multi_router.route_multiple_origins(origins, destinations, distance_matrix_km)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        coord_influx = [joint["destination_market_states"][n]["total_arriving_tonnes"] for n in dest_names]
        coord_prices = [joint["destination_market_states"][n]["clearing_price_per_tonne"] for n in dest_names]
        pdi_coord = float(np.std(coord_prices) / np.mean(coord_prices))
        pdi_drop_pct = ((pdi_uncoord - pdi_coord) / max(1e-9, pdi_uncoord)) * 100.0

        mandis_labels = ["Pune APMC", "Vashi (Mumbai)", "Kolhapur APMC", "Solapur APMC"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
        x = np.arange(len(mandis_labels))
        width = 0.35

        # Panel 1: Volume vs Capacity
        ax1 = axes[0, 0]
        ax1.bar(x - width / 2, uncoord_influx, width, label="Uncoordinated Influx", color="#e41a1c", alpha=0.85)
        ax1.bar(x + width / 2, coord_influx, width, label="Coordinated Equilibrium Influx", color="#377eb8", alpha=0.85)
        ax1.scatter(x, capacities, color="black", marker="_", s=400, linewidth=2.5, zorder=5, label="Absorption Capacity")
        ax1.set_title("(A) Terminal Mandi Arrival Volume vs Capacity", fontweight="bold")
        ax1.set_ylabel("Arrival Volume (Tonnes)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(mandis_labels, fontweight="bold")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, linestyle=":", alpha=0.6)
        vashi_util = (uncoord_influx[1] / capacities[1]) * 100.0
        ax1.annotate(
            f"{vashi_util:.1f}% Overload!",
            xy=(1 - width / 2, uncoord_influx[1]),
            xytext=(1 - 0.15, max(uncoord_influx) * 0.88),
            arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
            fontweight="bold",
            color="crimson",
        )

        # Panel 2: Clearing Prices
        ax2 = axes[0, 1]
        ax2.bar(x - width / 2, uncoord_prices, width, label="Uncoordinated Clearing Price", color="#fb8072", alpha=0.9)
        ax2.bar(x + width / 2, coord_prices, width, label="Coordinated Clearing Price", color="#4daf4a", alpha=0.9)
        ax2.set_title("(B) Terminal Market Clearing Price (Post-Arrival)", fontweight="bold")
        ax2.set_ylabel("Price (INR / tonne)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(mandis_labels, fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, linestyle=":", alpha=0.6)
        vashi_jump = ((coord_prices[1] - uncoord_prices[1]) / max(1.0, uncoord_prices[1])) * 100.0
        ax2.annotate(
            f"+{vashi_jump:.1f}% Recovery\n(INR {uncoord_prices[1]:,.0f} -> {coord_prices[1]:,.0f})",
            xy=(1 + width / 2, coord_prices[1]),
            xytext=(0.75, coord_prices[1] * 0.58),
            arrowprops=dict(arrowstyle="->", color="darkgreen", lw=1.5),
            fontweight="bold",
            color="darkgreen",
        )

        # Panel 3: PDI Comparison
        ax3 = axes[1, 0]
        bars5 = ax3.bar(
            ["Independent Routing\n(Uncoordinated)", "Joint Wardrop Equilibrium\n(Coordinated)"],
            [pdi_uncoord, pdi_coord],
            color=["#e41a1c", "#2ca02c"],
            width=0.45,
            edgecolor="black",
            linewidth=1.2,
        )
        ax3.set_ylabel("Price Dispersion Index (CV)", fontweight="bold")
        ax3.set_title("(C) Regional Market Integration & Volatility Index", fontweight="bold")
        ax3.set_ylim(0, max(0.45, pdi_uncoord * 1.25))
        for bar in bars5:
            h = bar.get_height()
            ax3.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")
        ax3.text(
            0.5,
            0.78,
            f"{pdi_drop_pct:.2f}% Volatility Collapse!\nSolved in {solve_ms:.2f} ms",
            transform=ax3.transAxes,
            ha="center",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#d4edda", edgecolor="#28a745"),
        )
        ax3.grid(True, linestyle=":", alpha=0.6)

        # Panel 4: Origin Dispatch Breakdown from live solver
        ax4 = axes[1, 1]
        origin_labels = [f"{o['name']}\n({o['volume_tonnes']:,.0f}t)" for o in origins]
        x_orig = np.arange(len(origins))
        bottom = np.zeros(len(origins))
        palette = ["#fdb462", "#386cb0", "#7fc97f", "#beaed4"]
        for d_idx, d_name in enumerate(dest_names):
            vals = np.array([
                joint["origin_recommendations"][o["name"]].get(d_name, {}).get("allocated_tonnes", 0.0)
                for o in origins
            ])
            if np.any(vals > 0):
                ax4.bar(x_orig, vals, 0.5, bottom=bottom, label=f"-> {d_name}", color=palette[d_idx % len(palette)])
                bottom += vals
        ax4.set_title("(D) Optimal Multi-Origin Dispatch Split (Wardrop Equilibrium)", fontweight="bold")
        ax4.set_ylabel("Dispatch Volume (Tonnes)")
        ax4.set_xticks(x_orig)
        ax4.set_xticklabels(origin_labels, fontweight="bold")
        ax4.legend(loc="upper right", fontsize=8)
        ax4.grid(True, linestyle=":", alpha=0.6)

        plt.suptitle("Multi-Origin Distributed Game Theory: Resolving Cross-Village Arbitrage Gluts", fontsize=15, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved multi-origin figure to: {save_png_path}")
        plt.close(fig)

        if save_html_path:
            labels = [f"{o['name']} ({o['volume_tonnes']:.0f}t)" for o in origins] + dest_names
            sources, targets, values = [], [], []
            for o_idx, o in enumerate(origins):
                for d_idx, d_name in enumerate(dest_names):
                    tonnes = joint["origin_recommendations"][o["name"]].get(d_name, {}).get("allocated_tonnes", 0.0)
                    if tonnes > 0:
                        sources.append(o_idx)
                        targets.append(len(origins) + d_idx)
                        values.append(tonnes)

            fig_sankey = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=labels,
                    color=["#4575b4", "#74add1", "#abd9e9", "#fdae61", "#f46d43", "#a6d96a", "#fee090"],
                ),
                link=dict(source=sources, target=targets, value=values),
            )])
            fig_sankey.update_layout(
                title_text="Multi-Origin Coordinated Dispatch Network (Live Wardrop Sankey Flow)",
                font_size=12,
                height=550,
                template="plotly_white",
            )
            os.makedirs(os.path.dirname(os.path.abspath(save_html_path)), exist_ok=True)
            fig_sankey.write_html(save_html_path)
            print(f"Saved multi-origin Sankey HTML to: {save_html_path}")
