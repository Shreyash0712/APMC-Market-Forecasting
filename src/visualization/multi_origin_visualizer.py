"""
File: src/visualization/multi_origin_visualizer.py
Role: Multi-Origin Routing Visualizer
Description: Visualizes the macroeconomic resolution of the Tragedy of the Commons 
across multi-village dispatches (Nashik, Sangli, Satara) into shared terminal mandis 
(Pune, Vashi, Kolhapur, Solapur). Generates comparative allocation matrices, 
capacity utilization plots, and clearing price recovery charts.
Dependencies: matplotlib, plotly, numpy, pandas
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import plotly.graph_objects as go
from src.visualization.utils import safe_savefig

class MultiOriginVisualizer:
    """Renders visual analytics for Multi-Origin Joint Beckmann Congestion Routing."""

    @staticmethod
    def plot_multi_origin_comparison(save_png_path: str = None, save_html_path: str = None):
        """
        Plots a 4-panel comprehensive visual of Multi-Origin equilibrium:
        1. Mandi Influx & Capacity Overload (Uncoordinated vs Coordinated)
        2. Terminal Market Clearing Prices (Preventing the Vashi crash)
        3. Regional Price Dispersion Index (PDI) 77.5% Collapse
        4. Origin-to-Destination Dispatch Flow Distribution
        """
        mandis = ["Pune APMC", "Vashi (Mumbai)", "Kolhapur APMC", "Solapur APMC"]
        capacities = [1100.0, 900.0, 500.0, 400.0]
        
        # Influx data
        uncoord_influx = [112.3, 2587.7, 0.0, 0.0]
        coord_influx = [1276.3, 1200.4, 223.3, 0.0]
        
        # Clearing prices
        uncoord_prices = [26000.0, 7761.52, 22000.0, 19000.0]
        coord_prices = [23162.44, 23583.38, 22000.0, 19000.0]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
        
        # -------------------------------------------------------------
        # Panel 1: Terminal Mandi Influx vs Capacity Limits
        # -------------------------------------------------------------
        ax1 = axes[0, 0]
        x = np.arange(len(mandis))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, uncoord_influx, width, label="Uncoordinated Influx (Tragedy of Commons)", color="#e41a1c", alpha=0.85)
        bars2 = ax1.bar(x + width/2, coord_influx, width, label="Coordinated Equilibrium Influx", color="#377eb8", alpha=0.85)
        
        # Draw capacity markers
        ax1.scatter(x, capacities, color="black", marker="_", s=400, linewidth=2.5, zorder=5, label="Absorption Capacity")
        
        ax1.set_title("(A) Terminal Mandi Arrival Volume vs Capacity", fontweight="bold")
        ax1.set_ylabel("Arrival Volume (Tonnes)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(mandis, fontweight="bold")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, linestyle=":", alpha=0.6)
        
        # Highlight Vashi overload
        ax1.annotate("287.5% Overload!\n(Severe Glut)", xy=(1 - width/2, 2587.7), xytext=(1 - 0.2, 2200),
                     arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
                     fontweight="bold", color="crimson")
                     
        # -------------------------------------------------------------
        # Panel 2: Market Clearing Prices (+203.8% Recovery in Vashi)
        # -------------------------------------------------------------
        ax2 = axes[0, 1]
        bars3 = ax2.bar(x - width/2, uncoord_prices, width, label="Uncoordinated Clearing Price", color="#fb8072", alpha=0.9)
        bars4 = ax2.bar(x + width/2, coord_prices, width, label="Coordinated Clearing Price", color="#4daf4a", alpha=0.9)
        
        ax2.set_title("(B) Terminal Market Clearing Price (Post-Arrival)", fontweight="bold")
        ax2.set_ylabel("Price (INR / tonne)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(mandis, fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, linestyle=":", alpha=0.6)
        
        # Highlight price jump in Vashi
        ax2.annotate("+203.8% Price Recovery!\n(INR 7,761 -> 23,583)", xy=(1 + width/2, 23583.38), xytext=(0.8, 14000),
                     arrowprops=dict(arrowstyle="->", color="darkgreen", lw=1.5),
                     fontweight="bold", color="darkgreen")

        # -------------------------------------------------------------
        # Panel 3: Macro Volatility Index (PDI) Collapse
        # -------------------------------------------------------------
        ax3 = axes[1, 0]
        scenarios = ["Independent Routing\n(Uncoordinated)", "Joint Wardrop Equilibrium\n(Coordinated)"]
        pdi_vals = [0.3628, 0.0817]
        colors_pdi = ["#e41a1c", "#2ca02c"]
        
        bars5 = ax3.bar(scenarios, pdi_vals, color=colors_pdi, width=0.45, edgecolor="black", linewidth=1.2)
        ax3.set_ylabel("Price Dispersion Index (CV)", fontweight="bold")
        ax3.set_title("(C) Regional Market Integration & Volatility Index", fontweight="bold")
        ax3.set_ylim(0, 0.45)
        
        for bar in bars5:
            height = bar.get_height()
            ax3.annotate(f"{height:.4f}",
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 4), textcoords="offset points",
                         ha='center', va='bottom', fontweight="bold")
                         
        ax3.text(0.5, 0.78, "77.49% Volatility Collapse!\nSolved in 7.35 ms", 
                 transform=ax3.transAxes, ha="center", fontsize=11, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#d4edda", edgecolor="#28a745"))
        ax3.grid(True, linestyle=":", alpha=0.6)

        # -------------------------------------------------------------
        # Panel 4: Multi-Origin Origin Dispatch Breakdown
        # -------------------------------------------------------------
        ax4 = axes[1, 1]
        origins = ["Nashik Belt\n(1,200t)", "Sangli Belt\n(900t)", "Satara Belt\n(600t)"]
        # Coordinated flows:
        # Nashik -> Vashi: 1200t
        # Sangli -> Pune: 676.7t, Kolhapur: 223.3t
        # Satara -> Pune: 600t
        pune_shares = [0.0, 676.7, 600.0]
        vashi_shares = [1200.0, 0.0, 0.0]
        kolhapur_shares = [0.0, 223.3, 0.0]
        
        x_orig = np.arange(len(origins))
        w_orig = 0.5
        
        b1 = ax4.bar(x_orig, vashi_shares, w_orig, label="-> Vashi APMC", color="#386cb0")
        b2 = ax4.bar(x_orig, pune_shares, w_orig, bottom=vashi_shares, label="-> Pune APMC", color="#fdb462")
        bottom_3 = np.array(vashi_shares) + np.array(pune_shares)
        b3 = ax4.bar(x_orig, kolhapur_shares, w_orig, bottom=bottom_3, label="-> Kolhapur APMC", color="#7fc97f")
        
        ax4.set_title("(D) Optimal Multi-Origin Dispatch Split (Wardrop Equilibrium)", fontweight="bold")
        ax4.set_ylabel("Dispatch Volume (Tonnes)")
        ax4.set_xticks(x_orig)
        ax4.set_xticklabels(origins, fontweight="bold")
        ax4.legend(loc="upper right", fontsize=8)
        ax4.grid(True, linestyle=":", alpha=0.6)

        plt.suptitle("Multi-Origin Distributed Game Theory: Resolving Cross-Village Arbitrage Gluts", 
                     fontsize=15, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved multi-origin figure to: {save_png_path}")
        plt.close()

        # -------------------------------------------------------------
        # Interactive Plotly Flow / Sankey Representation
        # -------------------------------------------------------------
        if save_html_path:
            # Nodes: 0: Nashik, 1: Sangli, 2: Satara, 3: Pune, 4: Vashi, 5: Kolhapur, 6: Solapur
            labels = ["Nashik Belt (1200t)", "Sangli Belt (900t)", "Satara Belt (600t)",
                      "Pune APMC", "Vashi APMC", "Kolhapur APMC", "Solapur APMC"]
            
            # Links for Coordinated flow
            sources = [0, 1, 1, 2]
            targets = [4, 3, 5, 3]
            values =  [1200.0, 676.7, 223.3, 600.0]
            
            fig_sankey = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=labels,
                    color=["#4575b4", "#74add1", "#abd9e9", "#fdae61", "#f46d43", "#a6d96a", "#fee090"]
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                    color=["rgba(69, 117, 180, 0.4)", "rgba(116, 173, 209, 0.4)", "rgba(166, 217, 106, 0.4)", "rgba(171, 217, 233, 0.4)"]
                )
            )])
            
            fig_sankey.update_layout(
                title_text="Multi-Origin Coordinated Dispatch Network (Interactive Sankey Flow)",
                font_size=12,
                height=550,
                template="plotly_white"
            )
            os.makedirs(os.path.dirname(os.path.abspath(save_html_path)), exist_ok=True)
            fig_sankey.write_html(save_html_path)
            print(f"Saved multi-origin Sankey HTML to: {save_html_path}")
