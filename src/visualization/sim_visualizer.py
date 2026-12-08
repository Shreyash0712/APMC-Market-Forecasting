"""
File: src/visualization/sim_visualizer.py
Role: Simulation Visualization Engine
Description: Generates publication-grade scientific figures and interactive browser charts
for the Mesa Agent-Based Simulation (Herding vs Wardrop Equilibrium, Compliance Trust
Spectrum, and Flood Disruption Rerouting) strictly from computed simulation metrics.
Dependencies: matplotlib, plotly, pandas, numpy, src.visualization.utils
"""

import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.utils import safe_savefig


def _get_style_ctx():
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    return plt.style.context(style)


class SimulationVisualizer:
    """Renders scientific comparisons and interactive telemetry for APMC Agent-Based Simulations."""

    @staticmethod
    def plot_herding_vs_wardrop(
        df_baseline: pd.DataFrame,
        df_intervention: pd.DataFrame,
        save_png_path: str = None,
        save_html_path: str = None,
        market_a_capacity: float = 500.0,
    ):
        days = list(range(1, len(df_baseline) + 1))
        c_mkt_a, c_mkt_b, c_mkt_c = "#d95f02", "#7570b3", "#1b9e77"
        c_base, c_inter = "#e41a1c", "#377eb8"

        with _get_style_ctx():
            fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

            ax1 = axes[0, 0]
            ax1.plot(days, df_baseline["Market_A_Price"], label="Market A (Baseline)", color=c_mkt_a, ls="--", alpha=0.8, lw=1.8)
            ax1.plot(days, df_baseline["Market_B_Price"], label="Market B (Baseline)", color=c_mkt_b, ls="--", alpha=0.8, lw=1.8)
            ax1.plot(days, df_baseline["Market_C_Price"], label="Market C (Baseline)", color=c_mkt_c, ls="--", alpha=0.8, lw=1.8)
            ax1.plot(days, df_intervention["Market_A_Price"], label="Market A (Wardrop)", color=c_mkt_a, lw=2.5)
            ax1.plot(days, df_intervention["Market_B_Price"], label="Market B (Wardrop)", color=c_mkt_b, lw=2.5)
            ax1.plot(days, df_intervention["Market_C_Price"], label="Market C (Wardrop)", color=c_mkt_c, lw=2.5)
            ax1.set_title("(A) 30-Day Market Price Dynamics (Clearing Equivalence)", fontweight="bold")
            ax1.set_xlabel("Simulation Day")
            ax1.set_ylabel("Clearing Price (INR / tonne)")
            ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)
            ax1.grid(True, linestyle=":", alpha=0.6)

            ax2 = axes[0, 1]
            pdi_base_mean = float(df_baseline["Price_Dispersion_Index"].mean())
            pdi_inter_mean = float(df_intervention["Price_Dispersion_Index"].mean())
            improvement = ((pdi_base_mean - pdi_inter_mean) / max(1e-9, pdi_base_mean)) * 100.0
            ax2.plot(days, df_baseline["Price_Dispersion_Index"], label=f"Baseline PDI (Mean: {pdi_base_mean:.3f})", color=c_base, lw=2.2, ls="--")
            ax2.plot(days, df_intervention["Price_Dispersion_Index"], label=f"Wardrop PDI (Mean: {pdi_inter_mean:.3f})", color=c_inter, lw=2.5)
            ax2.fill_between(
                days,
                df_baseline["Price_Dispersion_Index"],
                df_intervention["Price_Dispersion_Index"],
                where=(df_baseline["Price_Dispersion_Index"] >= df_intervention["Price_Dispersion_Index"]),
                color=c_inter,
                alpha=0.15,
                label=f"Volatility Reduction (-{improvement:.1f}%)",
            )
            ax2.set_title("(B) Regional Price Dispersion Index (Macroeconomic Volatility)", fontweight="bold")
            ax2.set_xlabel("Simulation Day")
            ax2.set_ylabel("Coefficient of Variation (PDI)")
            ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)
            ax2.grid(True, linestyle=":", alpha=0.6)

            ax3 = axes[1, 0]
            ax3.plot(days, df_baseline["Market_A_Volume"], label="Market A Influx (Baseline)", color=c_mkt_a, ls="--", lw=1.8)
            ax3.plot(days, df_intervention["Market_A_Volume"], label="Market A Influx (Wardrop)", color=c_mkt_a, lw=2.5)
            ax3.axhline(market_a_capacity, color="black", ls=":", lw=1.5, label=f"Market A Capacity ({market_a_capacity:.0f}t)")
            ax3.set_title("(C) Daily Arrival Volumes vs Capacity Limits", fontweight="bold")
            ax3.set_xlabel("Simulation Day")
            ax3.set_ylabel("Arriving Volume (Tonnes)")
            ax3.legend(loc="upper right", fontsize=8, framealpha=0.9)
            ax3.grid(True, linestyle=":", alpha=0.6)

            ax4 = axes[1, 1]
            ax4.plot(days, df_baseline["Avg_Farmer_Profit"], label="Baseline Avg Profit", color=c_base, ls="--", lw=1.8)
            ax4.plot(days, df_intervention["Avg_Farmer_Profit"], label="Wardrop Avg Profit", color=c_inter, lw=2.5)
            ax4.axhline(0, color="gray", ls="-", lw=0.8)
            ax4.set_title("(D) Average Daily Farmer Net Income", fontweight="bold")
            ax4.set_xlabel("Simulation Day")
            ax4.set_ylabel("Net Income (INR / farmer)")
            ax4.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
            ax4.legend(loc="upper right", fontsize=8, framealpha=0.9)
            ax4.grid(True, linestyle=":", alpha=0.6)

            plt.suptitle(
                "APMC Agent-Based Simulation: Herding Dilemma vs Game-Theoretic Wardrop Routing",
                fontsize=14,
                fontweight="bold",
                y=0.98,
            )
            plt.tight_layout(rect=[0, 0, 1, 0.96])

            if save_png_path:
                safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
                print(f"Saved publication figure to: {save_png_path}")
            plt.close(fig)

        if save_html_path:
            fig_plotly = make_subplots(
                rows=2,
                cols=2,
                subplot_titles=(
                    "30-Day Market Price Dynamics",
                    "Price Dispersion Index (Macro Volatility)",
                    "Market A Arrival Volume vs Capacity",
                    "Farmer Net Daily Earnings",
                ),
            )
            fig_plotly.add_trace(go.Scatter(x=days, y=df_baseline["Market_A_Price"], mode="lines", name="Baseline Mkt A", line=dict(dash="dash", color=c_mkt_a)), row=1, col=1)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_intervention["Market_A_Price"], mode="lines", name="Wardrop Mkt A", line=dict(color=c_mkt_a, width=3)), row=1, col=1)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_baseline["Market_B_Price"], mode="lines", name="Baseline Mkt B", line=dict(dash="dash", color=c_mkt_b)), row=1, col=1)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_intervention["Market_B_Price"], mode="lines", name="Wardrop Mkt B", line=dict(color=c_mkt_b, width=3)), row=1, col=1)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_baseline["Price_Dispersion_Index"], mode="lines", name="Baseline PDI", line=dict(dash="dash", color=c_base)), row=1, col=2)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_intervention["Price_Dispersion_Index"], mode="lines", name="Wardrop PDI", line=dict(color=c_inter, width=3)), row=1, col=2)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_baseline["Market_A_Volume"], mode="lines", name="Mkt A Influx (Baseline)", line=dict(dash="dash", color="crimson")), row=2, col=1)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_intervention["Market_A_Volume"], mode="lines", name="Mkt A Influx (Wardrop)", line=dict(color="royalblue", width=3)), row=2, col=1)
            fig_plotly.add_hline(y=market_a_capacity, line_dash="dot", line_color="black", annotation_text=f"Capacity ({market_a_capacity:.0f}t)", row=2, col=1)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_baseline["Avg_Farmer_Profit"], mode="lines", name="Baseline Net Payoff", line=dict(dash="dash", color="firebrick")), row=2, col=2)
            fig_plotly.add_trace(go.Scatter(x=days, y=df_intervention["Avg_Farmer_Profit"], mode="lines", name="Wardrop Net Payoff", line=dict(color="forestgreen", width=3)), row=2, col=2)
            fig_plotly.update_layout(title_text="APMC Agent-Based Simulation Interactive Visualizer", template="plotly_white", height=750, hovermode="x unified")
            os.makedirs(os.path.dirname(os.path.abspath(save_html_path)), exist_ok=True)
            fig_plotly.write_html(save_html_path)
            print(f"Saved interactive HTML to: {save_html_path}")

    @staticmethod
    def plot_compliance_trust_spectrum(trust_data: dict, save_png_path: str = None):
        """Plots macroeconomic volatility and 25-day mean farmer profit across compliance regimes."""
        regimes = ["0% (Herding)", "35% (Black-Box AI)", "85% (Explainable AI)", "100% (Full Equilibrium)"]
        pdi_values = [
            float(trust_data["pdi_zero"]),
            float(trust_data["pdi_blackbox"]),
            float(trust_data["pdi_explainable"]),
            float(trust_data["pdi_full"]),
        ]
        profits = [
            float(trust_data["prof_zero"]),
            float(trust_data["prof_blackbox"]),
            float(trust_data["prof_explainable"]),
            float(trust_data["prof_full"]),
        ]

        with _get_style_ctx():
            fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=300)
            x = np.arange(len(regimes))
            width = 0.35
            color_pdi, color_profit = "#d95f02", "#1b9e77"

            b1 = ax1.bar(x - width / 2, pdi_values, width, label="Price Dispersion Index (PDI)", color=color_pdi, alpha=0.85)
            ax1.set_ylabel("Price Dispersion Index (Lower is Better)", color=color_pdi, fontweight="bold")
            ax1.tick_params(axis="y", labelcolor=color_pdi)
            ax1.set_ylim(0, max(1.0, max(pdi_values) * 1.25))
            ax1.set_xticks(x)
            ax1.set_xticklabels(regimes, fontweight="bold")

            ax2 = ax1.twinx()
            b2 = ax2.bar(x + width / 2, profits, width, label="Mean Daily Farmer Profit (INR)", color=color_profit, alpha=0.85)
            ax2.set_ylabel("Mean Daily Net Profit (INR)", color=color_profit, fontweight="bold")
            ax2.tick_params(axis="y", labelcolor=color_profit)
            ax2.axhline(0, color="black", ls="--", lw=0.8)
            ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

            handles = [b1, b2]
            labels = [h.get_label() for h in handles]
            ax1.legend(handles, labels, loc="upper left", frameon=True)
            plt.title("Impact of Explainability Trust & Compliance on Regional Agricultural Economy", fontsize=13, fontweight="bold")
            fig.tight_layout()

            if save_png_path:
                safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
                print(f"Saved compliance spectrum figure to: {save_png_path}")
            plt.close(fig)

    @staticmethod
    def plot_flood_rerouting(naive_profit: float, defended_profit: float, save_png_path: str = None):
        """Visualizes economic protection delivered by dynamic flood rerouting."""
        with _get_style_ctx():
            fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
            bars = ["Naive Router\n(No Disruption Aware)", "Disruption-Aware Router\n(Dynamic Rerouting)"]
            profits = [float(naive_profit), float(defended_profit)]
            colors = ["#e41a1c", "#2ca02c"]

            rects = ax.bar(bars, profits, color=colors, width=0.5, edgecolor="black", lw=1.2)
            ax.set_ylabel("Mean Daily Farmer Profit (INR)", fontweight="bold")
            ax.set_title("Severe Monsoon Flood Stress Test (July 2023 Case)\nPhysical Highway Impedance Rerouting", fontweight="bold")
            ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

            improvement = ((defended_profit - naive_profit) / max(1.0, abs(naive_profit))) * 100.0
            for rect in rects:
                height = rect.get_height()
                ax.annotate(
                    f"INR {height:,.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )

            ax.text(
                0.5,
                0.85,
                f"Protection Gain: +{improvement:.2f}%",
                transform=ax.transAxes,
                ha="center",
                fontsize=11,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#d4edda", edgecolor="#28a745"),
            )
            ax.set_ylim(0, max(profits) * 1.25)
            plt.tight_layout()

            if save_png_path:
                safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
                print(f"Saved flood rerouting figure to: {save_png_path}")
            plt.close(fig)
