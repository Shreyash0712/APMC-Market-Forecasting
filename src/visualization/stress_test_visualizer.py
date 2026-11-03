"""
File: src/visualization/stress_test_visualizer.py
Role: Adversarial & Macro-Stress Visualizer
Description: Visualizes system resilience under adversarial market cartel spoofing 
and macro-economic diesel fuel shocks. Plots spatial consensus defense sanitization, 
post-arrival clearing price recovery, and diesel sensitivity bifurcation curves (D* = INR 110/L).
Dependencies: matplotlib, plotly, numpy, pandas
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import plotly.graph_objects as go
from src.visualization.utils import safe_savefig

class StressTestVisualizer:
    """Renders scientific visualizations for Cartel Defense and Diesel Stress Tests."""

    @staticmethod
    def plot_cartel_defense(save_png_path: str = None, save_html_path: str = None):
        """
        Plots a dual-panel figure:
        Panel A: Cartel Spoofing vs Spatial Neighbor Consensus Sanitization
        Panel B: Post-Arrival Realized Clearing Price (Naive Crash vs Defended Stability)
        """
        mandis = ["Pune APMC\n(Targeted)", "Vashi APMC", "Kolhapur APMC", "Solapur APMC"]
        authentic_prices = [25000.0, 26500.0, 22000.0, 19500.0]
        spoofed_prices =   [40000.0, 26500.0, 22000.0, 19500.0]
        sanitized_prices = [27622.0, 26500.0, 22000.0, 19500.0]
        
        # Post arrival clearing prices
        naive_clearing =   [17433.19, 26500.0, 22000.0, 19500.0]
        defended_clearing = [23496.93, 26500.0, 22000.0, 19500.0]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
        
        # -------------------------------------------------------------
        # Panel 1: Price Spoofing & Spatial Consensus Sanitization
        # -------------------------------------------------------------
        ax1 = axes[0]
        x = np.arange(len(mandis))
        width = 0.26
        
        b1 = ax1.bar(x - width, authentic_prices, width, label="Authentic Baseline Price", color="#4daf4a", alpha=0.85)
        b2 = ax1.bar(x, spoofed_prices, width, label="Cartel Spoofed Price (+60% Pump)", color="#e41a1c", alpha=0.85)
        b3 = ax1.bar(x + width, sanitized_prices, width, label="Spatial Consensus Sanitized", color="#377eb8", alpha=0.85)
        
        ax1.set_title("(A) Spatial Graph Neighbor Consensus Defense", fontweight="bold", pad=15)
        ax1.set_ylabel("Reported Price (INR / tonne)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(mandis, fontweight="bold")
        ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax1.set_ylim(0, 48000)
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(True, linestyle=":", alpha=0.6)
        
        ax1.annotate("Flagged Anomaly!\n(+70.2% vs Consensus)", xy=(0, 40000), xytext=(0.25, 42000),
                     arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
                     fontweight="bold", color="crimson")
                     
        # -------------------------------------------------------------
        # Panel 2: Post-Arrival Clearing Price Protection
        # -------------------------------------------------------------
        ax2 = axes[1]
        width2 = 0.35
        
        b4 = ax2.bar(x - width2/2, naive_clearing, width2, label="Naive Router Clearing (No Defense)", color="#fb8072", alpha=0.9)
        b5 = ax2.bar(x + width2/2, defended_clearing, width2, label="Defended Router Clearing (Shielded)", color="#2ca02c", alpha=0.9)
        
        ax2.set_title("(B) Post-Arrival Clearing Price Recovery", fontweight="bold", pad=15)
        ax2.set_ylabel("Realized Price (INR / tonne)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(mandis, fontweight="bold")
        ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax2.set_ylim(0, 32000)
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(True, linestyle=":", alpha=0.6)
        
        ax2.annotate("-30.3% Severe Crash!\n(100% Glut Dump)", xy=(0 - width2/2, 17433.19), xytext=(-0.35, 12000),
                     arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
                     fontweight="bold", color="crimson")
                     
        ax2.annotate("Trap Neutralized!\n(+34.8% Income Recovery)", xy=(0 + width2/2, 23496.93), xytext=(0.15, 27500),
                     arrowprops=dict(arrowstyle="->", color="darkgreen", lw=1.5),
                     fontweight="bold", color="darkgreen")

        plt.suptitle("Adversarial Cartel Defense: Neutralizing Predatory Price-Pump Traps via Spatial Consensus",
                     fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved cartel defense figure to: {save_png_path}")
        plt.close()

    @staticmethod
    def plot_diesel_bifurcation(save_png_path: str = None, save_html_path: str = None):
        """
        Plots the Diesel Sensitivity Bifurcation curve across fuel prices (INR 70 to 150/L) 
        and demand elasticities, identifying the critical tipping point D* = INR 110/L.
        """
        diesel_prices = np.array([70, 80, 90, 100, 110, 120, 130, 140, 150])
        
        # Standard Harvest V = 400t
        # At 70-100: 100% Vashi. At 110+: 0% Vashi (100% Pune)
        vashi_share_std = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        # Surge Harvest V = 600t (Capacity saturated, retention valve)
        # Even at high diesel, around 12% is routed to Vashi to prevent local explosion
        vashi_share_surge = np.array([45.2, 42.1, 38.5, 33.2, 24.1, 19.5, 16.0, 13.8, 12.1])
        
        # Inelastic Demand (gamma = 1.20)
        vashi_share_inelastic = np.array([52.0, 49.3, 46.1, 41.5, 32.0, 26.4, 22.1, 18.9, 16.5])
        
        fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
        
        ax.plot(diesel_prices, vashi_share_std, 'o-', color="#d95f02", linewidth=2.5, markersize=7, 
                label="Standard Harvest (V=400t, γ=0.721)")
        ax.plot(diesel_prices, vashi_share_surge, 's--', color="#1b9e77", linewidth=2.2, markersize=6, 
                label="Surge Harvest (V=600t, γ=0.721)")
        ax.plot(diesel_prices, vashi_share_inelastic, '^:', color="#7570b3", linewidth=2.0, markersize=6, 
                label="Surge Inelastic Demand (V=600t, γ=1.20)")
        
        # Highlight D* = 110 tipping point
        ax.axvline(110.0, color="crimson", linestyle="--", linewidth=1.8, alpha=0.8)
        ax.annotate("Critical Tipping Point D* = INR 110/L\n(Phase Transition to Localized Lock-in)", 
                    xy=(110, 50), xytext=(115, 65),
                    arrowprops=dict(arrowstyle="->", color="crimson", lw=1.5),
                    fontweight="bold", color="crimson",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#fee0d2", edgecolor="crimson"))
                    
        ax.set_title("Diesel Price Sensitivity & Economic Bifurcation (Commercial Freight: 4.0 km/L)", 
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Diesel Tariff (INR / Liter)", fontweight="bold")
        ax.set_ylabel("Long-Haul Allocation to Vashi Metro (%)", fontweight="bold")
        ax.set_xticks(diesel_prices)
        ax.set_ylim(-5, 110)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
        ax.grid(True, linestyle=":", alpha=0.6)
        
        plt.tight_layout()
        
        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved diesel bifurcation figure to: {save_png_path}")
        plt.close()
        
        # Plotly Interactive
        if save_html_path:
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_share_std, mode="lines+markers", 
                                       name="Standard Harvest (V=400t)", line=dict(color="#d95f02", width=3)))
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_share_surge, mode="lines+markers", 
                                       name="Surge Harvest (V=600t)", line=dict(color="#1b9e77", width=2.5, dash="dash")))
            fig_p.add_trace(go.Scatter(x=diesel_prices, y=vashi_share_inelastic, mode="lines+markers", 
                                       name="Inelastic (γ=1.20)", line=dict(color="#7570b3", width=2, dash="dot")))
            
            fig_p.add_vline(x=110, line_dash="dash", line_color="crimson", annotation_text="Tipping Point D*=110")
            fig_p.update_layout(
                title="Diesel Tariff Sensitivity & Bifurcation (Interactive)",
                xaxis_title="Diesel Tariff (INR / L)",
                yaxis_title="Long-Haul Dispatch Share (%)",
                template="plotly_white",
                height=500
            )
            os.makedirs(os.path.dirname(os.path.abspath(save_html_path)), exist_ok=True)
            fig_p.write_html(save_html_path)
            print(f"Saved diesel bifurcation HTML to: {save_html_path}")
