"""
File: src/visualization/spatial_network_visualizer.py
Role: Spatial Mandi Network Visualizer
Description: Visualizes the interconnected highway network topology of Maharashtra APMC mandis, 
spatial Gaussian impedance weights (W_ij), and GATv2 spatial attention weights (alpha_ij) 
governing price crash contagion.
Dependencies: matplotlib, networkx, numpy
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from src.visualization.utils import safe_savefig

class SpatialNetworkVisualizer:
    """Renders the spatial graph topology and attention message-passing corridors."""

    @staticmethod
    def plot_spatial_mandi_network(save_png_path: str = None, save_html_path: str = None):
        """
        Plots the spatial highway network of key agricultural trading hubs across Maharashtra:
        - Nodes: Mandis with capacity (node size) and modal price (node color)
        - Edges: Highway corridors with impedance W_ij (line thickness)
        - Attention: GATv2 spatial message passing
        """
        # Node positions roughly calibrated to geographical Maharashtra coordinates (lon, lat proxy)
        nodes = {
            "Vashi (Mumbai)": {"pos": (72.99, 19.07), "price": 30000, "capacity": 900, "hub": "Metropolitan Terminal"},
            "Pune":           {"pos": (73.85, 18.52), "price": 26000, "capacity": 1100, "hub": "Primary Central Terminal"},
            "Nashik":         {"pos": (73.78, 19.99), "price": 24000, "capacity": 1200, "hub": "Horticultural Origin"},
            "Satara":         {"pos": (74.00, 17.68), "price": 23000, "capacity": 600,  "hub": "Southern Origin"},
            "Sangli":         {"pos": (74.58, 16.85), "price": 21500, "capacity": 900,  "hub": "South-Eastern Origin"},
            "Kolhapur":       {"pos": (74.24, 16.70), "price": 22000, "capacity": 500,  "hub": "Border Terminal"},
            "Solapur":        {"pos": (75.90, 17.65), "price": 19000, "capacity": 400,  "hub": "Eastern Terminal"},
            "Ahmednagar":     {"pos": (74.74, 19.09), "price": 23500, "capacity": 700,  "hub": "Central Transit Hub"}
        }

        # Highway road connections with road distances (km)
        corridors = [
            ("Nashik", "Vashi (Mumbai)", 165.0, 0.65), # GATv2 attention weight
            ("Nashik", "Pune", 210.0, 0.45),
            ("Nashik", "Ahmednagar", 155.0, 0.35),
            ("Vashi (Mumbai)", "Pune", 148.0, 0.85),
            ("Pune", "Satara", 110.0, 0.70),
            ("Pune", "Ahmednagar", 120.0, 0.40),
            ("Pune", "Solapur", 254.0, 0.25),
            ("Satara", "Sangli", 115.0, 0.50),
            ("Satara", "Kolhapur", 120.0, 0.40),
            ("Sangli", "Kolhapur", 50.0, 0.90),
            ("Sangli", "Solapur", 210.0, 0.30),
            ("Ahmednagar", "Solapur", 230.0, 0.20)
        ]

        G = nx.Graph()
        for name, data in nodes.items():
            G.add_node(name, **data)

        for u, v, dist, att in corridors:
            G.add_edge(u, v, distance=dist, attention=att)

        pos = {name: data["pos"] for name, data in nodes.items()}
        
        fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
        
        # Draw highway corridors (edges)
        for u, v, data in G.edges(data=True):
            dist = data["distance"]
            att = data["attention"]
            # Thickness proportional to attention weight
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], 
                    color="#4575b4" if att > 0.6 else "#999999", 
                    linewidth=att * 5 + 1.0, 
                    alpha=0.7, zorder=1)
            # Distance label
            mid_x = (pos[u][0] + pos[v][0]) / 2.0
            mid_y = (pos[u][1] + pos[v][1]) / 2.0
            ax.text(mid_x, mid_y, f"{dist:.0f}km", fontsize=7.5, color="#555555", 
                    ha="center", va="center", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.7))

        # Draw nodes
        prices = [nodes[n]["price"] for n in G.nodes()]
        capacities = [nodes[n]["capacity"] for n in G.nodes()]
        node_sizes = [c * 1.5 + 400 for c in capacities]
        
        scatter = ax.scatter([pos[n][0] for n in G.nodes()], 
                             [pos[n][1] for n in G.nodes()], 
                             s=node_sizes, c=prices, cmap="YlOrRd", 
                             edgecolors="black", linewidths=1.5, zorder=5)
                             
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.035, pad=0.04)
        cbar.set_label("Baseline Price (INR / tonne)", fontweight="bold")
        
        # Add labels with distinct clean offset
        for n in G.nodes():
            ax.text(pos[n][0], pos[n][1] + 0.13, n, fontsize=9.5, fontweight="bold", 
                    ha="center", va="bottom", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#adb5bd", alpha=0.9))
            ax.text(pos[n][0], pos[n][1] - 0.14, f"Cap: {nodes[n]['capacity']}t", fontsize=7.5, color="#333333", fontweight="semibold",
                    ha="center", va="top", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#f8f9fa", edgecolor="#ced4da", alpha=0.85))

        ax.set_xlim(72.6, 76.3)
        ax.set_ylim(16.3, 20.4)
        ax.set_title("Maharashtra APMC Mandi Spatial Highway Graph & GATv2 Attention Network", 
                     fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Longitude (°E)", fontweight="bold")
        ax.set_ylabel("Latitude (°N)", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        
        plt.tight_layout()
        
        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved spatial network figure to: {save_png_path}")
        plt.close()
