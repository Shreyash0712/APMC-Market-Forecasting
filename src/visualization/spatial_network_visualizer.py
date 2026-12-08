"""
File: src/visualization/spatial_network_visualizer.py
Role: Spatial Mandi Network Visualizer
Description: Visualizes the Maharashtra APMC highway network topology using real node
coordinates from market_spatial_graph_v2.pt and real GATv2Conv attention weights (alpha_ij)
extracted from the trained v2 ST_GNN model on historical Tomato market windows.
Dependencies: matplotlib, networkx, numpy, torch, json, src.models.st_gnn, src.data.apmc_dataset
"""

import json
import os
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from src.data.apmc_dataset import APMCDataset
from src.models.st_gnn import ST_GNN
from src.visualization.utils import safe_savefig


class SpatialNetworkVisualizer:
    """Renders the spatial graph topology and real GATv2 attention message-passing corridors."""

    @staticmethod
    def plot_spatial_mandi_network(save_png_path: str = None, save_html_path: str = None):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        graph_path = os.path.join(base_dir, "data", "processed", "market_spatial_graph_v2.pt")
        weights_path = os.path.join(base_dir, "data", "processed", "st_gnn_weights_v2.pt")
        meta_path = os.path.join(base_dir, "data", "processed", "st_gnn_v2_meta.json")
        data_csv = os.path.join(base_dir, "IDP_APMC_NEW", "filtered_perishables.csv")

        graph_data = torch.load(graph_path, weights_only=False)
        edge_index = graph_data["edge_index"]
        edge_attr = graph_data["edge_attr"]
        node_mapping = graph_data["node_mapping"]
        dist_matrix = graph_data["dist_matrix_km"]
        coords_lat_lon = graph_data["coords_lat_lon"]

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        model = ST_GNN(
            num_nodes=len(node_mapping),
            in_channels=meta["in_channels"],
            hidden_channels=meta["hidden_channels"],
            out_channels=meta["out_channels"],
            seq_len=meta["seq_len"],
            heads=meta["heads"],
        )
        model.load_state_dict(torch.load(weights_path, weights_only=True))
        model.eval()

        dataset = APMCDataset(
            data_csv, graph_path, commodity="Tomato",
            seq_len=meta["seq_len"], horizon=meta["horizon"], norm_stats=meta["train_norm_stats"],
        )
        real_x, _ = dataset[len(dataset) // 2]
        with torch.no_grad():
            logits, (att_edge_index, att_weights) = model.forward_with_attention(
                real_x.unsqueeze(0), edge_index, edge_attr
            )
            probs = torch.softmax(logits[0], dim=-1).numpy()

        # Select Maharashtra cluster nodes present in graph
        mh_indices = [idx for key, idx in node_mapping.items() if key.endswith(", Maharashtra")]
        # Rank by active observation count and degree
        obs_counts = real_x[:, :, 2].sum(dim=-1).numpy()
        active_mh = [idx for idx in mh_indices if obs_counts[idx] >= 8.0]
        if len(active_mh) < 10:
            active_mh = mh_indices[:20]
        selected = sorted(active_mh, key=lambda i: obs_counts[i], reverse=True)[:18]
        selected_set = set(selected)
        idx_to_key = {v: k for k, v in node_mapping.items()}

        G = nx.Graph()
        for idx in selected:
            lat, lon = float(coords_lat_lon[idx, 0]), float(coords_lat_lon[idx, 1])
            short_name = idx_to_key[idx].split(" | ")[0].replace(" Apmc", "")
            crash_prob = float(probs[idx, 1])
            G.add_node(idx, label=short_name, pos=(lon, lat), crash_prob=crash_prob)

        att_mean = att_weights.mean(dim=-1).numpy()
        src_arr = att_edge_index[0].numpy()
        dst_arr = att_edge_index[1].numpy()
        for u, v, w in zip(src_arr, dst_arr, att_mean):
            u_i, v_i = int(u), int(v)
            if u_i != v_i and u_i in selected_set and v_i in selected_set:
                dist_km = float(dist_matrix[u_i, v_i])
                if G.has_edge(u_i, v_i):
                    if w > G[u_i][v_i]["attention"]:
                        G[u_i][v_i]["attention"] = float(w)
                else:
                    G.add_edge(u_i, v_i, distance=dist_km, attention=float(w))

        pos = {n: d["pos"] for n, d in G.nodes(data=True)}
        fig, ax = plt.subplots(figsize=(12, 8), dpi=300)

        max_att = max((d["attention"] for _, _, d in G.edges(data=True)), default=0.1)
        for u, v, data in G.edges(data=True):
            att = data["attention"]
            norm_w = att / max(1e-6, max_att)
            ax.plot(
                [pos[u][0], pos[v][0]],
                [pos[u][1], pos[v][1]],
                color="#4575b4" if norm_w > 0.5 else "#999999",
                linewidth=norm_w * 4.0 + 0.8,
                alpha=0.65,
                zorder=1,
            )

        crash_probs = [G.nodes[n]["crash_prob"] * 100.0 for n in G.nodes()]
        scatter = ax.scatter(
            [pos[n][0] for n in G.nodes()],
            [pos[n][1] for n in G.nodes()],
            s=420,
            c=crash_probs,
            cmap="YlOrRd",
            vmin=0.0,
            vmax=100.0,
            edgecolors="black",
            linewidths=1.4,
            zorder=5,
        )
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.035, pad=0.04)
        cbar.set_label("ST-GNN Predicted Crash Probability (%)", fontweight="bold")

        for n in G.nodes():
            ax.text(
                pos[n][0],
                pos[n][1] + 0.12,
                G.nodes[n]["label"],
                fontsize=8.0,
                fontweight="bold",
                ha="center",
                va="bottom",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", edgecolor="#adb5bd", alpha=0.88),
            )

        ax.set_title(
            f"Maharashtra APMC Spatial Graph & Live GATv2 Attention Topology ({len(G.nodes())} Active Mandis)",
            fontsize=13,
            fontweight="bold",
            pad=14,
        )
        ax.set_xlabel("Longitude (°E)", fontweight="bold")
        ax.set_ylabel("Latitude (°N)", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        plt.tight_layout()

        if save_png_path:
            safe_savefig(fig, save_png_path, dpi=300, bbox_inches="tight")
            print(f"Saved spatial network figure to: {save_png_path}")
        plt.close(fig)
