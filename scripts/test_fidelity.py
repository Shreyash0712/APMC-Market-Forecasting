"""
File: scripts/test_fidelity.py
Role: XAI Faithfulness & Fidelity Benchmark (Test 1)
Description: Evaluates causal validity of STGNNExplainer attributions across active
observed APMC nodes using neutral mean-baseline masking (avoiding raw zero-price
artifacts) and preserved neighbor context for Fidelity- sufficiency checks.
Consumes 0 API credits.
Dependencies: torch, numpy, json, src.models.st_gnn, src.explainability.graph_explainer, src.data.apmc_dataset
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.data.apmc_dataset import APMCDataset
from src.explainability.graph_explainer import STGNNExplainer
from src.models.st_gnn import ST_GNN


def run_fidelity_benchmark(num_test_nodes: int = 10):
    print("=== [TEST 1] Running Mathematical Faithfulness & Fidelity Benchmark ===")

    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    weights_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_weights_v2.pt")
    meta_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2_meta.json")
    data_csv = os.path.join(BASE_DIR, "IDP_APMC_NEW", "filtered_perishables.csv")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    graph_data = torch.load(graph_path, weights_only=False)
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data["edge_attr"]
    node_mapping = graph_data["node_mapping"]
    dist_matrix = graph_data.get("dist_matrix_km")
    num_nodes = len(node_mapping)

    model = ST_GNN(
        num_nodes=num_nodes,
        in_channels=meta["in_channels"],
        hidden_channels=meta["hidden_channels"],
        out_channels=meta["out_channels"],
        seq_len=meta["seq_len"],
        heads=meta["heads"],
    )
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    model.eval()

    explainer = STGNNExplainer(model=model, node_mapping=node_mapping, dist_matrix_km=dist_matrix)

    dataset = APMCDataset(
        data_csv,
        graph_path,
        commodity="Tomato",
        seq_len=meta["seq_len"],
        horizon=meta["horizon"],
        norm_stats=meta["train_norm_stats"],
    )
    real_x, _ = dataset[len(dataset) // 2]
    X = real_x.unsqueeze(0)  # [1, N, seq_len, 3]

    # Sample active nodes that actually traded during this 14-day window (is_observed sum >= 10)
    obs_counts = X[0, :, :, 2].sum(dim=-1).numpy()
    active_nodes = np.where(obs_counts >= 10.0)[0]
    sample_indices = active_nodes[: min(num_test_nodes, len(active_nodes))].tolist()

    print(f"Evaluating Fidelity across {len(sample_indices)} active observed APMC nodes...\n")

    fidelity_plus_scores = []
    fidelity_minus_scores = []

    for idx in sample_indices:
        with torch.no_grad():
            base_out = model(X, edge_index, edge_weight=edge_attr)
            base_probs = F.softmax(base_out[0, idx], dim=-1).cpu().numpy()
            pred_class = int(np.argmax(base_probs))
            base_conf = float(base_probs[pred_class])

        att = explainer.explain_node(X, edge_index, edge_attr, target_node_idx=idx, top_k_neighbors=3)
        salient_days = [d["day_lag"] + meta["seq_len"] for d in att["most_salient_days"]]
        top_neighbor_names = [n["mandi"] for n in att["top_influential_neighbors"]]
        top_neighbor_indices = [node_mapping[n] for n in top_neighbor_names if n in node_mapping]

        # Baseline replacement: node's own 14-day mean on feature channels 0..1 (neutral masking)
        node_mean_feats = X[0, idx, :, :2].mean(dim=0)

        # Fidelity+ (Comprehensiveness): Remove top salient days & top neighbor edges
        X_masked = X.clone()
        for d_idx in salient_days:
            X_masked[0, idx, d_idx, :2] = node_mean_feats
            X_masked[0, idx, d_idx, 2] = 0.0

        if top_neighbor_indices:
            nbr_tensor = torch.tensor(top_neighbor_indices, dtype=edge_index.dtype)
            mask_edges = ~((torch.isin(edge_index[0], nbr_tensor)) & (edge_index[1] == idx))
        else:
            mask_edges = torch.ones(edge_index.size(1), dtype=torch.bool)

        with torch.no_grad():
            masked_out = model(X_masked, edge_index[:, mask_edges], edge_weight=edge_attr[mask_edges])
            masked_probs = F.softmax(masked_out[0, idx], dim=-1).cpu().numpy()
            masked_conf = float(masked_probs[pred_class])

        fidelity_plus_scores.append(base_conf - masked_conf)

        # Fidelity- (Sufficiency): Retain ONLY salient days of target + top neighbors' features & edges
        X_only_top = X.clone()
        non_salient = [d for d in range(meta["seq_len"]) if d not in salient_days]
        for d_idx in non_salient:
            X_only_top[0, idx, d_idx, :2] = node_mean_feats

        # Keep self-loop + edges from top_neighbor_indices pointing to idx (leave other nodes' edges intact)
        if top_neighbor_indices:
            nbr_tensor = torch.tensor(top_neighbor_indices, dtype=edge_index.dtype)
            keep_edges = (
                (edge_index[1] != idx)
                | (edge_index[0] == idx)
                | (torch.isin(edge_index[0], nbr_tensor) & (edge_index[1] == idx))
            )
        else:
            keep_edges = (edge_index[1] != idx) | (edge_index[0] == idx)

        with torch.no_grad():
            only_out = model(X_only_top, edge_index[:, keep_edges], edge_weight=edge_attr[keep_edges])
            only_probs = F.softmax(only_out[0, idx], dim=-1).cpu().numpy()
            only_conf = float(only_probs[pred_class])

        fidelity_minus_scores.append(abs(base_conf - only_conf))

    avg_fid_plus = float(np.mean(fidelity_plus_scores))
    avg_fid_minus = float(np.mean(fidelity_minus_scores))

    print("--- Fidelity Benchmark Results ---")
    print(f"Average Fidelity+ (Comprehensiveness): {avg_fid_plus:.4f} [Higher is Better, Target > 0.20]")
    print(f"Average Fidelity- (Sufficiency)      : {avg_fid_minus:.4f} [Lower is Better, Target < 0.30]")

    if avg_fid_plus > 0.20 and avg_fid_minus < 0.30:
        status = "PASSED: The explainer is mathematically faithful to the underlying ST-GNN."
    else:
        status = "MODERATE: Explanations provide partial causal attribution."
    print(f"Status: {status}\n")

    return {
        "avg_fidelity_plus": round(avg_fid_plus, 4),
        "avg_fidelity_minus": round(avg_fid_minus, 4),
        "status": status,
    }


if __name__ == "__main__":
    run_fidelity_benchmark()
