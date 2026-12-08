"""
File: src/explainability/graph_explainer.py
Role: Mathematical Graph & Temporal Attribution Engine
Description: Extracts dynamic GATv2Conv spatial attention weights directly via ST_GNN's
return_attention=True path and computes autograd temporal saliency across all feature
channels without mutating model parameter gradients.
Dependencies: torch, numpy
"""

import numpy as np
import torch
import torch.nn.functional as F


class STGNNExplainer:
    def __init__(self, model, node_mapping, dist_matrix_km=None):
        self.model = model
        self.node_mapping = node_mapping
        self.idx_to_node = {idx: name for name, idx in node_mapping.items()}
        self.dist_matrix_km = dist_matrix_km
        self.class_labels = {0: "Stable", 1: "Crash", 2: "Spike"}

    def resolve_node_index(self, query_name: str) -> tuple[str, int]:
        """Resolves exact canonical key or case-insensitive prefix match to (key, idx)."""
        if query_name in self.node_mapping:
            return query_name, self.node_mapping[query_name]
        q_lower = query_name.strip().lower()
        for key, idx in self.node_mapping.items():
            short = key.split(" | ")[0].strip().lower()
            if short == q_lower or short.startswith(q_lower):
                return key, idx
        first_key = next(iter(self.node_mapping.keys()))
        return first_key, self.node_mapping[first_key]

    def explain_node(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, target_node_idx: int, top_k_neighbors: int = 3):
        """
        Extracts spatial GATv2 neighbor attention and multi-channel temporal gradient saliency
        for a single batch item (x.size(0) == 1).
        """
        if x.size(0) != 1:
            raise ValueError(f"explain_node requires batch_size=1, got {x.size(0)}")

        self.model.eval()
        x_in = x.clone().detach().requires_grad_(True)

        logits, (att_edge_index, att_weights) = self.model.forward_with_attention(
            x_in, edge_index, edge_attr
        )

        target_logits = logits[0, target_node_idx]
        probs = F.softmax(target_logits, dim=-1).detach().cpu().numpy()
        pred_class_idx = int(np.argmax(probs))
        pred_label = self.class_labels[pred_class_idx]

        # Compute input gradient without polluting model parameter .grad attributes
        target_score = target_logits[pred_class_idx]
        x_grad = torch.autograd.grad(target_score, x_in, retain_graph=False)[0]

        # Sum absolute saliency across input channels: [seq_len]
        seq_len = x_in.size(2)
        grad_per_day = x_grad[0, target_node_idx].abs().sum(dim=-1).detach().cpu().numpy()
        grad_norm = grad_per_day / (np.sum(grad_per_day) + 1e-8)

        salient_day_indices = np.argsort(grad_norm)[::-1][:3]
        salient_days = [
            {"day_lag": int(d - seq_len), "saliency_percent": round(float(grad_norm[d]) * 100.0, 2)}
            for d in salient_day_indices
        ]

        # Spatial neighbor attribution from GATv2 attention
        dest_nodes = att_edge_index[1].detach().cpu().numpy()
        source_nodes = att_edge_index[0].detach().cpu().numpy()
        weights_mean = att_weights.mean(dim=-1).detach().cpu().numpy()

        incoming_mask = (dest_nodes == target_node_idx) & (source_nodes != target_node_idx)
        src_neighbors = source_nodes[incoming_mask]
        weights_neighbors = weights_mean[incoming_mask]

        top_neighbors = []
        if len(weights_neighbors) > 0:
            sorted_indices = np.argsort(weights_neighbors)[::-1][:top_k_neighbors]
            for idx in sorted_indices:
                nbr_id = int(src_neighbors[idx])
                nbr_name = self.idx_to_node.get(nbr_id, f"Node_{nbr_id}")
                dist = (
                    round(float(self.dist_matrix_km[target_node_idx, nbr_id]), 1)
                    if self.dist_matrix_km is not None
                    else None
                )
                top_neighbors.append({
                    "mandi": nbr_name,
                    "attention_weight": round(float(weights_neighbors[idx]), 4),
                    "distance_km": dist,
                })

        target_name = self.idx_to_node.get(target_node_idx, f"Node_{target_node_idx}")
        return {
            "target_mandi": target_name,
            "predicted_class": pred_label,
            "confidence": round(float(probs[pred_class_idx]), 4),
            "class_probabilities": {
                "Stable": round(float(probs[0]), 4),
                "Crash": round(float(probs[1]), 4),
                "Spike": round(float(probs[2]), 4),
            },
            "top_influential_neighbors": top_neighbors,
            "most_salient_days": salient_days,
        }
