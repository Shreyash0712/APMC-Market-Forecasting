"""
File: scripts/train.py
Role: ML Orchestration
Description: Trains the v2 ST-GNN on leak-free, embargoed chronological Train/Val/Test splits
with train-only log1p feature normalization, dynamic inverse-frequency class weights on valid
observations, and serialized v2 weights/metadata output.
Dependencies: torch, numpy, src.data.apmc_dataset, src.models.st_gnn, src.models.trainer
"""

import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.data.apmc_dataset import (
    IGNORE_INDEX,
    APMCDataset,
    compute_normalization_stats,
    prepare_commodity_matrices,
)
from src.models.st_gnn import ST_GNN
from src.models.trainer import evaluate, train_epoch


def set_deterministic_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_dynamic_class_weights(targets: torch.Tensor) -> torch.Tensor:
    """Computes smoothed square-root inverse class weights over valid (!= -100) targets."""
    valid = targets[targets != IGNORE_INDEX].numpy()
    counts = np.bincount(valid, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = np.sqrt(counts.sum() / (3.0 * counts))
    # Slightly emphasize Crash detection (Class 1) while preserving Spike sensitivity
    raw_weights[1] *= 1.25
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def main():
    set_deterministic_seed(42)

    data_path = os.path.join(BASE_DIR, "IDP_APMC_NEW", "filtered_perishables.csv")
    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    model_save_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_weights_v2.pt")
    meta_save_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2_meta.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on Device: {device}")

    seq_len = 14
    horizon = 7
    embargo_days = horizon  # Disjoint slices + 7-day horizon embargo prevents all X and Y leakage

    print("Preparing contiguous Tomato panel...")
    panel = prepare_commodity_matrices(data_path, graph_path, commodity="Tomato")
    total_days = len(panel["dates"])

    # Chronological 56% Train | embargo | 22% Val | embargo | 22% Test
    train_end = int(0.56 * total_days)
    val_start = train_end + embargo_days
    val_end = val_start + int(0.21 * total_days)
    test_start = val_end + embargo_days
    test_end = total_days

    # Fit normalization strictly on training slice
    train_norm_stats = compute_normalization_stats(
        panel["raw_price"][:train_end],
        panel["raw_volume"][:train_end],
        panel["observed_mask"][:train_end],
    )

    train_dataset = APMCDataset(
        data_path, graph_path, commodity="Tomato", seq_len=seq_len, horizon=horizon,
        day_start=0, day_end=train_end, norm_stats=train_norm_stats, preloaded=panel,
    )
    val_dataset = APMCDataset(
        data_path, graph_path, commodity="Tomato", seq_len=seq_len, horizon=horizon,
        day_start=val_start, day_end=val_end, norm_stats=train_norm_stats, preloaded=panel,
    )
    test_dataset = APMCDataset(
        data_path, graph_path, commodity="Tomato", seq_len=seq_len, horizon=horizon,
        day_start=test_start, day_end=test_end, norm_stats=train_norm_stats, preloaded=panel,
    )

    print(
        f"Chronological Split (days={total_days}, embargo={embargo_days}d): "
        f"Train windows={len(train_dataset)}, Val windows={len(val_dataset)}, Test windows={len(test_dataset)}"
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("Dataset split resulted in 0 samples.")

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False) if len(test_dataset) > 0 else None

    graph_data = torch.load(graph_path, weights_only=False)
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data["edge_attr"]
    num_nodes = len(graph_data["node_mapping"])

    hidden_channels = 32
    heads = 2
    model = ST_GNN(
        num_nodes=num_nodes,
        in_channels=3,
        hidden_channels=hidden_channels,
        out_channels=3,
        seq_len=seq_len,
        heads=heads,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    class_weights = compute_dynamic_class_weights(train_dataset.targets).to(device)
    print(f"Dynamic Valid-Label Class Weights [Stable, Crash, Spike]: {np.round(class_weights.cpu().numpy(), 3).tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)

    epochs = 15
    best_pr_auc = -1.0
    best_val_metrics = None

    print("\n--- Initiating Leak-Free Training Loop ---")
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, edge_index, edge_attr, device)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, edge_index, edge_attr, device, criterion=criterion)

        print(
            f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Crash PR-AUC: {val_metrics['crash_pr_auc']:.4f} | "
            f"Spike PR-AUC: {val_metrics['spike_pr_auc']:.4f}"
        )

        if val_metrics["crash_pr_auc"] > best_pr_auc:
            best_pr_auc = val_metrics["crash_pr_auc"]
            best_val_metrics = val_metrics
            torch.save(model.state_dict(), model_save_path)

    print(f"\nBest Validation Crash PR-AUC: {best_pr_auc:.4f} (valid targets: {best_val_metrics['valid_target_count']})")
    print("Best Checkpoint Validation Report:")
    print(best_val_metrics["report"])

    test_metrics = None
    if test_loader is not None:
        model.load_state_dict(torch.load(model_save_path, weights_only=True))
        test_metrics = evaluate(model, test_loader, edge_index, edge_attr, device, criterion=criterion)
        print(
            f"Held-Out Embargoed Test | Crash PR-AUC: {test_metrics['crash_pr_auc']:.4f} | "
            f"Spike PR-AUC: {test_metrics['spike_pr_auc']:.4f} (valid targets: {test_metrics['valid_target_count']})"
        )
        print(test_metrics["report"])

    meta = {
        "graph_path": os.path.relpath(graph_path, BASE_DIR),
        "weights_path": os.path.relpath(model_save_path, BASE_DIR),
        "num_nodes": num_nodes,
        "in_channels": 3,
        "hidden_channels": hidden_channels,
        "out_channels": 3,
        "seq_len": seq_len,
        "heads": heads,
        "horizon": horizon,
        "embargo_days": embargo_days,
        "train_norm_stats": train_norm_stats,
        "best_val_crash_pr_auc": round(best_pr_auc, 4),
        "best_val_spike_pr_auc": round(best_val_metrics["spike_pr_auc"], 4),
        "test_crash_pr_auc": round(test_metrics["crash_pr_auc"], 4) if test_metrics else None,
        "test_spike_pr_auc": round(test_metrics["spike_pr_auc"], 4) if test_metrics else None,
    }
    with open(meta_save_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved model metadata to: {meta_save_path}")


if __name__ == "__main__":
    main()
