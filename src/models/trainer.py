"""
File: src/models/trainer.py
Role: ML Training Loop
Description: Implements the training and evaluation loop for the ST-GNN. Filters out
unobserved ignore_index (-100) targets so missing market data never corrupts loss or
validation PR-AUC metrics. Computes sample-weighted loss and Crash/Spike PR-AUC.
Dependencies: torch, scikit-learn, numpy
"""

import numpy as np
import torch
from sklearn.metrics import auc, classification_report, precision_recall_curve

from src.data.apmc_dataset import IGNORE_INDEX


def calculate_pr_auc(y_true: np.ndarray, y_prob: np.ndarray, target_class: int = 1) -> float:
    """Computes PR-AUC for a specific valid class, ignoring missing (-100) targets."""
    valid_mask = y_true != IGNORE_INDEX
    if not np.any(valid_mask):
        return 0.0

    y_true_valid = y_true[valid_mask]
    y_prob_class = y_prob[valid_mask, target_class]
    y_true_binary = (y_true_valid == target_class).astype(int)

    if not np.any(y_true_binary):
        return 0.0

    precision, recall, _ = precision_recall_curve(y_true_binary, y_prob_class)
    return float(auc(recall, precision))


def train_epoch(model, dataloader, optimizer, criterion, edge_index, edge_attr, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    edge_index_dev = edge_index.to(device)
    edge_attr_dev = edge_attr.to(device)

    for batch_X, batch_Y in dataloader:
        batch_X = batch_X.to(device)
        batch_Y = batch_Y.to(device)

        optimizer.zero_grad()
        logits = model(batch_X, edge_index_dev, edge_attr_dev)

        logits_flat = logits.reshape(-1, logits.size(-1))
        targets_flat = batch_Y.reshape(-1)
        valid_count = int((targets_flat != IGNORE_INDEX).sum().item())
        if valid_count == 0:
            continue

        loss = criterion(logits_flat, targets_flat)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * valid_count
        total_samples += valid_count

    return total_loss / max(1, total_samples)


def evaluate(model, dataloader, edge_index, edge_attr, device, criterion=None):
    model.eval()
    all_targets = []
    all_probs = []
    total_loss = 0.0
    total_samples = 0

    edge_index_dev = edge_index.to(device)
    edge_attr_dev = edge_attr.to(device)

    with torch.no_grad():
        for batch_X, batch_Y in dataloader:
            batch_X = batch_X.to(device)
            batch_Y = batch_Y.to(device)

            logits = model(batch_X, edge_index_dev, edge_attr_dev)
            probs = torch.softmax(logits, dim=-1)

            if criterion is not None:
                logits_flat = logits.reshape(-1, logits.size(-1))
                targets_flat = batch_Y.reshape(-1)
                valid_count = int((targets_flat != IGNORE_INDEX).sum().item())
                if valid_count > 0:
                    total_loss += criterion(logits_flat, targets_flat).item() * valid_count
                    total_samples += valid_count

            all_targets.append(batch_Y.reshape(-1).cpu().numpy())
            all_probs.append(probs.reshape(-1, probs.size(-1)).cpu().numpy())

    if not all_targets:
        return {"crash_pr_auc": 0.0, "spike_pr_auc": 0.0, "val_loss": 0.0, "report": "No evaluation batches."}

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)

    valid_mask = y_true != IGNORE_INDEX
    y_true_valid = y_true[valid_mask]
    y_prob_valid = y_prob[valid_mask]

    pr_auc_crash = calculate_pr_auc(y_true_valid, y_prob_valid, target_class=1)
    pr_auc_spike = calculate_pr_auc(y_true_valid, y_prob_valid, target_class=2)

    y_pred_valid = np.argmax(y_prob_valid, axis=1)
    report = classification_report(
        y_true_valid,
        y_pred_valid,
        labels=[0, 1, 2],
        target_names=["Stable", "Crash", "Spike"],
        zero_division=0,
    )

    return {
        "crash_pr_auc": pr_auc_crash,
        "spike_pr_auc": pr_auc_spike,
        "val_loss": total_loss / max(1, total_samples),
        "report": report,
        "valid_target_count": int(len(y_true_valid)),
    }
