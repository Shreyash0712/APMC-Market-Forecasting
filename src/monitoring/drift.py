"""
File: src/monitoring/drift.py
Role: Phase 7.4C Statistical Drift (PSI) & Prospective Classification Metrics
Description: Computes Population Stability Index (PSI) with Laplace smoothing to detect live
prediction-distribution shift against historical reference baselines, plus tie-safe
step-function Average Precision (Crash AP / Spike AP), ECE, CrashECE, Brier, and Macro-F1
reusing src.models.calibration.compute_calibration_metrics.
Dependencies: numpy, scikit-learn, src.models.calibration
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from src.models.calibration import compute_calibration_metrics

CRASH_THRESHOLD = -0.20
SPIKE_THRESHOLD = 0.20


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Computes Population Stability Index between reference (expected) and live (actual) distributions."""
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    # Quantile edges on reference distribution (deduped for tied rare-event scores)
    edges = np.unique(np.quantile(exp_arr, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(float(min(exp_arr.min(), act_arr.min())), float(max(exp_arr.max(), act_arr.max())) + 1e-6, n_bins + 1)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = (exp_counts + eps) / (np.sum(exp_counts) + eps * len(exp_counts))
    act_pct = (act_counts + eps) / (np.sum(act_counts) + eps * len(act_counts))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_drift(psi_value: float) -> str:
    """Classifies PSI magnitude using standard credit/ML monitoring thresholds."""
    if psi_value >= 0.25:
        return "significant"
    if psi_value >= 0.10:
        return "moderate"
    return "ok"


def compute_regime_labels(realized_prices: np.ndarray, ref_sma_14: np.ndarray) -> np.ndarray:
    """Assigns causal 3-class volatility labels {0: Stable, 1: Crash, 2: Spike} vs frozen SMA_14."""
    rel = (realized_prices - ref_sma_14) / ref_sma_14
    labels = np.zeros(len(rel), dtype=np.int64)
    labels[rel <= CRASH_THRESHOLD] = 1
    labels[rel >= SPIKE_THRESHOLD] = 2
    return labels


def compute_prospective_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    naive_probs: np.ndarray | None = None,
) -> dict:
    """Computes tie-safe step-function AP + calibration metrics for matured prospective predictions."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = int(len(y))
    if n == 0:
        return {"n_valid": 0}

    y_crash = (y == 1).astype(int)
    y_spike = (y == 2).astype(int)
    crash_base = float(np.mean(y_crash))
    spike_base = float(np.mean(y_spike))

    crash_ap = float(average_precision_score(y_crash, p[:, 1])) if (0 < y_crash.sum() < n) else None
    spike_ap = float(average_precision_score(y_spike, p[:, 2])) if (0 < y_spike.sum() < n) else None

    cal = compute_calibration_metrics(y, p, n_bins=10)

    naive_crash_ap = None
    naive_spike_ap = None
    if naive_probs is not None:
        np_arr = np.asarray(naive_probs, dtype=np.float64)
        if 0 < y_crash.sum() < n:
            naive_crash_ap = float(average_precision_score(y_crash, np_arr[:, 1]))
        if 0 < y_spike.sum() < n:
            naive_spike_ap = float(average_precision_score(y_spike, np_arr[:, 2]))

    return {
        "n_valid": n,
        "crash_base_rate": round(crash_base, 4),
        "spike_base_rate": round(spike_base, 4),
        "crash_ap": round(crash_ap, 4) if crash_ap is not None else None,
        "spike_ap": round(spike_ap, 4) if spike_ap is not None else None,
        "naive_crash_ap": round(naive_crash_ap, 4) if naive_crash_ap is not None else None,
        "naive_spike_ap": round(naive_spike_ap, 4) if naive_spike_ap is not None else None,
        "ece": round(float(cal["ece"]), 4),
        "crash_ece": round(float(cal["classwise_ece"]["Crash"]), 4),
        "brier_score": round(float(cal["brier_score"]), 4),
        "macro_f1": round(float(cal["macro_f1"]), 4),
    }
