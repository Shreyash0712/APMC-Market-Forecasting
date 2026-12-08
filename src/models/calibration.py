"""
File: src/models/calibration.py
Role: Probability Calibration & Uncertainty Evaluation
Description: Computes multiclass Expected Calibration Error (confidence ECE and per-class
one-vs-rest ECE), Brier Score, Negative Log-Likelihood (NLL), and post-hoc validation-fit
Temperature Scaling and Temperature+Bias Calibration for downstream Bayesian gating.
Dependencies: numpy, scipy, scikit-learn, src.data.apmc_dataset
"""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import accuracy_score, f1_score

from src.data.apmc_dataset import IGNORE_INDEX

CLASS_NAMES = ("Stable", "Crash", "Spike")


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for [N, C] logits."""
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _binary_ece(y_binary: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Computes equal-width Expected Calibration Error for binary outcomes."""
    n = len(y_binary)
    if n == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_binary[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Returns per-bin accuracy/confidence counts for confidence reliability diagrams."""
    valid_mask = y_true != IGNORE_INDEX
    yv = y_true[valid_mask]
    pv = y_prob[valid_mask]
    if len(yv) == 0:
        return []

    confidences = np.max(pv, axis=1)
    preds = np.argmax(pv, axis=1)
    correct = (preds == yv).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for b in range(n_bins):
        low, high = float(bin_edges[b]), float(bin_edges[b + 1])
        mask = (confidences >= low) & (confidences <= high if b == n_bins - 1 else confidences < high)
        count = int(np.sum(mask))
        bins.append({
            "bin_low": round(low, 4),
            "bin_high": round(high, 4),
            "count": count,
            "avg_confidence": round(float(np.mean(confidences[mask])), 6) if count > 0 else None,
            "avg_accuracy": round(float(np.mean(correct[mask])), 6) if count > 0 else None,
        })
    return bins


def compute_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> dict:
    """
    Computes classification & probability calibration metrics over valid (!= IGNORE_INDEX) targets:
      - Confidence ECE (top-label calibration)
      - Classwise ECE for Stable (0), Crash (1), Spike (2)
      - Multiclass Brier Score (sum_c (p_c - y_c)^2 in [0, 2])
      - Unweighted Negative Log-Likelihood (NLL)
      - Macro-F1 and Accuracy
    """
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    valid_mask = y_true_arr != IGNORE_INDEX
    yv = y_true_arr[valid_mask].astype(np.int64)
    pv = y_prob_arr[valid_mask]
    if len(yv) == 0:
        return {
            "ece": 0.0,
            "mean_classwise_ece": 0.0,
            "classwise_ece": {name: 0.0 for name in CLASS_NAMES},
            "brier_score": 0.0,
            "nll": 0.0,
            "macro_f1": 0.0,
            "accuracy": 0.0,
            "valid_count": 0,
        }

    pv = np.clip(pv, 1e-12, 1.0)
    pv = pv / np.sum(pv, axis=1, keepdims=True)

    confidences = np.max(pv, axis=1)
    preds = np.argmax(pv, axis=1)
    correct = (preds == yv).astype(np.float64)
    ece = _binary_ece(correct, confidences, n_bins=n_bins)

    classwise_ece = {}
    for idx, name in enumerate(CLASS_NAMES):
        classwise_ece[name] = round(_binary_ece((yv == idx).astype(np.float64), pv[:, idx], n_bins=n_bins), 6)
    mean_classwise_ece = float(np.mean(list(classwise_ece.values())))

    num_classes = pv.shape[1]
    one_hot = np.eye(num_classes, dtype=np.float64)[yv]
    brier_score = float(np.mean(np.sum((pv - one_hot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(pv[np.arange(len(yv)), yv])))

    macro_f1 = float(f1_score(yv, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    accuracy = float(accuracy_score(yv, preds))

    return {
        "ece": round(ece, 6),
        "mean_classwise_ece": round(mean_classwise_ece, 6),
        "classwise_ece": classwise_ece,
        "brier_score": round(brier_score, 6),
        "nll": round(nll, 6),
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(accuracy, 6),
        "valid_count": int(len(yv)),
    }


def fit_temperature_scaler(val_logits: np.ndarray, val_targets: np.ndarray) -> dict:
    """
    Fits post-hoc calibration parameters strictly on valid validation-split targets:
      1. Scalar Temperature T > 0 (preserves argmax class ordering)
      2. Temperature + Class-Bias Vector (z / T + b) to correct training class-weight prior shift
    """
    valid_mask = val_targets != IGNORE_INDEX
    z = np.asarray(val_logits, dtype=np.float64)[valid_mask]
    y = np.asarray(val_targets, dtype=np.int64)[valid_mask]

    def nll_scalar(log_t: float) -> float:
        t = float(np.exp(log_t))
        probs = np.clip(softmax_logits(z / t), 1e-12, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y)), y])))

    res_t = minimize_scalar(nll_scalar, bounds=(np.log(0.1), np.log(20.0)), method="bounded")
    best_t = float(np.exp(res_t.x))

    # Temperature + class bias vector (with b[0] anchored at 0.0 for identifiability)
    def nll_temp_bias(params: np.ndarray) -> float:
        t = float(np.exp(params[0]))
        bias = np.array([0.0, params[1], params[2]], dtype=np.float64)
        probs = np.clip(softmax_logits((z / t) + bias), 1e-12, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y)), y])))

    init_params = np.array([np.log(best_t), 0.0, 0.0], dtype=np.float64)
    res_tb = minimize(
        nll_temp_bias,
        init_params,
        method="L-BFGS-B",
        bounds=[(np.log(0.1), np.log(20.0)), (-5.0, 5.0), (-5.0, 5.0)],
    )
    tb_t = float(np.exp(res_tb.x[0]))
    tb_bias = [0.0, float(res_tb.x[1]), float(res_tb.x[2])]

    return {
        "temperature_only": best_t,
        "temp_bias_T": tb_t,
        "temp_bias_b": tb_bias,
    }


def apply_calibration(logits: np.ndarray, temperature: float = 1.0, bias: list[float] | np.ndarray | None = None) -> np.ndarray:
    """Applies calibrated temperature scaling and optional class-bias shift to logits -> probabilities."""
    z = np.asarray(logits, dtype=np.float64) / max(1e-6, float(temperature))
    if bias is not None:
        z = z + np.asarray(bias, dtype=np.float64)
    return softmax_logits(z)
