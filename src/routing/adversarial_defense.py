"""
File: src/routing/adversarial_defense.py
Role: Adversarial Robustness & Cartel Defense
Description: Detects artificial auction price manipulation by unscrupulous mandi cartels
using two-pass outlier-masked spatial neighbor consensus (weighted median pass followed by
uncorrupted neighbor weighted mean). Sanitizes spoofed prices down to safe neighbor bounds
so attackers cannot poison neighbors' consensus or retain an arbitrage bait premium.
Dependencies: numpy
"""

import numpy as np


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Computes weighted median with 50% breakdown point against colluding price pumps."""
    valid = weights > 1e-8
    if not np.any(valid):
        return 0.0
    v = values[valid]
    w = weights[valid]
    order = np.argsort(v)
    v_sorted = v[order]
    w_sorted = w[order]
    cum_w = np.cumsum(w_sorted)
    cutoff = 0.5 * cum_w[-1]
    idx = int(np.searchsorted(cum_w, cutoff))
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


class CartelAnomalyDetector:
    def __init__(self, divergence_threshold: float = 0.35):
        """
        Args:
            divergence_threshold: Maximum allowable fractional divergence above spatial
                                  neighbor consensus before flagging manipulation.
        """
        self.divergence_threshold = float(divergence_threshold)

    def evaluate_spatial_consensus(self, candidate_prices, neighbor_graph_weights):
        """Two-pass robust spatial consensus filtering against cartel price spoofing."""
        prices = np.asarray(candidate_prices, dtype=np.float64)
        W = np.asarray(neighbor_graph_weights, dtype=np.float64).copy()
        num_mandis = len(prices)

        if W.shape != (num_mandis, num_mandis):
            raise ValueError(f"neighbor_graph_weights shape {W.shape} must match ({num_mandis}, {num_mandis}).")

        np.fill_diagonal(W, 0.0)

        # Pass 1: Robust weighted median per node to isolate outliers without poisoning
        pass1_medians = np.zeros(num_mandis, dtype=np.float64)
        suspect_mask = np.zeros(num_mandis, dtype=bool)
        for i in range(num_mandis):
            w_med = _weighted_median(prices, W[i])
            pass1_medians[i] = w_med
            if w_med > 1e-4 and ((prices[i] - w_med) / w_med) > self.divergence_threshold:
                suspect_mask[i] = True

        # Pass 2: Exclude suspect manipulators from neighbor pool when computing final consensus
        W_clean = W.copy()
        if np.any(~suspect_mask):
            W_clean[:, suspect_mask] = 0.0

        row_sums = np.sum(W_clean, axis=1, keepdims=True)
        W_norm = np.divide(W_clean, row_sums, out=np.zeros_like(W_clean), where=row_sums > 1e-6)
        consensus_prices = np.dot(W_norm, prices)

        # Fallback to pass-1 weighted median if a node's neighbors were all flagged
        zero_mask = consensus_prices <= 1e-4
        consensus_prices[zero_mask] = pass1_medians[zero_mask]

        flags = np.zeros(num_mandis, dtype=bool)
        divergence_scores = np.zeros(num_mandis, dtype=np.float64)
        sanitized_prices = prices.copy()

        for i in range(num_mandis):
            exp_p = consensus_prices[i]
            if exp_p > 1e-4:
                divergence = (prices[i] - exp_p) / exp_p
                divergence_scores[i] = divergence
                if divergence > self.divergence_threshold:
                    flags[i] = True
                    # Clamp to conservative consensus bound (prevents retaining baiting premium)
                    sanitized_prices[i] = exp_p * (1.0 + self.divergence_threshold * 0.15)

        return {
            "manipulation_flagged": flags,
            "spatial_consensus_prices": np.round(consensus_prices, 2),
            "sanitized_prices": np.round(sanitized_prices, 2),
            "divergence_pct": np.round(divergence_scores * 100.0, 2),
        }
