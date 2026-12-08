"""
File: src/explainability/exogenous_gate.py
Role: Bayesian Residual Disruption Gate
Description: Applies a log-odds Bayesian belief update to raw ST-GNN forecast probabilities
when verified exogenous supply/transport shocks occur, preventing false crash alarms
during catastrophic weather or logistics events regardless of prior class.
Dependencies: numpy
"""

import numpy as np


class BayesianExogenousGate:
    def __init__(self, sensitivity: float = 1.5):
        """
        Args:
            sensitivity: Likelihood scaling factor governing how strongly verified shocks
                         update log-odds priors across [Stable, Crash, Spike].
        """
        self.sensitivity = float(sensitivity)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        return exps / np.sum(exps)

    def update_probabilities(self, gnn_probs, supply_disruption_index: float, road_accessibility: float = 1.0):
        """
        Applies a Bayesian log-odds likelihood update to ST-GNN prior probabilities.

        Args:
            gnn_probs: Dict {'Stable': p0, 'Crash': p1, 'Spike': p2} or sequence [p0, p1, p2].
            supply_disruption_index: Float in [-1.0, 1.0] (-1=bumper glut, +1=supply destruction).
            road_accessibility: Float in [0.0, 1.0] (0=total blockade, 1=unobstructed).
        """
        if isinstance(gnn_probs, dict):
            raw_p = np.array(
                [
                    float(gnn_probs.get("Stable", 0.0)),
                    float(gnn_probs.get("Crash", 0.0)),
                    float(gnn_probs.get("Spike", 0.0)),
                ],
                dtype=np.float64,
            )
        else:
            raw_p = np.asarray(gnn_probs, dtype=np.float64)
            if raw_p.shape != (3,):
                raise ValueError(f"gnn_probs must have 3 entries [Stable, Crash, Spike], got {raw_p.shape}")

        raw_p = np.maximum(0.0, raw_p)
        p_sum = float(np.sum(raw_p))
        prior = raw_p / p_sum if p_sum > 0 else np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        clipped_disruption = float(np.clip(supply_disruption_index, -1.0, 1.0))
        clipped_road = float(np.clip(road_accessibility, 0.0, 1.0))

        # Road blockages amplify effective supply scarcity (+)
        effective_shock = float(np.clip(clipped_disruption + (1.0 - clipped_road) * 0.4, -1.0, 1.0))

        # Log-prior + class log-likelihood ratio given effective exogenous shock
        log_prior = np.log(np.clip(prior, 1e-6, 1.0))
        if effective_shock > 0:
            # Supply destruction / transport halt: suppresses Crash & Stable, boosts Spike
            llr = self.sensitivity * effective_shock * np.array([-0.6, -2.5, 2.2], dtype=np.float64)
        elif effective_shock < 0:
            # Bumper harvest influx: reinforces Crash, suppresses Spike
            llr = self.sensitivity * abs(effective_shock) * np.array([-0.5, 2.0, -2.2], dtype=np.float64)
        else:
            llr = np.zeros(3, dtype=np.float64)

        p_updated = prior if effective_shock == 0.0 else self._softmax(log_prior + llr)

        classes = ["Stable", "Crash", "Spike"]
        original_pred = classes[int(np.argmax(prior))]
        new_pred = classes[int(np.argmax(p_updated))]
        override_occurred = new_pred != original_pred

        return {
            "original_prediction": original_pred,
            "original_probabilities": {
                "Stable": round(float(prior[0]), 4),
                "Crash": round(float(prior[1]), 4),
                "Spike": round(float(prior[2]), 4),
            },
            "updated_prediction": new_pred,
            "updated_probabilities": {
                "Stable": round(float(p_updated[0]), 4),
                "Crash": round(float(p_updated[1]), 4),
                "Spike": round(float(p_updated[2]), 4),
            },
            "override_occurred": override_occurred,
            "effective_shock": round(effective_shock, 4),
            "rationale": (
                f"Exogenous shock ({effective_shock:+.2f}) shifted posterior from {original_pred} to {new_pred}."
                if override_occurred
                else f"Shock magnitude ({effective_shock:+.2f}) reinforced or preserved baseline forecast {original_pred}."
            ),
        }
