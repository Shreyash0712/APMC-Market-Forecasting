"""
File: src/routing/forecast_coupling.py
Role: Closed-Loop Forecast-to-Routing Coupling
Description: Bridges calibrated ST-GNN v2 volatility posteriors and Bayesian exogenous
disruption updates directly into the Pairwise Frank-Wolfe routing payoff engine.
Maps [P(Stable), P(Crash), P(Spike)] posteriors into expected pre-congestion baseline
prices P_{0,j} and downside crash-risk (semi-deviation + expected crash shortfall)
penalties prior to Wardrop Equilibrium optimization.
Dependencies: numpy, src.models.calibration, src.explainability.exogenous_gate
"""

from dataclasses import dataclass
import numpy as np

from src.explainability.exogenous_gate import BayesianExogenousGate
from src.models.calibration import apply_calibration, softmax_logits

# Validation-fit ST_GNN v2 Temperature + Class-Bias calibration parameters (Phase 6A)
PHASE6A_TEMP_BIAS_T = 2.0600451649866383
PHASE6A_TEMP_BIAS_B = (0.0, -1.5061921921533026, -0.8535530618912216)

# Empirical training-split conditional median 7-day relative price shifts (no test leakage)
EMPIRICAL_TRAIN_REGIME_SHIFTS = (-0.0141, -0.3136, 0.4400)


@dataclass
class CoupledForecastOutput:
    """Structured output from ClosedLoopForecastCoupler for downstream routing & auditing."""

    expected_base_prices: np.ndarray
    risk_penalties: np.ndarray
    posterior_probs: np.ndarray
    prior_probs: np.ndarray
    override_flags: list[bool]
    expected_rel_shifts: np.ndarray
    downside_semidev: np.ndarray


class ClosedLoopForecastCoupler:
    """
    Couples ST-GNN v2 regime probabilities and Bayesian exogenous disruption gates
    into risk-adjusted baseline prices and downside crash-risk penalties for routing.
    """

    def __init__(
        self,
        calibration_temperature: float = PHASE6A_TEMP_BIAS_T,
        calibration_bias: tuple[float, float, float] | list[float] | None = PHASE6A_TEMP_BIAS_B,
        regime_shifts: tuple[float, float, float] = EMPIRICAL_TRAIN_REGIME_SHIFTS,
        cvar_weight: float = 0.35,
        gate_sensitivity: float = 1.5,
        min_price_floor_ratio: float = 0.25,
    ):
        self.calibration_temperature = float(calibration_temperature)
        self.calibration_bias = None if calibration_bias is None else np.asarray(calibration_bias, dtype=np.float64)
        self.regime_shifts = np.asarray(regime_shifts, dtype=np.float64)
        if self.regime_shifts.shape != (3,):
            raise ValueError("regime_shifts must have 3 entries (Stable, Crash, Spike).")
        self.cvar_weight = max(0.0, float(cvar_weight))
        self.min_price_floor_ratio = float(np.clip(min_price_floor_ratio, 0.05, 1.0))
        self.gate = BayesianExogenousGate(sensitivity=gate_sensitivity)

    def couple(
        self,
        reference_prices,
        mandi_names=None,
        forecast_logits=None,
        forecast_probs=None,
        disruptions: dict | None = None,
        use_calibration: bool = True,
    ) -> CoupledForecastOutput:
        """
        Transforms reference prices and ST-GNN logits/probabilities into coupled
        expected baseline prices and downside crash-risk penalties per mandi.
        """
        ref_prices = np.asarray(reference_prices, dtype=np.float64)
        num_mandis = len(ref_prices)
        if num_mandis == 0:
            raise ValueError("reference_prices cannot be empty.")

        if forecast_logits is not None:
            logits = np.asarray(forecast_logits, dtype=np.float64)
            if logits.shape != (num_mandis, 3):
                raise ValueError(f"forecast_logits shape {logits.shape} must match ({num_mandis}, 3).")
            if use_calibration:
                prior_probs = apply_calibration(
                    logits,
                    temperature=self.calibration_temperature,
                    bias=self.calibration_bias,
                )
            else:
                prior_probs = softmax_logits(logits)
        elif forecast_probs is not None:
            prior_probs = np.asarray(forecast_probs, dtype=np.float64)
            if prior_probs.shape != (num_mandis, 3):
                raise ValueError(f"forecast_probs shape {prior_probs.shape} must match ({num_mandis}, 3).")
            prior_probs = np.maximum(0.0, prior_probs)
            row_sums = np.sum(prior_probs, axis=1, keepdims=True)
            prior_probs = np.where(row_sums > 0.0, prior_probs / np.maximum(row_sums, 1e-12), 1.0 / 3.0)
        else:
            raise ValueError("Either forecast_logits or forecast_probs must be provided.")

        posterior_probs = prior_probs.copy()
        override_flags = [False] * num_mandis

        if disruptions and mandi_names is not None:
            for idx, m_name in enumerate(mandi_names):
                if m_name in disruptions:
                    d_info = disruptions[m_name]
                    supply_dis = float(d_info.get("supply_disruption", 0.0))
                    road_acc = float(d_info.get("road_accessibility", 1.0))
                    if supply_dis != 0.0 or road_acc < 1.0:
                        gated = self.gate.update_probabilities(
                            prior_probs[idx],
                            supply_disruption_index=supply_dis,
                            road_accessibility=road_acc,
                        )
                        up = gated["updated_probabilities"]
                        posterior_probs[idx] = np.array(
                            [up["Stable"], up["Crash"], up["Spike"]], dtype=np.float64
                        )
                        override_flags[idx] = bool(gated["override_occurred"])

        # Expected relative shift E[Delta_j | p_j]
        expected_rel = posterior_probs @ self.regime_shifts
        expected_prices = np.maximum(
            ref_prices * self.min_price_floor_ratio,
            ref_prices * (1.0 + expected_rel),
        )

        # Downside semi-deviation relative to expected shift + crash tail mass
        diff_below = np.maximum(0.0, expected_rel[:, None] - self.regime_shifts[None, :])
        downside_semidev = np.sqrt(np.sum(posterior_probs * (diff_below ** 2), axis=1))
        crash_severity = abs(float(self.regime_shifts[1]))
        crash_tail = posterior_probs[:, 1] * crash_severity
        risk_penalties = self.cvar_weight * ref_prices * (crash_tail + downside_semidev)

        return CoupledForecastOutput(
            expected_base_prices=expected_prices,
            risk_penalties=risk_penalties,
            posterior_probs=posterior_probs,
            prior_probs=prior_probs,
            override_flags=override_flags,
            expected_rel_shifts=expected_rel,
            downside_semidev=downside_semidev,
        )
