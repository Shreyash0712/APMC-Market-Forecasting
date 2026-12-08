"""
File: src/simulation/agents.py
Role: Agent-Based Modeling
Description: Defines the synthetic FarmerAgent using Mesa 3.x. Supports:
  - Baseline: uncoordinated herding toward yesterday's highest clearing price (cobweb).
  - StatusQuo: 100% local dispatch to each farmer's assigned home_mandi.
  - HerdingApp: naive greedy price-chaser chasing highest predicted/observed price.
  - Intervention / StandardFW / SocialOptimum: compliance-weighted routing modulated
    by Kahneman-Tversky Prospect Theory loss aversion (lambda=2.25).
Dependencies: mesa, numpy
"""

import numpy as np
from mesa import Agent


class FarmerAgent(Agent):
    """An autonomous synthetic farmer deciding daily where to dispatch their harvest."""

    def __init__(
        self,
        model,
        volume_tonnes: float,
        loss_aversion_factor: float = 2.25,
        home_mandi: str | None = None,
    ):
        super().__init__(model)
        self.volume_tonnes = float(volume_tonnes)
        # Kahneman & Tversky Prospect Theory loss aversion parameter (lambda ~= 2.25)
        self.loss_aversion_factor = float(loss_aversion_factor)
        self.home_mandi = home_mandi
        self.chosen_mandi = None
        self.daily_profit = 0.0

    def _apply_prospect_aversion(self, mandis, base_probs: np.ndarray) -> np.ndarray:
        """
        Applies Kahneman-Tversky value-function downside penalty v(-L) = -lambda * L^0.88
        against observed mandi crash risk, dampening routes with higher historical downside.
        """
        if self.loss_aversion_factor <= 0.0:
            return base_probs

        weights = np.empty(len(mandis), dtype=np.float64)
        for idx, m_name in enumerate(mandis):
            downside = float(self.model.mandi_states[m_name].get("downside_risk", 0.0))
            # Bounded prospect penalty in [0.25, 1.0] preserving non-zero exploration
            loss_disutility = self.loss_aversion_factor * (max(0.0, downside) ** 0.88) * 0.20
            weights[idx] = max(0.25, 1.0 - loss_disutility)

        adjusted = base_probs * weights
        total = float(np.sum(adjusted))
        return adjusted / total if total > 0.0 else base_probs

    def step(self):
        """Selects destination mandi for today's harvest and registers arriving volume."""
        if not self.model.mandi_states:
            return

        if self.model.sim_scenario == "Baseline":
            # Herding Dilemma: blindly chase yesterday's highest clearing price
            self.chosen_mandi = max(
                self.model.mandi_states.keys(),
                key=lambda k: self.model.mandi_states[k]["current_price"],
            )
        elif self.model.sim_scenario == "StatusQuo":
            # Uncoordinated Status Quo: 100% local mandi dispatch
            if self.home_mandi and self.home_mandi in self.model.mandi_states:
                self.chosen_mandi = self.home_mandi
            else:
                self.chosen_mandi = min(
                    self.model.mandi_states.keys(),
                    key=lambda k: self.model.mandi_states[k]["distance_km"],
                )
        elif self.model.sim_scenario == "HerdingApp":
            # Naive Greedy Price-Chaser: chases highest broadcasted/observed pre-congestion price
            obs_prices = getattr(self.model, "current_observed_prices", None)
            if obs_prices:
                self.chosen_mandi = max(obs_prices.keys(), key=lambda k: obs_prices[k])
            else:
                self.chosen_mandi = max(
                    self.model.mandi_states.keys(),
                    key=lambda k: self.model.mandi_states[k]["baseline_price"],
                )
        elif self.model.sim_scenario in ("Intervention", "StandardFW", "SocialOptimum"):
            # Non-compliant farmers revert to local home_mandi under dynamic-trust abandonment,
            # or chase highest raw price under classic rogue-herding mode.
            if self.model.rng.random() >= self.model.compliance_rate:
                if (
                    getattr(self.model, "dynamic_trust_config", None) is not None
                    and self.home_mandi
                    and self.home_mandi in self.model.mandi_states
                ):
                    self.chosen_mandi = self.home_mandi
                else:
                    obs_prices = getattr(self.model, "current_observed_prices", None)
                    if obs_prices and self.model.misspecification is not None:
                        self.chosen_mandi = max(obs_prices.keys(), key=lambda k: obs_prices[k])
                    else:
                        self.chosen_mandi = max(
                            self.model.mandi_states.keys(),
                            key=lambda k: self.model.mandi_states[k]["current_price"],
                        )
            else:
                routing_vector = self.model.current_routing_recommendation
                if not routing_vector:
                    self.chosen_mandi = next(iter(self.model.mandi_states.keys()))
                else:
                    mandis = list(routing_vector.keys())
                    probs = np.array([float(routing_vector[m]) / 100.0 for m in mandis], dtype=np.float64)
                    prob_sum = float(np.sum(probs))
                    if prob_sum <= 0.0:
                        self.chosen_mandi = mandis[0]
                    else:
                        probs = probs / prob_sum
                        probs = self._apply_prospect_aversion(mandis, probs)
                        self.chosen_mandi = str(self.model.rng.choice(mandis, p=probs))
        else:
            raise ValueError(f"Unknown simulation scenario: {self.model.sim_scenario}")

        self.model.mandi_states[self.chosen_mandi]["arriving_volume"] += self.volume_tonnes
