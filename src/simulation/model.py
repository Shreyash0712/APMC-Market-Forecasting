"""
File: src/simulation/model.py
Role: Agent-Based Modeling Environment
Description: Core Mesa 3.x Model orchestrating the APMC agricultural ecosystem. Supports
deterministic seeded RNG, variable compliance adherence (theta), real-time flood disruption
rerouting, Prospect Theory risk tracking, inverse-demand price clearing, optimization
baselines (StatusQuo, HerdingApp, StandardFW, Wardrop Intervention, SocialOptimum), and
simulator-planner model misspecification to eliminate circular validation.
Dependencies: mesa, numpy, src.simulation.agents, src.simulation.metrics, src.routing.router, src.routing.payoff_functions
"""

import copy
import time
import numpy as np
from mesa import Model
from mesa.datacollection import DataCollector

from src.routing.payoff_functions import (
    AVERAGE_TRUCK_SPEED_KMPH,
    ELASTICITY_COEFFICIENT,
    SPOILAGE_RATE_PER_HOUR,
    calculate_transport_cost,
    compute_net_payoff,
    inverse_demand_function,
)
from src.routing.router import GameTheoreticRouter
from src.simulation.agents import FarmerAgent
from src.simulation.metrics import (
    compute_avg_farmer_profit,
    compute_price_dispersion_index,
    compute_total_welfare,
)

DEFAULT_MANDI_CONFIGS = {
    "Market A (Premium)": {
        "baseline_price": 25000.0,
        "current_price": 25000.0,
        "capacity": 500.0,
        "distance_km": 120.0,
        "arriving_volume": 0.0,
        "downside_risk": 0.0,
    },
    "Market B (Standard)": {
        "baseline_price": 15000.0,
        "current_price": 15000.0,
        "capacity": 300.0,
        "distance_km": 40.0,
        "arriving_volume": 0.0,
        "downside_risk": 0.0,
    },
    "Market C (Low)": {
        "baseline_price": 10000.0,
        "current_price": 10000.0,
        "capacity": 200.0,
        "distance_km": 10.0,
        "arriving_volume": 0.0,
        "downside_risk": 0.0,
    },
}


class APMCMesaModel(Model):
    """Mesa simulation of spatial arbitrage across regional APMC mandis."""

    def __init__(
        self,
        num_agents: int,
        scenario: str = "Baseline",
        state: str = "Maharashtra",
        compliance_rate: float = 1.0,
        flood_active: bool = False,
        disruption_aware: bool = True,
        loss_aversion_factor: float = 2.25,
        seed: int = 42,
        mandi_configs: dict | None = None,
        catchment_weights: dict | None = None,
        local_distance_km: float | None = None,
        misspecification: dict | None = None,
        fw_max_iter: int = 200,
        elasticity: float | None = None,
        spoilage_rate: float | None = None,
        dynamic_trust_config: dict | None = None,
    ):
        super().__init__(rng=seed)
        self.num_agents = int(num_agents)
        self.sim_scenario = scenario
        self.state = state
        self.compliance_rate = float(compliance_rate)
        self.loss_aversion_factor = float(loss_aversion_factor)
        self.flood_active = bool(flood_active)
        self.disruption_aware = bool(disruption_aware)
        self.local_distance_km = None if local_distance_km is None else float(local_distance_km)
        self.misspecification = dict(misspecification) if misspecification is not None else None
        self.fw_max_iter = int(fw_max_iter)
        self.elasticity = ELASTICITY_COEFFICIENT if elasticity is None else float(elasticity)
        self.spoilage_rate = SPOILAGE_RATE_PER_HOUR if spoilage_rate is None else float(spoilage_rate)
        self.dynamic_trust_config = dict(dynamic_trust_config) if dynamic_trust_config is not None else None

        # Isolated world & trust RNGs preserve exact Phase 3/4 self.rng sequence
        self.world_rng = np.random.default_rng(int(seed) + 10_000)
        self.trust_rng = np.random.default_rng(int(seed) + 20_000)
        self.ewma_trust_value = 0.0
        self.compliance_history = []
        self.last_forecast_accurate = True

        self.router = GameTheoreticRouter(state=self.state)
        self.current_routing_recommendation = {}
        self.current_observed_prices = {}
        self.last_router_latency_ms = 0.0

        self.mandi_states = copy.deepcopy(mandi_configs if mandi_configs is not None else DEFAULT_MANDI_CONFIGS)
        for m_data in self.mandi_states.values():
            m_data.setdefault("current_price", m_data["baseline_price"])
            m_data.setdefault("arriving_volume", 0.0)
            m_data.setdefault("downside_risk", 0.0)

        mandi_names = list(self.mandi_states.keys())
        self.true_base_elasticities = {}
        if self.misspecification is not None:
            e_mandi_std = float(self.misspecification.get("elasticity_mandi_std", 0.0))
            for m_name in mandi_names:
                drawn_e = self.elasticity + (
                    float(self.world_rng.normal(0.0, e_mandi_std)) if e_mandi_std > 0.0 else 0.0
                )
                self.true_base_elasticities[m_name] = float(np.clip(drawn_e, 0.25, 1.50))
        else:
            for m_name in mandi_names:
                self.true_base_elasticities[m_name] = self.elasticity

        # Optional deterministic catchment assignment for regional multi-belt StatusQuo
        home_mandis = [None] * self.num_agents
        if catchment_weights:
            weights = np.array([max(0.0, float(catchment_weights.get(m, 0.0))) for m in mandi_names], dtype=np.float64)
            if float(np.sum(weights)) > 0.0:
                probs = weights / float(np.sum(weights))
                home_mandis = list(self.world_rng.choice(mandi_names, size=self.num_agents, p=probs))

        for idx in range(self.num_agents):
            volume = float(self.rng.uniform(1.0, 5.0))
            FarmerAgent(
                self,
                volume_tonnes=volume,
                loss_aversion_factor=loss_aversion_factor,
                home_mandi=home_mandis[idx],
            )

        reporter_dict = {
            "Price_Dispersion_Index": compute_price_dispersion_index,
            "Avg_Farmer_Profit": compute_avg_farmer_profit,
            "Total_Welfare": compute_total_welfare,
            "Router_Latency_Ms": lambda m: m.last_router_latency_ms,
        }
        # Preserve original 3-market reporters when default names exist
        if "Market A (Premium)" in self.mandi_states:
            reporter_dict.update({
                "Market_A_Price": lambda m: m.mandi_states["Market A (Premium)"]["current_price"],
                "Market_B_Price": lambda m: m.mandi_states["Market B (Standard)"]["current_price"],
                "Market_C_Price": lambda m: m.mandi_states["Market C (Low)"]["current_price"],
                "Market_A_Volume": lambda m: m.mandi_states["Market A (Premium)"]["arriving_volume"],
                "Market_B_Volume": lambda m: m.mandi_states["Market B (Standard)"]["arriving_volume"],
                "Market_C_Volume": lambda m: m.mandi_states["Market C (Low)"]["arriving_volume"],
            })

        self.datacollector = DataCollector(
            model_reporters=reporter_dict,
            agent_reporters={"Profit": "daily_profit", "Chosen_Mandi": "chosen_mandi"},
        )

    def _sample_real_world_day(self):
        """
        Draws unobserved daily real-world market parameters and noisy planner observations
        when simulator-planner misspecification is enabled.
        """
        mandi_names = list(self.mandi_states.keys())
        if self.misspecification is None:
            obs_prices = {m: self.mandi_states[m]["baseline_price"] for m in mandi_names}
            true_params = {
                m: {
                    "base_price": self.mandi_states[m]["baseline_price"],
                    "capacity": self.mandi_states[m]["capacity"],
                    "elasticity": self.elasticity,
                }
                for m in mandi_names
            }
            return obs_prices, true_params, self.spoilage_rate

        cap_std = float(self.misspecification.get("capacity_shock_std", 0.0))
        e_day_std = float(self.misspecification.get("elasticity_daily_std", 0.0))
        p_shock_std = float(self.misspecification.get("price_shock_std", 0.0))
        p_obs_std = float(self.misspecification.get("price_obs_noise_std", 0.0))
        spoil_std = float(self.misspecification.get("spoilage_noise_std", 0.0))

        obs_prices = {}
        true_params = {}
        for m in mandi_names:
            est_p = float(self.mandi_states[m]["baseline_price"])
            est_cap = float(self.mandi_states[m]["capacity"])

            p_mult = 1.0 + (float(self.world_rng.normal(0.0, p_shock_std)) if p_shock_std > 0.0 else 0.0)
            true_p = est_p * float(np.clip(p_mult, 0.65, 1.35))

            obs_mult = 1.0 + (float(self.world_rng.normal(0.0, p_obs_std)) if p_obs_std > 0.0 else 0.0)
            obs_prices[m] = true_p * float(np.clip(obs_mult, 0.70, 1.30))

            c_mult = 1.0 + (float(self.world_rng.normal(0.0, cap_std)) if cap_std > 0.0 else 0.0)
            true_cap = est_cap * float(np.clip(c_mult, 0.50, 1.50))

            base_e = self.true_base_elasticities[m]
            true_e = base_e + (float(self.world_rng.normal(0.0, e_day_std)) if e_day_std > 0.0 else 0.0)
            true_params[m] = {
                "base_price": true_p,
                "capacity": true_cap,
                "elasticity": float(np.clip(true_e, 0.25, 1.50)),
            }

        spoil_rate = self.spoilage_rate + (
            float(self.world_rng.normal(0.0, spoil_std)) if spoil_std > 0.0 else 0.0
        )
        true_spoilage_rate = float(np.clip(spoil_rate, 0.0002, 0.0040))
        return obs_prices, true_params, true_spoilage_rate

    def step(self):
        """Advances the simulation by one trading day."""
        for mandi in self.mandi_states.values():
            mandi["arriving_volume"] = 0.0

        obs_prices, true_params, true_spoilage_rate = self._sample_real_world_day()
        self.current_observed_prices = obs_prices
        self.last_router_latency_ms = 0.0

        solver_by_scenario = {
            "Intervention": "pairwise_fw",
            "StandardFW": "standard_fw",
            "SocialOptimum": "social_optimum",
        }
        if self.sim_scenario in solver_by_scenario:
            mandi_names = list(self.mandi_states.keys())
            planner_prices = dict(obs_prices)
            self.last_forecast_accurate = True
            if self.dynamic_trust_config is not None:
                q_prec = float(self.dynamic_trust_config.get("forecast_precision", 0.75))
                if self.trust_rng.random() >= q_prec and len(mandi_names) >= 2:
                    self.last_forecast_accurate = False
                    # False alarm (false-positive crash alert on top mandi + hype on secondary mandi)
                    sorted_by_price = sorted(mandi_names, key=lambda m: obs_prices[m])
                    top_mandi = sorted_by_price[-1]
                    low_mandi = sorted_by_price[0]
                    crash_mult = float(self.dynamic_trust_config.get("false_crash_mult", 0.40))
                    hype_mult = float(self.dynamic_trust_config.get("false_alarm_target_mult", 1.35))
                    planner_prices[top_mandi] = planner_prices[top_mandi] * crash_mult
                    planner_prices[low_mandi] = max(planner_prices[low_mandi], obs_prices[top_mandi] * hype_mult)

            predicted_prices = np.array([planner_prices[m] for m in mandi_names], dtype=np.float64)
            distances = np.array([self.mandi_states[m]["distance_km"] for m in mandi_names], dtype=np.float64)
            capacities = np.array([self.mandi_states[m]["capacity"] for m in mandi_names], dtype=np.float64)
            total_village_volume = float(sum(a.volume_tonnes for a in self.agents))

            disruptions = None
            if self.flood_active and self.disruption_aware and "Market A (Premium)" in self.mandi_states:
                disruptions = {
                    "Market A (Premium)": {
                        "road_accessibility": 0.15,
                        "supply_disruption": 0.85,
                    }
                }

            t0 = time.perf_counter()
            self.current_routing_recommendation = self.router.generate_recommendation(
                mandi_names=mandi_names,
                predicted_prices=predicted_prices,
                distances=distances,
                total_village_volume=total_village_volume,
                baseline_capacities=capacities,
                adherence_rate=self.compliance_rate,
                disruptions=disruptions,
                elasticity=self.elasticity,
                max_iter=self.fw_max_iter,
                solver=solver_by_scenario[self.sim_scenario],
                spoilage_rate=self.spoilage_rate,
            )
            self.last_router_latency_ms = (time.perf_counter() - t0) * 1000.0

        # Agents decide routes using Mesa 3.x random activation
        self.agents.shuffle_do("step")

        # End-of-day price clearing via TRUE Real-World Inverse Demand & Prospect Theory risk tracking
        for m_name, mandi_data in self.mandi_states.items():
            tp = true_params[m_name]
            new_price = inverse_demand_function(
                base_price=tp["base_price"],
                allocated_volume=mandi_data["arriving_volume"],
                baseline_capacity=tp["capacity"],
                elasticity=tp["elasticity"],
            )
            mandi_data["current_price"] = new_price
            daily_drop = max(0.0, (tp["base_price"] - new_price) / max(1e-6, tp["base_price"]))
            mandi_data["downside_risk"] = 0.7 * mandi_data["downside_risk"] + 0.3 * daily_drop

        # Realized net profit per agent under TRUE Real-World logistics & clearing prices
        for agent in self.agents:
            chosen_name = agent.chosen_mandi
            chosen = self.mandi_states[chosen_name]
            tp = true_params[chosen_name]
            eff_dist = chosen["distance_km"]
            if self.local_distance_km is not None and agent.home_mandi == chosen_name:
                eff_dist = min(eff_dist, self.local_distance_km)
            if self.flood_active and chosen_name == "Market A (Premium)":
                eff_dist = eff_dist * 4.0

            if self.misspecification is None:
                profit_per_tonne = compute_net_payoff(
                    predicted_price_per_tonne=tp["base_price"],
                    distance_km=eff_dist,
                    volume_tonnes=agent.volume_tonnes,
                    allocated_volume=chosen["arriving_volume"],
                    baseline_capacity=tp["capacity"],
                    apmc_fee_rate=self.router.state_fee_rate,
                    elasticity=tp["elasticity"],
                    clearing_price=chosen["current_price"],
                    spoilage_rate=self.spoilage_rate,
                )
            else:
                transit_hours = eff_dist / max(1.0, AVERAGE_TRUCK_SPEED_KMPH)
                spoilage_factor = float(np.clip(1.0 - transit_hours * true_spoilage_rate, 0.0, 1.0))
                gross_after_tax = (
                    chosen["current_price"] * agent.volume_tonnes * spoilage_factor * (1.0 - self.router.state_fee_rate)
                )
                freight = float(calculate_transport_cost(eff_dist, agent.volume_tonnes))
                profit_per_tonne = float((gross_after_tax - freight) / agent.volume_tonnes)

            agent.daily_profit = profit_per_tonne * agent.volume_tonnes

        if self.dynamic_trust_config is not None and self.current_routing_recommendation:
            self._update_prospect_trust(true_params, true_spoilage_rate)

        self.compliance_history.append(self.compliance_rate)
        self.datacollector.collect(self)

    def _update_prospect_trust(self, true_params: dict, true_spoilage_rate: float) -> None:
        """
        Updates population routing compliance via Kahneman-Tversky Prospect Theory
        comparing expected payoff under the issued routing recommendation against a
        local/static reference payoff.
        """
        mandi_names = list(self.mandi_states.keys())
        rec = self.current_routing_recommendation
        rec_payoff = 0.0
        for m_name in mandi_names:
            w = float(rec.get(m_name, 0.0)) / 100.0
            if w <= 0.0:
                continue
            m_data = self.mandi_states[m_name]
            eff_dist = m_data["distance_km"]
            if self.flood_active and m_name == "Market A (Premium)":
                eff_dist = eff_dist * 4.0
            rec_payoff += w * compute_net_payoff(
                predicted_price_per_tonne=true_params[m_name]["base_price"],
                distance_km=eff_dist,
                volume_tonnes=3.0,
                allocated_volume=m_data["arriving_volume"],
                baseline_capacity=true_params[m_name]["capacity"],
                apmc_fee_rate=self.router.state_fee_rate,
                elasticity=true_params[m_name]["elasticity"],
                clearing_price=m_data["current_price"],
                spoilage_rate=true_spoilage_rate,
            )

        # Reference payoff: baseline unrouted local/default expectation (configurable or fixed reference)
        ref_payoff = float(self.dynamic_trust_config.get("reference_payoff_per_tonne", 9000.0))
        rel_return = (rec_payoff - ref_payoff) / max(1.0, abs(ref_payoff))
        if rel_return >= 0.0:
            pt_val = rel_return ** 0.88
        else:
            pt_val = -self.loss_aversion_factor * ((-rel_return) ** 0.88)

        rho = float(self.dynamic_trust_config.get("ewma_alpha", 0.25))
        lr = float(self.dynamic_trust_config.get("trust_lr", 0.35))
        min_c = float(self.dynamic_trust_config.get("min_compliance", 0.02))
        max_c = float(self.dynamic_trust_config.get("max_compliance", 0.98))

        self.ewma_trust_value = (1.0 - rho) * self.ewma_trust_value + rho * pt_val
        self.compliance_rate = float(np.clip(self.compliance_rate + lr * self.ewma_trust_value, min_c, max_c))
