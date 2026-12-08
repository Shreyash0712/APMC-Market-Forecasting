"""
File: src/simulation/model.py
Role: Agent-Based Modeling Environment
Description: Core Mesa 3.x Model orchestrating the APMC agricultural ecosystem. Supports
deterministic seeded RNG, variable compliance adherence (theta), real-time flood disruption
rerouting, Prospect Theory risk tracking, and inverse-demand price clearing.
Dependencies: mesa, numpy, src.simulation.agents, src.simulation.metrics, src.routing.router, src.routing.payoff_functions
"""

import numpy as np
from mesa import Model
from mesa.datacollection import DataCollector

from src.routing.payoff_functions import compute_net_payoff, inverse_demand_function
from src.routing.router import GameTheoreticRouter
from src.simulation.agents import FarmerAgent
from src.simulation.metrics import compute_avg_farmer_profit, compute_price_dispersion_index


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
    ):
        super().__init__(rng=seed)
        self.num_agents = int(num_agents)
        self.sim_scenario = scenario
        self.state = state
        self.compliance_rate = float(compliance_rate)
        self.flood_active = bool(flood_active)
        self.disruption_aware = bool(disruption_aware)

        self.router = GameTheoreticRouter(state=self.state)
        self.current_routing_recommendation = {}

        # Initialize 3 regional mandis with capacities calibrated to regional harvest
        self.mandi_states = {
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

        for _ in range(self.num_agents):
            volume = float(self.rng.uniform(1.0, 5.0))
            FarmerAgent(self, volume_tonnes=volume, loss_aversion_factor=loss_aversion_factor)

        self.datacollector = DataCollector(
            model_reporters={
                "Price_Dispersion_Index": compute_price_dispersion_index,
                "Market_A_Price": lambda m: m.mandi_states["Market A (Premium)"]["current_price"],
                "Market_B_Price": lambda m: m.mandi_states["Market B (Standard)"]["current_price"],
                "Market_C_Price": lambda m: m.mandi_states["Market C (Low)"]["current_price"],
                "Market_A_Volume": lambda m: m.mandi_states["Market A (Premium)"]["arriving_volume"],
                "Market_B_Volume": lambda m: m.mandi_states["Market B (Standard)"]["arriving_volume"],
                "Market_C_Volume": lambda m: m.mandi_states["Market C (Low)"]["arriving_volume"],
                "Avg_Farmer_Profit": compute_avg_farmer_profit,
            },
            agent_reporters={"Profit": "daily_profit", "Chosen_Mandi": "chosen_mandi"},
        )

    def step(self):
        """Advances the simulation by one trading day."""
        for mandi in self.mandi_states.values():
            mandi["arriving_volume"] = 0.0

        # Query Game-Theoretic Router before dispatch using pre-congestion baseline prices
        if self.sim_scenario == "Intervention":
            mandi_names = list(self.mandi_states.keys())
            predicted_prices = np.array([m["baseline_price"] for m in self.mandi_states.values()], dtype=np.float64)
            distances = np.array([m["distance_km"] for m in self.mandi_states.values()], dtype=np.float64)
            capacities = np.array([m["capacity"] for m in self.mandi_states.values()], dtype=np.float64)
            total_village_volume = float(sum(a.volume_tonnes for a in self.agents))

            disruptions = None
            if self.flood_active and self.disruption_aware:
                disruptions = {
                    "Market A (Premium)": {
                        "road_accessibility": 0.15,
                        "supply_disruption": 0.85,
                    }
                }

            self.current_routing_recommendation = self.router.generate_recommendation(
                mandi_names=mandi_names,
                predicted_prices=predicted_prices,
                distances=distances,
                total_village_volume=total_village_volume,
                baseline_capacities=capacities,
                adherence_rate=self.compliance_rate,
                disruptions=disruptions,
            )

        # Agents decide routes using Mesa 3.x random activation
        self.agents.shuffle_do("step")

        # End-of-day price clearing via Inverse Demand & Prospect Theory risk tracking
        for mandi_data in self.mandi_states.values():
            new_price = inverse_demand_function(
                base_price=mandi_data["baseline_price"],
                allocated_volume=mandi_data["arriving_volume"],
                baseline_capacity=mandi_data["capacity"],
            )
            mandi_data["current_price"] = new_price
            daily_drop = max(0.0, (mandi_data["baseline_price"] - new_price) / mandi_data["baseline_price"])
            mandi_data["downside_risk"] = 0.7 * mandi_data["downside_risk"] + 0.3 * daily_drop

        # Realized net profit per agent (with physical flood delay if Market A highway is flooded)
        for agent in self.agents:
            chosen = self.mandi_states[agent.chosen_mandi]
            eff_dist = chosen["distance_km"]
            if self.flood_active and agent.chosen_mandi == "Market A (Premium)":
                eff_dist = eff_dist * 4.0

            profit_per_tonne = compute_net_payoff(
                predicted_price_per_tonne=chosen["baseline_price"],
                distance_km=eff_dist,
                volume_tonnes=agent.volume_tonnes,
                allocated_volume=chosen["arriving_volume"],
                baseline_capacity=chosen["capacity"],
                apmc_fee_rate=self.router.state_fee_rate,
                clearing_price=chosen["current_price"],
            )
            agent.daily_profit = profit_per_tonne * agent.volume_tonnes

        self.datacollector.collect(self)
