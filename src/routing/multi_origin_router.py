"""
File: src/routing/multi_origin_router.py
Role: Distributed Multi-Origin Coordinator
Description: High-level routing engine coordinating simultaneous agricultural dispatches
across multiple regional farming origins to shared APMC terminals. Supports disruption
impedance scaling, adversarial cartel defense, anticipatory compliance buffering, and
dynamic fuel/elasticity parameters.
Dependencies: numpy, src.routing.router, src.routing.multi_origin_frank_wolfe, src.routing.payoff_functions
"""

import numpy as np
from src.routing.multi_origin_frank_wolfe import compute_multi_origin_wardrop_equilibrium
from src.routing.payoff_functions import ELASTICITY_COEFFICIENT, inverse_demand_function
from src.routing.router import GameTheoreticRouter


class MultiOriginRouter(GameTheoreticRouter):
    def __init__(
        self,
        state="DEFAULT",
        enable_adversarial_defense=False,
        divergence_threshold=0.35,
        forecast_coupler=None,
    ):
        super().__init__(
            state=state,
            enable_adversarial_defense=enable_adversarial_defense,
            divergence_threshold=divergence_threshold,
            forecast_coupler=forecast_coupler,
        )

    def route_multiple_origins(
        self,
        origins,
        destinations,
        distance_matrix_km,
        disruptions=None,
        adherence_rate=1.0,
        spatial_weights=None,
        elasticity=None,
        diesel_price=None,
        truck_mileage=None,
        forecast_logits=None,
        forecast_probs=None,
        use_calibration=True,
        spoilage_rate=None,
    ):
        """Calculates joint Wardrop User Equilibrium across multiple origin hubs."""
        if not origins or not destinations:
            raise ValueError("origins and destinations must be non-empty.")

        origin_names = [o["name"] for o in origins]
        origin_volumes = np.array([float(o["volume_tonnes"]) for o in origins], dtype=np.float64)
        dest_names = [d["name"] for d in destinations]
        raw_dest_prices = np.array([float(d["base_price"]) for d in destinations], dtype=np.float64)
        dest_capacities = np.array([float(d["capacity"]) for d in destinations], dtype=np.float64)

        if np.any(dest_capacities <= 0):
            raise ValueError("All destination capacities must be strictly positive.")

        dist_matrix = np.array(distance_matrix_km, dtype=np.float64).copy()
        gamma = ELASTICITY_COEFFICIENT if elasticity is None else float(elasticity)

        # Optional spatial cartel sanitization
        dest_prices = raw_dest_prices
        if self.enable_adversarial_defense and spatial_weights is not None:
            defense = self.detector.evaluate_spatial_consensus(raw_dest_prices, spatial_weights)
            dest_prices = defense["sanitized_prices"]

        # Optional Closed-Loop ST-GNN + Bayesian Exogenous Gate coupling
        risk_penalties = None
        self.last_coupling_output = None
        if forecast_logits is not None or forecast_probs is not None:
            coupled = self.forecast_coupler.couple(
                reference_prices=dest_prices,
                mandi_names=dest_names,
                forecast_logits=forecast_logits,
                forecast_probs=forecast_probs,
                disruptions=disruptions,
                use_calibration=use_calibration,
            )
            dest_prices = coupled.expected_base_prices
            risk_penalties = coupled.risk_penalties
            self.last_coupling_output = coupled

        # Exogenous disruption impedance scaling
        if disruptions:
            for d_idx, d_name in enumerate(dest_names):
                if d_name in disruptions:
                    road_acc = float(disruptions[d_name].get("road_accessibility", 1.0))
                    if road_acc < 1.0:
                        dist_matrix[:, d_idx] = dist_matrix[:, d_idx] / max(0.05, road_acc)

        # Anticipatory rogue-herder background volume
        background_volumes = np.zeros(len(destinations), dtype=np.float64)
        compliant_origin_vols = origin_volumes
        if adherence_rate < 1.0:
            rogue_total = float(np.sum(origin_volumes) * (1.0 - adherence_rate))
            compliant_origin_vols = origin_volumes * adherence_rate
            rogue_dest_idx = int(np.argmax(raw_dest_prices))
            background_volumes[rogue_dest_idx] = rogue_total

        X_opt, iters = compute_multi_origin_wardrop_equilibrium(
            origin_volumes=compliant_origin_vols,
            destination_base_prices=dest_prices,
            destination_capacities=dest_capacities,
            distance_matrix_km=dist_matrix,
            apmc_fee_rate=self.state_fee_rate,
            elasticity_gamma=gamma,
            diesel_price=diesel_price,
            truck_mileage=truck_mileage,
            background_volumes=background_volumes,
            risk_penalties=risk_penalties,
            spoilage_rate=spoilage_rate,
        )

        # Format normalized per-origin recommendations
        recommendations = {}
        for o_idx, o_name in enumerate(origin_names):
            recommendations[o_name] = {}
            vol_total = float(compliant_origin_vols[o_idx])
            for d_idx, d_name in enumerate(dest_names):
                tonnage = float(X_opt[o_idx, d_idx])
                pct = (tonnage / vol_total) * 100.0 if vol_total > 0 else 0.0
                if pct > 0.5:
                    recommendations[o_name][d_name] = {
                        "allocated_tonnes": round(tonnage, 1),
                        "percentage": round(pct, 1),
                    }

        total_arrivals = background_volumes + np.sum(X_opt, axis=0)
        clearing_prices = {}
        for d_idx, d_name in enumerate(dest_names):
            price = inverse_demand_function(
                base_price=raw_dest_prices[d_idx],
                allocated_volume=total_arrivals[d_idx],
                baseline_capacity=dest_capacities[d_idx],
                elasticity=gamma,
            )
            clearing_prices[d_name] = {
                "clearing_price_per_tonne": round(price, 2),
                "total_arriving_tonnes": round(float(total_arrivals[d_idx]), 1),
                "capacity_tonnes": float(dest_capacities[d_idx]),
                "utilization_pct": round(float(total_arrivals[d_idx] / dest_capacities[d_idx]) * 100.0, 1),
            }

        return {
            "origin_recommendations": recommendations,
            "destination_market_states": clearing_prices,
            "optimization_iterations": iters,
        }
