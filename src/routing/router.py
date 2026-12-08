"""
File: src/routing/router.py
Role: Core Routing Interface
Description: Primary entry point for generating congestion-aware Wardrop routing
recommendations. Integrates statutory state APMC fees (with deterministic fallback),
adversarial cartel consensus sanitization, exogenous road disruption impedance scaling,
and anticipatory rogue-herder background volume buffering.
Dependencies: numpy, psycopg2, python-dotenv, src.routing.frank_wolfe, src.routing.adversarial_defense
"""

import os
import time
import numpy as np
import psycopg2
from dotenv import load_dotenv

from src.routing.adversarial_defense import CartelAnomalyDetector
from src.routing.forecast_coupling import ClosedLoopForecastCoupler
from src.routing.frank_wolfe import (
    compute_social_optimum,
    compute_standard_frank_wolfe,
    compute_wardrop_equilibrium,
)

DEFAULT_STATE_FEES = {
    "Punjab": 0.085,
    "Haryana": 0.065,
    "Madhya Pradesh": 0.035,
    "Maharashtra": 0.020,
    "Gujarat": 0.015,
    "DEFAULT": 0.030,
}


class GameTheoreticRouter:
    _tax_cache = {}
    _db_retry_after = 0.0
    _db_warned = False

    def __init__(
        self,
        state="DEFAULT",
        enable_adversarial_defense=False,
        divergence_threshold=0.35,
        forecast_coupler: ClosedLoopForecastCoupler | None = None,
    ):
        self.state = state
        self.state_fee_rate = self._fetch_state_fee_from_db(state)
        self.enable_adversarial_defense = enable_adversarial_defense
        self.detector = (
            CartelAnomalyDetector(divergence_threshold=divergence_threshold)
            if enable_adversarial_defense
            else None
        )
        self.forecast_coupler = forecast_coupler if forecast_coupler is not None else ClosedLoopForecastCoupler()
        self.last_coupling_output = None
        self.last_solver_diagnostics = None

    def _fetch_state_fee_from_db(self, state_name: str) -> float:
        """Fetches gazetted APMC tax rate from TimescaleDB with deterministic state fallback."""
        if state_name in GameTheoreticRouter._tax_cache:
            return GameTheoreticRouter._tax_cache[state_name]

        fallback_fee = DEFAULT_STATE_FEES.get(state_name, DEFAULT_STATE_FEES["DEFAULT"])

        load_dotenv()
        db_url = os.environ.get("DB_URL")
        if not db_url or time.monotonic() < GameTheoreticRouter._db_retry_after:
            GameTheoreticRouter._tax_cache[state_name] = fallback_fee
            return fallback_fee

        try:
            with psycopg2.connect(db_url, connect_timeout=1) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        "SELECT tax_rate_decimal FROM state_apmc_taxes WHERE state_name = %s",
                        (state_name,),
                    )
                    result = cursor.fetchone()
                    if not result:
                        cursor.execute(
                            "SELECT tax_rate_decimal FROM state_apmc_taxes WHERE state_name = 'DEFAULT'"
                        )
                        result = cursor.fetchone()
            fee = float(result[0]) if result else fallback_fee
            GameTheoreticRouter._tax_cache[state_name] = fee
            return fee
        except Exception as exc:
            if not GameTheoreticRouter._db_warned:
                print(
                    f"Info: Database unavailable ({exc}); using statutory fallback rate "
                    f"{fallback_fee*100:.1f}% for {state_name}."
                )
                GameTheoreticRouter._db_warned = True
            # Retry DB at most once every 60s instead of spamming timeouts
            GameTheoreticRouter._db_retry_after = time.monotonic() + 60.0
            GameTheoreticRouter._tax_cache[state_name] = fallback_fee
            return fallback_fee

    @staticmethod
    def _format_allocation(mandi_names, optimal_split: np.ndarray, min_pct_threshold: float = 0.01) -> dict:
        """Prunes negligible tails (<1%), renormalizes, and ensures percentages sum cleanly to 100.00%."""
        cleaned = np.where(optimal_split > min_pct_threshold, optimal_split, 0.0)
        if float(np.sum(cleaned)) <= 0.0:
            best_idx = int(np.argmax(optimal_split))
            cleaned[best_idx] = 1.0
        else:
            cleaned = cleaned / np.sum(cleaned)

        active_indices = [i for i, w in enumerate(cleaned) if w > 0.0]
        raw_pcts = [round(float(cleaned[i]) * 100.0, 2) for i in active_indices]
        if raw_pcts:
            diff = round(100.0 - sum(raw_pcts), 2)
            max_pos = int(np.argmax(raw_pcts))
            raw_pcts[max_pos] = round(raw_pcts[max_pos] + diff, 2)

        return {mandi_names[idx]: pct for idx, pct in zip(active_indices, raw_pcts) if pct > 0.0}

    def generate_recommendation(
        self,
        mandi_names,
        predicted_prices,
        distances,
        total_village_volume,
        baseline_capacities,
        adherence_rate=1.0,
        disruptions=None,
        spatial_weights=None,
        diesel_price=None,
        elasticity=None,
        truck_mileage=None,
        max_iter=200,
        tol=1e-5,
        return_defense_diagnostics=False,
        forecast_logits=None,
        forecast_probs=None,
        use_calibration=True,
        solver="pairwise_fw",
        spoilage_rate=None,
    ):
        """
        Calculates Wardrop User Equilibrium (or Social Optimum / Standard FW baseline)
        with optional closed-loop ST-GNN + Bayesian Gate coupling, anticipatory
        rogue-herder background volume, exogenous road disruption impedance scaling,
        and adversarial cartel defense.
        """
        num_mandis = len(mandi_names)
        if num_mandis == 0:
            raise ValueError("mandi_names cannot be empty.")

        raw_prices = np.asarray(predicted_prices, dtype=np.float64).copy()
        eff_distances = np.asarray(distances, dtype=np.float64).copy()
        capacities = np.asarray(baseline_capacities, dtype=np.float64).copy()

        if not (len(raw_prices) == len(eff_distances) == len(capacities) == num_mandis):
            raise ValueError("All mandi input arrays must match len(mandi_names).")
        if np.any(capacities <= 0):
            raise ValueError("All baseline_capacities must be strictly positive.")
        if total_village_volume < 0:
            raise ValueError("total_village_volume must be non-negative.")
        if not (0.0 <= adherence_rate <= 1.0):
            raise ValueError("adherence_rate must be in [0.0, 1.0].")

        # 0. Adversarial Cartel Defense (Spatial Graph Consensus)
        defense_diagnostics = None
        sanitized_prices = raw_prices
        if self.enable_adversarial_defense:
            if spatial_weights is None:
                raise ValueError("spatial_weights must be provided when enable_adversarial_defense=True.")
            w_arr = np.asarray(spatial_weights, dtype=np.float64)
            if w_arr.shape != (num_mandis, num_mandis):
                raise ValueError(f"spatial_weights shape {w_arr.shape} must match ({num_mandis}, {num_mandis}).")
            if self.detector is None:
                self.detector = CartelAnomalyDetector()
            defense_diagnostics = self.detector.evaluate_spatial_consensus(raw_prices, w_arr)
            sanitized_prices = defense_diagnostics["sanitized_prices"]

        # 0b. Closed-Loop ST-GNN + Bayesian Exogenous Gate Coupling
        risk_penalties = None
        self.last_coupling_output = None
        if forecast_logits is not None or forecast_probs is not None:
            coupled = self.forecast_coupler.couple(
                reference_prices=sanitized_prices,
                mandi_names=mandi_names,
                forecast_logits=forecast_logits,
                forecast_probs=forecast_probs,
                disruptions=disruptions,
                use_calibration=use_calibration,
            )
            sanitized_prices = coupled.expected_base_prices
            risk_penalties = coupled.risk_penalties
            self.last_coupling_output = coupled

        # 1. Exogenous Disruption Penalties (Road Accessibility)
        if disruptions:
            for i, name in enumerate(mandi_names):
                if name in disruptions:
                    road_acc = float(disruptions[name].get("road_accessibility", 1.0))
                    if road_acc < 1.0:
                        eff_distances[i] = eff_distances[i] / max(0.05, road_acc)

        # 2. Anticipatory Compliance Buffering (Background Rogue Volume)
        # Rogue herders ignore AI sanitization and chase the highest RAW reported price.
        background_volumes = np.zeros(num_mandis, dtype=np.float64)
        compliant_volume = float(total_village_volume)
        if adherence_rate < 1.0 and total_village_volume > 0:
            rogue_volume = float(total_village_volume) * (1.0 - adherence_rate)
            compliant_volume = float(total_village_volume) * adherence_rate
            rogue_target_idx = int(np.argmax(raw_prices))
            background_volumes[rogue_target_idx] = rogue_volume

        # 3. Convex Optimization Solver Dispatch
        solver_fn_map = {
            "pairwise_fw": compute_wardrop_equilibrium,
            "standard_fw": compute_standard_frank_wolfe,
            "social_optimum": compute_social_optimum,
        }
        if solver not in solver_fn_map:
            raise ValueError(f"Unsupported solver '{solver}'. Choose from {list(solver_fn_map.keys())}.")

        optimal_split, solver_diag = solver_fn_map[solver](
            predicted_prices=sanitized_prices,
            distances=eff_distances,
            total_village_volume=compliant_volume,
            baseline_capacities=capacities,
            apmc_fee_rate=self.state_fee_rate,
            max_iter=max_iter,
            tol=tol,
            elasticity=elasticity,
            diesel_price=diesel_price,
            truck_mileage=truck_mileage,
            background_volumes=background_volumes,
            risk_penalties=risk_penalties,
            return_diagnostics=True,
            spoilage_rate=spoilage_rate,
        )
        self.last_solver_diagnostics = solver_diag

        routing_allocation = self._format_allocation(mandi_names, optimal_split)
        if return_defense_diagnostics:
            return routing_allocation, defense_diagnostics
        return routing_allocation
