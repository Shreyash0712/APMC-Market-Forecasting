"""
File: src/routing/router.py
Role: Core Routing Interface
Description: The primary entry point for generating routing recommendations. It 
aggregates the ST-GNN predictions and physical constraints, passing them to the 
Frank-Wolfe algorithm to generate a stable, equilibrium-bound distribution of farmers.
Dependencies: numpy
"""

import numpy as np
import os
import psycopg2
from dotenv import load_dotenv
from src.routing.frank_wolfe import compute_wardrop_equilibrium
from src.routing.adversarial_defense import CartelAnomalyDetector

class GameTheoreticRouter:
    _tax_cache = {}
    _db_available = None

    def __init__(self, state="DEFAULT", enable_adversarial_defense=False, divergence_threshold=0.35):
        self.state = state
        self.state_fee_rate = self._fetch_state_fee_from_db(state)
        self.enable_adversarial_defense = enable_adversarial_defense
        self.detector = CartelAnomalyDetector(divergence_threshold=divergence_threshold)
        
    def _fetch_state_fee_from_db(self, state_name):
        """Fetches the latest gazetted APMC tax rate for the state from TimescaleDB with caching and fast failover."""
        if state_name in GameTheoreticRouter._tax_cache:
            return GameTheoreticRouter._tax_cache[state_name]

        if GameTheoreticRouter._db_available is False:
            fee = 0.030
            GameTheoreticRouter._tax_cache[state_name] = fee
            return fee

        load_dotenv()
        db_url = os.environ.get("DB_URL")
        
        try:
            conn = psycopg2.connect(db_url, connect_timeout=1)
            cursor = conn.cursor()
            # Fetch specific state, fallback to DEFAULT if not found in db
            cursor.execute("SELECT tax_rate_decimal FROM state_apmc_taxes WHERE state_name = %s", (state_name,))
            result = cursor.fetchone()
            
            if not result:
                cursor.execute("SELECT tax_rate_decimal FROM state_apmc_taxes WHERE state_name = 'DEFAULT'")
                result = cursor.fetchone()
                
            cursor.close()
            conn.close()
            
            GameTheoreticRouter._db_available = True
            fee = float(result[0]) if result else 0.030
            GameTheoreticRouter._tax_cache[state_name] = fee
            return fee
        except Exception as e:
            if GameTheoreticRouter._db_available is None:
                print(f"Warning: Database connection failed, falling back to 3% default fee. Error: {e}")
            GameTheoreticRouter._db_available = False
            fee = 0.030
            GameTheoreticRouter._tax_cache[state_name] = fee
            return fee
        
    def generate_recommendation(self, mandi_names, predicted_prices, distances, 
                              total_village_volume, baseline_capacities,
                              adherence_rate=1.0, disruptions=None,
                              spatial_weights=None, diesel_price=None, elasticity=None,
                              truck_mileage=None, return_defense_diagnostics=False):
        """
        Calculates the Wardrop User Equilibrium with anticipatory compliance buffering,
        real-time exogenous disruption impedance, and adversarial cartel defense.
        
        Args:
            mandi_names (list): Names of candidate destination mandis.
            predicted_prices (list/array): Predicted price for each mandi (INR/tonne).
            distances (list/array): Geodesic driving distances to each mandi (km).
            total_village_volume (float): Total tonnes of produce to route.
            baseline_capacities (list/array): Organic daily capacity of each mandi.
            adherence_rate (float): Estimated fraction of farmers complying (0.0 to 1.0).
            disruptions (dict): Optional {mandi_name: {'road_accessibility': float, 'supply_disruption': float}}.
            spatial_weights (np.ndarray): Optional [M, M] spatial adjacency weights for cartel anomaly detection.
            diesel_price (float): Optional diesel price in INR/L.
            elasticity (float): Optional price flexibility elasticity coefficient.
            return_defense_diagnostics (bool): Whether to return anomaly detection metrics.
            
        Returns:
            dict or tuple: Mapping of {mandi_name: percentage_allocation}, optionally with defense diagnostics.
        """
        # Convert to numpy arrays
        predicted_prices = np.array(predicted_prices, dtype=np.float64)
        distances = np.array(distances, dtype=np.float64)
        capacities = np.array(baseline_capacities, dtype=np.float64)
        
        # 0. Adversarial Cartel Defense (Spatial Graph Consensus)
        defense_diagnostics = None
        if self.enable_adversarial_defense and spatial_weights is not None:
            defense_diagnostics = self.detector.evaluate_spatial_consensus(predicted_prices, spatial_weights)
            predicted_prices = defense_diagnostics["sanitized_prices"]
        
        # 1. Apply Exogenous Disruption Penalties (Road Accessibility & Floods)
        if disruptions:
            for i, name in enumerate(mandi_names):
                if name in disruptions:
                    d_info = disruptions[name]
                    road_acc = float(d_info.get("road_accessibility", 1.0))
                    # Scale distance inversely with road accessibility (submerged road = severe transit penalty)
                    if road_acc < 1.0:
                        distances[i] = distances[i] / max(0.05, road_acc)
                        
        # 2. Anticipatory Compliance Buffering (Shield against Rogue Herders)
        effective_volume = total_village_volume
        if adherence_rate < 1.0:
            rogue_volume = total_village_volume * (1.0 - adherence_rate)
            compliant_volume = total_village_volume * adherence_rate
            
            # Identify the target market that naive rogue herders will attack (highest raw price)
            rogue_target_idx = int(np.argmax(predicted_prices))
            
            # Pre-deduct the rogue volume from that market's capacity buffer
            capacities[rogue_target_idx] = max(10.0, capacities[rogue_target_idx] - rogue_volume)
            effective_volume = compliant_volume

        # 3. Run Frank-Wolfe Convex Optimization
        optimal_split = compute_wardrop_equilibrium(
            predicted_prices=predicted_prices,
            distances=distances,
            total_village_volume=effective_volume,
            baseline_capacities=capacities,
            apmc_fee_rate=self.state_fee_rate,
            max_iter=200,
            tol=1e-5,
            elasticity=elasticity,
            diesel_price=diesel_price,
            truck_mileage=truck_mileage
        )
        
        # Format the output as a percentage allocation for compliant farmers
        routing_allocation = {}
        for i, name in enumerate(mandi_names):
            if optimal_split[i] > 0.01:
                routing_allocation[name] = round(float(optimal_split[i]) * 100, 2)
                
        if return_defense_diagnostics:
            return routing_allocation, defense_diagnostics
            
        return routing_allocation
