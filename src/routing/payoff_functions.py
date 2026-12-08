"""
File: src/routing/payoff_functions.py
Role: Game Theory Economic Engine
Description: Calculates the net realization (payoff) for farmers engaging in spatial
arbitrage, incorporating transit perishability decay, diesel-pegged haulage costs,
state-specific APMC statutory fees, piecewise-exponential Inverse Demand congestion,
and the analytical concave Beckmann potential for exact Wardrop equilibrium line search.
Dependencies: numpy, python-dotenv
"""

import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Logistics & Economic Assumptions (pulled from environment variables for dynamic tuning)
# Note: ELASTICITY_COEFFICIENT is the congestion price-decay sensitivity (gamma = 0.721,
# calibrated from RBI tomato ARDL elasticity studies).
ELASTICITY_COEFFICIENT = float(os.environ.get("ELASTICITY_COEFFICIENT", 0.721))
SPOILAGE_RATE_PER_HOUR = float(os.environ.get("SPOILAGE_RATE_PER_HOUR", 0.001))
AVERAGE_TRUCK_SPEED_KMPH = float(os.environ.get("AVERAGE_TRUCK_SPEED_KMPH", 40.0))
CURRENT_DIESEL_PRICE = float(os.environ.get("CURRENT_DIESEL_PRICE", 90.0))
TRUCK_MILEAGE_KMPL = float(os.environ.get("TRUCK_MILEAGE_KMPL", 15.0))
BASE_LOADING_CHARGE = float(os.environ.get("BASE_LOADING_CHARGE", 500.0))


def compute_spoilage_factor(distance_km, spoilage_rate=None):
    """Returns bounded saleable fraction in [0, 1] after road transit perishability."""
    rate = SPOILAGE_RATE_PER_HOUR if spoilage_rate is None else float(spoilage_rate)
    speed = max(1.0, AVERAGE_TRUCK_SPEED_KMPH)
    transit_hours = np.asarray(distance_km, dtype=np.float64) / speed
    loss_fraction = transit_hours * rate
    return np.clip(1.0 - loss_fraction, 0.0, 1.0)


def calculate_transport_cost(distance_km, volume_tonnes, diesel_price=None, truck_mileage=None):
    """Computes freight haulage cost: base loading charge + diesel-pegged per-km cost."""
    fuel_price = CURRENT_DIESEL_PRICE if diesel_price is None else float(diesel_price)
    mileage = TRUCK_MILEAGE_KMPL if truck_mileage is None else float(truck_mileage)
    fuel_cost_per_km = fuel_price / max(0.5, mileage)
    trip_fuel_cost = fuel_cost_per_km * np.asarray(distance_km, dtype=np.float64)
    return BASE_LOADING_CHARGE + (trip_fuel_cost * volume_tonnes)


def inverse_demand_vectorized(base_prices, allocated_volumes, baseline_capacities, elasticity=None):
    """Vectorized piecewise-exponential inverse demand curve across N mandis."""
    gamma = ELASTICITY_COEFFICIENT if elasticity is None else float(elasticity)
    base_p = np.asarray(base_prices, dtype=np.float64)
    alloc_v = np.maximum(0.0, np.asarray(allocated_volumes, dtype=np.float64))
    caps = np.maximum(1e-3, np.asarray(baseline_capacities, dtype=np.float64))

    utilization = alloc_v / caps
    excess = np.maximum(0.0, utilization - 1.0)
    return base_p * np.exp(-gamma * excess)


def inverse_demand_function(base_price, allocated_volume, baseline_capacity, elasticity=None):
    """Scalar inverse demand clearing price for a single mandi."""
    gamma = ELASTICITY_COEFFICIENT if elasticity is None else float(elasticity)
    cap = max(1e-3, float(baseline_capacity))
    alloc = max(0.0, float(allocated_volume))
    utilization = alloc / cap
    if utilization <= 1.0:
        return float(base_price)
    return float(base_price * np.exp(-gamma * (utilization - 1.0)))


def compute_beckmann_potential(
    base_prices,
    compliant_volumes,
    baseline_capacities,
    spoilage_factors,
    transport_costs_per_tonne,
    apmc_fee_rate,
    background_volumes=None,
    elasticity=None,
):
    """
    Computes the exact concave Beckmann potential Phi(v) whose gradient with respect to
    compliant volume v_i equals the marginal net payoff pi_i(b_i + v_i).
    Maximizing Phi(v) yields exact Wardrop User Equilibrium.
    """
    gamma = ELASTICITY_COEFFICIENT if elasticity is None else float(elasticity)
    base_p = np.asarray(base_prices, dtype=np.float64)
    caps = np.maximum(1e-3, np.asarray(baseline_capacities, dtype=np.float64))
    v = np.maximum(0.0, np.asarray(compliant_volumes, dtype=np.float64))
    bg = np.zeros_like(v) if background_volumes is None else np.maximum(0.0, np.asarray(background_volumes, dtype=np.float64))
    u = bg + v

    # Antiderivative I(u) = int_0^u P(w) dw
    below = np.minimum(u, caps)
    integral_p = base_p * below

    over_mask = u > caps
    if np.any(over_mask):
        if gamma > 1e-8:
            excess_u = (u[over_mask] / caps[over_mask]) - 1.0
            integral_p[over_mask] += (base_p[over_mask] * caps[over_mask] / gamma) * (1.0 - np.exp(-gamma * excess_u))
        else:
            integral_p[over_mask] += base_p[over_mask] * (u[over_mask] - caps[over_mask])

    revenue_integral = spoilage_factors * (1.0 - apmc_fee_rate) * integral_p
    freight_cost_term = transport_costs_per_tonne * v
    return float(np.sum(revenue_integral - freight_cost_term))


def compute_net_payoff(
    predicted_price_per_tonne,
    distance_km,
    volume_tonnes,
    allocated_volume,
    baseline_capacity,
    apmc_fee_rate,
    elasticity=None,
    diesel_price=None,
    truck_mileage=None,
    clearing_price=None,
    spoilage_rate=None,
):
    """Calculates realized net profit per shipped tonne for a farmer dispatch."""
    if volume_tonnes < 0:
        raise ValueError("volume_tonnes must be non-negative.")
    if volume_tonnes == 0:
        return 0.0

    spoilage_factor = float(compute_spoilage_factor(distance_km, spoilage_rate=spoilage_rate))
    effective_volume = volume_tonnes * spoilage_factor

    if clearing_price is None:
        clearing_price = inverse_demand_function(
            base_price=predicted_price_per_tonne,
            allocated_volume=allocated_volume,
            baseline_capacity=baseline_capacity,
            elasticity=elasticity,
        )

    gross_realization = clearing_price * effective_volume
    net_after_tax = gross_realization * (1.0 - apmc_fee_rate)
    transport_cost = float(
        calculate_transport_cost(distance_km, volume_tonnes, diesel_price=diesel_price, truck_mileage=truck_mileage)
    )
    return float((net_after_tax - transport_cost) / volume_tonnes)
