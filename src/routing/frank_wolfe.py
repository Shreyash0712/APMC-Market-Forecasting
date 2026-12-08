"""
File: src/routing/frank_wolfe.py
Role: Convex Optimization Engine
Description: Implements Pairwise Frank-Wolfe (PFW) with exact 1D scalar root-finding
line search to achieve linear convergence to Wardrop User Equilibrium in sub-1ms
without projection operations.
Dependencies: numpy, src.routing.payoff_functions
"""

import numpy as np
from src.routing.payoff_functions import (
    ELASTICITY_COEFFICIENT,
    calculate_transport_cost,
    compute_spoilage_factor,
    inverse_demand_vectorized,
)


def linear_maximization_oracle(current_payoffs: np.ndarray) -> np.ndarray:
    """Selects the single mandi offering the highest marginal payoff."""
    best_mandi_idx = int(np.argmax(current_payoffs))
    s = np.zeros_like(current_payoffs)
    s[best_mandi_idx] = 1.0
    return s


def compute_wardrop_equilibrium(
    predicted_prices,
    distances,
    total_village_volume,
    baseline_capacities,
    apmc_fee_rate,
    max_iter=100,
    tol=1e-4,
    elasticity=None,
    diesel_price=None,
    truck_mileage=None,
    background_volumes=None,
):
    """
    Computes the Wardrop User Equilibrium probability split across N candidate mandis
    using Pairwise Frank-Wolfe (moving mass directly from worst active mandi to best mandi).
    """
    prices = np.asarray(predicted_prices, dtype=np.float64)
    dists = np.asarray(distances, dtype=np.float64)
    caps = np.maximum(1e-3, np.asarray(baseline_capacities, dtype=np.float64))
    num_mandis = len(prices)

    if num_mandis == 0:
        raise ValueError("At least one candidate mandi is required.")
    if not (len(dists) == len(caps) == num_mandis):
        raise ValueError("predicted_prices, distances, and baseline_capacities must have matching lengths.")

    gamma_elast = ELASTICITY_COEFFICIENT if elasticity is None else float(elasticity)
    bg = (
        np.zeros(num_mandis, dtype=np.float64)
        if background_volumes is None
        else np.maximum(0.0, np.asarray(background_volumes, dtype=np.float64))
    )

    spoilage_factors = compute_spoilage_factor(dists)
    transport_costs = calculate_transport_cost(
        dists, volume_tonnes=1.0, diesel_price=diesel_price, truck_mileage=truck_mileage
    )
    net_mult = spoilage_factors * (1.0 - apmc_fee_rate)

    if total_village_volume <= 0:
        clearing_prices = inverse_demand_vectorized(prices, bg, caps, elasticity=gamma_elast)
        return linear_maximization_oracle(clearing_prices * net_mult - transport_costs)

    if num_mandis == 1:
        return np.array([1.0], dtype=np.float64)

    V = float(total_village_volume)
    x = np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)

    for _ in range(max_iter):
        allocated_vols = bg + x * V
        clearing_prices = inverse_demand_vectorized(prices, allocated_vols, caps, elasticity=gamma_elast)
        payoffs = clearing_prices * net_mult - transport_costs

        best_idx = int(np.argmax(payoffs))
        max_payoff = float(payoffs[best_idx])
        fw_gap = max_payoff - float(np.dot(x, payoffs))
        if fw_gap < tol:
            break

        # Pairwise away vertex among active positive-flow mandis
        active_mask = x > 1e-12
        active_indices = np.flatnonzero(active_mask)
        away_idx = int(active_indices[np.argmin(payoffs[active_indices])])
        if away_idx == best_idx:
            break

        delta_max = float(x[away_idx])

        # Exact 1D scalar root search for payoff_best(x_best + alpha) == payoff_away(x_away - alpha)
        def _diff(alpha: float) -> float:
            u_b = bg[best_idx] + (x[best_idx] + alpha) * V
            u_a = bg[away_idx] + (x[away_idx] - alpha) * V
            util_b = max(0.0, u_b / caps[best_idx] - 1.0)
            util_a = max(0.0, u_a / caps[away_idx] - 1.0)
            p_b = prices[best_idx] * (np.exp(-gamma_elast * util_b) if util_b > 0.0 else 1.0)
            p_a = prices[away_idx] * (np.exp(-gamma_elast * util_a) if util_a > 0.0 else 1.0)
            pay_b = p_b * net_mult[best_idx] - transport_costs[best_idx]
            pay_a = p_a * net_mult[away_idx] - transport_costs[away_idx]
            return float(pay_b - pay_a)

        if _diff(delta_max) >= 0.0:
            step = delta_max
        else:
            lo, hi = 0.0, delta_max
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                if _diff(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            step = 0.5 * (lo + hi)

        x[best_idx] += step
        x[away_idx] -= step

    x = np.maximum(0.0, x)
    total = float(np.sum(x))
    return x / total if total > 0 else np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)
