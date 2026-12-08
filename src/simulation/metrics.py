"""
File: src/simulation/metrics.py
Role: Agent-Based Modeling Data Collection
Description: Computes macroeconomic and agent-level evaluation metrics for the Mesa
simulation, including the Price Dispersion Index (Coefficient of Variation) and
mean daily farmer profit.
Dependencies: numpy
"""

import numpy as np


def compute_price_dispersion_index(model) -> float:
    """
    Computes the Coefficient of Variation (CV = std / mean) of clearing prices across mandis.
    Lower CV indicates stronger spatial market integration and reduced localized crashes.
    """
    if not model.mandi_states:
        return 0.0
    prices = [float(m["current_price"]) for m in model.mandi_states.values()]
    mean_price = float(np.mean(prices))
    if mean_price <= 1e-9:
        return 0.0
    return float(np.std(prices) / mean_price)


def compute_avg_farmer_profit(model) -> float:
    """Computes mean daily net profit (INR) across all simulated FarmerAgents."""
    if len(model.agents) == 0:
        return 0.0
    return float(np.mean([a.daily_profit for a in model.agents]))


def compute_total_welfare(model) -> float:
    """Computes total daily net welfare (INR) summed across all simulated FarmerAgents."""
    if len(model.agents) == 0:
        return 0.0
    return float(np.sum([a.daily_profit for a in model.agents]))
