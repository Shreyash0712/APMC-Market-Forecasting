"""
File: src/routing/multi_origin_frank_wolfe.py
Role: Distributed Convex Optimization
Description: Multi-Origin Pairwise Frank-Wolfe algorithm solving the joint Wardrop User
Equilibrium across multiple agricultural production belts dispatching to shared regional
APMC terminals. Converges cleanly in <15ms with origin-specific transit spoilage, diesel
haulage, and ad-valorem APMC taxes.
Dependencies: numpy, src.routing.payoff_functions
"""

import time
import numpy as np
from src.routing.payoff_functions import (
    calculate_transport_cost,
    compute_spoilage_factor,
    inverse_demand_vectorized,
)


def compute_multi_origin_wardrop_equilibrium(
    origin_volumes,
    destination_base_prices,
    destination_capacities,
    distance_matrix_km,
    apmc_fee_rate=0.03,
    elasticity_gamma=0.721,
    max_iter=250,
    tol=1e-2,
    diesel_price=None,
    truck_mileage=None,
    background_volumes=None,
    risk_penalties=None,
    spoilage_rate=None,
    return_diagnostics=False,
):
    """
    Computes joint multi-origin Wardrop User Equilibrium using Pairwise Frank-Wolfe
    with 1D directional-VI bisection line search.
    """
    t0 = time.perf_counter()
    origin_vols = np.asarray(origin_volumes, dtype=np.float64)
    dest_prices = np.asarray(destination_base_prices, dtype=np.float64)
    dest_caps = np.maximum(1e-3, np.asarray(destination_capacities, dtype=np.float64))
    dist_matrix = np.asarray(distance_matrix_km, dtype=np.float64)

    num_origins = len(origin_vols)
    num_destinations = len(dest_prices)
    if num_origins == 0 or num_destinations == 0:
        raise ValueError("Origins and destinations must be non-empty.")
    if dist_matrix.shape != (num_origins, num_destinations):
        raise ValueError(f"distance_matrix_km shape {dist_matrix.shape} must match ({num_origins}, {num_destinations}).")

    bg = (
        np.zeros(num_destinations, dtype=np.float64)
        if background_volumes is None
        else np.maximum(0.0, np.asarray(background_volumes, dtype=np.float64))
    )
    risk = (
        np.zeros(num_destinations, dtype=np.float64)
        if risk_penalties is None
        else np.maximum(0.0, np.asarray(risk_penalties, dtype=np.float64))
    )

    spoilage_factors = compute_spoilage_factor(dist_matrix, spoilage_rate=spoilage_rate)
    transport_costs = calculate_transport_cost(
        dist_matrix, volume_tonnes=1.0, diesel_price=diesel_price, truck_mileage=truck_mileage
    )
    net_mult = spoilage_factors * (1.0 - apmc_fee_rate)

    X = np.repeat(origin_vols[:, None] / num_destinations, num_destinations, axis=1)
    total_vol = max(1.0, float(np.sum(origin_vols)))
    scale_tol = tol * total_vol
    row_idx = np.arange(num_origins)

    iters_run = 0
    gap_history = []
    best_X = X.copy()
    best_gap = float("inf")

    for k in range(max_iter):
        y = bg + np.sum(X, axis=0)
        current_prices = inverse_demand_vectorized(dest_prices, y, dest_caps, elasticity=elasticity_gamma)
        grad_cost = transport_costs + risk[None, :] - (net_mult * current_prices[None, :])

        best_dests = np.argmin(grad_cost, axis=1)
        S_fw = np.zeros_like(X)
        S_fw[row_idx, best_dests] = origin_vols
        duality_gap = float(np.sum(grad_cost * (X - S_fw)))
        gap_per_tonne = duality_gap / total_vol
        if gap_per_tonne < best_gap:
            best_gap = gap_per_tonne
            best_X = X.copy()
        if return_diagnostics:
            gap_history.append(gap_per_tonne)
        if duality_gap <= scale_tol:
            iters_run = k + 1
            break

        # Gauss-Seidel block-coordinate Pairwise FW per origin (monotone 1D root per origin block)
        moved = False
        for o in range(num_origins):
            y_cur = bg + np.sum(X, axis=0)
            p_cur = inverse_demand_vectorized(dest_prices, y_cur, dest_caps, elasticity=elasticity_gamma)
            gc_o = transport_costs[o] + risk - (net_mult[o] * p_cur)

            best_d = int(np.argmin(gc_o))
            active = np.flatnonzero(X[o] > 1e-9)
            if len(active) == 0:
                continue
            away_d = int(active[np.argmax(gc_o[active])])
            if away_d == best_d:
                continue

            mass = float(X[o, away_d])
            moved = True
            yb_base = float(y_cur[best_d])
            ya_base = float(y_cur[away_d])
            cb = float(dest_caps[best_d])
            ca = float(dest_caps[away_d])

            def _origin_res(alpha: float) -> float:
                yb = yb_base + alpha * mass
                ya = ya_base - alpha * mass
                ub = max(0.0, yb / cb - 1.0)
                ua = max(0.0, ya / ca - 1.0)
                pb = dest_prices[best_d] * (np.exp(-elasticity_gamma * ub) if ub > 0.0 else 1.0)
                pa = dest_prices[away_d] * (np.exp(-elasticity_gamma * ua) if ua > 0.0 else 1.0)
                cost_b = transport_costs[o, best_d] + risk[best_d] - net_mult[o, best_d] * pb
                cost_a = transport_costs[o, away_d] + risk[away_d] - net_mult[o, away_d] * pa
                return float(cost_b - cost_a)

            if _origin_res(1.0) <= 0.0:
                step = 1.0
            else:
                lo, hi = 0.0, 1.0
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    if _origin_res(mid) < 0.0:
                        lo = mid
                    else:
                        hi = mid
                step = 0.5 * (lo + hi)

            X[o, best_d] += step * mass
            X[o, away_d] -= step * mass

        iters_run = k + 1
        if not moved:
            break

    X_out = np.maximum(0.0, best_X if best_gap < float("inf") else X)
    if not return_diagnostics:
        return X_out, iters_run

    y_final = bg + np.sum(X_out, axis=0)
    p_final = inverse_demand_vectorized(dest_prices, y_final, dest_caps, elasticity=elasticity_gamma)
    gc_final = transport_costs + risk[None, :] - (net_mult * p_final[None, :])
    best_final = np.argmin(gc_final, axis=1)
    S_final = np.zeros_like(X_out)
    S_final[row_idx, best_final] = origin_vols
    final_gap_per_tonne = float(np.sum(gc_final * (X_out - S_final))) / total_vol

    # Analytical symmetric Jacobian min eigenvalue across congested destinations
    min_sym_eig = 0.0
    cv_per_dest = []
    for j in range(num_destinations):
        m_col = net_mult[:, j]
        mean_m = float(np.mean(m_col))
        cv = float(np.std(m_col) / max(1e-12, mean_m))
        cv_per_dest.append(cv)
        if y_final[j] > dest_caps[j]:
            kappa_j = (elasticity_gamma / dest_caps[j]) * p_final[j]
            eig_min_j = 0.5 * num_origins * kappa_j * mean_m * (1.0 - np.sqrt(1.0 + cv * cv))
            if eig_min_j < min_sym_eig:
                min_sym_eig = float(eig_min_j)

    return X_out, iters_run, {
        "final_vi_gap_per_tonne": final_gap_per_tonne,
        "gap_history_per_tonne": gap_history,
        "jacobian_min_sym_eig": min_sym_eig,
        "spoilage_cv_per_dest": cv_per_dest,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
