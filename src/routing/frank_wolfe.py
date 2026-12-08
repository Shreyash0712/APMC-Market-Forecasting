"""
File: src/routing/frank_wolfe.py
Role: Convex Optimization Engine
Description: Implements Pairwise Frank-Wolfe (PFW) with exact 1D scalar root-finding
line search to achieve linear convergence to Wardrop User Equilibrium without projection
operations, alongside Standard 2/(k+2) Frank-Wolfe and Centralized Social Optimum
solvers for Price of Anarchy (PoA) benchmarking.
Dependencies: time, numpy, src.routing.payoff_functions
"""

import time
import numpy as np
from src.routing.payoff_functions import (
    ELASTICITY_COEFFICIENT,
    calculate_transport_cost,
    compute_beckmann_potential,
    compute_spoilage_factor,
    inverse_demand_vectorized,
)


def linear_maximization_oracle(current_payoffs: np.ndarray) -> np.ndarray:
    """Selects the single mandi offering the highest marginal payoff."""
    best_mandi_idx = int(np.argmax(current_payoffs))
    s = np.zeros_like(current_payoffs)
    s[best_mandi_idx] = 1.0
    return s


def _prepare_routing_inputs(
    predicted_prices,
    distances,
    baseline_capacities,
    apmc_fee_rate,
    elasticity=None,
    diesel_price=None,
    truck_mileage=None,
    background_volumes=None,
    risk_penalties=None,
    spoilage_rate=None,
):
    """Validates and precomputes vectorized economic parameters for routing solvers."""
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
    risk = (
        np.zeros(num_mandis, dtype=np.float64)
        if risk_penalties is None
        else np.maximum(0.0, np.asarray(risk_penalties, dtype=np.float64))
    )
    if len(bg) != num_mandis or len(risk) != num_mandis:
        raise ValueError("background_volumes and risk_penalties must match len(predicted_prices).")

    spoilage_factors = compute_spoilage_factor(dists, spoilage_rate=spoilage_rate)
    transport_costs = calculate_transport_cost(
        dists, volume_tonnes=1.0, diesel_price=diesel_price, truck_mileage=truck_mileage
    )
    net_mult = spoilage_factors * (1.0 - apmc_fee_rate)
    return prices, caps, gamma_elast, bg, risk, spoilage_factors, transport_costs, net_mult


def _eval_total_welfare(
    alloc_vols: np.ndarray,
    prices: np.ndarray,
    caps: np.ndarray,
    bg: np.ndarray,
    net_mult: np.ndarray,
    transport_costs: np.ndarray,
    risk: np.ndarray,
    gamma_elast: float,
) -> float:
    """Evaluates total net welfare W(v) = sum_j v_j * (m_j * P_j(b_j + v_j) - c_j - r_j)."""
    clearing_prices = inverse_demand_vectorized(prices, bg + alloc_vols, caps, elasticity=gamma_elast)
    unit_payoffs = clearing_prices * net_mult - transport_costs - risk
    return float(np.sum(alloc_vols * unit_payoffs))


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
    risk_penalties=None,
    return_diagnostics=False,
    spoilage_rate=None,
):
    """
    Computes the Wardrop User Equilibrium probability split across N candidate mandis
    using Pairwise Frank-Wolfe (moving mass directly from worst active mandi to best mandi).
    """
    t0 = time.perf_counter()
    prices, caps, gamma_elast, bg, risk, spoilage_factors, transport_costs, net_mult = _prepare_routing_inputs(
        predicted_prices=predicted_prices,
        distances=distances,
        baseline_capacities=baseline_capacities,
        apmc_fee_rate=apmc_fee_rate,
        elasticity=elasticity,
        diesel_price=diesel_price,
        truck_mileage=truck_mileage,
        background_volumes=background_volumes,
        risk_penalties=risk_penalties,
        spoilage_rate=spoilage_rate,
    )
    num_mandis = len(prices)

    if total_village_volume <= 0:
        clearing_prices = inverse_demand_vectorized(prices, bg, caps, elasticity=gamma_elast)
        x = linear_maximization_oracle(clearing_prices * net_mult - transport_costs - risk)
        if return_diagnostics:
            return x, {
                "algorithm": "Pairwise Frank-Wolfe",
                "iterations": 0,
                "final_fw_gap": 0.0,
                "beckmann_potential": 0.0,
                "gap_history": [0.0],
                "potential_history": [0.0],
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        return x

    if num_mandis == 1:
        x = np.array([1.0], dtype=np.float64)
        if return_diagnostics:
            v = x * float(total_village_volume)
            phi = compute_beckmann_potential(
                prices, v, caps, spoilage_factors, transport_costs + risk, apmc_fee_rate, bg, gamma_elast
            )
            return x, {
                "algorithm": "Pairwise Frank-Wolfe",
                "iterations": 0,
                "final_fw_gap": 0.0,
                "beckmann_potential": phi,
                "gap_history": [0.0],
                "potential_history": [phi],
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        return x

    V = float(total_village_volume)
    x = np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)
    gap_history = []
    potential_history = []
    iters_run = 0
    fw_gap = 0.0

    for k in range(max_iter):
        allocated_vols = bg + x * V
        clearing_prices = inverse_demand_vectorized(prices, allocated_vols, caps, elasticity=gamma_elast)
        payoffs = clearing_prices * net_mult - transport_costs - risk

        best_idx = int(np.argmax(payoffs))
        max_payoff = float(payoffs[best_idx])
        fw_gap = max_payoff - float(np.dot(x, payoffs))
        if return_diagnostics:
            gap_history.append(float(fw_gap))
            potential_history.append(
                compute_beckmann_potential(
                    prices, x * V, caps, spoilage_factors, transport_costs + risk, apmc_fee_rate, bg, gamma_elast
                )
            )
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
            pay_b = p_b * net_mult[best_idx] - transport_costs[best_idx] - risk[best_idx]
            pay_a = p_a * net_mult[away_idx] - transport_costs[away_idx] - risk[away_idx]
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
        iters_run = k + 1

    x = np.maximum(0.0, x)
    total = float(np.sum(x))
    x = x / total if total > 0 else np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)

    if return_diagnostics:
        allocated_vols = bg + x * V
        clearing_prices = inverse_demand_vectorized(prices, allocated_vols, caps, elasticity=gamma_elast)
        payoffs = clearing_prices * net_mult - transport_costs - risk
        final_gap = float(np.max(payoffs) - np.dot(x, payoffs))
        final_phi = compute_beckmann_potential(
            prices, x * V, caps, spoilage_factors, transport_costs + risk, apmc_fee_rate, bg, gamma_elast
        )
        return x, {
            "algorithm": "Pairwise Frank-Wolfe",
            "iterations": iters_run,
            "final_fw_gap": final_gap,
            "beckmann_potential": final_phi,
            "gap_history": gap_history,
            "potential_history": potential_history,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    return x


def compute_standard_frank_wolfe(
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
    risk_penalties=None,
    return_diagnostics=False,
    spoilage_rate=None,
):
    """
    Standard open-loop 2/(k+2) Frank-Wolfe baseline solving the identical concave
    Beckmann potential for convergence-speed benchmarking against Pairwise Frank-Wolfe.
    """
    t0 = time.perf_counter()
    prices, caps, gamma_elast, bg, risk, spoilage_factors, transport_costs, net_mult = _prepare_routing_inputs(
        predicted_prices=predicted_prices,
        distances=distances,
        baseline_capacities=baseline_capacities,
        apmc_fee_rate=apmc_fee_rate,
        elasticity=elasticity,
        diesel_price=diesel_price,
        truck_mileage=truck_mileage,
        background_volumes=background_volumes,
        risk_penalties=risk_penalties,
        spoilage_rate=spoilage_rate,
    )
    num_mandis = len(prices)

    if total_village_volume <= 0 or num_mandis == 1:
        return compute_wardrop_equilibrium(
            predicted_prices=predicted_prices,
            distances=distances,
            total_village_volume=total_village_volume,
            baseline_capacities=baseline_capacities,
            apmc_fee_rate=apmc_fee_rate,
            max_iter=max_iter,
            tol=tol,
            elasticity=elasticity,
            diesel_price=diesel_price,
            truck_mileage=truck_mileage,
            background_volumes=background_volumes,
            risk_penalties=risk_penalties,
            return_diagnostics=return_diagnostics,
            spoilage_rate=spoilage_rate,
        )

    V = float(total_village_volume)
    x = np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)
    gap_history = []
    potential_history = []
    iters_run = 0

    for k in range(max_iter):
        allocated_vols = bg + x * V
        clearing_prices = inverse_demand_vectorized(prices, allocated_vols, caps, elasticity=gamma_elast)
        payoffs = clearing_prices * net_mult - transport_costs - risk

        best_idx = int(np.argmax(payoffs))
        fw_gap = float(payoffs[best_idx] - np.dot(x, payoffs))
        if return_diagnostics:
            gap_history.append(fw_gap)
            potential_history.append(
                compute_beckmann_potential(
                    prices, x * V, caps, spoilage_factors, transport_costs + risk, apmc_fee_rate, bg, gamma_elast
                )
            )
        if fw_gap < tol:
            break

        step = 2.0 / (k + 2.0)
        s = np.zeros(num_mandis, dtype=np.float64)
        s[best_idx] = 1.0
        x = (1.0 - step) * x + step * s
        iters_run = k + 1

    x = np.maximum(0.0, x)
    total = float(np.sum(x))
    x = x / total if total > 0 else np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)

    if return_diagnostics:
        allocated_vols = bg + x * V
        clearing_prices = inverse_demand_vectorized(prices, allocated_vols, caps, elasticity=gamma_elast)
        payoffs = clearing_prices * net_mult - transport_costs - risk
        final_gap = float(np.max(payoffs) - np.dot(x, payoffs))
        final_phi = compute_beckmann_potential(
            prices, x * V, caps, spoilage_factors, transport_costs + risk, apmc_fee_rate, bg, gamma_elast
        )
        return x, {
            "algorithm": "Standard 2/(k+2) Frank-Wolfe",
            "iterations": iters_run,
            "final_fw_gap": final_gap,
            "beckmann_potential": final_phi,
            "gap_history": gap_history,
            "potential_history": potential_history,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    return x


def compute_social_optimum(
    predicted_prices,
    distances,
    total_village_volume,
    baseline_capacities,
    apmc_fee_rate,
    max_iter=150,
    tol=1e-4,
    elasticity=None,
    diesel_price=None,
    truck_mileage=None,
    background_volumes=None,
    risk_penalties=None,
    return_diagnostics=False,
    spoilage_rate=None,
):
    """
    Computes the Centralized Social Optimum (benevolent planner) allocation maximizing
    total system net welfare W(v) = sum_j v_j * (m_j * P_j(b_j + v_j) - c_j - r_j).
    Uses Marginal Social Payoff gradients (including the Pigouvian congestion externality
    -gamma * (v_j / C_j) * m_j * P_j on congested mandis) with exact piecewise 1D search.
    """
    t0 = time.perf_counter()
    prices, caps, gamma_elast, bg, risk, _, transport_costs, net_mult = _prepare_routing_inputs(
        predicted_prices=predicted_prices,
        distances=distances,
        baseline_capacities=baseline_capacities,
        apmc_fee_rate=apmc_fee_rate,
        elasticity=elasticity,
        diesel_price=diesel_price,
        truck_mileage=truck_mileage,
        background_volumes=background_volumes,
        risk_penalties=risk_penalties,
        spoilage_rate=spoilage_rate,
    )
    num_mandis = len(prices)

    if total_village_volume <= 0 or num_mandis == 1:
        x = (
            linear_maximization_oracle(
                inverse_demand_vectorized(prices, bg, caps, elasticity=gamma_elast) * net_mult - transport_costs - risk
            )
            if total_village_volume <= 0
            else np.array([1.0], dtype=np.float64)
        )
        if return_diagnostics:
            w = _eval_total_welfare(x * max(0.0, float(total_village_volume)), prices, caps, bg, net_mult, transport_costs, risk, gamma_elast)
            return x, {
                "algorithm": "Centralized Social Optimum",
                "iterations": 0,
                "final_fw_gap": 0.0,
                "total_welfare": w,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
        return x

    V = float(total_village_volume)
    # Capacity-proportional warm start avoids extreme initial over-saturation tails
    x = caps / float(np.sum(caps))
    iters_run = 0
    welfare_history = []
    golden_phi = 0.5 * (np.sqrt(5.0) - 1.0)

    for k in range(max_iter):
        v = x * V
        u = bg + v
        clearing_prices = inverse_demand_vectorized(prices, u, caps, elasticity=gamma_elast)
        congested = u > caps
        externality = np.where(congested, (gamma_elast * v) / caps, 0.0)
        marginal_social_payoffs = clearing_prices * net_mult * (1.0 - externality) - transport_costs - risk

        best_idx = int(np.argmax(marginal_social_payoffs))
        fw_gap = float(marginal_social_payoffs[best_idx] - np.dot(x, marginal_social_payoffs))
        if return_diagnostics:
            welfare_history.append(_eval_total_welfare(v, prices, caps, bg, net_mult, transport_costs, risk, gamma_elast))
        if fw_gap < tol:
            break

        active_indices = np.flatnonzero(x > 1e-12)
        away_idx = int(active_indices[np.argmin(marginal_social_payoffs[active_indices])])
        if away_idx == best_idx:
            break

        delta_max = float(x[away_idx])

        def _pair_welfare(alpha: float) -> float:
            vb = (x[best_idx] + alpha) * V
            va = (x[away_idx] - alpha) * V
            ub = bg[best_idx] + vb
            ua = bg[away_idx] + va
            util_b = max(0.0, ub / caps[best_idx] - 1.0)
            util_a = max(0.0, ua / caps[away_idx] - 1.0)
            pb = prices[best_idx] * (np.exp(-gamma_elast * util_b) if util_b > 0.0 else 1.0)
            pa = prices[away_idx] * (np.exp(-gamma_elast * util_a) if util_a > 0.0 else 1.0)
            wb = vb * (pb * net_mult[best_idx] - transport_costs[best_idx] - risk[best_idx])
            wa = va * (pa * net_mult[away_idx] - transport_costs[away_idx] - risk[away_idx])
            return float(wb + wa)

        # Partition [0, delta_max] at any capacity-kink breakpoints for exact 1D optimization
        breakpoints = [0.0, delta_max]
        kink_b = (caps[best_idx] - bg[best_idx]) / V - x[best_idx]
        kink_a = x[away_idx] - (caps[away_idx] - bg[away_idx]) / V
        for bp in (kink_b, kink_a):
            if 1e-9 < bp < delta_max - 1e-9:
                breakpoints.append(float(bp))
        breakpoints = sorted(set(breakpoints))

        best_step = 0.0
        best_val = _pair_welfare(0.0)
        for seg_idx in range(len(breakpoints) - 1):
            a_lo = breakpoints[seg_idx]
            b_hi = breakpoints[seg_idx + 1]
            c = b_hi - golden_phi * (b_hi - a_lo)
            d = a_lo + golden_phi * (b_hi - a_lo)
            fc = _pair_welfare(c)
            fd = _pair_welfare(d)
            for _ in range(20):
                if fc < fd:
                    a_lo = c
                    c = d
                    fc = fd
                    d = a_lo + golden_phi * (b_hi - a_lo)
                    fd = _pair_welfare(d)
                else:
                    b_hi = d
                    d = c
                    fd = fc
                    c = b_hi - golden_phi * (b_hi - a_lo)
                    fc = _pair_welfare(c)
            for cand in (a_lo, 0.5 * (a_lo + b_hi), b_hi):
                val = _pair_welfare(cand)
                if val > best_val:
                    best_val = val
                    best_step = cand

        if best_step <= 1e-12:
            break

        x[best_idx] += best_step
        x[away_idx] -= best_step
        iters_run = k + 1

    x = np.maximum(0.0, x)
    total = float(np.sum(x))
    x = x / total if total > 0 else np.full(num_mandis, 1.0 / num_mandis, dtype=np.float64)

    if return_diagnostics:
        final_w = _eval_total_welfare(x * V, prices, caps, bg, net_mult, transport_costs, risk, gamma_elast)
        u = bg + x * V
        cp = inverse_demand_vectorized(prices, u, caps, elasticity=gamma_elast)
        ext = np.where(u > caps, (gamma_elast * (x * V)) / caps, 0.0)
        msp = cp * net_mult * (1.0 - ext) - transport_costs - risk
        final_gap = float(np.max(msp) - np.dot(x, msp))
        return x, {
            "algorithm": "Centralized Social Optimum",
            "iterations": iters_run,
            "final_fw_gap": final_gap,
            "total_welfare": final_w,
            "welfare_history": welfare_history,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    return x


def compute_price_of_anarchy(
    predicted_prices,
    distances,
    total_village_volume,
    baseline_capacities,
    apmc_fee_rate,
    elasticity=None,
    diesel_price=None,
    truck_mileage=None,
    background_volumes=None,
    risk_penalties=None,
    spoilage_rate=None,
):
    """
    Computes Wardrop User Equilibrium (UE) and Centralized Social Optimum (SO) splits,
    returning total welfare, Price Dispersion Index (PDI), and Price of Anarchy (W_SO / W_UE).
    """
    prices, caps, gamma_elast, bg, risk, _, transport_costs, net_mult = _prepare_routing_inputs(
        predicted_prices=predicted_prices,
        distances=distances,
        baseline_capacities=baseline_capacities,
        apmc_fee_rate=apmc_fee_rate,
        elasticity=elasticity,
        diesel_price=diesel_price,
        truck_mileage=truck_mileage,
        background_volumes=background_volumes,
        risk_penalties=risk_penalties,
        spoilage_rate=spoilage_rate,
    )
    V = float(total_village_volume)

    x_ue, diag_ue = compute_wardrop_equilibrium(
        predicted_prices, distances, V, baseline_capacities, apmc_fee_rate,
        elasticity=elasticity, diesel_price=diesel_price, truck_mileage=truck_mileage,
        background_volumes=background_volumes, risk_penalties=risk_penalties,
        return_diagnostics=True, spoilage_rate=spoilage_rate,
    )
    x_so, diag_so = compute_social_optimum(
        predicted_prices, distances, V, baseline_capacities, apmc_fee_rate,
        elasticity=elasticity, diesel_price=diesel_price, truck_mileage=truck_mileage,
        background_volumes=background_volumes, risk_penalties=risk_penalties,
        return_diagnostics=True, spoilage_rate=spoilage_rate,
    )

    w_ue = _eval_total_welfare(x_ue * V, prices, caps, bg, net_mult, transport_costs, risk, gamma_elast)
    w_so = _eval_total_welfare(x_so * V, prices, caps, bg, net_mult, transport_costs, risk, gamma_elast)

    p_ue = inverse_demand_vectorized(prices, bg + x_ue * V, caps, elasticity=gamma_elast)
    p_so = inverse_demand_vectorized(prices, bg + x_so * V, caps, elasticity=gamma_elast)
    pdi_ue = float(np.std(p_ue) / max(1e-9, float(np.mean(p_ue))))
    pdi_so = float(np.std(p_so) / max(1e-9, float(np.mean(p_so))))

    poa = float(w_so / w_ue) if w_ue > 1e-9 else float("nan")
    return {
        "ue_split": x_ue,
        "so_split": x_so,
        "welfare_ue": w_ue,
        "welfare_so": w_so,
        "price_of_anarchy": poa,
        "welfare_gap_pct": ((w_so - w_ue) / max(1e-9, abs(w_so))) * 100.0,
        "pdi_ue": pdi_ue,
        "pdi_so": pdi_so,
        "ue_diagnostics": diag_ue,
        "so_diagnostics": diag_so,
    }
