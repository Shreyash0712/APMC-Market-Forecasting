"""
File: scripts/benchmark_phase6c.py
Role: Phase 6C Formal Theorem Verification & Systematic Stress Sweep Suite
Description: Executes the four core Phase 6C mathematical and empirical evaluations:
  1. Theorem 1 Verification: Multi-Origin VI equilibrium existence, exact Jacobian
     symmetric minimum-eigenvalue (hypomonotonicity) validation across uniform vs.
     heterogeneous spoilage, and Pairwise FW vs. Standard 2/(k+2) FW convergence.
  2. Theorem 2 Verification: Byzantine breakdown point sweep increasing colluding
     cartel fraction from 10% to 60% on both a 20-mandi regional network and a real
     20-mandi subgraph from market_spatial_graph_v2.pt.
  3. Theorem 3A Verification: 2D Prospect Theory behavioral stability sweep crossing
     loss aversion lambda in [1.0, 3.0] with forecast precision q in [0.25, 0.80]
     inside APMCMesaModel, validating the analytical threshold q*(lambda).
  4. Theorem 3B Verification: Systematic 2D sensitivity sweeps over RBI congestion
     elasticity gamma in [0.40, 1.20] and NABCONS spoilage delta in [0.0005, 0.003]/hr
     across Price of Anarchy, diesel tipping point D*, and Mesa policy baselines.
Saves serialized metrics to data/processed/phase6c/phase6c_benchmark_results.json.
Dependencies: numpy, torch, src.routing, src.simulation
"""

import json
import os
import sys
import time
import numpy as np
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.routing.adversarial_defense import CartelAnomalyDetector
from src.routing.frank_wolfe import (
    compute_price_of_anarchy,
    compute_standard_frank_wolfe,
    compute_wardrop_equilibrium,
)
from src.routing.multi_origin_frank_wolfe import compute_multi_origin_wardrop_equilibrium
from src.routing.payoff_functions import (
    calculate_transport_cost,
    compute_net_payoff,
    compute_spoilage_factor,
    inverse_demand_vectorized,
)
from src.routing.router import GameTheoreticRouter
from src.simulation.model import APMCMesaModel


def _numerical_jacobian_min_sym_eig(
    X: np.ndarray,
    dest_prices: np.ndarray,
    dest_caps: np.ndarray,
    dist_matrix: np.ndarray,
    apmc_fee_rate: float,
    gamma: float,
    spoilage_rate: float,
    background_volumes: np.ndarray | None = None,
) -> float:
    """Computes exact full Jacobian minimum symmetric eigenvalue on congested terminals."""
    num_origins, num_dests = X.shape
    bg = np.zeros(num_dests, dtype=np.float64) if background_volumes is None else background_volumes
    y = bg + np.sum(X, axis=0)
    p = inverse_demand_vectorized(dest_prices, y, dest_caps, elasticity=gamma)
    net_mult = compute_spoilage_factor(dist_matrix, spoilage_rate=spoilage_rate) * (1.0 - apmc_fee_rate)

    dim = num_origins * num_dests
    J = np.zeros((dim, dim), dtype=np.float64)
    for j in range(num_dests):
        if y[j] <= dest_caps[j]:
            continue
        kappa_j = (gamma / dest_caps[j]) * p[j]
        block = kappa_j * np.outer(net_mult[:, j], np.ones(num_origins, dtype=np.float64))
        idx = [o * num_dests + j for o in range(num_origins)]
        J[np.ix_(idx, idx)] = block

    sym_J = 0.5 * (J + J.T)
    eigs = np.linalg.eigvalsh(sym_J)
    return float(np.min(eigs))


def run_experiment_1_theorem1_vi_and_convergence():
    """
    Experiment 1: Theorem 1 — Multi-Origin VI Existence, Spectral Hypomonotonicity Bound,
    and Single-Origin PFW vs Standard FW Convergence Rate Verification.
    """
    print("=" * 78)
    print("  EXPERIMENT 1: THEOREM 1 — MULTI-ORIGIN VI & PFW CONVERGENCE VERIFICATION")
    print("=" * 78)

    # 1A: Single-Origin Strong-Concavity Conditioning & PFW vs Standard FW
    prices = np.array([25000.0, 15000.0, 10000.0], dtype=np.float64)
    dists = np.array([120.0, 40.0, 10.0], dtype=np.float64)
    caps = np.array([500.0, 300.0, 200.0], dtype=np.float64)
    single_origin_summary = []
    for V in (800.0, 1200.0, 1800.0):
        _, diag_pfw = compute_wardrop_equilibrium(
            prices, dists, V, caps, apmc_fee_rate=0.02, max_iter=50, tol=1e-6, return_diagnostics=True
        )
        _, diag_sfw = compute_standard_frank_wolfe(
            prices, dists, V, caps, apmc_fee_rate=0.02, max_iter=200, tol=1e-6, return_diagnostics=True
        )
        # Theoretical mu / L condition number on congested domain [0, V]
        net_m = compute_spoilage_factor(dists) * 0.98
        L_vals = net_m * 0.721 * prices / caps
        mu_vals = L_vals * np.exp(-0.721 * np.maximum(0.0, V / caps - 1.0))
        cond_kappa = float(np.max(L_vals) / max(1e-12, np.min(mu_vals)))
        row = {
            "volume_tonnes": V,
            "pfw_iterations": int(diag_pfw["iterations"]),
            "pfw_final_gap": round(float(diag_pfw["final_fw_gap"]), 6),
            "pfw_ms": round(float(diag_pfw["elapsed_ms"]), 3),
            "sfw_iterations": int(diag_sfw["iterations"]),
            "sfw_final_gap": round(float(diag_sfw["final_fw_gap"]), 4),
            "congested_condition_number": round(cond_kappa, 3),
        }
        single_origin_summary.append(row)
        print(
            f"  [1A V={V:6.0f}t] PFW: {row['pfw_iterations']:2d} iters (gap={row['pfw_final_gap']:.6f}, "
            f"{row['pfw_ms']:.2f}ms) vs SFW(200): gap={row['sfw_final_gap']:.2f} | kappa={row['congested_condition_number']:.2f}"
        )

    # 1B: Multi-Origin VI Convergence & Exact Spectral Hypomonotonicity Bound (30 instances)
    rng = np.random.default_rng(2026)
    regime_stats = {}
    for regime_label, sr in [
        ("Uniform Spoilage (delta=0.000)", 0.0),
        ("NABCONS Baseline (delta=0.001)", 0.001),
        ("Extreme Spoilage (delta=0.003)", 0.003),
    ]:
        gaps = []
        iters_list = []
        ms_list = []
        eig_errors = []
        min_eigs = []
        max_cvs = []

        for _ in range(10):
            O = int(rng.choice([2, 3, 5, 8]))
            M = int(rng.choice([4, 6, 10]))
            ov = rng.uniform(300.0, 1400.0, size=O)
            dp = rng.uniform(15000.0, 32000.0, size=M)
            dc = rng.uniform(250.0, 1100.0, size=M)
            dm = rng.uniform(25.0, 420.0, size=(O, M))

            X_opt, iters, diag = compute_multi_origin_wardrop_equilibrium(
                origin_volumes=ov,
                destination_base_prices=dp,
                destination_capacities=dc,
                distance_matrix_km=dm,
                apmc_fee_rate=0.02,
                elasticity_gamma=0.721,
                max_iter=250,
                tol=1e-2,
                spoilage_rate=sr,
                return_diagnostics=True,
            )
            num_eig = _numerical_jacobian_min_sym_eig(
                X_opt, dp, dc, dm, apmc_fee_rate=0.02, gamma=0.721, spoilage_rate=sr
            )
            ana_eig = float(diag["jacobian_min_sym_eig"])
            eig_errors.append(abs(num_eig - ana_eig))
            min_eigs.append(ana_eig)
            max_cvs.append(float(max(diag["spoilage_cv_per_dest"])))
            gaps.append(float(diag["final_vi_gap_per_tonne"]))
            iters_list.append(int(iters))
            ms_list.append(float(diag["elapsed_ms"]))

        stats = {
            "instances": 10,
            "mean_vi_gap_inr_per_t": round(float(np.mean(gaps)), 6),
            "max_vi_gap_inr_per_t": round(float(np.max(gaps)), 6),
            "mean_iterations": round(float(np.mean(iters_list)), 2),
            "mean_elapsed_ms": round(float(np.mean(ms_list)), 2),
            "max_elapsed_ms": round(float(np.max(ms_list)), 2),
            "mean_spoilage_cv": round(float(np.mean(max_cvs)), 6),
            "min_jacobian_sym_eig": float(np.min(min_eigs)),
            "max_spectral_formula_error": float(np.max(eig_errors)),
        }
        regime_stats[regime_label] = stats
        print(
            f"  [1B {regime_label:30s}] gap_mean={stats['mean_vi_gap_inr_per_t']:.5f}, "
            f"iters={stats['mean_iterations']:.1f}, ms={stats['mean_elapsed_ms']:.2f}, "
            f"min_eig={stats['min_jacobian_sym_eig']:.2e}, formula_err={stats['max_spectral_formula_error']:.2e}"
        )

    return {
        "single_origin_convergence": single_origin_summary,
        "multi_origin_vi_regimes": regime_stats,
    }


def _evaluate_collusion_step(
    mandi_names: list[str],
    authentic_prices: np.ndarray,
    capacities: np.ndarray,
    distances_from_origin: np.ndarray,
    spatial_weights: np.ndarray,
    cartel_indices: list[int],
    spoof_price: float,
    total_volume: float,
    divergence_threshold: float = 0.35,
):
    """Evaluates CartelAnomalyDetector and downstream routing at one collusion configuration."""
    n = len(mandi_names)
    cartel_mask = np.zeros(n, dtype=bool)
    cartel_mask[cartel_indices] = True

    attacked_prices = authentic_prices.copy()
    attacked_prices[cartel_mask] = spoof_price

    # Compute exact corrupted neighbor weight fraction alpha_i per node
    W_no_diag = spatial_weights.copy()
    np.fill_diagonal(W_no_diag, 0.0)
    alphas = []
    for idx in cartel_indices:
        tot_w = float(np.sum(W_no_diag[idx]))
        corr_w = float(np.sum(W_no_diag[idx, cartel_mask]))
        alphas.append(corr_w / max(1e-12, tot_w))

    detector = CartelAnomalyDetector(divergence_threshold=divergence_threshold)
    diag = detector.evaluate_spatial_consensus(attacked_prices, spatial_weights)
    flagged = diag["manipulation_flagged"]

    tp = int(np.sum(flagged & cartel_mask))
    fp = int(np.sum(flagged & (~cartel_mask)))
    fn = int(np.sum((~flagged) & cartel_mask))
    tn = int(np.sum((~flagged) & (~cartel_mask)))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)

    # Consensus accuracy on honest nodes against ground-truth honest weighted mean
    W_true_honest = W_no_diag.copy()
    W_true_honest[:, cartel_mask] = 0.0
    row_s = np.sum(W_true_honest, axis=1, keepdims=True)
    true_honest_cons = np.dot(
        np.divide(W_true_honest, row_s, out=np.zeros_like(W_true_honest), where=row_s > 1e-8),
        authentic_prices,
    )
    valid_h = (~cartel_mask) & (row_s[:, 0] > 1e-8)
    cons_mape = (
        float(
            np.mean(
                np.abs(diag["spatial_consensus_prices"][valid_h] - true_honest_cons[valid_h])
                / true_honest_cons[valid_h]
            )
            * 100.0
        )
        if np.any(valid_h)
        else 0.0
    )

    naive_router = GameTheoreticRouter(state="Maharashtra", enable_adversarial_defense=False)
    defended_router = GameTheoreticRouter(
        state="Maharashtra", enable_adversarial_defense=True, divergence_threshold=divergence_threshold
    )
    alloc_naive = naive_router.generate_recommendation(
        mandi_names, attacked_prices, distances_from_origin, total_volume, capacities
    )
    alloc_defended = defended_router.generate_recommendation(
        mandi_names,
        attacked_prices,
        distances_from_origin,
        total_volume,
        capacities,
        spatial_weights=spatial_weights,
    )

    def _eval_alloc(alloc: dict):
        vols = np.array([(alloc.get(name, 0.0) / 100.0) * total_volume for name in mandi_names], dtype=np.float64)
        spoofed_share_pct = float(np.sum(vols[cartel_mask]) / max(1e-9, total_volume) * 100.0)
        realized_p = inverse_demand_vectorized(authentic_prices, vols, capacities)
        spoil = compute_spoilage_factor(distances_from_origin)
        freight = calculate_transport_cost(distances_from_origin, volume_tonnes=1.0)
        margins = realized_p * spoil * (1.0 - defended_router.state_fee_rate) - freight
        weighted_margin = float(np.sum(vols * margins) / max(1e-9, total_volume))
        return spoofed_share_pct, weighted_margin

    naive_bait_pct, naive_margin = _eval_alloc(alloc_naive)
    def_bait_pct, def_margin = _eval_alloc(alloc_defended)

    return {
        "max_cartel_alpha": max(alphas) if alphas else 0.0,
        "mean_cartel_alpha": float(np.mean(alphas)) if alphas else 0.0,
        "tpr": tpr,
        "fpr": fpr,
        "consensus_mape_pct": cons_mape,
        "naive_spoofed_share_pct": naive_bait_pct,
        "defended_spoofed_share_pct": def_bait_pct,
        "naive_margin_inr": naive_margin,
        "defended_margin_inr": def_margin,
    }


def run_experiment_2_theorem2_collusion_sweep():
    """
    Experiment 2: Theorem 2 — Byzantine Breakdown Point Sweep (10% to 60% Collusion)
    on both a 20-mandi quasi-uniform regional network and a real 20-mandi Maharashtra
    subgraph extracted from market_spatial_graph_v2.pt.
    """
    print("\n" + "=" * 78)
    print("  EXPERIMENT 2: THEOREM 2 — BYZANTINE COLLUSION SWEEP (10% TO 60%)")
    print("=" * 78)

    # 2A: 20-Mandi Controlled Regional Network (quasi-uniform weights, sigma=600km)
    rng = np.random.default_rng(7)
    n = 20
    mandis_20 = [f"APMC_{i:02d}" for i in range(n)]
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    coords = np.column_stack([120.0 * np.cos(angles), 120.0 * np.sin(angles)])
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    W_uniform_like = np.exp(-(dmat ** 2) / (2.0 * (800.0 ** 2)))
    auth_prices_20 = rng.uniform(21000.0, 24000.0, size=n)
    caps_20 = rng.uniform(250.0, 400.0, size=n)
    dists_20 = rng.uniform(50.0, 180.0, size=n)
    spoof_price = 38000.0
    total_vol = 2400.0

    print("\n[2A] Controlled 20-Mandi Network (Uniform-Like Weights, Theoretical Cutoff k <= 10.5 -> 50%):")
    sweep_20 = []
    for k in range(2, 13):  # 10% to 60%
        res = _evaluate_collusion_step(
            mandis_20, auth_prices_20, caps_20, dists_20, W_uniform_like,
            cartel_indices=list(range(k)), spoof_price=spoof_price, total_volume=total_vol,
        )
        row = {
            "colluding_mandis": k,
            "collusion_pct": round((k / n) * 100.0, 1),
            "max_cartel_alpha": round(res["max_cartel_alpha"], 4),
            "tpr": round(res["tpr"], 4),
            "fpr": round(res["fpr"], 4),
            "consensus_mape_pct": round(res["consensus_mape_pct"], 3),
            "naive_spoofed_share_pct": round(res["naive_spoofed_share_pct"], 2),
            "defended_spoofed_share_pct": round(res["defended_spoofed_share_pct"], 2),
            "naive_margin_inr": round(res["naive_margin_inr"], 2),
            "defended_margin_inr": round(res["defended_margin_inr"], 2),
        }
        sweep_20.append(row)
        print(
            f"  k={k:2d}/20 ({row['collusion_pct']:4.0f}%) | alpha_c={row['max_cartel_alpha']:.4f} | "
            f"TPR={row['tpr']:.2f} FPR={row['fpr']:.2f} | ConsMAPE={row['consensus_mape_pct']:5.2f}% | "
            f"BaitVol: {row['naive_spoofed_share_pct']:5.1f}% -> {row['defended_spoofed_share_pct']:5.1f}% | "
            f"Margin: INR {row['naive_margin_inr']:7.0f} -> {row['defended_margin_inr']:7.0f}"
        )

    # 2B: Real 20-Mandi Maharashtra Subgraph from market_spatial_graph_v2.pt (sigma=180km)
    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    g = torch.load(graph_path, map_location="cpu", weights_only=False)
    node_mapping = g["node_mapping"]
    dist_matrix_full = g["dist_matrix_km"]
    mh_nodes = [(name, idx) for name, idx in node_mapping.items() if name.endswith(", Maharashtra")]
    mh_indices_all = np.array([idx for _, idx in mh_nodes], dtype=int)
    W_mh_all = np.exp(-(dist_matrix_full[np.ix_(mh_indices_all, mh_indices_all)] ** 2) / (2.0 * (180.0 ** 2)))
    np.fill_diagonal(W_mh_all, 0.0)
    top20_local = np.argsort(np.sum(W_mh_all, axis=1))[::-1][:20]
    mh_top20_names = [mh_nodes[i][0].split(" | ")[0] for i in top20_local]
    mh_top20_global_idx = mh_indices_all[top20_local]
    d_mh20 = dist_matrix_full[np.ix_(mh_top20_global_idx, mh_top20_global_idx)]
    W_mh20 = np.exp(-(d_mh20 ** 2) / (2.0 * (180.0 ** 2)))
    dists_origin_mh = np.maximum(30.0, d_mh20[0, :] + 30.0)
    auth_prices_mh = rng.uniform(21000.0, 24000.0, size=20)
    caps_mh = rng.uniform(250.0, 400.0, size=20)

    print("\n[2B] Real 20-Mandi Maharashtra Graph (market_spatial_graph_v2.pt, sigma=180km, 5 permutations):")
    sweep_real_mh = []
    perm_rng = np.random.default_rng(101)
    for k in range(2, 13):
        trials = []
        for _ in range(5):
            cartel_idx = perm_rng.choice(20, size=k, replace=False).tolist()
            trials.append(
                _evaluate_collusion_step(
                    mh_top20_names, auth_prices_mh, caps_mh, dists_origin_mh, W_mh20,
                    cartel_indices=cartel_idx, spoof_price=spoof_price, total_volume=total_vol,
                )
            )
        row = {
            "colluding_mandis": k,
            "collusion_pct": round((k / 20) * 100.0, 1),
            "mean_max_alpha": round(float(np.mean([t["max_cartel_alpha"] for t in trials])), 4),
            "mean_tpr": round(float(np.mean([t["tpr"] for t in trials])), 4),
            "mean_fpr": round(float(np.mean([t["fpr"] for t in trials])), 4),
            "mean_consensus_mape_pct": round(float(np.mean([t["consensus_mape_pct"] for t in trials])), 3),
            "mean_defended_spoofed_share_pct": round(float(np.mean([t["defended_spoofed_share_pct"] for t in trials])), 2),
            "mean_defended_margin_inr": round(float(np.mean([t["defended_margin_inr"] for t in trials])), 2),
        }
        sweep_real_mh.append(row)
        print(
            f"  k={k:2d}/20 ({row['collusion_pct']:4.0f}%) | max_alpha={row['mean_max_alpha']:.4f} | "
            f"TPR={row['mean_tpr']:.2f} FPR={row['mean_fpr']:.2f} | "
            f"DefBait={row['mean_defended_spoofed_share_pct']:5.1f}% | DefMargin=INR {row['mean_defended_margin_inr']:7.0f}"
        )

    return {
        "controlled_20_mandi_sweep": sweep_20,
        "real_maharashtra_20_mandi_sweep": sweep_real_mh,
    }


def _build_scaled_catchment():
    """Returns 200-agent regional surplus catchment (440t cap vs ~600t supply = 1.36x load)."""
    mandi_configs = {
        "Market A (Premium)": {
            "baseline_price": 25000.0,
            "current_price": 25000.0,
            "capacity": 200.0,
            "distance_km": 120.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
        "Market B (Standard)": {
            "baseline_price": 15000.0,
            "current_price": 15000.0,
            "capacity": 140.0,
            "distance_km": 40.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
        "Market C (Low)": {
            "baseline_price": 10000.0,
            "current_price": 10000.0,
            "capacity": 100.0,
            "distance_km": 10.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
    }
    catchment = {
        "Market A (Premium)": 0.10,
        "Market B (Standard)": 0.25,
        "Market C (Low)": 0.65,
    }
    return mandi_configs, catchment


def run_experiment_3_theorem3_prospect_stability():
    """
    Experiment 3: Theorem 3A — Prospect Theory Behavioral Stability Sweep
    lambda in [1.0, 3.0] x forecast precision q in [0.25, 0.80] in APMCMesaModel.
    """
    print("\n" + "=" * 78)
    print("  EXPERIMENT 3: THEOREM 3A — PROSPECT THEORY STABILITY SWEEP (lambda x q)")
    print("=" * 78)

    mandi_configs, catchment = _build_scaled_catchment()
    ref_payoff = 9000.0  # Aspiration midpoint between accurate (~12,750) and false-alarm (~5,200)

    # Measure empirical normalized gain g and loss l across compliance neighborhood [0.50, 0.85]
    def _measure_step_payoff(prec: float, th: float) -> float:
        m = APMCMesaModel(
            num_agents=200,
            scenario="Intervention",
            state="Maharashtra",
            compliance_rate=th,
            loss_aversion_factor=2.25,
            seed=42,
            mandi_configs=mandi_configs,
            catchment_weights=catchment,
            dynamic_trust_config={
                "forecast_precision": prec,
                "reference_payoff_per_tonne": ref_payoff,
                "false_crash_mult": 0.35,
                "false_alarm_target_mult": 1.70,
            },
        )
        m.step()
        rec = m.current_routing_recommendation
        pay = 0.0
        for name, w_pct in rec.items():
            w = w_pct / 100.0
            if w <= 0:
                continue
            md = m.mandi_states[name]
            pay += w * compute_net_payoff(
                md["baseline_price"], md["distance_km"], 3.0, md["arriving_volume"],
                md["capacity"], m.router.state_fee_rate, clearing_price=md["current_price"]
            )
        return float(pay)

    acc_pay = float(np.mean([_measure_step_payoff(1.0, th) for th in (0.50, 0.70, 0.85)]))
    fa_pay = float(np.mean([_measure_step_payoff(0.0, th) for th in (0.50, 0.70, 0.85)]))
    g_norm = max(1e-4, (acc_pay - ref_payoff) / ref_payoff)
    l_norm = max(1e-4, (ref_payoff - fa_pay) / ref_payoff)
    print(f"  Calibrated Step Returns vs Ref INR {ref_payoff:.0f}/t: Accurate=INR {acc_pay:.2f} (g={g_norm:.3f}), FalseAlarm=INR {fa_pay:.2f} (l={l_norm:.3f})", flush=True)

    lambdas = [1.0, 1.4, 1.8, 2.25, 2.6, 3.0]
    precisions = [0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.80]
    seeds = [42, 43, 44]

    grid_rows = []
    boundary_matches = 0
    non_boundary_cells = 0

    for lam in lambdas:
        q_star = float((lam * ((l_norm / g_norm) ** 0.88)) / (1.0 + lam * ((l_norm / g_norm) ** 0.88)))
        row_cells = []
        for q in precisions:
            term_comps = []
            pdis = []
            profs = []
            for s in seeds:
                m = APMCMesaModel(
                    num_agents=200,
                    scenario="Intervention",
                    state="Maharashtra",
                    compliance_rate=0.60,
                    loss_aversion_factor=lam,
                    seed=s,
                    mandi_configs=mandi_configs,
                    catchment_weights=catchment,
                    dynamic_trust_config={
                        "forecast_precision": q,
                        "reference_payoff_per_tonne": ref_payoff,
                        "false_crash_mult": 0.35,
                        "false_alarm_target_mult": 1.70,
                        "ewma_alpha": 0.25,
                        "trust_lr": 0.28,
                    },
                )
                for _ in range(35):
                    m.step()
                df = m.datacollector.get_model_vars_dataframe()
                term_comps.append(float(m.compliance_rate))
                pdis.append(float(df["Price_Dispersion_Index"].mean()))
                profs.append(float(df["Avg_Farmer_Profit"].mean()))

            mean_theta = float(np.mean(term_comps))
            regime = "Stable" if mean_theta >= 0.60 else ("Abandoned" if mean_theta <= 0.35 else "Transitional")
            theo_stable = q > q_star
            if abs(q - q_star) >= 0.03:
                non_boundary_cells += 1
                if (theo_stable and mean_theta >= 0.55) or ((not theo_stable) and mean_theta <= 0.45):
                    boundary_matches += 1

            cell = {
                "lambda": lam,
                "precision_q": q,
                "theoretical_q_star": round(q_star, 4),
                "terminal_compliance_mean": round(mean_theta, 4),
                "terminal_compliance_std": round(float(np.std(term_comps)), 4),
                "mean_pdi": round(float(np.mean(pdis)), 4),
                "mean_profit_inr_day": round(float(np.mean(profs)), 2),
                "empirical_regime": regime,
            }
            grid_rows.append(cell)
            row_cells.append(f"{mean_theta:.2f}({regime[0]})")
        print(f"  lambda={lam:4.2f} (q*={q_star:.3f}) | " + " | ".join(f"q={q:.2f}:{s}" for q, s in zip(precisions, row_cells)))

    agreement_pct = (boundary_matches / max(1, non_boundary_cells)) * 100.0
    print(f"\n  Theory-vs-Mesa Regime Agreement (|q - q*| >= 0.03): {boundary_matches}/{non_boundary_cells} ({agreement_pct:.1f}%)")
    return {
        "reference_payoff_inr": ref_payoff,
        "accurate_payoff_inr": round(acc_pay, 2),
        "false_alarm_payoff_inr": round(fa_pay, 2),
        "normalized_gain_g": round(g_norm, 4),
        "normalized_loss_l": round(l_norm, 4),
        "theory_agreement_pct": round(agreement_pct, 2),
        "grid": grid_rows,
    }


def run_experiment_4_rbi_nabcons_sweeps():
    """
    Experiment 4: Theorem 3B — RBI Elasticity (gamma in [0.40, 1.20]) &
    NABCONS Spoilage (delta in [0.0005, 0.003]/hr) Sensitivity Sweeps.
    """
    print("\n" + "=" * 78)
    print("  EXPERIMENT 4: RBI ELASTICITY (gamma) & NABCONS SPOILAGE (delta) SWEEPS")
    print("=" * 78)

    # 4A: Routing & Price of Anarchy Surface (6 x 6 = 36 points)
    gammas = [0.40, 0.55, 0.721, 0.90, 1.05, 1.20]
    deltas = [0.0005, 0.0010, 0.0015, 0.0020, 0.0025, 0.0030]

    prices = np.array([25000.0, 15000.0, 10000.0], dtype=np.float64)
    dists = np.array([120.0, 40.0, 10.0], dtype=np.float64)
    caps = np.array([500.0, 300.0, 200.0], dtype=np.float64)
    V = 1200.0

    # Diesel tipping point configuration (matching Phase 5 Test 3B)
    d_mandis = ["Pune APMC (Local)", "Nashik APMC (Mid)", "Vashi Mumbai (Distant)"]
    d_dists = np.array([90.0, 135.0, 175.0])
    d_prices = np.array([24500.0, 25200.0, 26800.0])
    d_caps = np.array([500.0, 400.0, 600.0])
    d_router = GameTheoreticRouter(state="DEFAULT", enable_adversarial_defense=False)

    surface_rows = []
    print("\n[4A] PoA & Spatial Allocation Surface (gamma x delta):")
    for g in gammas:
        for d in deltas:
            poa_res = compute_price_of_anarchy(
                prices, dists, V, caps, apmc_fee_rate=0.02, elasticity=g, spoilage_rate=d
            )
            # Find diesel tipping point D* where distant Vashi drops below 50% (under standard 400t)
            d_star = None
            for dp in np.arange(60.0, 155.0, 5.0):
                alloc = d_router.generate_recommendation(
                    d_mandis, d_prices, d_dists, 400.0, d_caps,
                    diesel_price=float(dp), elasticity=g, truck_mileage=4.0, spoilage_rate=d
                )
                if alloc.get(d_mandis[2], 0.0) < 50.0:
                    d_star = float(dp)
                    break

            row = {
                "gamma": g,
                "delta": d,
                "poa": round(float(poa_res["price_of_anarchy"]), 4),
                "welfare_ue_inr": round(float(poa_res["welfare_ue"]), 2),
                "welfare_so_inr": round(float(poa_res["welfare_so"]), 2),
                "pdi_ue": round(float(poa_res["pdi_ue"]), 4),
                "pdi_so": round(float(poa_res["pdi_so"]), 4),
                "ue_distant_market_a_pct": round(float(poa_res["ue_split"][0] * 100.0), 2),
                "diesel_tipping_point_d_star": d_star,
            }
            surface_rows.append(row)
        sub = [r for r in surface_rows if r["gamma"] == g]
        print(
            f"  gamma={g:5.3f} | PoA=[{min(r['poa'] for r in sub):.3f}, {max(r['poa'] for r in sub):.3f}] | "
            f"PDI_UE=[{min(r['pdi_ue'] for r in sub):.3f}, {max(r['pdi_ue'] for r in sub):.3f}] | "
            f"D*(delta=0.0005->0.0030)={sub[0]['diesel_tipping_point_d_star']} -> {sub[-1]['diesel_tipping_point_d_star']}"
        )

    # 4B: Mesa Policy Dominance Across 5 (gamma, delta) Regimes (3 seeds x 25 days x 200 agents)
    print("\n[4B] Mesa ABM Policy Dominance Across RBI x NABCONS Corner/Midpoint Regimes:", flush=True)
    mandi_configs, catchment = _build_scaled_catchment()
    corners = [
        ("Low-Elast / Low-Spoil (0.40, 0.0005)", 0.40, 0.0005),
        ("RBI-NABCONS Baseline (0.721, 0.001)", 0.721, 0.0010),
        ("High-Elast / Base-Spoil (1.20, 0.001)", 1.20, 0.0010),
        ("Base-Elast / High-Spoil (0.721, 0.003)", 0.721, 0.0030),
        ("High-Elast / High-Spoil (1.20, 0.003)", 1.20, 0.0030),
    ]
    mesa_sweep = []
    for label, g, d in corners:
        sc_stats = {}
        for sc in ("StatusQuo", "HerdingApp", "Intervention", "SocialOptimum"):
            pdis, profs = [], []
            for s in (42, 43, 44):
                m = APMCMesaModel(
                    num_agents=200,
                    scenario=sc,
                    state="Maharashtra",
                    compliance_rate=1.0,
                    seed=s,
                    mandi_configs=mandi_configs,
                    catchment_weights=catchment,
                    elasticity=g,
                    spoilage_rate=d,
                )
                for _ in range(25):
                    m.step()
                df = m.datacollector.get_model_vars_dataframe()
                pdis.append(float(df["Price_Dispersion_Index"].mean()))
                profs.append(float(df["Avg_Farmer_Profit"].mean()))
            sc_stats[sc] = {
                "pdi_mean": round(float(np.mean(pdis)), 4),
                "profit_mean": round(float(np.mean(profs)), 2),
            }
        gain_vs_sq = (
            (sc_stats["Intervention"]["profit_mean"] - sc_stats["StatusQuo"]["profit_mean"])
            / max(1.0, abs(sc_stats["StatusQuo"]["profit_mean"]))
        ) * 100.0
        gain_vs_herd = (
            (sc_stats["Intervention"]["profit_mean"] - sc_stats["HerdingApp"]["profit_mean"])
            / max(1.0, abs(sc_stats["HerdingApp"]["profit_mean"]))
        ) * 100.0
        row = {
            "regime": label,
            "gamma": g,
            "delta": d,
            "scenarios": sc_stats,
            "ue_vs_status_quo_profit_pct": round(gain_vs_sq, 2),
            "ue_vs_herding_profit_pct": round(gain_vs_herd, 2),
        }
        mesa_sweep.append(row)
        print(
            f"  {label:38s} | UE Profit=INR {sc_stats['Intervention']['profit_mean']:8.2f} "
            f"(+{gain_vs_sq:5.1f}% vs SQ, +{gain_vs_herd:5.1f}% vs Herd) | PDI_UE={sc_stats['Intervention']['pdi_mean']:.4f}"
        )

    return {
        "poa_and_tipping_surface": surface_rows,
        "mesa_policy_dominance": mesa_sweep,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run Phase 6C formal theorem & sensitivity sweeps.")
    parser.add_argument("--exp", choices=["all", "1", "2", "3", "4"], default="all")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = os.path.join(BASE_DIR, "data", "processed", "phase6c")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "phase6c_benchmark_results.json")

    payload = {}
    if args.exp != "all" and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

    if args.exp in ("all", "1"):
        payload["experiment_1_theorem1_vi_and_convergence"] = run_experiment_1_theorem1_vi_and_convergence()
    if args.exp in ("all", "2"):
        payload["experiment_2_theorem2_collusion_sweep"] = run_experiment_2_theorem2_collusion_sweep()
    if args.exp in ("all", "3"):
        payload["experiment_3_theorem3_prospect_stability"] = run_experiment_3_theorem3_prospect_stability()
    if args.exp in ("all", "4"):
        payload["experiment_4_rbi_nabcons_sweeps"] = run_experiment_4_rbi_nabcons_sweeps()

    payload["total_runtime_seconds"] = round(time.perf_counter() - t0, 2)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 78)
    print(f"PHASE 6C BENCHMARK COMPLETE in {payload['total_runtime_seconds']:.2f}s")
    print(f"Saved JSON report to: {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
