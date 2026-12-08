"""
File: scripts/benchmark_phase6b.py
Role: Phase 6B Closed-Loop Coupling, Baselines & Non-Circular Evaluation Suite
Description: Executes the four core Phase 6B research benchmarks:
  1. Closed-Loop Forecast-to-Routing Coupling on the held-out 17-window real Tomato
     test split (Static PFW vs. Uncalibrated ST-GNN+PFW vs. Calibrated ST-GNN+PFW vs.
     Naive Greedy Herding) plus Bayesian Exogenous Gate coupling verification.
  2. Solver Convergence & Price of Anarchy (Standard 2/(k+2) FW vs. Pairwise FW vs.
     Centralized Social Optimum) across load factors 0.6x to 1.8x.
  3. Mesa ABM Policy Baselines (StatusQuo vs. HerdingApp vs. Cobweb Baseline vs.
     StandardFW vs. Wardrop Intervention vs. SocialOptimum) across 5 seeds.
  4. Non-Circular Validation under Simulator-Planner Misspecification (stochastic
     capacity shocks, heterogeneous noisy elasticities, noisy price observations,
     and stochastic spoilage) across Low, Moderate, and Severe regimes.
Saves complete metrics to data/processed/phase6b/phase6b_benchmark_results.json.
Dependencies: torch, numpy, pandas, src.data, src.models, src.routing, src.simulation
"""

import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.data.apmc_dataset import (
    APMCDataset,
    IGNORE_INDEX,
    compute_normalization_stats,
    prepare_commodity_matrices,
)
from src.models.onnx_inference import STGNNInferenceEngine
from src.routing.forecast_coupling import ClosedLoopForecastCoupler
from src.routing.frank_wolfe import (
    compute_price_of_anarchy,
    compute_standard_frank_wolfe,
    compute_wardrop_equilibrium,
)
from src.routing.payoff_functions import (
    compute_spoilage_factor,
    calculate_transport_cost,
    inverse_demand_vectorized,
)
from src.routing.router import GameTheoreticRouter
from src.simulation.model import APMCMesaModel


def _fit_train_regime_shifts(raw_price: np.ndarray, observed_mask: np.ndarray, train_end: int, horizon: int = 7):
    """Computes empirical median relative 7-day price shifts strictly on the training split."""
    tr_p = raw_price[:train_end]
    tr_obs = observed_mask[:train_end]
    sma = pd.DataFrame(tr_p).rolling(14, min_periods=3).mean().to_numpy(dtype=np.float64)
    buckets = {0: [], 1: [], 2: []}
    for t in range(train_end - horizon):
        valid = (
            tr_obs[t + horizon]
            & (~np.isnan(tr_p[t + horizon]))
            & (tr_p[t + horizon] > 0)
            & (~np.isnan(sma[t]))
            & (sma[t] > 0)
        )
        if not np.any(valid):
            continue
        rel = (tr_p[t + horizon, valid] - sma[t, valid]) / sma[t, valid]
        buckets[0].extend(rel[(rel > -0.20) & (rel < 0.20)].tolist())
        buckets[1].extend(rel[rel <= -0.20].tolist())
        buckets[2].extend(rel[rel >= 0.20].tolist())
    return tuple(round(float(np.median(buckets[c])), 4) for c in (0, 1, 2))


def _eval_realized_dispatch(
    alloc_dict: dict,
    mandi_names: list[str],
    true_prices: np.ndarray,
    distances: np.ndarray,
    capacities: np.ndarray,
    total_volume: float,
    apmc_fee_rate: float,
    true_labels: np.ndarray,
):
    """Evaluates a routing allocation against realized held-out t+7 clearing prices & regimes."""
    vols = np.array([(alloc_dict.get(name, 0.0) / 100.0) * total_volume for name in mandi_names], dtype=np.float64)
    clearing_prices = inverse_demand_vectorized(true_prices, vols, capacities)
    spoilage = compute_spoilage_factor(distances)
    freight = calculate_transport_cost(distances, volume_tonnes=1.0)
    unit_payoffs = clearing_prices * spoilage * (1.0 - apmc_fee_rate) - freight

    realized_profit_per_tonne = float(np.sum(vols * unit_payoffs) / max(1e-9, total_volume))
    crash_share = float(np.sum(vols[true_labels == 1]) / max(1e-9, total_volume))
    spike_share = float(np.sum(vols[true_labels == 2]) / max(1e-9, total_volume))
    pdi = float(np.std(clearing_prices) / max(1e-9, float(np.mean(clearing_prices))))
    return realized_profit_per_tonne, crash_share, spike_share, pdi


def run_experiment_1_closed_loop_real_data():
    """
    Experiment 1: Closed-Loop Forecast-to-Routing Coupling on Held-Out Tomato Test Windows.
    Compares Static PFW vs. Uncalibrated ST-GNN+PFW vs. Calibrated ST-GNN+PFW vs. Naive Herding.
    """
    print("=" * 78)
    print("  EXPERIMENT 1: CLOSED-LOOP FORECAST-TO-ROUTING COUPLING (REAL TOMATO TEST)")
    print("=" * 78)

    data_path = os.path.join(BASE_DIR, "IDP_APMC_NEW", "filtered_perishables.csv")
    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    weights_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_weights_v2.pt")
    meta_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2_meta.json")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    graph_data = torch.load(graph_path, weights_only=False)
    dist_matrix_km = np.asarray(graph_data["dist_matrix_km"], dtype=np.float64)
    node_mapping = graph_data["node_mapping"]
    keys = sorted(node_mapping.keys(), key=lambda k: node_mapping[k])
    node_states = np.array([k.split(", ")[-1] for k in keys])

    panel = prepare_commodity_matrices(data_path, graph_path, commodity="Tomato")
    total_days = len(panel["dates"])
    seq_len = meta["seq_len"]
    horizon = meta["horizon"]
    embargo_days = meta["embargo_days"]

    train_end = int(0.56 * total_days)
    val_start = train_end + embargo_days
    val_end = val_start + int(0.21 * total_days)
    test_start = val_end + embargo_days

    train_norm = compute_normalization_stats(
        panel["raw_price"][:train_end],
        panel["raw_volume"][:train_end],
        panel["observed_mask"][:train_end],
    )
    train_shifts = _fit_train_regime_shifts(panel["raw_price"], panel["observed_mask"], train_end, horizon=horizon)
    print(f"Train-split empirical median regime shifts (Stable, Crash, Spike): {train_shifts}")

    test_ds = APMCDataset(
        data_path,
        graph_path,
        commodity="Tomato",
        seq_len=seq_len,
        horizon=horizon,
        day_start=test_start,
        day_end=total_days,
        norm_stats=train_norm,
        preloaded=panel,
    )

    engine = STGNNInferenceEngine(
        pytorch_weights_path=weights_path,
        graph_path=graph_path,
        meta_path=meta_path,
        backend="pytorch",
    )

    # Precompute strictly training-derived baseline capacities per node (75th pct observed arrival)
    tr_vols = panel["raw_volume"][:train_end]
    tr_obs = panel["observed_mask"][:train_end]
    hist_caps = np.zeros(len(keys), dtype=np.float64)
    for j in range(len(keys)):
        v_obs = tr_vols[tr_obs[:, j], j]
        v_pos = v_obs[v_obs > 0]
        hist_caps[j] = float(np.percentile(v_pos, 75)) if len(v_pos) > 0 else 25.0
        hist_caps[j] = max(20.0, hist_caps[j])

    raw_p = panel["raw_price"]
    obs = panel["observed_mask"]
    sma_all = pd.DataFrame(raw_p).rolling(seq_len, min_periods=3).mean().to_numpy(dtype=np.float64)

    coupler = ClosedLoopForecastCoupler(regime_shifts=train_shifts, cvar_weight=0.35)
    target_states = ["Maharashtra", "Karnataka", "Gujarat", "Uttar Pradesh"]

    policies = ["Herding (Max SMA)", "Static PFW", "Uncalibrated ST-GNN+PFW", "Calibrated ST-GNN+PFW"]
    metrics_acc = {
        p: {"profit": [], "crash_share": [], "spike_share": [], "pdi": []}
        for p in policies
    }

    episodes = 0
    for w_idx in range(len(test_ds)):
        x_w, y_w = test_ds[w_idx]
        logits_w = engine.predict(x_w.unsqueeze(0))[0]  # [N, 3]
        t_abs = test_start + w_idx + seq_len - 1
        y_np = y_w.numpy()

        for state in target_states:
            valid_mask = (
                (node_states == state)
                & (y_np != IGNORE_INDEX)
                & obs[t_abs]
                & obs[t_abs + horizon]
                & (~np.isnan(sma_all[t_abs]))
                & (sma_all[t_abs] > 0)
                & (raw_p[t_abs + horizon] > 0)
            )
            valid_idx = np.flatnonzero(valid_mask)
            if len(valid_idx) < 4:
                continue

            # Pick state's highest-capacity hub as dispatch origin, route to up to 10 nearest regional mandis
            origin_local = int(np.argmax(hist_caps[valid_idx]))
            origin_node = int(valid_idx[origin_local])
            dists_from_origin = dist_matrix_km[origin_node, valid_idx]
            order = np.argsort(dists_from_origin)[: min(10, len(valid_idx))]
            cand_idx = valid_idx[order]

            mandi_names = [keys[i] for i in cand_idx]
            # Agmarknet modal_price is INR/quintal -> * 10.0 gives INR/tonne
            ref_prices = sma_all[t_abs, cand_idx] * 10.0
            true_prices = raw_p[t_abs + horizon, cand_idx] * 10.0
            dists = np.maximum(10.0, dist_matrix_km[origin_node, cand_idx])
            caps = hist_caps[cand_idx]
            labels = y_np[cand_idx]
            cand_logits = logits_w[cand_idx]

            # Dispatch volume = 1.05x regional cluster capacity (tight harvest balance)
            dispatch_vol = float(np.sum(caps)) * 1.05
            router = GameTheoreticRouter(state=state, forecast_coupler=coupler)

            # 1. Herding on highest static SMA
            best_static_name = mandi_names[int(np.argmax(ref_prices))]
            alloc_herd = {best_static_name: 100.0}

            # 2. Static PFW (uninformed baseline)
            alloc_static = router.generate_recommendation(
                mandi_names=mandi_names,
                predicted_prices=ref_prices,
                distances=dists,
                total_village_volume=dispatch_vol,
                baseline_capacities=caps,
            )

            # 3. Uncalibrated ST-GNN + PFW
            alloc_uncal = router.generate_recommendation(
                mandi_names=mandi_names,
                predicted_prices=ref_prices,
                distances=dists,
                total_village_volume=dispatch_vol,
                baseline_capacities=caps,
                forecast_logits=cand_logits,
                use_calibration=False,
            )

            # 4. Calibrated ST-GNN + PFW
            alloc_cal = router.generate_recommendation(
                mandi_names=mandi_names,
                predicted_prices=ref_prices,
                distances=dists,
                total_village_volume=dispatch_vol,
                baseline_capacities=caps,
                forecast_logits=cand_logits,
                use_calibration=True,
            )

            for p_name, alloc in [
                ("Herding (Max SMA)", alloc_herd),
                ("Static PFW", alloc_static),
                ("Uncalibrated ST-GNN+PFW", alloc_uncal),
                ("Calibrated ST-GNN+PFW", alloc_cal),
            ]:
                prof, cr_s, sp_s, pdi = _eval_realized_dispatch(
                    alloc, mandi_names, true_prices, dists, caps, dispatch_vol, router.state_fee_rate, labels
                )
                metrics_acc[p_name]["profit"].append(prof)
                metrics_acc[p_name]["crash_share"].append(cr_s)
                metrics_acc[p_name]["spike_share"].append(sp_s)
                metrics_acc[p_name]["pdi"].append(pdi)

            episodes += 1

    summary_real = {}
    print(f"\nEvaluated across {episodes} held-out state-day regional dispatch episodes:")
    for p_name in policies:
        m = metrics_acc[p_name]
        mean_prof = float(np.mean(m["profit"]))
        mean_crash = float(np.mean(m["crash_share"])) * 100.0
        mean_spike = float(np.mean(m["spike_share"])) * 100.0
        mean_pdi = float(np.mean(m["pdi"]))
        summary_real[p_name] = {
            "mean_realized_profit_inr_per_t": round(mean_prof, 2),
            "mean_crash_exposure_pct": round(mean_crash, 2),
            "mean_spike_capture_pct": round(mean_spike, 2),
            "mean_realized_pdi": round(mean_pdi, 4),
        }
        print(
            f"  * {p_name:24s} | Profit: INR {mean_prof:8.2f}/t | "
            f"Crash Exposure: {mean_crash:5.2f}% | Spike Capture: {mean_spike:5.2f}% | PDI: {mean_pdi:.4f}"
        )

    # Experiment 1B: Controlled Exogenous Gate + Closed-Loop Coupling Demonstration
    mandis = ["Nashik APMC", "Pune APMC", "Vashi APMC"]
    ref_p = np.array([22000.0, 24000.0, 26000.0])
    dists = np.array([30.0, 140.0, 170.0])
    caps = np.array([400.0, 500.0, 450.0])
    # Suppose ST-GNN emits a high-crash logit on Nashik & Pune before monsoon flood news arrives
    raw_logits = np.array([
        [-0.2, 1.4, -0.8],  # False crash prior on Nashik
        [0.8, 0.2, 0.1],    # Stable Pune
        [0.4, 0.1, 0.9],    # Spike-leaning Vashi
    ])
    disruptions = {"Nashik APMC": {"supply_disruption": 0.85, "road_accessibility": 0.25}}
    coupled_no_shock = coupler.couple(ref_p, mandi_names=mandis, forecast_logits=raw_logits, disruptions=None)
    coupled_flood = coupler.couple(ref_p, mandi_names=mandis, forecast_logits=raw_logits, disruptions=disruptions)

    router_demo = GameTheoreticRouter(state="Maharashtra", forecast_coupler=coupler)
    alloc_no_shock = router_demo.generate_recommendation(
        mandis, ref_p, dists, 900.0, caps, forecast_logits=raw_logits, use_calibration=True
    )
    alloc_flood = router_demo.generate_recommendation(
        mandis, ref_p, dists, 900.0, caps, disruptions=disruptions, forecast_logits=raw_logits, use_calibration=True
    )

    print("\nControlled Exogenous Gate + Closed-Loop Coupling Check (Nashik Flood: S=0.85, R=0.25):")
    print(f"  * Nashik Pre-Gate Posterior : {np.round(coupled_no_shock.posterior_probs[0], 4).tolist()} -> E[P0]={coupled_no_shock.expected_base_prices[0]:.2f}, Risk={coupled_no_shock.risk_penalties[0]:.2f}")
    print(f"  * Nashik Post-Gate Posterior: {np.round(coupled_flood.posterior_probs[0], 4).tolist()} -> E[P0]={coupled_flood.expected_base_prices[0]:.2f}, Risk={coupled_flood.risk_penalties[0]:.2f}")
    print(f"  * Routing Without Flood     : {alloc_no_shock}")
    print(f"  * Routing With Flood + Gate : {alloc_flood}")

    return {
        "train_empirical_regime_shifts": {"Stable": train_shifts[0], "Crash": train_shifts[1], "Spike": train_shifts[2]},
        "held_out_episodes": episodes,
        "real_data_policies": summary_real,
        "exogenous_gate_coupling": {
            "nashik_pre_gate_probs": [round(float(x), 4) for x in coupled_no_shock.posterior_probs[0]],
            "nashik_post_gate_probs": [round(float(x), 4) for x in coupled_flood.posterior_probs[0]],
            "nashik_override_occurred": bool(coupled_flood.override_flags[0]),
            "alloc_no_shock": alloc_no_shock,
            "alloc_with_flood_gate": alloc_flood,
        },
    }


def run_experiment_2_convergence_and_poa():
    """
    Experiment 2: Standard 2/(k+2) FW vs. Pairwise FW Convergence & Price of Anarchy (PoA).
    """
    print("\n" + "=" * 78)
    print("  EXPERIMENT 2: STANDARD FW VS PAIRWISE FW & PRICE OF ANARCHY (PoA)")
    print("=" * 78)

    prices = np.array([25000.0, 15000.0, 10000.0])
    distances = np.array([120.0, 40.0, 10.0])
    capacities = np.array([500.0, 300.0, 200.0])
    fee_rate = 0.02

    # 2A. Iteration convergence benchmark at V=1200t (1.2x regional capacity)
    iter_budgets = [10, 25, 50, 100, 200]
    convergence_table = []
    print("\n--- 2A. Solver Convergence Gap vs. Iteration Budget (V = 1200t, Cap = 1000t) ---")
    for max_it in iter_budgets:
        _, diag_std = compute_standard_frank_wolfe(
            prices, distances, 1200.0, capacities, fee_rate, max_iter=max_it, tol=1e-9, return_diagnostics=True
        )
        _, diag_pfw = compute_wardrop_equilibrium(
            prices, distances, 1200.0, capacities, fee_rate, max_iter=max_it, tol=1e-9, return_diagnostics=True
        )
        convergence_table.append({
            "max_iter": max_it,
            "std_fw_gap": round(diag_std["final_fw_gap"], 4),
            "std_fw_iters": diag_std["iterations"],
            "std_fw_ms": round(diag_std["elapsed_ms"], 3),
            "pfw_gap": round(diag_pfw["final_fw_gap"], 4),
            "pfw_iters": diag_pfw["iterations"],
            "pfw_ms": round(diag_pfw["elapsed_ms"], 3),
        })
        print(
            f"  max_iter={max_it:3d} | Std 2/(k+2) FW: gap={diag_std['final_fw_gap']:8.4f} "
            f"({diag_std['iterations']:3d} it, {diag_std['elapsed_ms']:5.2f} ms) | "
            f"Pairwise FW: gap={diag_pfw['final_fw_gap']:8.4f} "
            f"({diag_pfw['iterations']:3d} it, {diag_pfw['elapsed_ms']:5.2f} ms)"
        )

    # 2B. Price of Anarchy (PoA) across load factors rho = V / sum(C)
    load_factors = [0.6, 0.8, 1.0, 1.2, 1.5, 1.8]
    poa_table = []
    total_cap = float(np.sum(capacities))
    print("\n--- 2B. Price of Anarchy (Wardrop UE vs. Centralized Social Optimum) ---")
    for rho in load_factors:
        vol = rho * total_cap
        res = compute_price_of_anarchy(prices, distances, vol, capacities, fee_rate)
        poa_table.append({
            "load_factor": rho,
            "total_volume_t": round(vol, 1),
            "welfare_ue_inr": round(res["welfare_ue"], 2),
            "welfare_so_inr": round(res["welfare_so"], 2),
            "price_of_anarchy": round(res["price_of_anarchy"], 4),
            "welfare_gap_pct": round(res["welfare_gap_pct"], 2),
            "pdi_ue": round(res["pdi_ue"], 4),
            "pdi_so": round(res["pdi_so"], 4),
        })
        print(
            f"  rho={rho:3.1f} (V={vol:6.0f}t) | W_UE=INR {res['welfare_ue']:11.2f} | "
            f"W_SO=INR {res['welfare_so']:11.2f} | PoA={res['price_of_anarchy']:.4f} "
            f"(Gap={res['welfare_gap_pct']:5.2f}%) | PDI UE={res['pdi_ue']:.4f}, SO={res['pdi_so']:.4f}"
        )

    return {"convergence_comparison": convergence_table, "price_of_anarchy_sweep": poa_table}


def _run_mesa_suite(
    scenarios: list[str],
    seeds: list[int],
    num_agents: int,
    days: int,
    mandi_configs: dict | None,
    catchment_weights: dict | None,
    local_distance_km: float | None,
    misspecification: dict | None,
    fw_max_iter: int = 200,
):
    results = {}
    for sc in scenarios:
        pdis, profs, welfares, lats = [], [], [], []
        for sd in seeds:
            m = APMCMesaModel(
                num_agents=num_agents,
                scenario=sc,
                state="Maharashtra",
                compliance_rate=1.0,
                seed=sd,
                mandi_configs=mandi_configs,
                catchment_weights=catchment_weights,
                local_distance_km=local_distance_km,
                misspecification=misspecification,
                fw_max_iter=fw_max_iter,
            )
            for _ in range(days):
                m.step()
            df = m.datacollector.get_model_vars_dataframe()
            pdis.append(float(df["Price_Dispersion_Index"].mean()))
            profs.append(float(df["Avg_Farmer_Profit"].mean()))
            welfares.append(float(df["Total_Welfare"].mean()))
            lats.append(float(df["Router_Latency_Ms"].mean()))

        results[sc] = {
            "pdi_mean": round(float(np.mean(pdis)), 4),
            "pdi_std": round(float(np.std(pdis)), 4),
            "profit_mean": round(float(np.mean(profs)), 2),
            "profit_std": round(float(np.std(profs)), 2),
            "welfare_mean": round(float(np.mean(welfares)), 2),
            "welfare_std": round(float(np.std(welfares)), 2),
            "router_latency_ms": round(float(np.mean(lats)), 3),
        }
    return results


def run_experiment_3_mesa_baselines():
    """
    Experiment 3: Mesa ABM Policy Comparison (StatusQuo vs. HerdingApp vs. Cobweb Baseline
    vs. StandardFW vs. Wardrop Intervention vs. SocialOptimum).
    """
    print("\n" + "=" * 78)
    print("  EXPERIMENT 3: MESA ABM OPTIMIZATION & HERDING BASELINES (5 SEEDS)")
    print("=" * 78)

    regional_mandis = {
        "Market A (Premium)": {
            "baseline_price": 25000.0,
            "current_price": 25000.0,
            "capacity": 1000.0,
            "distance_km": 120.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
        "Market B (Standard)": {
            "baseline_price": 15000.0,
            "current_price": 15000.0,
            "capacity": 700.0,
            "distance_km": 40.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
        "Market C (Low)": {
            "baseline_price": 10000.0,
            "current_price": 10000.0,
            "capacity": 500.0,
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
    scenarios = ["StatusQuo", "HerdingApp", "Baseline", "StandardFW", "Intervention", "SocialOptimum"]
    seeds = [42, 43, 44, 45, 46]

    res = _run_mesa_suite(
        scenarios=scenarios,
        seeds=seeds,
        num_agents=1000,
        days=30,
        mandi_configs=regional_mandis,
        catchment_weights=catchment,
        local_distance_km=None,
        misspecification=None,
        fw_max_iter=200,
    )

    print("\nRegional Surplus Catchment Mode (1,000 farmers, 10%/25%/65% A/B/C, ~3,000t vs 2,200t cap, 30d x 5 seeds):")
    for sc in scenarios:
        r = res[sc]
        print(
            f"  * {sc:14s} | PDI: {r['pdi_mean']:.4f} +/- {r['pdi_std']:.4f} | "
            f"Avg Profit: INR {r['profit_mean']:9.2f} +/- {r['profit_std']:6.2f} | "
            f"Welfare: INR {r['welfare_mean']:11.2f}"
        )

    poa_mesa = res["SocialOptimum"]["welfare_mean"] / max(1e-9, res["Intervention"]["welfare_mean"])
    print(f"\nEmpirical Mesa Price of Anarchy (SocialOptimum / Wardrop UE): {poa_mesa:.4f}")
    return {"regional_catchment_baselines": res, "mesa_price_of_anarchy": round(poa_mesa, 4)}


def run_experiment_4_non_circular_misspecification():
    """
    Experiment 4: Non-Circular Simulation Under Simulator-Planner Misspecification.
    Separates True Real-World clearing parameters from Planner's imperfect estimates.
    """
    print("\n" + "=" * 78)
    print("  EXPERIMENT 4: NON-CIRCULAR VALIDATION UNDER MODEL MISSPECIFICATION (5 SEEDS)")
    print("=" * 78)

    regional_mandis = {
        "Market A (Premium)": {
            "baseline_price": 25000.0,
            "current_price": 25000.0,
            "capacity": 1000.0,
            "distance_km": 120.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
        "Market B (Standard)": {
            "baseline_price": 15000.0,
            "current_price": 15000.0,
            "capacity": 700.0,
            "distance_km": 40.0,
            "arriving_volume": 0.0,
            "downside_risk": 0.0,
        },
        "Market C (Low)": {
            "baseline_price": 10000.0,
            "current_price": 10000.0,
            "capacity": 500.0,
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
    regimes = {
        "Oracle (Zero Mismatch)": None,
        "Low Misspecification": {
            "capacity_shock_std": 0.08,
            "elasticity_mandi_std": 0.06,
            "elasticity_daily_std": 0.03,
            "price_shock_std": 0.05,
            "price_obs_noise_std": 0.04,
            "spoilage_noise_std": 0.0001,
        },
        "Moderate Misspecification": {
            "capacity_shock_std": 0.15,
            "elasticity_mandi_std": 0.12,
            "elasticity_daily_std": 0.06,
            "price_shock_std": 0.10,
            "price_obs_noise_std": 0.08,
            "spoilage_noise_std": 0.00025,
        },
        "Severe Misspecification": {
            "capacity_shock_std": 0.25,
            "elasticity_mandi_std": 0.20,
            "elasticity_daily_std": 0.10,
            "price_shock_std": 0.15,
            "price_obs_noise_std": 0.12,
            "spoilage_noise_std": 0.0004,
        },
    }
    scenarios = ["StatusQuo", "HerdingApp", "Intervention", "SocialOptimum"]
    seeds = [42, 43, 44, 45, 46]

    sweep_out = {}
    for reg_name, misspec in regimes.items():
        print(f"\n--- {reg_name} ---")
        reg_res = _run_mesa_suite(
            scenarios=scenarios,
            seeds=seeds,
            num_agents=1000,
            days=30,
            mandi_configs=regional_mandis,
            catchment_weights=catchment,
            local_distance_km=None,
            misspecification=misspec,
            fw_max_iter=200,
        )
        sq_prof = reg_res["StatusQuo"]["profit_mean"]
        ue_prof = reg_res["Intervention"]["profit_mean"]
        sq_pdi = reg_res["StatusQuo"]["pdi_mean"]
        ue_pdi = reg_res["Intervention"]["pdi_mean"]
        gain_vs_sq = ((ue_prof - sq_prof) / max(1.0, abs(sq_prof))) * 100.0
        pdi_drop_vs_sq = ((sq_pdi - ue_pdi) / max(1e-9, sq_pdi)) * 100.0
        reg_res["ue_profit_gain_vs_status_quo_pct"] = round(gain_vs_sq, 2)
        reg_res["ue_pdi_reduction_vs_status_quo_pct"] = round(pdi_drop_vs_sq, 2)
        sweep_out[reg_name] = reg_res

        for sc in scenarios:
            r = reg_res[sc]
            print(
                f"  * {sc:14s} | PDI: {r['pdi_mean']:.4f} +/- {r['pdi_std']:.4f} | "
                f"Avg Profit: INR {r['profit_mean']:9.2f} +/- {r['profit_std']:6.2f}"
            )
        print(f"  => Wardrop UE vs StatusQuo: Profit {gain_vs_sq:+.2f}%, PDI {pdi_drop_vs_sq:+.2f}% reduction")

    return sweep_out


def main():
    t_start = time.perf_counter()
    out_dir = os.path.join(BASE_DIR, "data", "processed", "phase6b")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "phase6b_benchmark_results.json")

    exp1 = run_experiment_1_closed_loop_real_data()
    exp2 = run_experiment_2_convergence_and_poa()
    exp3 = run_experiment_3_mesa_baselines()
    exp4 = run_experiment_4_non_circular_misspecification()

    payload = {
        "experiment_1_closed_loop_coupling": exp1,
        "experiment_2_convergence_and_poa": exp2,
        "experiment_3_mesa_baselines": exp3,
        "experiment_4_non_circular_misspecification": exp4,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 78)
    print(f"PHASE 6B BENCHMARK COMPLETE in {payload['total_runtime_seconds']:.2f}s")
    print(f"Saved JSON report to: {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
