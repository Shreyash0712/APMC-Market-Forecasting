"""
File: scripts/benchmark_v3_xai_and_closed_loop.py
Role: Phase 7.4A ST_GNN v3 XAI Fidelity & 4-Crop Closed-Loop Routing Benchmark
Description: Runs two core Phase 7.4A empirical proofs on the frozen ST_GNN v3 checkpoints
(leaving all v1/v2 and Phase 6 artifacts untouched):
  1. Decomposed XAI Fidelity (Fidelity+ temporal-only, spatial top-3 edges, spatial all
     non-self edges, combined, and sufficiency Fidelity-) across 45 state-diverse active
     Test A Tomato nodes via STGNNExplainer.
  2. Closed-Loop ST_GNN v3 -> Pairwise Frank-Wolfe routing benchmark across ALL 4 crops
     (Tomato, Onion, Potato, Green Chilli) on real held-out episodes in BOTH Test A
     (Nov 2025-May 2026) and Test B Live (Jun-Dec 2026, price-only data.gov.in!).
     Uses strict train-split (2021-2024) median capacities & regime shifts (zero leakage).
     Compares: Naive Greedy Herding vs Static PFW vs Uncalibrated v3+PFW vs Calibrated v3+PFW.
Exports: data/processed/phase7/v3_xai_and_closed_loop.json
Dependencies: torch, numpy, pandas, scikit-learn, src/data/apmc_dataset_v3.py,
src/models/st_gnn.py, src/models/calibration.py, src/explainability/graph_explainer.py,
src/routing/forecast_coupling.py, src/routing/frank_wolfe.py, src/routing/payoff_functions.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import haversine_distances

from src.data.apmc_dataset import IGNORE_INDEX
from src.data.apmc_dataset_v3 import APMCDatasetV3, prepare_v3_matrices
from src.explainability.graph_explainer import STGNNExplainer
from src.models.calibration import apply_calibration
from src.models.st_gnn import ST_GNN
from src.routing.forecast_coupling import ClosedLoopForecastCoupler
from src.routing.frank_wolfe import compute_wardrop_equilibrium
from src.routing.payoff_functions import (
    calculate_transport_cost,
    compute_spoilage_factor,
    inverse_demand_vectorized,
)
from src.routing.router import DEFAULT_STATE_FEES

CROPS = (
    ("Tomato", ""),
    ("Onion", "_onion"),
    ("Potato", "_potato"),
    ("Green Chilli", "_green_chilli"),
)
EARTH_RADIUS_KM = 6371.0088


def _load_v3_model(crop_slug: str, n_nodes: int) -> tuple[ST_GNN, dict]:
    meta = json.loads((BASE_DIR / "data" / "processed" / f"st_gnn_v3{crop_slug}_meta.json").read_text(encoding="utf-8"))
    model = ST_GNN(
        num_nodes=n_nodes,
        in_channels=int(meta["in_channels"]),
        hidden_channels=int(meta["hidden_channels"]),
        out_channels=int(meta["out_channels"]),
        seq_len=int(meta["seq_len"]),
        heads=int(meta["heads"]),
    )
    w_path = BASE_DIR / "data" / "processed" / f"st_gnn_weights_v3{crop_slug}.pt"
    model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, meta


def _fit_train_shifts(panel: dict, train_end_date: str = "2024-12-31", horizon: int = 7) -> tuple[float, float, float]:
    """Empirical train-split median 7-day relative price shifts (zero test leakage)."""
    mask = panel["dates"] <= pd.Timestamp(train_end_date)
    p = panel["raw_price"][mask]
    obs = panel["price_obs"][mask]
    sma = pd.DataFrame(p).rolling(14, min_periods=3).mean().to_numpy(dtype=np.float64)
    buckets: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for t in range(len(p) - horizon):
        valid = obs[t + horizon] & (~np.isnan(p[t + horizon])) & (p[t + horizon] > 0) & (~np.isnan(sma[t])) & (sma[t] > 0)
        if not np.any(valid):
            continue
        rel = (p[t + horizon, valid] - sma[t, valid]) / sma[t, valid]
        buckets[0].extend(rel[(rel > -0.20) & (rel < 0.20)].tolist())
        buckets[1].extend(rel[rel <= -0.20].tolist())
        buckets[2].extend(rel[rel >= 0.20].tolist())
    return tuple(round(float(np.median(buckets[c])), 4) for c in (0, 1, 2))


def run_xai_fidelity_v3(graph: dict, dist_km: np.ndarray, panel_tomato: dict) -> dict:
    """Decomposed Fidelity+ / Fidelity- across 45 state-diverse active Test A Tomato nodes."""
    print("=== [1/2] Running ST_GNN v3 Decomposed XAI Fidelity (45 active nodes) ===", flush=True)
    n_nodes = int(graph["num_nodes"])
    ei, ew = graph["edge_index"], graph["edge_weight"]
    node_meta = graph["node_meta"]
    model, meta = _load_v3_model("", n_nodes)
    explainer = STGNNExplainer(model, graph["node_mapping"], dist_matrix_km=dist_km)
    cal = meta["calibration"]

    test_ds = APMCDatasetV3(panel_tomato, start_date="2025-11-03", end_date="2026-05-31", norm_stats=meta["train_norm_stats"])
    # Pick mid-test window with strong active market count
    x_win, y_win = test_ds[len(test_ds) // 2]
    active_nodes = [
        i for i in range(n_nodes)
        if float(x_win[i, -1, 2].item()) > 0.5 and int(y_win[i].item()) != IGNORE_INDEX
    ]
    # Pick up to 45 state-diverse nodes (round-robin by state)
    by_state: dict[str, list[int]] = {}
    for i in active_nodes:
        by_state.setdefault(node_meta[i]["canonical_state"], []).append(i)
    selected: list[int] = []
    round_idx = 0
    states_sorted = sorted(by_state.keys())
    while len(selected) < 45 and any(round_idx < len(by_state[s]) for s in states_sorted):
        for s in states_sorted:
            if round_idx < len(by_state[s]) and len(selected) < 45:
                selected.append(by_state[s][round_idx])
        round_idx += 1

    # Neutral per-channel mean baseline across active window
    x_b1 = x_win.unsqueeze(0)
    mean_baseline = x_win.mean(dim=(0, 1))  # [7]

    src_np, dst_np = ei[0].numpy(), ei[1].numpy()
    fid_temp, fid_temp_all14, fid_sp3, fid_sp_all, fid_comb, fid_suff = [], [], [], [], [], []
    fid_temp_uncal, fid_sp3_uncal, fid_sp_all_uncal, fid_comb_uncal, fid_suff_uncal = [], [], [], [], []
    cls_counts = {"Stable": 0, "Crash": 0, "Spike": 0}
    fid_temp_by_cls: dict[str, list[float]] = {"Stable": [], "Crash": [], "Spike": []}
    fid_sp_all_by_cls: dict[str, list[float]] = {"Stable": [], "Crash": [], "Spike": []}

    def _prob_pair(x_t, ei_t, ew_t, node_idx, cls_idx) -> tuple[float, float]:
        with torch.no_grad():
            z = model(x_t, ei_t, ew_t)[0, node_idx].numpy()
        p_cal = apply_calibration(z[None, :], cal["temp_bias_T"], cal["temp_bias_b"])[0]
        p_raw = torch.softmax(torch.tensor(z, dtype=torch.float32), dim=-1).numpy()
        return float(p_cal[cls_idx]), float(p_raw[cls_idx])

    for n_idx in selected:
        exp = explainer.explain_node(x_b1, ei, ew, target_node_idx=n_idx, top_k_neighbors=3)
        cls_map = {"Stable": 0, "Crash": 1, "Spike": 2}
        pred_lbl = exp["predicted_class"]
        cls_counts[pred_lbl] += 1
        target_cls = cls_map[pred_lbl]
        p_orig_c, p_orig_u = _prob_pair(x_b1, ei, ew, n_idx, target_cls)

        salient_lags = [d["day_lag"] for d in exp["most_salient_days"]]
        top_nbr_ids = {graph["node_mapping"][nb["mandi"]] for nb in exp["top_influential_neighbors"]}

        # A. Temporal-only masking (top-3 salient days -> mean baseline)
        x_temp = x_b1.clone()
        for lag in salient_lags:
            t_pos = 14 + lag
            if 0 <= t_pos < 14:
                x_temp[0, n_idx, t_pos, :] = mean_baseline
        pc, pu = _prob_pair(x_temp, ei, ew, n_idx, target_cls)
        fid_temp.append(p_orig_c - pc)
        fid_temp_uncal.append(p_orig_u - pu)
        fid_temp_by_cls[pred_lbl].append(p_orig_c - pc)

        # A2. Mask ALL 14 days of target node to mean baseline (diagnostic: total own-history effect)
        x_all14 = x_b1.clone()
        x_all14[0, n_idx, :, :] = mean_baseline.view(1, 7)
        pc_all14, _ = _prob_pair(x_all14, ei, ew, n_idx, target_cls)
        fid_temp_all14.append(p_orig_c - pc_all14)

        # B. Spatial top-3 neighbor removal
        keep_top3 = ~((dst_np == n_idx) & np.isin(src_np, list(top_nbr_ids)))
        pc, pu = _prob_pair(x_b1, ei[:, keep_top3], ew[keep_top3], n_idx, target_cls)
        fid_sp3.append(p_orig_c - pc)
        fid_sp3_uncal.append(p_orig_u - pu)

        # C. Spatial all non-self neighbor removal
        keep_self = ~((dst_np == n_idx) & (src_np != n_idx))
        pc, pu = _prob_pair(x_b1, ei[:, keep_self], ew[keep_self], n_idx, target_cls)
        fid_sp_all.append(p_orig_c - pc)
        fid_sp_all_uncal.append(p_orig_u - pu)
        fid_sp_all_by_cls[pred_lbl].append(p_orig_c - pc)

        # D. Combined (mask top-3 salient days AND remove top-3 neighbors)
        pc, pu = _prob_pair(x_temp, ei[:, keep_top3], ew[keep_top3], n_idx, target_cls)
        fid_comb.append(p_orig_c - pc)
        fid_comb_uncal.append(p_orig_u - pu)

        # E. Sufficiency (Fidelity-): keep ONLY top-3 salient days + top-3 neighbors + self-loop
        x_suff = mean_baseline.view(1, 1, 1, 7).expand_as(x_b1).clone()
        for lag in salient_lags:
            t_pos = 14 + lag
            if 0 <= t_pos < 14:
                x_suff[0, n_idx, t_pos, :] = x_b1[0, n_idx, t_pos, :]
        for nid in top_nbr_ids:
            x_suff[0, nid, :, :] = x_b1[0, nid, :, :]
        keep_suff = (dst_np != n_idx) | (src_np == n_idx) | np.isin(src_np, list(top_nbr_ids))
        pc, pu = _prob_pair(x_suff, ei[:, keep_suff], ew[keep_suff], n_idx, target_cls)
        fid_suff.append(abs(p_orig_c - pc))
        fid_suff_uncal.append(abs(p_orig_u - pu))

    res = {
        "nodes_evaluated": len(selected),
        "states_represented": len({node_meta[i]["canonical_state"] for i in selected}),
        "predicted_class_counts_uncal": cls_counts,
        "fidelity_plus_combined": round(float(np.mean(fid_comb)), 4),
        "fidelity_plus_temporal_top3": round(float(np.mean(fid_temp)), 4),
        "fidelity_plus_temporal_top3_abs": round(float(np.mean(np.abs(fid_temp))), 4),
        "fidelity_plus_temporal_all14": round(float(np.mean(fid_temp_all14)), 4),
        "fidelity_plus_spatial_top3": round(float(np.mean(fid_sp3)), 4),
        "fidelity_plus_spatial_all_nbrs": round(float(np.mean(fid_sp_all)), 4),
        "fidelity_plus_spatial_all_nbrs_abs": round(float(np.mean(np.abs(fid_sp_all))), 4),
        "fidelity_minus_sufficiency": round(float(np.mean(fid_suff)), 4),
        "uncalibrated": {
            "fidelity_plus_combined": round(float(np.mean(fid_comb_uncal)), 4),
            "fidelity_plus_temporal_top3": round(float(np.mean(fid_temp_uncal)), 4),
            "fidelity_plus_spatial_top3": round(float(np.mean(fid_sp3_uncal)), 4),
            "fidelity_plus_spatial_all_nbrs": round(float(np.mean(fid_sp_all_uncal)), 4),
            "fidelity_minus_sufficiency": round(float(np.mean(fid_suff_uncal)), 4),
        },
        "by_predicted_class_cal": {
            c: {
                "count": len(fid_temp_by_cls[c]),
                "temporal_top3": round(float(np.mean(fid_temp_by_cls[c])), 4) if fid_temp_by_cls[c] else None,
                "spatial_all_nbrs": round(float(np.mean(fid_sp_all_by_cls[c])), 4) if fid_sp_all_by_cls[c] else None,
            }
            for c in ("Stable", "Crash", "Spike")
        },
        "comparison_v2_phase6a": {"combined_fid_plus": 0.0977, "temporal_top3": 0.0830, "spatial_top3": 0.0124, "spatial_all": 0.0012, "fid_minus": 0.0272},
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def _build_clusters(node_meta: list[dict], dist_km: np.ndarray) -> list[dict]:
    """Builds non-trivial regional hub clusters (origin + up to 5 nearby destinations <= 250 km)."""
    by_state: dict[str, list[int]] = {}
    for i, m in enumerate(node_meta):
        if m.get("coord_precision") in ("yard", "town"):
            by_state.setdefault(m["canonical_state"], []).append(i)
    clusters = []
    # Pick well-populated agricultural states for diverse regional routing
    target_states = ["Maharashtra", "Karnataka", "Gujarat", "Madhya Pradesh", "Uttar Pradesh", "Andhra Pradesh", "Telangana", "Rajasthan"]
    for st in target_states:
        idxs = by_state.get(st, [])
        if len(idxs) < 5:
            continue
        # Select top-3 spatially central hubs per state
        sub_d = dist_km[np.ix_(idxs, idxs)]
        nbr_counts = (sub_d <= 250.0).sum(axis=1)
        hub_order = np.argsort(nbr_counts)[::-1]
        picked_origins: list[int] = []
        for h_pos in hub_order:
            origin = idxs[int(h_pos)]
            if any(dist_km[origin, po] < 80.0 for po in picked_origins):
                continue
            cands = [j for j in idxs if j != origin and dist_km[origin, j] <= 250.0]
            if len(cands) >= 4:
                clusters.append({"state": st, "origin": origin, "candidates": cands})
                picked_origins.append(origin)
            if len(picked_origins) >= 2:
                break
    return clusters


def _eval_alloc(
    alloc_frac: np.ndarray,
    true_p_t7_inr_t: np.ndarray,
    dists: np.ndarray,
    caps: np.ndarray,
    total_vol: float,
    fee_rate: float,
    true_labels: np.ndarray,
) -> tuple[float, float, float, float]:
    vols = alloc_frac * total_vol
    clearing = inverse_demand_vectorized(true_p_t7_inr_t, vols, caps)
    spoil = compute_spoilage_factor(dists)
    freight = calculate_transport_cost(dists, volume_tonnes=1.0)
    unit_payoff = clearing * spoil * (1.0 - fee_rate) - freight
    net_profit = float(np.sum(vols * unit_payoff) / max(1e-9, total_vol))
    crash_exp = float(np.sum(alloc_frac[true_labels == 1]))
    spike_cap = float(np.sum(alloc_frac[true_labels == 2]))
    pdi = float(np.std(clearing) / max(1e-9, float(np.mean(clearing))))
    return net_profit, crash_exp, spike_cap, pdi


def run_closed_loop_v3(graph: dict, dist_km: np.ndarray) -> dict:
    """Evaluates closed-loop ST_GNN v3 -> Pairwise Frank-Wolfe across all 4 crops x Test A & Live Test B."""
    print("\n=== [2/2] Running Closed-Loop ST_GNN v3 -> Pairwise Frank-Wolfe (4 Crops) ===", flush=True)
    n_nodes = int(graph["num_nodes"])
    ei, ew = graph["edge_index"], graph["edge_weight"]
    node_meta = graph["node_meta"]
    clusters = _build_clusters(node_meta, dist_km)
    print(f"Regional hub clusters: {len(clusters)} across {len({c['state'] for c in clusters})} states", flush=True)

    summary = {}
    for crop, slug in CROPS:
        panel = prepare_v3_matrices(BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt", crop, prefer_db=False)
        model, meta = _load_v3_model(slug, n_nodes)
        cal = meta["calibration"]
        shifts = _fit_train_shifts(panel, train_end_date="2024-12-31", horizon=7)

        # Strict train-only median capacity priors (2021-2024) — zero test leakage!
        tr_mask = panel["dates"] <= pd.Timestamp("2024-12-31")
        tr_vol = np.where(panel["vol_obs"][tr_mask] & (panel["raw_volume"][tr_mask] > 0), panel["raw_volume"][tr_mask], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cap_prior = np.nanmedian(tr_vol, axis=0)
        cap_prior = np.where(np.isnan(cap_prior) | (cap_prior < 5.0), 40.0, cap_prior)

        coupler = ClosedLoopForecastCoupler(
            calibration_temperature=cal["temp_bias_T"],
            calibration_bias=cal["temp_bias_b"],
            regime_shifts=shifts,
            cvar_weight=0.35,
        )

        # Causal 14-day SMA matching APMCDatasetV3 target denominator (strictly past/current!)
        sma_all = pd.DataFrame(panel["raw_price"]).rolling(window=14, min_periods=3).mean().to_numpy(dtype=np.float64)

        crop_res = {"train_regime_shifts": list(shifts), "splits": {}}
        for split_label, d_start, d_end in (
            ("test_a_full", "2025-11-03", "2026-05-31"),
            ("test_b_live", "2026-06-08", "2026-12-17"),
        ):
            ds = APMCDatasetV3(panel, start_date=d_start, end_date=d_end, norm_stats=meta["train_norm_stats"])
            # Evaluate every 5th day for broad seasonal coverage with crisp runtime
            day_idxs = list(range(0, len(ds), 5))
            date_mask = (panel["dates"] >= pd.Timestamp(d_start)) & (panel["dates"] <= pd.Timestamp(d_end))
            raw_p_slice = panel["raw_price"][date_mask]
            raw_obs_slice = panel["price_obs"][date_mask]
            sma_slice = sma_all[date_mask]

            load_results = {}
            for load_factor in (0.65, 1.05):
                pol_keys = ("herding_spot", "static_pfw_spot", "static_pfw_sma", "uncal_v3_pfw", "cal_v3_pfw")
                rec = {k: {"profit": [], "crash": [], "spike": [], "pdi": []} for k in pol_keys}
                inf_times_ms, fw_times_ms = [], []
                episodes = 0

                for di in day_idxs:
                    x_win, y_win = ds[di]
                    t_now = di + 13
                    t_fut = t_now + 7
                    if t_fut >= len(raw_p_slice):
                        continue

                    t0 = time.perf_counter()
                    with torch.no_grad():
                        logits_all = model(x_win.unsqueeze(0), ei, ew)[0].numpy()
                    inf_times_ms.append((time.perf_counter() - t0) * 1000.0)

                    for cl in clusters:
                        # Pick up to 5 candidates observed today (price + valid SMA) and t+7 (realized price + valid label)
                        valid_c = [
                            j for j in cl["candidates"]
                            if raw_obs_slice[t_now, j]
                            and raw_obs_slice[t_fut, j]
                            and (not np.isnan(sma_slice[t_now, j]))
                            and sma_slice[t_now, j] > 0
                            and int(y_win[j].item()) != IGNORE_INDEX
                        ]
                        if len(valid_c) < 4:
                            continue
                        valid_c = valid_c[:5]
                        origin = cl["origin"]
                        dists = np.maximum(5.0, dist_km[origin, valid_c])
                        # Prices in INR/tonne (= INR/quintal * 10)
                        p_now = raw_p_slice[t_now, valid_c].astype(np.float64) * 10.0
                        ref_sma = sma_slice[t_now, valid_c].astype(np.float64) * 10.0
                        p_fut = raw_p_slice[t_fut, valid_c].astype(np.float64) * 10.0
                        y_true = np.array([int(y_win[j].item()) for j in valid_c], dtype=np.int64)
                        caps = cap_prior[valid_c].astype(np.float64)
                        total_vol = float(load_factor * np.sum(caps))
                        fee = DEFAULT_STATE_FEES.get(cl["state"], DEFAULT_STATE_FEES["DEFAULT"])
                        names = [node_meta[j]["canonical_market_name"] for j in valid_c]
                        z_sub = logits_all[valid_c]

                        # 1. Naive Greedy Herding: 100% into highest current spot quote
                        h_alloc = np.zeros(len(valid_c), dtype=np.float64)
                        h_alloc[int(np.argmax(p_now))] = 1.0

                        # 2a. Static PFW on spot price
                        s_spot_alloc = compute_wardrop_equilibrium(
                            predicted_prices=p_now,
                            distances=dists,
                            total_village_volume=total_vol,
                            baseline_capacities=caps,
                            apmc_fee_rate=fee,
                        )

                        # 2b. Static PFW on SMA_14 (matches Phase 6B & v3 forecast reference)
                        t_fw = time.perf_counter()
                        s_sma_alloc = compute_wardrop_equilibrium(
                            predicted_prices=ref_sma,
                            distances=dists,
                            total_village_volume=total_vol,
                            baseline_capacities=caps,
                            apmc_fee_rate=fee,
                        )
                        fw_times_ms.append((time.perf_counter() - t_fw) * 1000.0)

                        # 3. Uncalibrated ST_GNN v3 + PFW (coupled to SMA_14 target base!)
                        c_uncal = coupler.couple(ref_sma, mandi_names=names, forecast_logits=z_sub, use_calibration=False)
                        u_alloc = compute_wardrop_equilibrium(
                            predicted_prices=c_uncal.expected_base_prices,
                            distances=dists,
                            total_village_volume=total_vol,
                            baseline_capacities=caps,
                            apmc_fee_rate=fee,
                            risk_penalties=c_uncal.risk_penalties,
                        )

                        # 4. Calibrated (T+b) ST_GNN v3 + PFW (coupled to SMA_14 target base!)
                        c_cal = coupler.couple(ref_sma, mandi_names=names, forecast_logits=z_sub, use_calibration=True)
                        cal_alloc = compute_wardrop_equilibrium(
                            predicted_prices=c_cal.expected_base_prices,
                            distances=dists,
                            total_village_volume=total_vol,
                            baseline_capacities=caps,
                            apmc_fee_rate=fee,
                            risk_penalties=c_cal.risk_penalties,
                        )

                        for pol_k, alloc in (
                            ("herding_spot", h_alloc),
                            ("static_pfw_spot", s_spot_alloc),
                            ("static_pfw_sma", s_sma_alloc),
                            ("uncal_v3_pfw", u_alloc),
                            ("cal_v3_pfw", cal_alloc),
                        ):
                            pr, cr, sp, pd_v = _eval_alloc(alloc, p_fut, dists, caps, total_vol, fee, y_true)
                            rec[pol_k]["profit"].append(pr)
                            rec[pol_k]["crash"].append(cr)
                            rec[pol_k]["spike"].append(sp)
                            rec[pol_k]["pdi"].append(pd_v)
                        episodes += 1

                lf_out = {
                    "load_factor": load_factor,
                    "episodes": episodes,
                    "mean_stgnn_ms": round(float(np.mean(inf_times_ms)), 2) if inf_times_ms else 0.0,
                    "mean_pfw_ms": round(float(np.mean(fw_times_ms)), 2) if fw_times_ms else 0.0,
                    "policies": {
                        k: {
                            "mean_profit_inr_t": round(float(np.mean(v["profit"])), 2),
                            "crash_exposure_pct": round(100.0 * float(np.mean(v["crash"])), 2),
                            "spike_capture_pct": round(100.0 * float(np.mean(v["spike"])), 2),
                            "mean_pdi": round(float(np.mean(v["pdi"])), 4),
                        }
                        for k, v in rec.items()
                        if v["profit"]
                    },
                }
                if episodes > 0:
                    pol = lf_out["policies"]
                    lf_out["delta_cal_vs_herding_inr_t"] = round(pol["cal_v3_pfw"]["mean_profit_inr_t"] - pol["herding_spot"]["mean_profit_inr_t"], 2)
                    lf_out["delta_cal_vs_static_sma_inr_t"] = round(pol["cal_v3_pfw"]["mean_profit_inr_t"] - pol["static_pfw_sma"]["mean_profit_inr_t"], 2)
                    lf_out["delta_cal_vs_static_spot_inr_t"] = round(pol["cal_v3_pfw"]["mean_profit_inr_t"] - pol["static_pfw_spot"]["mean_profit_inr_t"], 2)
                    lf_out["delta_cal_vs_uncal_inr_t"] = round(pol["cal_v3_pfw"]["mean_profit_inr_t"] - pol["uncal_v3_pfw"]["mean_profit_inr_t"], 2)
                load_results[f"lf_{load_factor:.2f}"] = lf_out
                if episodes > 0:
                    pol = lf_out["policies"]
                    print(
                        f"  [{crop:12s} | {split_label:11s} | LF={load_factor:.2f}] ep={episodes:3d} | "
                        f"Herd={pol['herding_spot']['mean_profit_inr_t']:8.1f} | "
                        f"StSpot={pol['static_pfw_spot']['mean_profit_inr_t']:8.1f} | "
                        f"StSMA={pol['static_pfw_sma']['mean_profit_inr_t']:8.1f} | "
                        f"Uncal={pol['uncal_v3_pfw']['mean_profit_inr_t']:8.1f} | "
                        f"CalV3={pol['cal_v3_pfw']['mean_profit_inr_t']:8.1f} | "
                        f"ΔStSMA={lf_out['delta_cal_vs_static_sma_inr_t']:+7.1f} ΔStSpot={lf_out['delta_cal_vs_static_spot_inr_t']:+7.1f} | "
                        f"Cr:{pol['herding_spot']['crash_exposure_pct']:.1f}%->{pol['cal_v3_pfw']['crash_exposure_pct']:.1f}% | "
                        f"lat={lf_out['mean_stgnn_ms']}+{lf_out['mean_pfw_ms']:.2f}ms",
                        flush=True,
                    )
            crop_res["splits"][split_label] = load_results
        summary[crop] = crop_res
    return summary


def main() -> None:
    torch.set_num_threads(8)
    graph_path = BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt"
    graph = torch.load(graph_path, weights_only=False)
    coords_rad = np.radians(np.column_stack([graph["lat"].numpy(), graph["lon"].numpy()]))
    dist_km = haversine_distances(coords_rad) * EARTH_RADIUS_KM

    panel_tomato = prepare_v3_matrices(graph_path, "Tomato", prefer_db=False)
    xai = run_xai_fidelity_v3(graph, dist_km, panel_tomato)
    closed_loop = run_closed_loop_v3(graph, dist_km)

    out_path = BASE_DIR / "data" / "processed" / "phase7" / "v3_xai_and_closed_loop.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"xai_fidelity_tomato_v3": xai, "closed_loop_4crop_v3": closed_loop}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path.relative_to(BASE_DIR)}", flush=True)


if __name__ == "__main__":
    main()
