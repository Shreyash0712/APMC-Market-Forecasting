"""
File: scripts/test_st_gnn_v3.py
Role: Phase 7.3B Verification Suite & Validation-Derived Alert Thresholds for ST_GNN v3
Description: Runs automated sanity, invariance, modality-dropout, and live-inference checks
across all 4 trained ST_GNN v3 checkpoints (Tomato, Onion, Potato, Green Chilli) and
market_spatial_graph_v3.pt:
  1. Graph hygiene invariants (1,466 nodes, 100% self-loops W_ii==1, 0 NaN/Inf, 100% polygon-valid)
  2. Finite-logit & B=1/B=2 batch-equivariance parity (< 1e-5) for every crop checkpoint
  3. Volume Modality Dropout behavioral stability (probabilities remain finite, sum to 1)
  4. Real live 2026-12-04 -> 2026-12-17 inference smoke test + latency + top-3 high-risk Tomato mandis
  5. Validation-fit PR-curve alert thresholds (best-F1 & precision>=0.40) for Phase 7.4 FastAPI
Exports: data/processed/phase7/st_gnn_v3_verification.json
Dependencies: torch, numpy, pandas, scikit-learn, src/models/st_gnn.py,
src/models/calibration.py, src/data/apmc_dataset_v3.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
from sklearn.metrics import precision_recall_curve

from src.data.apmc_dataset import IGNORE_INDEX
from src.data.apmc_dataset_v3 import APMCDatasetV3, prepare_v3_matrices
from src.models.calibration import apply_calibration
from src.models.st_gnn import ST_GNN

CROPS = (
    ("Tomato", ""),
    ("Onion", "_onion"),
    ("Potato", "_potato"),
    ("Green Chilli", "_green_chilli"),
)


def _best_pr_thresholds(y_true: np.ndarray, probs: np.ndarray, target_class: int) -> dict:
    """Finds optimal F1 and precision>=0.40 thresholds strictly on Validation split."""
    valid = y_true != IGNORE_INDEX
    yb = (y_true[valid] == target_class).astype(int)
    pb = probs[valid, target_class]
    prec, rec, thr = precision_recall_curve(yb, pb)
    # align thr length with prec[:-1], rec[:-1]
    p_t, r_t = prec[:-1], rec[:-1]
    f1 = np.where((p_t + r_t) > 1e-12, 2.0 * p_t * r_t / (p_t + r_t), 0.0)
    best_i = int(np.argmax(f1))
    out = {
        "best_f1_threshold": round(float(thr[best_i]), 4),
        "best_f1": round(float(f1[best_i]), 4),
        "precision_at_best_f1": round(float(p_t[best_i]), 4),
        "recall_at_best_f1": round(float(r_t[best_i]), 4),
    }
    hi = np.where(p_t >= 0.40)[0]
    if len(hi):
        hi_i = int(hi[np.argmax(r_t[hi])])
        out["prec40_threshold"] = round(float(thr[hi_i]), 4)
        out["prec40_recall"] = round(float(r_t[hi_i]), 4)
    else:
        out["prec40_threshold"] = None
        out["prec40_recall"] = 0.0
    return out


def main() -> None:
    torch.set_num_threads(8)
    graph_path = BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt"
    g = torch.load(graph_path, weights_only=False)
    n_nodes = int(g["num_nodes"])
    ei, ew = g["edge_index"], g["edge_weight"]
    node_meta = g["node_meta"]

    # 1. Graph Hygiene Assertions
    assert n_nodes == 1466, f"Expected 1466 nodes, got {n_nodes}"
    assert torch.isfinite(ew).all(), "Non-finite edge weights found!"
    assert (ew > 0).all() and (ew <= 1.0001).all(), "Edge weights out of (0, 1]!"
    self_mask = ei[0] == ei[1]
    assert int(self_mask.sum().item()) == n_nodes, "Missing explicit self-loops!"
    assert torch.allclose(ew[self_mask], torch.ones(n_nodes), atol=1e-6), "Self-loop weights != 1.0!"
    poly_valid = sum(1 for m in node_meta if m.get("polygon_validated"))
    assert poly_valid == n_nodes, f"Only {poly_valid}/{n_nodes} polygon-validated!"
    print(f"[PASS] Graph hygiene: {n_nodes} nodes, {ei.size(1)} edges, 100% self-loops=1.0, 100% polygon-valid", flush=True)

    report = {
        "graph_check": {
            "passed": True,
            "num_nodes": n_nodes,
            "num_edges": int(ei.size(1)),
            "polygon_validated": poly_valid,
        },
        "crops": {},
    }

    for crop, slug in CROPS:
        meta_path = BASE_DIR / "data" / "processed" / f"st_gnn_v3{slug}_meta.json"
        w_path = BASE_DIR / "data" / "processed" / f"st_gnn_weights_v3{slug}.pt"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model = ST_GNN(
            num_nodes=n_nodes,
            in_channels=int(meta["in_channels"]),
            hidden_channels=int(meta["hidden_channels"]),
            out_channels=int(meta["out_channels"]),
            seq_len=int(meta["seq_len"]),
            heads=int(meta["heads"]),
        )
        model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
        model.eval()

        # 2. B=1 / B=2 batch-equivariance & finite-output check
        torch.manual_seed(123)
        x1 = torch.randn(1, n_nodes, 14, 7)
        x2 = torch.cat([x1, torch.randn(1, n_nodes, 14, 7)], dim=0)
        with torch.no_grad():
            y1 = model(x1, ei, ew)
            y2 = model(x2, ei, ew)
        assert torch.isfinite(y1).all() and torch.isfinite(y2).all(), f"{crop}: non-finite logits!"
        eq_delta = float(torch.max(torch.abs(y1[0] - y2[0])).item())
        assert eq_delta < 1e-5, f"{crop}: equivariance delta {eq_delta} >= 1e-5!"

        # 3. Modality-dropout probability simplex check
        x_drop = x1.clone()
        x_drop[:, :, :, 1] = 0.0
        x_drop[:, :, :, 3] = 0.0
        with torch.no_grad():
            z_full = model(x1, ei, ew)[0].numpy()
            z_drop = model(x_drop, ei, ew)[0].numpy()
        cal = meta["calibration"]
        p_full = apply_calibration(z_full, cal["temp_bias_T"], cal["temp_bias_b"])
        p_drop = apply_calibration(z_drop, cal["temp_bias_T"], cal["temp_bias_b"])
        assert np.isfinite(p_drop).all()
        assert float(np.max(np.abs(p_drop.sum(axis=-1) - 1.0))) < 1e-5
        drop_mad = float(np.mean(np.abs(p_full - p_drop)))

        # 4. Real live 2026-12-04 -> 2026-12-17 inference + validation PR thresholds
        panel = prepare_v3_matrices(graph_path, crop, prefer_db=False)
        val_ds = APMCDatasetV3(
            panel, start_date="2025-01-08", end_date="2025-10-26", norm_stats=meta["train_norm_stats"]
        )
        # Collect val logits in fast chunks of 8
        vl_list, vy_list = [], []
        for start in range(0, len(val_ds), 8):
            bx = torch.stack([val_ds[i][0] for i in range(start, min(start + 8, len(val_ds)))])
            by = np.concatenate([val_ds[i][1].numpy() for i in range(start, min(start + 8, len(val_ds)))])
            with torch.no_grad():
                vl_list.append(model(bx, ei, ew).reshape(-1, 3).numpy())
            vy_list.append(by)
        val_probs = apply_calibration(np.concatenate(vl_list, axis=0), cal["temp_bias_T"], cal["temp_bias_b"])
        val_y = np.concatenate(vy_list, axis=0)
        crash_thr = _best_pr_thresholds(val_y, val_probs, target_class=1)
        spike_thr = _best_pr_thresholds(val_y, val_probs, target_class=2)

        # Latest real 14-day live window (2026-12-04 -> 2026-12-17)
        live_ds = APMCDatasetV3(
            panel, start_date="2026-12-04", end_date="2026-12-17", norm_stats=meta["train_norm_stats"]
        )
        live_x = live_ds.features[-14:].transpose(0, 1).unsqueeze(0).contiguous()
        t0 = time.perf_counter()
        with torch.no_grad():
            live_logits = model(live_x, ei, ew)[0].numpy()
        live_ms = (time.perf_counter() - t0) * 1000.0
        live_probs = apply_calibration(live_logits, cal["temp_bias_T"], cal["temp_bias_b"])
        active_today = live_x[0, :, -1, 2].numpy() > 0.5
        active_n = int(active_today.sum())

        top_risks = []
        if active_n > 0:
            active_idx = np.where(active_today)[0]
            order = active_idx[np.argsort(live_probs[active_idx, 1])[::-1][:3]]
            for idx in order:
                m = node_meta[int(idx)]
                top_risks.append({
                    "market": f"{m['canonical_market_name']} ({m['canonical_district']}, {m['canonical_state']})",
                    "p_crash": round(float(live_probs[idx, 1]), 4),
                    "p_spike": round(float(live_probs[idx, 2]), 4),
                })

        report["crops"][crop] = {
            "passed": True,
            "equivariance_delta_b2": eq_delta,
            "dropout_mean_prob_shift": round(drop_mad, 4),
            "live_inference_ms": round(live_ms, 2),
            "live_active_markets_2026_12_17": active_n,
            "live_mean_p_crash": round(float(live_probs[active_today, 1].mean()), 4) if active_n else None,
            "live_mean_p_spike": round(float(live_probs[active_today, 2].mean()), 4) if active_n else None,
            "top_3_crash_risk_2026_12_17": top_risks,
            "val_crash_thresholds": crash_thr,
            "val_spike_thresholds": spike_thr,
        }
        print(
            f"[PASS] {crop:12s} | eq_delta={eq_delta:.2e} | drop_MAD={drop_mad:.4f} | "
            f"live_ms={live_ms:5.1f} | active={active_n:3d} | "
            f"Crash_F1_thr={crash_thr['best_f1_threshold']:.3f} (F1={crash_thr['best_f1']:.3f}) | "
            f"Spike_F1_thr={spike_thr['best_f1_threshold']:.3f} (F1={spike_thr['best_f1']:.3f})",
            flush=True,
        )

    out_path = BASE_DIR / "data" / "processed" / "phase7" / "st_gnn_v3_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved verification report -> {out_path.relative_to(BASE_DIR)}", flush=True)


if __name__ == "__main__":
    main()
