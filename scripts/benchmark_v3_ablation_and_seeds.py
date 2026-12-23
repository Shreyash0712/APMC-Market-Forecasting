"""
File: scripts/benchmark_v3_ablation_and_seeds.py
Role: Phase 7.4A 6-Year Spatial Ablation (Causal TCN vs GATv2) & Multi-Seed Variance Check
Description: Isolates the exact generalization contribution of GATv2 spatial message passing
on the 6-year, 7-channel Tomato panel by training TemporalCausalTCN(in_channels=7) under
identical hyperparameters (epochs=12, stride=4, vol_dropout=0.25, T+b calibration), and
measures multi-seed variance of ST_GNN v3 across seeds {42, 123, 2026} (reusing existing
seed=42 st_gnn_v3_eval.json without modifying st_gnn_weights_v3.pt).
Exports:
  - data/processed/phase7/temporal_causal_tcn_v3.pt
  - data/processed/phase7/v3_ablation_and_seeds.json
Dependencies: torch, numpy, scikit-learn, src/data/apmc_dataset_v3.py,
src/models/st_gnn.py, src/models/baselines.py, src/models/calibration.py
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
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.data.apmc_dataset import IGNORE_INDEX
from src.data.apmc_dataset_v3 import APMCDatasetV3, prepare_v3_matrices
from src.models.baselines import TemporalCausalTCN
from src.models.calibration import (
    apply_calibration,
    compute_calibration_metrics,
    fit_temperature_scaler,
)
from src.models.st_gnn import ST_GNN


def _class_weights(ds: APMCDatasetV3) -> torch.Tensor:
    targets = ds.targets[ds.seq_len - 1 : len(ds.targets) - ds.horizon]
    valid = targets[targets != IGNORE_INDEX].numpy()
    counts = np.maximum(np.bincount(valid, minlength=3).astype(np.float64), 1.0)
    inv = np.sqrt(counts.sum() / (3.0 * counts))
    return torch.tensor(inv / inv.mean(), dtype=torch.float32)


def _collect_logits(model, loader, ei, ew):
    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for bx, by in loader:
            out = model(bx, ei, ew)
            zs.append(out.reshape(-1, 3).numpy())
            ys.append(by.reshape(-1).numpy())
    return np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)


def _score(logits: np.ndarray, targets: np.ndarray, temp: float = 1.0, bias=None) -> dict:
    probs = apply_calibration(logits, temperature=temp, bias=bias)
    valid = targets != IGNORE_INDEX
    yv, pv = targets[valid], probs[valid]
    c_ap = float(average_precision_score((yv == 1).astype(int), pv[:, 1]))
    s_ap = float(average_precision_score((yv == 2).astype(int), pv[:, 2]))
    cal = compute_calibration_metrics(targets, probs)
    return {"crash_ap": round(c_ap, 4), "spike_ap": round(s_ap, 4), "ece": cal["ece"], "crash_ece": cal["classwise_ece"]["Crash"], "brier_score": cal["brier_score"], "macro_f1": cal["macro_f1"]}


def _train_one(label: str, model: nn.Module, train_ds_full, val_fast, val_full, ta_full, tb_live, cw, ei, ew, *, seed: int, epochs: int = 12, stride: int = 4, batch_size: int = 4) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=cw, ignore_index=IGNORE_INDEX)

    best_score = -1.0
    best_state = None
    best_ep = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        phase = (ep - 1) % stride
        subset = torch.utils.data.Subset(train_ds_full, list(range(phase, len(train_ds_full), stride)))
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            lf = model(bx, ei, ew).reshape(-1, 3)
            yf = by.reshape(-1)
            if int((yf != IGNORE_INDEX).sum().item()) == 0:
                continue
            criterion(lf, yf).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        vl, vy = _collect_logits(model, val_fast, ei, ew)
        vm = _score(vl, vy)
        sc = 0.5 * (vm["crash_ap"] + vm["spike_ap"])
        if sc > best_score:
            best_score = sc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, 12):
            print(f"  [{label}] Ep {ep:02d}/{epochs} | val_C_AP={vm['crash_ap']:.4f} val_S_AP={vm['spike_ap']:.4f} | {time.time()-t0:.1f}s", flush=True)

    model.load_state_dict(best_state)
    vl, vy = _collect_logits(model, val_full, ei, ew)
    cal = fit_temperature_scaler(vl, vy)
    ta_l, ta_y = _collect_logits(model, ta_full, ei, ew)
    tb_l, tb_y = _collect_logits(model, tb_live, ei, ew)
    out = {
        "label": label,
        "seed": seed,
        "best_epoch": best_ep,
        "elapsed_sec": round(time.time() - t0, 1),
        "test_a_cal": _score(ta_l, ta_y, cal["temp_bias_T"], cal["temp_bias_b"]),
        "test_b_live_cal": _score(tb_l, tb_y, cal["temp_bias_T"], cal["temp_bias_b"]),
    }
    print(f"  [DONE {label}] TestA C/S={out['test_a_cal']['crash_ap']:.4f}/{out['test_a_cal']['spike_ap']:.4f} ECE={out['test_a_cal']['ece']:.4f} | TestB C/S={out['test_b_live_cal']['crash_ap']:.4f}/{out['test_b_live_cal']['spike_ap']:.4f}", flush=True)
    return {"metrics": out, "state": best_state}


def main() -> None:
    torch.set_num_threads(8)
    graph_path = BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt"
    g = torch.load(graph_path, weights_only=False)
    n_nodes, ei, ew = int(g["num_nodes"]), g["edge_index"], g["edge_weight"]

    panel = prepare_v3_matrices(graph_path, "Tomato", prefer_db=False)
    train_full = APMCDatasetV3(panel, start_date="2021-01-01", end_date="2024-12-31", vol_dropout_p=0.25, seed=42)
    stats = train_full.norm_stats
    cw = _class_weights(train_full)
    val_ds = APMCDatasetV3(panel, start_date="2025-01-08", end_date="2025-10-26", norm_stats=stats)
    val_fast = DataLoader(torch.utils.data.Subset(val_ds, list(range(0, len(val_ds), 2))), batch_size=4, shuffle=False)
    val_full = DataLoader(val_ds, batch_size=4, shuffle=False)
    ta_full = DataLoader(APMCDatasetV3(panel, start_date="2025-11-03", end_date="2026-05-31", norm_stats=stats), batch_size=4, shuffle=False)
    tb_live = DataLoader(APMCDatasetV3(panel, start_date="2026-06-08", end_date="2026-12-17", norm_stats=stats), batch_size=4, shuffle=False)

    out_dir = BASE_DIR / "data" / "processed" / "phase7"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 6-year Spatial Ablation: TemporalCausalTCN (no graph!)
    print("=== [1/3] Training TemporalCausalTCN (7-ch, No-Graph Ablation, seed=42) ===", flush=True)
    tcn_model = TemporalCausalTCN(num_nodes=n_nodes, in_channels=7, hidden_channels=32, out_channels=3, seq_len=14)
    tcn_res = _train_one("CausalTCN_v3_s42", tcn_model, train_full, val_fast, val_full, ta_full, tb_live, cw, ei, ew, seed=42)
    torch.save(tcn_res["state"], out_dir / "temporal_causal_tcn_v3.pt")

    # 2. Multi-seed variance check: reuse seed=42 + train seeds 123 & 2026
    s42_eval = json.loads((out_dir / "st_gnn_v3_eval.json").read_text(encoding="utf-8"))
    seed_runs = [
        {
            "label": "ST_GNN_v3_s42",
            "seed": 42,
            "best_epoch": s42_eval["best_epoch"],
            "test_a_cal": {k: s42_eval["splits"]["test_a_full_cal_tb"][k] for k in ("crash_ap", "spike_ap", "ece", "brier_score", "macro_f1")},
            "test_b_live_cal": {k: s42_eval["splits"]["test_b_live_data_gov_in_cal_tb"][k] for k in ("crash_ap", "spike_ap", "ece", "brier_score", "macro_f1")},
        }
    ]
    for idx, sd in enumerate((123, 2026), start=2):
        print(f"\n=== [{idx}/3] Training ST_GNN v3 (seed={sd}) ===", flush=True)
        # Re-seed dataset modality-dropout RNG cleanly per run
        train_sd = APMCDatasetV3(panel, start_date="2021-01-01", end_date="2024-12-31", vol_dropout_p=0.25, seed=sd, norm_stats=stats)
        m_sd = ST_GNN(num_nodes=n_nodes, in_channels=7, hidden_channels=32, out_channels=3, seq_len=14, heads=2)
        res_sd = _train_one(f"ST_GNN_v3_s{sd}", m_sd, train_sd, val_fast, val_full, ta_full, tb_live, cw, ei, ew, seed=sd)
        seed_runs.append(res_sd["metrics"])

    def _agg(split_key: str, metric: str) -> dict:
        vals = [r[split_key][metric] for r in seed_runs]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4), "values": vals}

    agg = {
        sp: {mt: _agg(sp, mt) for mt in ("crash_ap", "spike_ap", "ece", "brier_score")}
        for sp in ("test_a_cal", "test_b_live_cal")
    }
    spatial_delta = {
        "test_a_crash_ap_delta": round(seed_runs[0]["test_a_cal"]["crash_ap"] - tcn_res["metrics"]["test_a_cal"]["crash_ap"], 4),
        "test_a_spike_ap_delta": round(seed_runs[0]["test_a_cal"]["spike_ap"] - tcn_res["metrics"]["test_a_cal"]["spike_ap"], 4),
        "test_b_crash_ap_delta": round(seed_runs[0]["test_b_live_cal"]["crash_ap"] - tcn_res["metrics"]["test_b_live_cal"]["crash_ap"], 4),
        "test_b_spike_ap_delta": round(seed_runs[0]["test_b_live_cal"]["spike_ap"] - tcn_res["metrics"]["test_b_live_cal"]["spike_ap"], 4),
    }
    payload = {
        "causal_tcn_v3": tcn_res["metrics"],
        "st_gnn_v3_seed_runs": seed_runs,
        "st_gnn_v3_multi_seed_summary": agg,
        "gatv2_minus_causal_tcn_seed42": spatial_delta,
    }
    out_path = out_dir / "v3_ablation_and_seeds.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print("GATv2 - CausalTCN (seed=42):", json.dumps(spatial_delta))
    print("3-Seed Test A:", json.dumps(agg["test_a_cal"]))
    print("3-Seed Test B:", json.dumps(agg["test_b_live_cal"]))
    print(f"Saved -> {out_path.relative_to(BASE_DIR)}", flush=True)


if __name__ == "__main__":
    main()
