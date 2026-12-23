"""
File: scripts/train_v3.py
Role: Phase 7.3B Multi-Year Split-Masked ST-GNN v3 Training, Calibration & ONNX Export
Description: Trains ST_GNN v3 (6 input channels: norm_log_price, norm_log_volume,
price_observed, volume_observed, sin_doy, cos_doy; Modality Dropout p=0.25 on volume) over
6 contiguous years (2021-01-01 -> 2026-12-17) and 1,466 polygon-validated nodes in
market_spatial_graph_v3.pt. Leaves all v1/v2 artifacts untouched. Evaluates with tie-safe
Average Precision (AP), ECE/Classwise-ECE, Brier, NLL, and post-hoc T+b calibration across:
  - Test A (Full-Channel):    2025-11-03 -> 2026-05-31 (exact v2 era)
  - Test A (Volume-Dropped):  measures exact AP delta when arrival quantities are absent
  - Test B (Live data.gov.in):2026-06-08 -> 2026-12-17 (real price-only deployment regime)
Exports data/processed/st_gnn_v3.onnx and verifies logit parity & CPU inference latency.
Dependencies: torch, torch_geometric, onnxruntime, numpy, scikit-learn,
src/data/apmc_dataset_v3.py, src/models/st_gnn.py, src/models/calibration.py
"""

from __future__ import annotations

import argparse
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
from src.models.calibration import (
    apply_calibration,
    compute_calibration_metrics,
    fit_temperature_scaler,
)
from src.models.st_gnn import ST_GNN


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_class_weights(dataset: APMCDatasetV3) -> torch.Tensor:
    targets = dataset.targets[dataset.seq_len - 1 : len(dataset.targets) - dataset.horizon]
    valid = targets[targets != IGNORE_INDEX].numpy()
    counts = np.bincount(valid, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    # Smoothed inverse frequency (sqrt damps extreme variance on imbalanced events)
    inv = np.sqrt(counts.sum() / (3.0 * counts))
    inv = inv / inv.mean()
    print(f"Train valid targets={int(counts.sum()):,} | counts={counts.astype(int).tolist()} | weights={np.round(inv, 3).tolist()}", flush=True)
    return torch.tensor(inv, dtype=torch.float32)


def _collect_logits(model, loader, edge_index, edge_weight, device):
    model.eval()
    logits_list, targets_list = [], []
    ei = edge_index.to(device)
    ew = edge_weight.to(device)
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(device)
            out = model(bx, ei, ew)
            logits_list.append(out.reshape(-1, out.size(-1)).cpu().numpy())
            targets_list.append(by.reshape(-1).numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(targets_list, axis=0)


def _score_predictions(logits: np.ndarray, targets: np.ndarray, *, temp: float = 1.0, bias=None) -> dict:
    probs = apply_calibration(logits, temperature=temp, bias=bias)
    valid = targets != IGNORE_INDEX
    yv = targets[valid]
    pv = probs[valid]
    crash_y = (yv == 1).astype(int)
    spike_y = (yv == 2).astype(int)
    crash_ap = float(average_precision_score(crash_y, pv[:, 1])) if crash_y.any() else 0.0
    spike_ap = float(average_precision_score(spike_y, pv[:, 2])) if spike_y.any() else 0.0
    cal = compute_calibration_metrics(targets, probs)
    return {
        "valid_targets": int(len(yv)),
        "crash_rate": round(float(crash_y.mean()), 4) if len(yv) else 0.0,
        "spike_rate": round(float(spike_y.mean()), 4) if len(yv) else 0.0,
        "crash_ap": round(crash_ap, 4),
        "spike_ap": round(spike_ap, 4),
        **cal,
    }


def _score_seasonal_naive(dataset: APMCDatasetV3) -> dict:
    """Evaluates Phase 6A's strongest classical baseline (7-Day Seasonal Naive) on exact same valid targets."""
    probs_list, y_list = [], []
    for i in range(len(dataset)):
        x_i, y_i = dataset[i]
        # Last step's ch6 = (P_t - SMA_14(t)) / SMA_14(t)
        dev = x_i[:, -1, 6].numpy()
        # Smooth margin scores around +-0.20 thresholds for AP ranking
        s_crash = np.clip((-dev - 0.10) * 5.0, -6.0, 6.0)
        s_spike = np.clip((dev - 0.10) * 5.0, -6.0, 6.0)
        s_stable = np.zeros_like(dev)
        logits = np.stack([s_stable, s_crash, s_spike], axis=-1)
        probs_list.append(logits)
        y_list.append(y_i.numpy())
    return _score_predictions(np.concatenate(probs_list, axis=0), np.concatenate(y_list, axis=0))


def _export_and_verify_onnx(model: ST_GNN, edge_index: torch.Tensor, edge_weight: torch.Tensor, onnx_path: Path) -> dict:
    import onnxruntime as ort

    model.eval()
    dummy_x = torch.randn(1, model.num_nodes, model.seq_len, model.in_channels)
    torch.onnx.export(
        model,
        (dummy_x, edge_index, edge_weight),
        str(onnx_path),
        input_names=["x", "edge_index", "edge_weight"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # B=1 & B=2 parity checks
    with torch.no_grad():
        pt_b1 = model(dummy_x, edge_index, edge_weight).numpy()
    ort_b1 = sess.run(
        ["logits"],
        {"x": dummy_x.numpy(), "edge_index": edge_index.numpy(), "edge_weight": edge_weight.numpy()},
    )[0]
    max_delta_b1 = float(np.max(np.abs(pt_b1 - ort_b1)))
    mismatches = int(np.sum(np.argmax(pt_b1, axis=-1) != np.argmax(ort_b1, axis=-1)))

    x_b2 = torch.cat([dummy_x, dummy_x * 0.7], dim=0)
    with torch.no_grad():
        pt_b2 = model(x_b2, edge_index, edge_weight).numpy()
    ort_b2 = sess.run(
        ["logits"],
        {"x": x_b2.numpy(), "edge_index": edge_index.numpy(), "edge_weight": edge_weight.numpy()},
    )[0]
    max_delta_b2 = float(np.max(np.abs(pt_b2 - ort_b2)))

    # Latency benchmark (5 warmup + 20 timed, B=1 CPU)
    for _ in range(5):
        with torch.no_grad():
            model(dummy_x, edge_index, edge_weight)
    t0 = time.perf_counter()
    for _ in range(20):
        with torch.no_grad():
            model(dummy_x, edge_index, edge_weight)
    pt_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    feeds = {"x": dummy_x.numpy(), "edge_index": edge_index.numpy(), "edge_weight": edge_weight.numpy()}
    for _ in range(5):
        sess.run(["logits"], feeds)
    t1 = time.perf_counter()
    for _ in range(20):
        sess.run(["logits"], feeds)
    ort_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

    return {
        "onnx_path": str(onnx_path.relative_to(BASE_DIR)),
        "max_delta_b1": max_delta_b1,
        "max_delta_b2": max_delta_b2,
        "pred_mismatches_b1": mismatches,
        "pytorch_cpu_ms": round(pt_ms, 2),
        "onnx_cpu_ms": round(ort_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & calibrate ST_GNN v3 on 6-year split-grain panel.")
    parser.add_argument("--commodity", type=str, default="Tomato")
    parser.add_argument("--graph", type=Path, default=BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--vol-dropout", type=float, default=0.25)
    parser.add_argument("--stride", type=int, default=1, help="Subsample training window stride (>1 speeds CPU training).")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU intra-op threads.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-db", action="store_true", help="Read directly from Silver Parquet.")
    parser.add_argument("--tag", type=str, default=None, help="Optional artifact suffix (auto-derived for non-Tomato crops).")
    args = parser.parse_args()

    crop_slug = args.tag if args.tag is not None else (
        "" if args.commodity.strip().lower() == "tomato" else "_" + "_".join(args.commodity.strip().lower().split())
    )

    torch.set_num_threads(args.threads)
    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading 6-year panel for {args.commodity} (device={device}, threads={args.threads}, stride={args.stride})...", flush=True)

    graph_data = torch.load(args.graph, weights_only=False)
    num_nodes = int(graph_data["num_nodes"])
    edge_index = graph_data["edge_index"]
    edge_weight = graph_data["edge_weight"]

    t_load = time.time()
    panel = prepare_v3_matrices(args.graph, args.commodity, prefer_db=not args.no_db)
    print(
        f"Panel ready in {time.time()-t_load:.1f}s: dates={panel['dates'][0].date()}->{panel['dates'][-1].date()} "
        f"({len(panel['dates'])} days), nodes={num_nodes}",
        flush=True,
    )

    # Strict chronological embargoed splits (7-day embargo between every split)
    train_ds_full = APMCDatasetV3(panel, start_date="2021-01-01", end_date="2024-12-31", vol_dropout_p=args.vol_dropout, seed=args.seed)
    stats = train_ds_full.norm_stats
    val_ds = APMCDatasetV3(panel, start_date="2025-01-08", end_date="2025-10-26", norm_stats=stats)
    val_ds_fast = torch.utils.data.Subset(val_ds, list(range(0, len(val_ds), 2)))
    test_a_full = APMCDatasetV3(panel, start_date="2025-11-03", end_date="2026-05-31", norm_stats=stats)
    test_a_novol = APMCDatasetV3(panel, start_date="2025-11-03", end_date="2026-05-31", norm_stats=stats, force_drop_volume=True)
    test_b_live = APMCDatasetV3(panel, start_date="2026-06-08", end_date="2026-12-17", norm_stats=stats)

    stride = max(1, args.stride)
    print(
        f"Windows -> train_full={len(train_ds_full)} (phase-shifted stride={stride} -> ~{len(train_ds_full)//stride}/ep), "
        f"val={len(val_ds)} (fast={len(val_ds_fast)}), test_a={len(test_a_full)}, test_b_live={len(test_b_live)}",
        flush=True,
    )

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    val_fast_loader = DataLoader(val_ds_fast, batch_size=args.batch_size, shuffle=False)
    ta_full_loader = DataLoader(test_a_full, batch_size=args.batch_size, shuffle=False)
    ta_novol_loader = DataLoader(test_a_novol, batch_size=args.batch_size, shuffle=False)
    tb_live_loader = DataLoader(test_b_live, batch_size=args.batch_size, shuffle=False)

    model = ST_GNN(
        num_nodes=num_nodes,
        in_channels=7,
        hidden_channels=args.hidden,
        out_channels=3,
        seq_len=14,
        heads=args.heads,
    ).to(device)

    cw = _compute_class_weights(train_ds_full).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    ei_dev = edge_index.to(device)
    ew_dev = edge_weight.to(device)
    history = []

    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        # Phase-shifted stride: sees 100% of all 1,441 training windows every `stride` epochs
        phase = (ep - 1) % stride
        ep_subset = torch.utils.data.Subset(train_ds_full, list(range(phase, len(train_ds_full), stride)))
        train_loader = DataLoader(ep_subset, batch_size=args.batch_size, shuffle=True)
        model.train()
        tot_loss, tot_n = 0.0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx, ei_dev, ew_dev)
            lf = logits.reshape(-1, 3)
            yf = by.reshape(-1)
            vc = int((yf != IGNORE_INDEX).sum().item())
            if vc == 0:
                continue
            loss = criterion(lf, yf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item()) * vc
            tot_n += vc
        scheduler.step()
        tr_loss = tot_loss / max(1, tot_n)

        val_logits, val_targets = _collect_logits(model, val_fast_loader, edge_index, edge_weight, device)
        val_m = _score_predictions(val_logits, val_targets)
        score = 0.5 * (val_m["crash_ap"] + val_m["spike_ap"])
        history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_crash_ap": val_m["crash_ap"], "val_spike_ap": val_m["spike_ap"], "val_nll": val_m["nll"]})
        print(
            f"Ep {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | "
            f"val_crash_AP={val_m['crash_ap']:.4f} val_spike_AP={val_m['spike_ap']:.4f} | "
            f"val_ECE={val_m['ece']:.4f} | {time.time()-t_train:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    weights_path = BASE_DIR / "data" / "processed" / f"st_gnn_weights_v3{crop_slug}.pt"
    torch.save(best_state, weights_path)

    # Fit post-hoc calibration strictly on validation split
    val_logits, val_targets = _collect_logits(model, val_loader, edge_index, edge_weight, device)
    cal_params = fit_temperature_scaler(val_logits, val_targets)
    T_tb = cal_params["temp_bias_T"]
    b_tb = cal_params["temp_bias_b"]

    ta_full_logits, ta_full_y = _collect_logits(model, ta_full_loader, edge_index, edge_weight, device)
    ta_novol_logits, ta_novol_y = _collect_logits(model, ta_novol_loader, edge_index, edge_weight, device)
    tb_live_logits, tb_live_y = _collect_logits(model, tb_live_loader, edge_index, edge_weight, device)

    results = {
        "commodity": args.commodity,
        "best_epoch": best_epoch,
        "train_elapsed_sec": round(time.time() - t_train, 1),
        "num_nodes": num_nodes,
        "in_channels": 7,
        "vol_dropout_p": args.vol_dropout,
        "stride": args.stride,
        "norm_stats": stats,
        "calibration": cal_params,
        "splits": {
            "val_uncal": _score_predictions(val_logits, val_targets),
            "val_cal_tb": _score_predictions(val_logits, val_targets, temp=T_tb, bias=b_tb),
            "test_a_full_uncal": _score_predictions(ta_full_logits, ta_full_y),
            "test_a_full_cal_tb": _score_predictions(ta_full_logits, ta_full_y, temp=T_tb, bias=b_tb),
            "test_a_novol_cal_tb": _score_predictions(ta_novol_logits, ta_novol_y, temp=T_tb, bias=b_tb),
            "test_b_live_data_gov_in_cal_tb": _score_predictions(tb_live_logits, tb_live_y, temp=T_tb, bias=b_tb),
            "baseline_seasonal_naive_test_a": _score_seasonal_naive(test_a_full),
            "baseline_seasonal_naive_test_b": _score_seasonal_naive(test_b_live),
        },
        "history": history,
    }

    onnx_path = BASE_DIR / "data" / "processed" / f"st_gnn_v3{crop_slug}.onnx"
    results["onnx"] = _export_and_verify_onnx(model.cpu(), edge_index.cpu(), edge_weight.cpu(), onnx_path)

    meta_path = BASE_DIR / "data" / "processed" / f"st_gnn_v3{crop_slug}_meta.json"
    meta = {
        "graph_path": str(args.graph.relative_to(BASE_DIR)),
        "weights_path": str(weights_path.relative_to(BASE_DIR)),
        "onnx_path": str(onnx_path.relative_to(BASE_DIR)),
        "commodity": args.commodity,
        "num_nodes": num_nodes,
        "in_channels": 7,
        "hidden_channels": args.hidden,
        "out_channels": 3,
        "seq_len": 14,
        "heads": args.heads,
        "horizon": 7,
        "embargo_days": 7,
        "train_window": "2021-01-01..2024-12-31",
        "val_window": "2025-01-08..2025-10-26",
        "test_a_window": "2025-11-03..2026-05-31",
        "test_b_live_window": "2026-06-08..2026-12-17",
        "train_norm_stats": stats,
        "calibration": cal_params,
        "test_a_full_crash_ap": results["splits"]["test_a_full_cal_tb"]["crash_ap"],
        "test_a_full_spike_ap": results["splits"]["test_a_full_cal_tb"]["spike_ap"],
        "test_b_live_crash_ap": results["splits"]["test_b_live_data_gov_in_cal_tb"]["crash_ap"],
        "test_b_live_spike_ap": results["splits"]["test_b_live_data_gov_in_cal_tb"]["spike_ap"],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    out_dir = BASE_DIR / "data" / "processed" / "phase7"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / f"st_gnn_v3{crop_slug}_eval.json"
    eval_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== ST_GNN v3 FINAL EVALUATION ===")
    for k, v in results["splits"].items():
        print(
            f"  {k:32s} | n={v['valid_targets']:6d} | "
            f"CrashAP={v['crash_ap']:.4f} (base {v['crash_rate']:.3f}) | "
            f"SpikeAP={v['spike_ap']:.4f} (base {v['spike_rate']:.3f}) | "
            f"ECE={v['ece']:.4f} CrashECE={v['classwise_ece']['Crash']:.4f} Brier={v['brier_score']:.4f} F1={v['macro_f1']:.3f}"
        )
    print("ONNX:", json.dumps(results["onnx"], indent=2))
    print(f"Saved: {eval_path.relative_to(BASE_DIR)} & {meta_path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
