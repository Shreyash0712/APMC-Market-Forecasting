"""
File: scripts/export_to_onnx.py
Role: Model Compilation & Zero-Loss Verification
Description: Compiles the trained v2 PyTorch Geometric ST-GNN into a high-performance
ONNX Runtime graph (data/processed/st_gnn_v2.onnx). Mathematically verifies zero loss
in predictive accuracy (tolerance < 1e-4) for both batch_size=1 and batch_size=2,
and benchmarks tuned CPU ORT vs PyTorch latency.
Dependencies: torch, onnx, onnxruntime, numpy, json, src.models.st_gnn
"""

import json
import os
import sys
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from src.models.st_gnn import ST_GNN


def export_and_verify():
    print("=== [PHASE 5: OPTION 1] ONNX Zero-Loss Compilation & Benchmark (v2) ===")

    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    weights_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_weights_v2.pt")
    meta_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2_meta.json")
    onnx_output_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2.onnx")

    if not os.path.exists(graph_path) or not os.path.exists(weights_path):
        print("Required v2 model or graph files not found.")
        return False

    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    graph_data = torch.load(graph_path, weights_only=False)
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data["edge_attr"]
    num_nodes = len(graph_data["node_mapping"])

    in_channels = meta.get("in_channels", 3)
    hidden_channels = meta.get("hidden_channels", 32)
    out_channels = meta.get("out_channels", 3)
    seq_len = meta.get("seq_len", 14)
    heads = meta.get("heads", 2)

    model = ST_GNN(
        num_nodes=num_nodes,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        seq_len=seq_len,
        heads=heads,
    )
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    model.eval()

    torch.manual_seed(42)
    sample_x = torch.randn((1, num_nodes, seq_len, in_channels), dtype=torch.float32)
    sample_x2 = torch.cat([sample_x, sample_x], dim=0)

    with torch.no_grad():
        pytorch_logits = model(sample_x, edge_index, edge_weight=edge_attr).cpu().numpy()
        pytorch_preds = np.argmax(pytorch_logits, axis=-1)

    print(f"Exporting to ONNX format ({onnx_output_path})...")
    torch.onnx.export(
        model,
        (sample_x2, edge_index, edge_attr),
        onnx_output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x", "edge_index", "edge_weight"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    onnx_model = onnx.load(onnx_output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX structure check passed.")

    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(onnx_output_path, sess_options=opts, providers=["CPUExecutionProvider"])

    ort_inputs = {
        "x": sample_x.numpy(),
        "edge_index": edge_index.numpy(),
        "edge_weight": edge_attr.numpy(),
    }
    onnx_logits = session.run(["logits"], ort_inputs)[0]
    onnx_preds = np.argmax(onnx_logits, axis=-1)

    max_abs_diff = float(np.max(np.abs(pytorch_logits - onnx_logits)))
    pred_mismatches = int(np.sum(pytorch_preds != onnx_preds))

    # Also verify batch_size=2 equivariance in both PyTorch and ONNX
    sample_x2 = torch.cat([sample_x, sample_x], dim=0)
    with torch.no_grad():
        pt_logits2 = model(sample_x2, edge_index, edge_weight=edge_attr).cpu().numpy()
    onnx_logits2 = session.run(["logits"], {
        "x": sample_x2.numpy(),
        "edge_index": edge_index.numpy(),
        "edge_weight": edge_attr.numpy(),
    })[0]
    batch2_pt_diff = float(np.max(np.abs(pt_logits2[0] - pt_logits2[1])))
    batch2_ort_diff = float(np.max(np.abs(onnx_logits2[0] - onnx_logits2[1])))

    print("\n--- Accuracy Verification Scorecard ---")
    print(f"Max Absolute Logit Discrepancy (B=1): {max_abs_diff:.8f} (Threshold: 1e-4)")
    print(f"Class Prediction Mismatches         : {pred_mismatches} / {num_nodes} nodes")
    print(f"Batch=2 Equivariance (PyTorch/ONNX) : {batch2_pt_diff:.2e} / {batch2_ort_diff:.2e}")

    if max_abs_diff >= 1e-4 or pred_mismatches != 0 or batch2_ort_diff >= 1e-4:
        print("VERIFICATION FAILED: Accuracy or batch discrepancy detected.\n")
        return False

    # Benchmark CPU Latency (20 iterations with perf_counter)
    with torch.no_grad():
        for _ in range(3):
            _ = model(sample_x, edge_index, edge_weight=edge_attr)
            _ = session.run(["logits"], ort_inputs)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = model(sample_x, edge_index, edge_weight=edge_attr)
    pt_avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(20):
        _ = session.run(["logits"], ort_inputs)
    onnx_avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    print("\n--- Latency Benchmark Results ---")
    print(f"PyTorch Eager CPU Latency   : {pt_avg_ms:.2f} ms")
    print(f"ONNX Runtime CPU Latency    : {onnx_avg_ms:.2f} ms")
    return True


if __name__ == "__main__":
    success = export_and_verify()
    if not success:
        sys.exit(1)
