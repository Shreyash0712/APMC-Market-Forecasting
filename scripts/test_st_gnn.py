"""
File: scripts/test_st_gnn.py
Role: Validation Script
Description: Validates the v2 ST-GNN tensor shapes, batch equivariance (ensuring batch items
1..B-1 receive identical spatial graph message passing), and benchmarks CPU inference latency
using high-resolution perf_counter against the sub-50ms target.
Dependencies: torch, time, json, src.models.st_gnn
"""

import json
import os
import sys
import time
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from src.models.st_gnn import ST_GNN


def run_synthetic_test():
    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    meta_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2_meta.json")

    print("Loading Graph Topology (v2)...")
    graph_data = torch.load(graph_path, weights_only=False)
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data["edge_attr"]
    num_nodes = len(graph_data["node_mapping"])

    print(f"Nodes: {num_nodes}")
    print(f"Edges: {edge_index.size(1)}")

    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    in_channels = meta.get("in_channels", 3)
    hidden_channels = meta.get("hidden_channels", 32)
    out_channels = meta.get("out_channels", 3)
    seq_len = meta.get("seq_len", 14)
    heads = meta.get("heads", 2)

    print("\nInitializing ST-GNN Model...")
    model = ST_GNN(
        num_nodes=num_nodes,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        seq_len=seq_len,
        heads=heads,
    )
    model.eval()

    # 1. Batch Equivariance Test (Verify batch_size > 1 passes graph edges to ALL batch items)
    torch.manual_seed(42)
    x_single = torch.randn((1, num_nodes, seq_len, in_channels))
    x_batch2 = torch.cat([x_single, x_single], dim=0)

    with torch.no_grad():
        out_single = model(x_single, edge_index, edge_attr)
        out_batch2 = model(x_batch2, edge_index, edge_attr)

    batch_diff = float(torch.max(torch.abs(out_batch2[0] - out_batch2[1])).item())
    single_vs_batch_diff = float(torch.max(torch.abs(out_single[0] - out_batch2[0])).item())
    assert out_single.shape == (1, num_nodes, out_channels), f"Unexpected shape: {out_single.shape}"
    assert out_batch2.shape == (2, num_nodes, out_channels), f"Unexpected batch shape: {out_batch2.shape}"
    assert batch_diff < 1e-5, f"Batched graph corruption detected: max diff={batch_diff}"
    assert single_vs_batch_diff < 1e-5, f"Single vs batch mismatch: {single_vs_batch_diff}"

    # 2. CPU Latency Benchmark (batch_size=1, 20 runs after warmup)
    with torch.no_grad():
        for _ in range(5):
            _ = model(x_single, edge_index, edge_attr)

        t0 = time.perf_counter()
        for _ in range(20):
            out = model(x_single, edge_index, edge_attr)
        t1 = time.perf_counter()

    latency_ms = ((t1 - t0) / 20.0) * 1000.0

    print("\n--- RESULTS ---")
    print(f"Input Shape:  {x_single.shape}")
    print(f"Output Shape: {out.shape}")
    print(f"Batch=2 Equivariance Max Diff: {batch_diff:.2e} (PASSED)")
    print(f"Mean CPU Inference Latency (20 runs): {latency_ms:.2f} ms")
    if latency_ms < 50.0:
        print("Latency Target (sub-50ms): PASSED!")
    else:
        print("Latency Target (sub-50ms): EXCEEDED ON CPU (see ONNX/CPU report)")


if __name__ == "__main__":
    run_synthetic_test()
