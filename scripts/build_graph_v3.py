"""
File: scripts/build_graph_v3.py
Role: Phase 7.3B Clean Polygon-Validated Spatial Graph Builder (v3)
Description: Builds data/processed/market_spatial_graph_v3.pt over ALL 1,466 polygon-validated
canonical markets from data/mappings/canonical_market_coords_v2.parquet (leaving v1 and v2
graphs untouched). Keyed directly by canonical_market_id (zero string collision risk), with
zero misplaced Odisha/WB/UP coordinates, Gaussian kernel W_ij = exp(-d_ij^2 / (2*sigma^2))
(sigma=100 km), top-16 neighbor pruning, explicit self-loops (W_ii = 1.0), and stored
coord_precision flags for downstream short-haul routing guards.
Dependencies: pandas, numpy, scikit-learn, torch
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import haversine_distances

BASE_DIR = Path(__file__).resolve().parent.parent
SIGMA_KM = 100.0
SPARSITY_THRESHOLD = 0.05
TOP_K_NEIGHBORS = 16
EARTH_RADIUS_KM = 6371.0088


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical v3 spatial graph from coords v2.")
    parser.add_argument(
        "--coords",
        type=Path,
        default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v2.parquet",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt",
    )
    parser.add_argument("--sigma-km", type=float, default=SIGMA_KM)
    parser.add_argument("--top-k", type=int, default=TOP_K_NEIGHBORS)
    args = parser.parse_args()

    df = pd.read_parquet(args.coords).copy()
    df = df.dropna(subset=["latitude", "longitude"]).copy()
    df = df[df["polygon_validated"] == True].sort_values("canonical_market_id").reset_index(drop=True)  # noqa: E712

    n = len(df)
    coords_rad = np.radians(df[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    dist_km = haversine_distances(coords_rad) * EARTH_RADIUS_KM
    W = np.exp(-(dist_km ** 2) / (2.0 * (args.sigma_km ** 2)))
    np.fill_diagonal(W, 1.0)

    # Top-k neighbor pruning per target node (preserving explicit self-loop W_ii = 1.0)
    src_list, dst_list, w_list = [], [], []
    for dst in range(n):
        row = W[dst]
        candidates = np.where(row >= SPARSITY_THRESHOLD)[0]
        if len(candidates) > args.top_k:
            order = np.argsort(row[candidates])[::-1][: args.top_k]
            candidates = candidates[order]
        if dst not in candidates:
            candidates = np.append(candidates[: args.top_k - 1], dst)
        for src in candidates:
            src_list.append(int(src))
            dst_list.append(int(dst))
            w_list.append(float(row[src]))

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(w_list, dtype=torch.float32)

    node_mapping = {mid: idx for idx, mid in enumerate(df["canonical_market_id"].tolist())}
    node_meta = df[
        [
            "canonical_market_id", "canonical_state", "canonical_district",
            "canonical_market_name", "latitude", "longitude",
            "coord_source", "coord_precision", "polygon_validated",
        ]
    ].to_dict("records")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v3",
            "num_nodes": n,
            "sigma_km": float(args.sigma_km),
            "top_k": int(args.top_k),
            "sparsity_threshold": SPARSITY_THRESHOLD,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
            "node_mapping": node_mapping,
            "node_meta": node_meta,
            "lat": torch.tensor(df["latitude"].to_numpy(dtype=np.float32)),
            "lon": torch.tensor(df["longitude"].to_numpy(dtype=np.float32)),
        },
        args.out,
    )
    print(
        f"Saved {args.out.name}: nodes={n}, edges={edge_index.size(1)}, "
        f"avg_deg={edge_index.size(1)/max(1,n):.2f}, "
        f"precision={df['coord_precision'].value_counts().to_dict()}"
    )


if __name__ == "__main__":
    main()
