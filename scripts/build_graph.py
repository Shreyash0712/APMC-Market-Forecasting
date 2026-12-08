"""
File: scripts/build_graph.py
Role: ML Graph Construction
Description: Fetches unique canonical market locations (disambiguated by state, district,
and market center name) from TimescaleDB/PostGIS with automatic CSV fallback. Computes the
pairwise Haversine geodesic distance matrix, applies the Gaussian kernel W_ij = exp(-d_ij^2 / (2*sigma^2)),
prunes to top-k significant neighbors, and serializes data/processed/market_spatial_graph_v2.pt.
Dependencies: pandas, psycopg2, numpy, scikit-learn, torch, python-dotenv
"""

import os
import numpy as np
import pandas as pd
import psycopg2
import torch
from dotenv import load_dotenv
from sklearn.metrics.pairwise import haversine_distances

load_dotenv()
DB_URL = os.environ.get("DB_URL")
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV_FALLBACK_PATH = os.path.join(BASE_DIR, "IDP_APMC_NEW", "filtered_perishables.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")

# Hyperparameters for the Spatial Graph
SIGMA_KM = 100.0
SPARSITY_THRESHOLD = 0.05
TOP_K_NEIGHBORS = 16  # Max outgoing/incoming edges per node (including self-loop) for sub-50ms CPU GATv2


def make_canonical_market_key(state_name: str, district_name: str, market_name: str) -> str:
    """Returns a globally unique market identifier across Indian states and districts."""
    return f"{str(market_name).strip()} | {str(district_name).strip()}, {str(state_name).strip()}"


def _filter_valid_indian_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Drops missing, (0, 0), or out-of-India geographic outliers and logs dropped count."""
    initial_count = len(df)
    valid = df.dropna(subset=["lat", "lon"]).copy()
    valid = valid[
        (valid["lat"].between(6.0, 38.0))
        & (valid["lon"].between(68.0, 98.0))
    ].reset_index(drop=True)
    dropped = initial_count - len(valid)
    if dropped > 0:
        print(f"Filtered out {dropped} market entries with missing or out-of-bounds coordinates.")
    return valid


def fetch_market_nodes() -> pd.DataFrame:
    """Fetches canonical market nodes from PostgreSQL if reachable, else falls back to CSV."""
    if DB_URL:
        query = """
            SELECT
                TRIM(state_name) AS state_name,
                TRIM(district_name) AS district_name,
                TRIM(market_center_name) AS market_center_name,
                AVG(latitude) AS lat,
                AVG(longitude) AS lon
            FROM market_arrivals
            GROUP BY TRIM(state_name), TRIM(district_name), TRIM(market_center_name)
            ORDER BY state_name, district_name, market_center_name;
        """
        try:
            print("Fetching canonical market locations from TimescaleDB...")
            with psycopg2.connect(DB_URL, connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute(query)
                    rows = cur.fetchall()
                    cols = [desc[0] for desc in cur.description]
            df = pd.DataFrame(rows, columns=cols)
            if not df.empty:
                return _filter_valid_indian_coords(df)
        except Exception as exc:
            print(f"Database unreachable ({exc}); falling back to local CSV: {CSV_FALLBACK_PATH}")

    print(f"Loading canonical market locations from {CSV_FALLBACK_PATH}...")
    df_raw = pd.read_csv(
        CSV_FALLBACK_PATH,
        usecols=["state_name", "district_name", "market_center_name", "latitude", "longitude"],
    )
    for col in ("state_name", "district_name", "market_center_name"):
        df_raw[col] = df_raw[col].astype(str).str.strip()

    df_grouped = (
        df_raw.groupby(["state_name", "district_name", "market_center_name"], as_index=False)
        .agg(lat=("latitude", "mean"), lon=("longitude", "mean"))
        .sort_values(["state_name", "district_name", "market_center_name"])
    )
    return _filter_valid_indian_coords(df_grouped)


def build_graph(output_filename: str = "market_spatial_graph_v2.pt"):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df_nodes = fetch_market_nodes()
    df_nodes["node_key"] = [
        make_canonical_market_key(s, d, m)
        for s, d, m in zip(df_nodes["state_name"], df_nodes["district_name"], df_nodes["market_center_name"])
    ]
    df_nodes = df_nodes.drop_duplicates(subset=["node_key"]).reset_index(drop=True)
    num_nodes = len(df_nodes)
    print(f"Found {num_nodes} unique canonical market nodes.")

    # 1. Pairwise Haversine Geodesic Distances (km)
    coords_rad = np.radians(df_nodes[["lat", "lon"]].to_numpy(dtype=np.float64))
    dist_matrix_km = haversine_distances(coords_rad, coords_rad) * 6371.0

    # 2. Gaussian Kernel: W_ij = exp(-d_ij^2 / (2 * sigma^2))
    print(f"Applying Gaussian Kernel (sigma={SIGMA_KM} km, factor=2*sigma^2)...")
    W = np.exp(-(dist_matrix_km ** 2) / (2.0 * (SIGMA_KM ** 2)))

    # 3. Sparsify with threshold + Top-K cap per target node (preserving self-loop W_ii = 1.0)
    print(f"Sparsifying graph (threshold={SPARSITY_THRESHOLD}, top_k={TOP_K_NEIGHBORS})...")
    src_list = []
    dst_list = []
    weight_list = []

    for dst in range(num_nodes):
        col_weights = W[:, dst].copy()
        col_weights[dst] = 1.0  # Explicit self-loop guaranteed
        valid_src = np.where(col_weights >= SPARSITY_THRESHOLD)[0]
        if len(valid_src) > TOP_K_NEIGHBORS:
            top_order = np.argsort(col_weights[valid_src])[::-1][:TOP_K_NEIGHBORS]
            valid_src = valid_src[top_order]
        src_list.append(valid_src)
        dst_list.append(np.full(len(valid_src), dst, dtype=np.int64))
        weight_list.append(col_weights[valid_src])

    src_nodes = np.concatenate(src_list)
    dst_nodes = np.concatenate(dst_list)
    edge_weights = np.concatenate(weight_list)

    edge_index = torch.tensor(np.vstack((src_nodes, dst_nodes)), dtype=torch.long)
    edge_attr = torch.tensor(edge_weights, dtype=torch.float32)

    print(f"Constructed sparse graph with {len(edge_weights)} edges across {num_nodes} nodes.")

    node_mapping = {key: idx for idx, key in enumerate(df_nodes["node_key"])}

    # Unambiguous short-name lookup for convenience in downstream tools
    name_aliases = {}
    for idx, row in df_nodes.iterrows():
        short = row["market_center_name"]
        name_aliases.setdefault(short, []).append(idx)

    graph_data = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "node_mapping": node_mapping,
        "name_aliases": name_aliases,
        "dist_matrix_km": dist_matrix_km.astype(np.float32),
        "coords_lat_lon": df_nodes[["lat", "lon"]].to_numpy(dtype=np.float32),
        "sigma_km": SIGMA_KM,
        "top_k": TOP_K_NEIGHBORS,
    }

    out_file = os.path.join(OUTPUT_DIR, output_filename)
    torch.save(graph_data, out_file)
    print(f"Graph topology successfully saved to: {out_file}")
    return out_file


if __name__ == "__main__":
    build_graph()
