"""
File: scripts/test_explainability.py
Role: Validation & Benchmark Script
Description: Tests the complete Neuro-Symbolic Explainability pipeline end-to-end
on a real observed Pune APMC window from the v2 dataset:
GNN Attention Extraction -> Tavily News Retrieval -> Groq Qwen3.8-27b Grounded Synthesis.
Dependencies: torch, json, src.data.apmc_dataset, src.models.st_gnn, src.explainability.*
"""

import json
import os
import sys
import time
import torch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.data.apmc_dataset import APMCDataset
from src.explainability.advisory_generator import AdvisoryGenerator
from src.explainability.graph_explainer import STGNNExplainer
from src.explainability.news_retriever import NewsRetriever
from src.models.st_gnn import ST_GNN


def main():
    print("=== Testing Neuro-Symbolic Explainability Pipeline ===")

    graph_path = os.path.join(BASE_DIR, "data", "processed", "market_spatial_graph_v2.pt")
    weights_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_weights_v2.pt")
    meta_path = os.path.join(BASE_DIR, "data", "processed", "st_gnn_v2_meta.json")
    data_csv = os.path.join(BASE_DIR, "IDP_APMC_NEW", "filtered_perishables.csv")

    if not os.path.exists(graph_path) or not os.path.exists(weights_path):
        print("Required v2 model or graph files not found.")
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    graph_data = torch.load(graph_path, weights_only=False)
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data["edge_attr"]
    node_mapping = graph_data["node_mapping"]
    dist_matrix = graph_data.get("dist_matrix_km")
    num_nodes = len(node_mapping)

    model = ST_GNN(
        num_nodes=num_nodes,
        in_channels=meta["in_channels"],
        hidden_channels=meta["hidden_channels"],
        out_channels=meta["out_channels"],
        seq_len=meta["seq_len"],
        heads=meta["heads"],
    )
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    model.eval()

    explainer = STGNNExplainer(model=model, node_mapping=node_mapping, dist_matrix_km=dist_matrix)
    target_name, target_idx = explainer.resolve_node_index("Pune")
    print(f"\nTarget Mandi: {target_name} (Index: {target_idx})")

    dataset = APMCDataset(
        data_csv,
        graph_path,
        commodity="Tomato",
        seq_len=meta["seq_len"],
        horizon=meta["horizon"],
        norm_stats=meta["train_norm_stats"],
    )
    real_x, _ = dataset[len(dataset) // 2]
    X_input = real_x.unsqueeze(0)

    print("\n--- Step 1: Extracting GATv2 Attention & Temporal Saliency ---")
    t0 = time.perf_counter()
    attribution = explainer.explain_node(
        x=X_input,
        edge_index=edge_index,
        edge_attr=edge_attr,
        target_node_idx=target_idx,
        top_k_neighbors=3,
    )
    att_time = (time.perf_counter() - t0) * 1000.0
    print(f"Attribution extracted in {att_time:.1f} ms:")
    print(f"  Forecast: {attribution['predicted_class']} (Confidence: {attribution['confidence']*100:.1f}%)")
    print(f"  Probabilities: {attribution['class_probabilities']}")
    print(f"  Top Influential Neighbors: {attribution['top_influential_neighbors']}")
    print(f"  Salient Lag Days: {attribution['most_salient_days']}")

    print("\n--- Step 2: Searching Regional Disruption Evidence (Tavily) ---")
    t1 = time.perf_counter()
    retriever = NewsRetriever()
    news_snippets = retriever.search_disruptions(
        target_mandi=target_name,
        neighbor_mandis=attribution["top_influential_neighbors"],
        commodity="Tomato",
        query_context="weather flood harvest arrival price",
    )
    search_time = (time.perf_counter() - t1) * 1000.0
    print(f"Search completed in {search_time:.1f} ms. Found {len(news_snippets)} evidence sources.")

    print("\n--- Step 3: Generating Grounded Advisory (Groq / Fallback) ---")
    t2 = time.perf_counter()
    generator = AdvisoryGenerator(model="qwen/qwen3.8-27b")
    advisory = generator.generate_advisory(
        attribution=attribution,
        news_snippets=news_snippets,
        historical_trend="Historically, harvest peaks in mid-October trigger a 20%+ price crash in this region.",
    )
    gen_time = (time.perf_counter() - t2) * 1000.0
    print(f"Advisory synthesized in {gen_time:.1f} ms.\n")
    print("FARMER EXPLANATION ADVISORY:\n", advisory)


if __name__ == "__main__":
    main()
