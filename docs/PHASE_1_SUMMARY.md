# Phase 1: Data Engineering & AI Forecasting Baseline

This document summarizes the data pipeline, spatial graph construction, and leak-free v2 Spatio-Temporal Graph Neural Network (ST-GNN) results.

## 1. Architectural Setup
Containerized PostgreSQL 15 + TimescaleDB + PostGIS data tier with idempotent ingestion and continuous aggregates:

**Key Files & Components:**
- [docker-compose.yml](../docker-compose.yml): Spins up `timescaledb-ha:pg15` and `pgadmin4` using environment variables from `.env` (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `PGADMIN_DEFAULT_EMAIL`, `PGADMIN_DEFAULT_PASSWORD`) with `service_healthy` gating.
- [01_enable_extensions.sql](../db_init/01_enable_extensions.sql), [02_schema.sql](../db_init/02_schema.sql), & [03_constraints_and_cagg.sql](../db_init/03_constraints_and_cagg.sql): Initializes PostGIS, the `market_arrivals` TimescaleDB hypertable, deduplicating natural-key unique index, and `daily_mandi_commodity_agg` continuous aggregate.
- [filter_dataset.py](../scripts/filter_dataset.py) & [ingest_to_db.py](../scripts/ingest_to_db.py): Filters raw Agmarknet CSVs to `481,123` perishable records and executes streaming `NaN`-sanitized `ON CONFLICT DO NOTHING` bulk inserts.

## 2. Canonical Graph Construction
- [build_graph.py](../scripts/build_graph.py): Disambiguates markets canonically by `(state_name, district_name, market_center_name)` (preventing cross-state name collisions), loads coordinates from TimescaleDB with automatic CSV fallback, filters out-of-India outliers, applies the Gaussian kernel $W_{ij} = \exp(-d_{ij}^2 / (2\sigma^2))$ ($\sigma = 100\text{ km}$), and prunes to top-16 neighbors per node with explicit self-loops ($W_{ii} = 1.0$).
- **Graph Topology (`v2`):** **1,054** canonical market nodes connected by **16,805** sparse spatial edges, serialized in `data/processed/market_spatial_graph_v2.pt` (preserving `market_spatial_graph.pt` as historical v1 baseline).

## 3. Neural Network Architecture (`v2`)
- [apmc_dataset.py](../src/data/apmc_dataset.py): Reindexes Tomato quotes onto a contiguous 217-day calendar, preserves true observation masks (`is_observed`), normalizes $\log(1+p)$ and $\log(1+v)$ strictly using training-slice statistics, and assigns `IGNORE_INDEX = -100` to unobserved target days so missing rows never trigger spurious Crash labels.
- [st_gnn.py](../src/models/st_gnn.py): Combines Causal Dilated 1D Convolutions (`CausalConv1dBlock`, `dilations = 1, 2, 4`) with `GATv2Conv(heads=2, hidden_channels=32, add_self_loops=False)` and properly offset block-diagonal `edge_index` batching across arbitrary `batch_size >= 1`.
- [trainer.py](../src/models/trainer.py) & [train.py](../scripts/train.py): Trains across an embargoed chronological Train/Val/Test split (`101 / 25 / 17` windows, 7-day embargo) with smoothed inverse-frequency valid-label weights.
- [test_st_gnn.py](../scripts/test_st_gnn.py): Verifies `batch_size=2` equivariance (`1.34e-7` max diff) and CPU inference latency.

## 4. Verified Results (`v2`)

### Hardware & Latency Benchmark (Batch Size = 1, CPU)
- **Target:** `< 50 ms` CPU Inference
- **Achieved (`test_st_gnn.py` / `export_to_onnx.py`):** **38.06 ms – 55.85 ms** PyTorch Eager CPU inference (`38.06–46.55 ms` under normal load, `55.85 ms` under concurrent build load)

### Embargoed Chronological Training Metrics (Tomato, Valid Observed Targets Only)
- **Validation Crash PR-AUC (best checkpoint):** **0.2454** (`8,470` valid targets)
- **Held-Out Test Crash PR-AUC:** **0.2663** (`6,233` valid targets; vs. ~`0.106` random crash rate)
- **Held-Out Test Spike PR-AUC:** **0.4422**
- **Held-Out Test Crash Recall / Precision:** `0.51` / `0.23` (Macro F1: `0.47`, Accuracy: `0.57`)
- **Historical Context:** Auditing v1 (`st_gnn_weights.pt`) revealed that its apparent `0.89–0.93` PR-AUC was inflated by missing `0 -> 0` entries labeled as Crash; on real non-zero trading nodes, v1 scored `0.1308` PR-AUC. Fixing observation masking and batch graph indexing raised real-market Crash PR-AUC by >2x (`0.1308 -> 0.2663` held-out test).

*v2 model weights and metadata are serialized at `data/processed/st_gnn_weights_v2.pt` and `data/processed/st_gnn_v2_meta.json`.*
