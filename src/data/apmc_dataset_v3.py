"""
File: src/data/apmc_dataset_v3.py
Role: Phase 7.3B 6-Channel Split-Masked Multi-Year ST-GNN Dataset
Description: Loads contiguous 6-year daily panels (2021-01-01 -> 2026-12-17) from the
materialized TimescaleDB table gold_mandi_commodity_mat (with fast Silver Parquet fallback),
aligned to market_spatial_graph_v3.pt (1,466 polygon-validated nodes keyed by
canonical_market_id). Uses 6 leak-free input channels:
  ch0: norm_log_price   (bounded 3-day ffill strictly for input continuity)
  ch1: norm_log_volume  (0.0 when volume_observed == False — NEVER fake zero-arrival!)
  ch2: price_observed   (0.0 / 1.0)
  ch3: volume_observed  (0.0 / 1.0)
  ch4: sin(2*pi*doy/365.25)  (Kharif/Rabi seasonality)
  ch5: cos(2*pi*doy/365.25)
  ch6: local_rel_dev    (clipped causal (P_t - SMA_14(t))/SMA_14(t) — fixes Phase 6A gap!)
Includes Modality Dropout (vol_dropout_p) during training so ST_GNN v3 handles both
full-channel (CEDA/IDP/DMI token) and price-only live data.gov.in inference seamlessly.
Dependencies: torch, pandas, numpy, psycopg2 (optional DB), python-dotenv
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from torch.utils.data import Dataset

from src.data.apmc_dataset import IGNORE_INDEX

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def compute_v3_norm_stats(
    raw_price: np.ndarray,
    raw_volume: np.ndarray,
    price_obs: np.ndarray,
    vol_obs: np.ndarray,
) -> dict:
    """Computes train-only log1p mean/std strictly over genuinely observed entries."""
    op = raw_price[price_obs & (~np.isnan(raw_price)) & (raw_price > 0)]
    ov = raw_volume[vol_obs & (~np.isnan(raw_volume)) & (raw_volume >= 0)]
    lp = np.log1p(op) if len(op) else np.array([0.0], dtype=np.float32)
    lv = np.log1p(ov) if len(ov) else np.array([0.0], dtype=np.float32)
    return {
        "price_mean": float(np.mean(lp)),
        "price_std": float(max(1e-4, np.std(lp))),
        "vol_mean": float(np.mean(lv)),
        "vol_std": float(max(1e-4, np.std(lv))),
    }


def _load_commodity_frame_from_db(commodity: str, db_url: str) -> pd.DataFrame:
    import psycopg2

    with psycopg2.connect(db_url, connect_timeout=5) as conn:
        df = pd.read_sql_query(
            """
            SELECT record_date, canonical_market_id, modal_price_inr_q, arrival_tonnes,
                   price_observed, volume_observed
            FROM gold_mandi_commodity_mat
            WHERE commodity_name = %s
            ORDER BY record_date;
            """,
            conn,
            params=(commodity,),
        )
    df["record_date"] = pd.to_datetime(df["record_date"])
    return df


def _load_commodity_frame_from_parquet(commodity: str) -> pd.DataFrame:
    """Fallback loader straight from Silver split-grain Parquet partitions."""
    p_frames = []
    for src in ("idp_old", "idp_new", "data_gov_in"):
        for fp in glob.glob(str(BASE_DIR / "data" / "silver" / "market_prices_daily" / src / "*.parquet")):
            sub = pd.read_parquet(
                fp,
                columns=["record_date", "canonical_market_id", "commodity_name", "source_rank", "modal_price", "price_observed"],
            )
            sub = sub[(sub["commodity_name"] == commodity) & sub["price_observed"] & (sub["modal_price"] > 0)]
            if not sub.empty:
                p_frames.append(sub)
    p_all = pd.concat(p_frames, ignore_index=True)
    p_all["record_date"] = pd.to_datetime(p_all["record_date"])
    win_p = p_all.groupby(["record_date", "canonical_market_id"], as_index=False)["source_rank"].max()
    p_best = p_all.merge(win_p, on=["record_date", "canonical_market_id", "source_rank"], how="inner")
    p_agg = p_best.groupby(["record_date", "canonical_market_id"], as_index=False)["modal_price"].median()
    p_agg.rename(columns={"modal_price": "modal_price_inr_q"}, inplace=True)
    p_agg["price_observed"] = True

    a_frames = []
    for src in ("idp_old", "idp_new"):
        for fp in glob.glob(str(BASE_DIR / "data" / "silver" / "market_arrivals_daily" / src / "*.parquet")):
            sub = pd.read_parquet(
                fp,
                columns=["record_date", "canonical_market_id", "commodity_name", "source_rank", "arrival_tonnes", "volume_observed"],
            )
            sub = sub[(sub["commodity_name"] == commodity) & sub["volume_observed"] & sub["arrival_tonnes"].notna()]
            if not sub.empty:
                a_frames.append(sub)
    a_all = pd.concat(a_frames, ignore_index=True)
    a_all["record_date"] = pd.to_datetime(a_all["record_date"])
    a_best = a_all.sort_values("source_rank", ascending=False).drop_duplicates(["record_date", "canonical_market_id"])
    a_best = a_best[["record_date", "canonical_market_id", "arrival_tonnes", "volume_observed"]]

    merged = p_agg.merge(a_best, on=["record_date", "canonical_market_id"], how="outer")
    merged["price_observed"] = merged["price_observed"].fillna(False).astype(bool)
    merged["volume_observed"] = merged["volume_observed"].fillna(False).astype(bool)
    return merged


def prepare_v3_matrices(
    graph_path: str | Path,
    commodity: str = "Tomato",
    *,
    prefer_db: bool = True,
) -> dict:
    """Aligns 6-year split-grain panel onto canonical_market_id nodes of v3 graph."""
    load_dotenv(BASE_DIR / ".env")
    graph_data = torch.load(graph_path, weights_only=False)
    node_mapping = graph_data["node_mapping"]
    aligned_ids = sorted(node_mapping.keys(), key=lambda k: node_mapping[k])

    db_url = os.environ.get("DB_URL", "").strip()
    df = None
    if prefer_db and db_url:
        try:
            df = _load_commodity_frame_from_db(commodity, db_url)
            if df.empty:
                df = None
        except Exception as exc:
            print(f"[WARN] gold_mandi_commodity_mat unavailable ({exc}); falling back to Silver Parquet.")
    if df is None:
        df = _load_commodity_frame_from_parquet(commodity)

    df = df[df["canonical_market_id"].isin(node_mapping)].copy()
    full_dates = pd.date_range(df["record_date"].min(), df["record_date"].max(), freq="D")

    pv_p = df.pivot_table(index="record_date", columns="canonical_market_id", values="modal_price_inr_q", aggfunc="median")
    pv_p = pv_p.reindex(index=full_dates, columns=aligned_ids)
    pv_v = df.pivot_table(index="record_date", columns="canonical_market_id", values="arrival_tonnes", aggfunc="max")
    pv_v = pv_v.reindex(index=full_dates, columns=aligned_ids)

    raw_price = pv_p.to_numpy(dtype=np.float32)
    raw_volume = pv_v.to_numpy(dtype=np.float32)
    price_obs = (~np.isnan(raw_price)) & (raw_price > 0)
    vol_obs = (~np.isnan(raw_volume)) & (raw_volume >= 0)
    raw_volume = np.nan_to_num(raw_volume, nan=0.0)

    return {
        "raw_price": raw_price,
        "raw_volume": raw_volume,
        "price_obs": price_obs,
        "vol_obs": vol_obs,
        "dates": full_dates,
        "node_mapping": node_mapping,
        "commodity": commodity,
    }


class APMCDatasetV3(Dataset):
    """6-channel split-masked dataset with seasonal encoding and training Modality Dropout."""

    def __init__(
        self,
        panel: dict,
        *,
        seq_len: int = 14,
        horizon: int = 7,
        start_date: str | None = None,
        end_date: str | None = None,
        norm_stats: dict | None = None,
        vol_dropout_p: float = 0.0,
        force_drop_volume: bool = False,
        seed: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.horizon = horizon
        self.vol_dropout_p = float(vol_dropout_p)
        self.force_drop_volume = bool(force_drop_volume)
        self.rng = np.random.default_rng(seed)

        dates = panel["dates"]
        mask = np.ones(len(dates), dtype=bool)
        if start_date:
            mask &= dates >= pd.Timestamp(start_date)
        if end_date:
            mask &= dates <= pd.Timestamp(end_date)

        self.dates = dates[mask]
        raw_price = panel["raw_price"][mask]
        raw_volume = panel["raw_volume"][mask]
        price_obs = panel["price_obs"][mask]
        vol_obs = panel["vol_obs"][mask] & (not force_drop_volume)
        self.node_mapping = panel["node_mapping"]
        self.num_nodes = len(self.node_mapping)

        if norm_stats is None:
            norm_stats = compute_v3_norm_stats(raw_price, raw_volume, price_obs, vol_obs)
        self.norm_stats = norm_stats

        self.features, self.targets = self._build_tensors(
            raw_price, raw_volume, price_obs, vol_obs, self.dates, norm_stats
        )

    def _build_tensors(
        self,
        raw_price: np.ndarray,
        raw_volume: np.ndarray,
        price_obs: np.ndarray,
        vol_obs: np.ndarray,
        dates: pd.DatetimeIndex,
        norm_stats: dict,
    ):
        num_days, num_nodes = raw_price.shape

        # Bounded causal 3-day ffill strictly for input continuity; mask remains exact observed
        filled_price = pd.DataFrame(raw_price).ffill(limit=3).to_numpy(dtype=np.float32)
        valid_fp = (~np.isnan(filled_price)) & (filled_price > 0)
        norm_p = np.zeros_like(raw_price, dtype=np.float32)
        norm_p[valid_fp] = (np.log1p(filled_price[valid_fp]) - norm_stats["price_mean"]) / norm_stats["price_std"]

        norm_v = np.zeros_like(raw_volume, dtype=np.float32)
        norm_v[vol_obs] = (np.log1p(raw_volume[vol_obs]) - norm_stats["vol_mean"]) / norm_stats["vol_std"]

        p_ch = price_obs.astype(np.float32)
        v_ch = vol_obs.astype(np.float32)

        doy = dates.dayofyear.to_numpy(dtype=np.float32)[:, None]
        angle = 2.0 * np.pi * doy / 365.25
        sin_doy = np.broadcast_to(np.sin(angle), (num_days, num_nodes)).copy()
        cos_doy = np.broadcast_to(np.cos(angle), (num_days, num_nodes)).copy()

        # Causal 14-day observed SMA (used BOTH for target labels and ch6 local relative deviation!)
        sma_14 = pd.DataFrame(raw_price).rolling(window=self.seq_len, min_periods=3).mean().to_numpy(dtype=np.float32)

        local_rel_dev = np.zeros_like(raw_price, dtype=np.float32)
        valid_dev = valid_fp & (~np.isnan(sma_14)) & (sma_14 > 0)
        local_rel_dev[valid_dev] = np.clip((filled_price[valid_dev] - sma_14[valid_dev]) / sma_14[valid_dev], -2.0, 2.0)

        # [T, N, 7]
        features = np.stack([norm_p, norm_v, p_ch, v_ch, sin_doy, cos_doy, local_rel_dev], axis=-1)

        # Causal target labels (Crash <= -20%, Spike >= +20% relative to SMA_14(t))
        targets = np.full((num_days, num_nodes), IGNORE_INDEX, dtype=np.int64)
        for t in range(num_days - self.horizon):
            fut_obs = price_obs[t + self.horizon]
            fut_p = raw_price[t + self.horizon]
            base = sma_14[t]
            valid = fut_obs & (~np.isnan(fut_p)) & (fut_p > 0) & (~np.isnan(base)) & (base > 0)
            if not np.any(valid):
                continue
            rel = (fut_p[valid] - base[valid]) / base[valid]
            cls = np.zeros(int(valid.sum()), dtype=np.int64)
            cls[rel <= -0.20] = 1
            cls[rel >= 0.20] = 2
            targets[t, valid] = cls

        return torch.tensor(features, dtype=torch.float32), torch.tensor(targets, dtype=torch.long)

    def __len__(self) -> int:
        return max(0, len(self.features) - self.seq_len - self.horizon + 1)

    def __getitem__(self, idx: int):
        # X: [N, L, 6], Y: [N]
        X = self.features[idx : idx + self.seq_len].transpose(0, 1).contiguous()
        if self.vol_dropout_p > 0.0 and self.rng.random() < self.vol_dropout_p:
            # Teach ST_GNN v3 to stay accurate when live data.gov.in provides no arrival volumes
            X = X.clone()
            X[:, :, 1] = 0.0
            X[:, :, 3] = 0.0
        Y = self.targets[idx + self.seq_len - 1]
        return X, Y
