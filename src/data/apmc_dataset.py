"""
File: src/data/apmc_dataset.py
Role: ML Data Pipeline
Description: Leak-free PyTorch Dataset for the Spatio-Temporal Graph Neural Network.
Builds contiguous daily panels keyed by canonical (state, district, market) identifiers,
preserves observation masks to avoid missing-data zero-price Crash artifacts, normalizes
log-price and log-arrival features strictly from training-slice statistics, and assigns
ignore_index (-100) to unobserved targets.
Dependencies: torch, pandas, numpy
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


def compute_normalization_stats(raw_price: np.ndarray, raw_volume: np.ndarray, observed_mask: np.ndarray) -> dict:
    """Computes log1p mean/std strictly over observed entries in the training split."""
    obs_prices = raw_price[observed_mask & (raw_price > 0)]
    obs_vols = raw_volume[observed_mask & (raw_volume >= 0)]

    log_p = np.log1p(obs_prices) if len(obs_prices) > 0 else np.array([0.0], dtype=np.float32)
    log_v = np.log1p(obs_vols) if len(obs_vols) > 0 else np.array([0.0], dtype=np.float32)

    return {
        "price_mean": float(np.mean(log_p)),
        "price_std": float(max(1e-4, np.std(log_p))),
        "vol_mean": float(np.mean(log_v)),
        "vol_std": float(max(1e-4, np.std(log_v))),
    }


def prepare_commodity_matrices(data_path: str, graph_path: str, commodity: str = "Tomato"):
    """
    Loads raw CSV for a single commodity and aligns it to the canonical spatial graph
    over a contiguous daily calendar index.

    Returns:
        dict with raw_price [T, N], raw_volume [T, N], observed_mask [T, N], dates, node_mapping
    """
    graph_data = torch.load(graph_path, weights_only=False)
    node_mapping = graph_data["node_mapping"]
    aligned_columns = sorted(node_mapping.keys(), key=lambda k: node_mapping[k])

    dtypes = {
        "state_name": "str",
        "district_name": "str",
        "market_center_name": "str",
        "commodity_name": "str",
        "arrival_quantity": "float32",
        "modal_price": "float32",
    }
    df = pd.read_csv(
        data_path,
        usecols=["date", "state_name", "district_name", "market_center_name", "commodity_name", "arrival_quantity", "modal_price"],
        dtype=dtypes,
        parse_dates=["date"],
    )
    df = df[df["commodity_name"].str.strip().str.lower() == commodity.strip().lower()].copy()
    if df.empty:
        raise ValueError(f"No rows found for commodity '{commodity}' in {data_path}.")

    # Detect whether graph uses canonical keys ('Market | District, State') or legacy short names
    sample_key = aligned_columns[0]
    if " | " in sample_key:
        df["node_key"] = (
            df["market_center_name"].str.strip()
            + " | "
            + df["district_name"].str.strip()
            + ", "
            + df["state_name"].str.strip()
        )
    else:
        df["node_key"] = df["market_center_name"].str.strip()

    # Keep strictly positive valid prices as observed market quotations
    df.loc[df["modal_price"] <= 0, "modal_price"] = np.nan

    full_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")

    pivot_price = df.pivot_table(index="date", columns="node_key", values="modal_price", aggfunc="mean")
    pivot_price = pivot_price.reindex(index=full_dates, columns=aligned_columns)

    pivot_vol = df.pivot_table(index="date", columns="node_key", values="arrival_quantity", aggfunc="sum")
    pivot_vol = pivot_vol.reindex(index=full_dates, columns=aligned_columns)

    observed_mask = pivot_price.notna().to_numpy(dtype=bool)
    raw_price = pivot_price.to_numpy(dtype=np.float32)
    raw_volume = np.nan_to_num(pivot_vol.to_numpy(dtype=np.float32), nan=0.0)
    raw_volume = np.maximum(0.0, raw_volume)

    return {
        "raw_price": raw_price,
        "raw_volume": raw_volume,
        "observed_mask": observed_mask,
        "dates": full_dates,
        "node_mapping": node_mapping,
    }


class APMCDataset(Dataset):
    """Sliding-window spatio-temporal dataset over a contiguous date slice."""

    def __init__(
        self,
        data_path: str,
        graph_path: str,
        commodity: str = "Tomato",
        seq_len: int = 14,
        horizon: int = 7,
        day_start: int = 0,
        day_end: int | None = None,
        norm_stats: dict | None = None,
        preloaded: dict | None = None,
    ):
        self.seq_len = seq_len
        self.horizon = horizon
        self.commodity = commodity

        panel = preloaded if preloaded is not None else prepare_commodity_matrices(data_path, graph_path, commodity)
        self.node_mapping = panel["node_mapping"]
        self.num_nodes = len(self.node_mapping)

        total_days = len(panel["dates"])
        end_idx = total_days if day_end is None else min(day_end, total_days)
        raw_price = panel["raw_price"][day_start:end_idx]
        raw_volume = panel["raw_volume"][day_start:end_idx]
        observed_mask = panel["observed_mask"][day_start:end_idx]

        if norm_stats is None:
            norm_stats = compute_normalization_stats(raw_price, raw_volume, observed_mask)
        self.norm_stats = norm_stats

        self.features, self.targets = self._build_tensors(raw_price, raw_volume, observed_mask, norm_stats)

    def _build_tensors(
        self,
        raw_price: np.ndarray,
        raw_volume: np.ndarray,
        observed_mask: np.ndarray,
        norm_stats: dict,
    ):
        num_days, num_nodes = raw_price.shape

        # Bounded forward-fill (max 3 days) ONLY for feature continuity; mask stays strictly true-observed
        df_price = pd.DataFrame(raw_price).ffill(limit=3)
        filled_price = df_price.to_numpy(dtype=np.float32)
        valid_feat_price = ~np.isnan(filled_price) & (filled_price > 0)

        norm_price = np.zeros_like(raw_price, dtype=np.float32)
        norm_price[valid_feat_price] = (
            np.log1p(filled_price[valid_feat_price]) - norm_stats["price_mean"]
        ) / norm_stats["price_std"]

        norm_vol = np.zeros_like(raw_volume, dtype=np.float32)
        obs_vol_mask = observed_mask & (raw_volume >= 0)
        norm_vol[obs_vol_mask] = (
            np.log1p(raw_volume[obs_vol_mask]) - norm_stats["vol_mean"]
        ) / norm_stats["vol_std"]

        obs_channel = observed_mask.astype(np.float32)
        # Shape: [T, N, 3]
        features = np.stack([norm_price, norm_vol, obs_channel], axis=-1)

        # Compute causal rolling 14-day observed mean for target baseline (min 3 real observations)
        df_raw_obs = pd.DataFrame(raw_price)
        sma_14 = df_raw_obs.rolling(window=self.seq_len, min_periods=3).mean().to_numpy(dtype=np.float32)

        targets = np.full((num_days, num_nodes), IGNORE_INDEX, dtype=np.int64)
        for t in range(num_days - self.horizon):
            future_obs = observed_mask[t + self.horizon]
            future_price = raw_price[t + self.horizon]
            baseline = sma_14[t]

            valid_target = future_obs & (~np.isnan(future_price)) & (future_price > 0) & (~np.isnan(baseline)) & (baseline > 0)
            if not np.any(valid_target):
                continue

            rel_change = np.zeros(num_nodes, dtype=np.float32)
            rel_change[valid_target] = (future_price[valid_target] - baseline[valid_target]) / baseline[valid_target]

            # Default valid targets to Stable (0), then mark Crash (1) and Spike (2)
            targets[t, valid_target] = 0
            targets[t, valid_target & (rel_change <= -0.20)] = 1
            targets[t, valid_target & (rel_change >= 0.20)] = 2

        return torch.tensor(features, dtype=torch.float32), torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.features) - self.seq_len - self.horizon + 1)

    def __getitem__(self, idx):
        """
        Returns:
            X: Tensor of shape [num_nodes, seq_len, 3] (norm_log_price, norm_log_volume, is_observed)
            Y: Tensor of shape [num_nodes] with classes {0, 1, 2} or IGNORE_INDEX (-100)
        """
        # Transpose [seq_len, num_nodes, C] -> [num_nodes, seq_len, C]
        X = self.features[idx : idx + self.seq_len].transpose(0, 1).contiguous()
        Y = self.targets[idx + self.seq_len - 1]
        return X, Y
