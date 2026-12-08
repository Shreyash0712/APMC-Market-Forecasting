"""
File: src/models/baselines.py
Role: Forecasting Baselines & Spatial Architecture Ablations
Description: Implements controlled baseline and spatial-ablation architectures matched to
ST_GNN v2 (TemporalCausalTCN without graph layers, GCN_TCN, GraphSAGE_TCN) as well as
leak-free tabular feature construction for GBDT and classical persistence/seasonal/prior
baselines over the exact same embargoed chronological windows and IGNORE_INDEX masks.
Dependencies: torch, torch_geometric, numpy, pandas, src.models.st_gnn, src.data.apmc_dataset
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv

from src.data.apmc_dataset import IGNORE_INDEX
from src.models.st_gnn import CausalConv1dBlock


class _BaseTemporalTCNBackbone(nn.Module):
    """Shared Causal Dilated TCN encoder + batched graph helper matching ST_GNN v2."""

    def __init__(self, num_nodes: int, in_channels: int = 3, hidden_channels: int = 32, seq_len: int = 14):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.seq_len = seq_len

        self.tcn_block1 = CausalConv1dBlock(in_channels, hidden_channels, kernel_size=3, dilation=1)
        self.tcn_block2 = CausalConv1dBlock(hidden_channels, hidden_channels, kernel_size=3, dilation=2)
        self.tcn_block3 = CausalConv1dBlock(hidden_channels, hidden_channels, kernel_size=3, dilation=4)
        self.temporal_proj = nn.Linear(hidden_channels * 2, hidden_channels)

    def _encode_temporal(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        t_in = x.reshape(batch_size * self.num_nodes, self.seq_len, self.in_channels).permute(0, 2, 1)
        t_h = self.tcn_block1(t_in)
        t_h = self.tcn_block2(t_h)
        t_h = self.tcn_block3(t_h)
        last_step = t_h[:, :, -1]
        mean_pool = t_h.mean(dim=-1)
        return F.relu(self.temporal_proj(torch.cat([last_step, mean_pool], dim=-1)))

    def _batch_graph(self, edge_index: torch.Tensor, edge_weight: torch.Tensor, batch_size: int):
        offsets = (
            torch.arange(batch_size, device=edge_index.device, dtype=edge_index.dtype).view(batch_size, 1, 1)
            * self.num_nodes
        )
        batched_edge_index = (edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1)
        batched_edge_weight = edge_weight.repeat(batch_size)
        return batched_edge_index, batched_edge_weight


class TemporalCausalTCN(_BaseTemporalTCNBackbone):
    """
    Spatial ablation of ST_GNN v2: identical Causal Dilated TCN + temporal projection,
    with all spatial graph message passing removed.
    """

    def __init__(self, num_nodes: int, in_channels: int = 3, hidden_channels: int = 32, out_channels: int = 3, seq_len: int = 14):
        super().__init__(num_nodes=num_nodes, in_channels=in_channels, hidden_channels=hidden_channels, seq_len=seq_len)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None, edge_weight: torch.Tensor | None = None):
        batch_size = x.size(0)
        temporal_emb = self._encode_temporal(x)
        return self.classifier(temporal_emb).reshape(batch_size, self.num_nodes, -1)


class GCN_TCN(_BaseTemporalTCNBackbone):
    """Alternative GNN backbone replacing GATv2Conv with weighted GCNConv."""

    def __init__(self, num_nodes: int, in_channels: int = 3, hidden_channels: int = 32, out_channels: int = 3, seq_len: int = 14):
        super().__init__(num_nodes=num_nodes, in_channels=in_channels, hidden_channels=hidden_channels, seq_len=seq_len)
        self.gcn = GCNConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            add_self_loops=False,
            normalize=True,
        )
        self.dropout = nn.Dropout(0.15)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor):
        batch_size = x.size(0)
        temporal_emb = self._encode_temporal(x)
        b_edge_index, b_edge_weight = self._batch_graph(edge_index, edge_weight, batch_size)
        spatial_emb = F.elu(self.dropout(self.gcn(temporal_emb, b_edge_index, edge_weight=b_edge_weight)))
        fused = torch.cat([temporal_emb, spatial_emb], dim=-1)
        return self.classifier(fused).reshape(batch_size, self.num_nodes, -1)


class GraphSAGE_TCN(_BaseTemporalTCNBackbone):
    """Alternative GNN backbone replacing GATv2Conv with unweighted inductive SAGEConv."""

    def __init__(self, num_nodes: int, in_channels: int = 3, hidden_channels: int = 32, out_channels: int = 3, seq_len: int = 14):
        super().__init__(num_nodes=num_nodes, in_channels=in_channels, hidden_channels=hidden_channels, seq_len=seq_len)
        self.sage = SAGEConv(in_channels=hidden_channels, out_channels=hidden_channels, aggr="mean")
        self.dropout = nn.Dropout(0.15)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor):
        batch_size = x.size(0)
        temporal_emb = self._encode_temporal(x)
        b_edge_index, _ = self._batch_graph(edge_index, edge_weight, batch_size)
        spatial_emb = F.elu(self.dropout(self.sage(temporal_emb, b_edge_index)))
        fused = torch.cat([temporal_emb, spatial_emb], dim=-1)
        return self.classifier(fused).reshape(batch_size, self.num_nodes, -1)


def build_spatial_neighbor_index(edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int, top_k_nbrs: int = 3):
    """
    Precomputes normalized non-self spatial adjacency matrix W_nbr [N, N] and top-k neighbor
    indices [N, top_k_nbrs] (with -1 padding when a node has fewer than top_k_nbrs neighbors).
    """
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    w = edge_weight.cpu().numpy()

    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    top_nbrs = np.full((num_nodes, top_k_nbrs), -1, dtype=np.int64)

    for node in range(num_nodes):
        mask = (dst == node) & (src != node)
        nbr_ids = src[mask]
        nbr_w = w[mask]
        if len(nbr_ids) == 0:
            continue
        order = np.argsort(nbr_w)[::-1]
        nbr_ids = nbr_ids[order]
        nbr_w = nbr_w[order]
        w_sum = float(np.sum(nbr_w))
        if w_sum > 0:
            adj[node, nbr_ids] = nbr_w / w_sum
        k_fill = min(top_k_nbrs, len(nbr_ids))
        top_nbrs[node, :k_fill] = nbr_ids[:k_fill]

    return adj, top_nbrs


def build_tabular_dataset(dataset, adj_norm: np.ndarray, top_nbrs: np.ndarray):
    """
    Extracts leak-free tabular features and valid target labels from an APMCDataset split.
    Features per valid (window, node):
      - 14d local norm_log_price, norm_log_volume, is_observed (42)
      - 7 local temporal summary stats (last/mean/std price, 3d & 7d momentum, obs_count, mean_vol)
      - 14d Gaussian-weighted neighbor mean price, volume, obs + latest local-vs-neighbor spread (43)
      - Top-3 spatial neighbors' recent price/lag-7 price/volume/obs (12)
    Returns:
      X_tab [M, 104], y_valid [M], node_ids [M], window_ids [M]
    """
    x_rows = []
    y_rows = []
    node_rows = []
    win_rows = []

    top_k = top_nbrs.shape[1]
    for w_idx in range(len(dataset)):
        x_win, y_win = dataset[w_idx]  # x_win: [N, L, 3], y_win: [N]
        y_np = y_win.numpy()
        valid_nodes = np.where(y_np != IGNORE_INDEX)[0]
        if len(valid_nodes) == 0:
            continue

        x_np = x_win.numpy()  # [N, L, 3]
        p = x_np[:, :, 0]
        v = x_np[:, :, 1]
        o = x_np[:, :, 2]

        # Spatial neighbor weighted means across all N nodes: [N, L]
        nbr_p = adj_norm @ p
        nbr_v = adj_norm @ v
        nbr_o = adj_norm @ o

        p_val = p[valid_nodes]
        v_val = v[valid_nodes]
        o_val = o[valid_nodes]
        nbr_p_val = nbr_p[valid_nodes]
        nbr_v_val = nbr_v[valid_nodes]
        nbr_o_val = nbr_o[valid_nodes]

        summary = np.column_stack([
            p_val[:, -1],
            np.mean(p_val, axis=1),
            np.std(p_val, axis=1),
            p_val[:, -1] - p_val[:, -4],
            p_val[:, -1] - p_val[:, -8],
            np.sum(o_val, axis=1),
            np.mean(v_val, axis=1),
            p_val[:, -1] - nbr_p_val[:, -1],
        ])

        nbr_top_feats = np.zeros((len(valid_nodes), top_k * 4), dtype=np.float32)
        for j, nid in enumerate(valid_nodes):
            for k in range(top_k):
                nbr_id = top_nbrs[nid, k]
                if nbr_id >= 0:
                    base = k * 4
                    nbr_top_feats[j, base] = p[nbr_id, -1]
                    nbr_top_feats[j, base + 1] = p[nbr_id, -8]
                    nbr_top_feats[j, base + 2] = v[nbr_id, -1]
                    nbr_top_feats[j, base + 3] = o[nbr_id, -1]

        feats = np.hstack([
            p_val,
            v_val,
            o_val,
            summary,
            nbr_p_val,
            nbr_v_val,
            nbr_o_val,
            nbr_top_feats,
        ]).astype(np.float32)

        x_rows.append(feats)
        y_rows.append(y_np[valid_nodes])
        node_rows.append(valid_nodes)
        win_rows.append(np.full(len(valid_nodes), w_idx, dtype=np.int64))

    return (
        np.vstack(x_rows),
        np.concatenate(y_rows),
        np.concatenate(node_rows),
        np.concatenate(win_rows),
    )


def evaluate_classical_baselines(
    panel: dict,
    train_dataset,
    test_start: int,
    test_end: int,
    seq_len: int = 14,
    horizon: int = 7,
    tau_prob: float = 0.10,
) -> dict:
    """
    Computes leak-free classical baselines on the exact test windows of test_dataset:
      1. Prior / Historical Class Frequency (constant empirical train-split distribution)
      2. Persistence (Latest Realized Shift): most recent observed 7-day shift Y[s] with s+7 <= t
      3. 7-Day Seasonal Naive: current latest observed price P_last(t) relative to SMA_14(t)
    Returns a dict mapping baseline_name -> {"y_true": np.ndarray, "y_prob": np.ndarray}.
    """
    train_targets = train_dataset.targets.numpy()
    valid_train = train_targets[train_targets != IGNORE_INDEX]
    counts = np.bincount(valid_train, minlength=3).astype(np.float64)
    prior_probs = counts / np.sum(counts)

    raw_price = panel["raw_price"][test_start:test_end]
    observed_mask = panel["observed_mask"][test_start:test_end]
    num_days, num_nodes = raw_price.shape

    df_raw = pd.DataFrame(raw_price)
    sma_14 = df_raw.rolling(window=seq_len, min_periods=3).mean().to_numpy(dtype=np.float32)
    filled_price = df_raw.ffill(limit=3).to_numpy(dtype=np.float32)

    # Precompute realized 7-day relative shift at each day s >= horizon using only prices up to s
    realized_rel = np.full((num_days, num_nodes), np.nan, dtype=np.float32)
    for s in range(horizon, num_days):
        obs_s = observed_mask[s] & (~np.isnan(raw_price[s])) & (raw_price[s] > 0)
        base_s = sma_14[s - horizon]
        valid_s = obs_s & (~np.isnan(base_s)) & (base_s > 0)
        realized_rel[s, valid_s] = (raw_price[s, valid_s] - base_s[valid_s]) / base_s[valid_s]

    y_true_all = []
    prior_prob_all = []
    persist_prob_all = []
    seasonal_prob_all = []

    num_windows = max(0, num_days - seq_len - horizon + 1)
    for w in range(num_windows):
        t = w + seq_len - 1
        future_obs = observed_mask[t + horizon]
        future_price = raw_price[t + horizon]
        base_t = sma_14[t]

        valid_target = (
            future_obs
            & (~np.isnan(future_price))
            & (future_price > 0)
            & (~np.isnan(base_t))
            & (base_t > 0)
        )
        nodes = np.where(valid_target)[0]
        if len(nodes) == 0:
            continue

        rel_future = (future_price[nodes] - base_t[nodes]) / base_t[nodes]
        y_w = np.zeros(len(nodes), dtype=np.int64)
        y_w[rel_future <= -0.20] = 1
        y_w[rel_future >= 0.20] = 2
        y_true_all.append(y_w)

        prior_prob_all.append(np.tile(prior_probs, (len(nodes), 1)))

        # 7-Day Seasonal Naive: use current price (7 days prior to t+7) vs SMA_14(t)
        p_curr = filled_price[t, nodes]
        valid_curr = (~np.isnan(p_curr)) & (p_curr > 0)
        r_seasonal = np.zeros(len(nodes), dtype=np.float64)
        r_seasonal[valid_curr] = (p_curr[valid_curr] - base_t[nodes[valid_curr]]) / base_t[nodes[valid_curr]]
        seasonal_prob_all.append(_rel_shift_to_probs(r_seasonal, tau_prob, prior_probs, valid_curr))

        # Persistence (t-1 / latest realized shift carried forward without future leakage)
        r_persist = np.zeros(len(nodes), dtype=np.float64)
        has_persist = np.zeros(len(nodes), dtype=bool)
        for i, nid in enumerate(nodes):
            # Look back from day t down to t - seq_len + 1 for most recent realized 7-day shift
            for s in range(t, max(horizon - 1, t - seq_len), -1):
                val = realized_rel[s, nid]
                if not np.isnan(val):
                    r_persist[i] = float(val)
                    has_persist[i] = True
                    break
        persist_prob_all.append(_rel_shift_to_probs(r_persist, tau_prob, prior_probs, has_persist))

    y_true = np.concatenate(y_true_all)
    return {
        "Prior (Train Frequency)": {"y_true": y_true, "y_prob": np.vstack(prior_prob_all)},
        "Persistence (Latest Realized Shift)": {"y_true": y_true, "y_prob": np.vstack(persist_prob_all)},
        "7-Day Seasonal Naive (P_t -> P_{t+7})": {"y_true": y_true, "y_prob": np.vstack(seasonal_prob_all)},
    }


def _rel_shift_to_probs(rel_shift: np.ndarray, tau: float, fallback_prior: np.ndarray, has_signal: np.ndarray) -> np.ndarray:
    """
    Converts a continuous relative price deviation r into calibrated-ordering probabilities
    around the +/-20% Crash/Spike thresholds:
      logits = [0, (-r - 0.20)/tau, (r - 0.20)/tau]
    Preserves exact +/-20% hard decision boundary at argmax while ranking Crash/Spike smoothly.
    """
    logits = np.zeros((len(rel_shift), 3), dtype=np.float64)
    logits[:, 1] = (-rel_shift - 0.20) / tau
    logits[:, 2] = (rel_shift - 0.20) / tau
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    probs[~has_signal] = fallback_prior
    return probs
