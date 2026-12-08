"""
File: src/models/st_gnn.py
Role: Core ML Architecture
Description: Spatio-Temporal Graph Neural Network combining Causal Dilated Temporal
Convolutions (TCN) to capture 14-day rolling price/volume momentum without future leakage,
and Graph Attention Networks v2 (GATv2Conv) with proper batched graph indexing and
preserved explicit self-loops for dynamic spatial contagion modeling.
Dependencies: torch, torch_geometric
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class CausalConv1dBlock(nn.Module):
    """Causal 1D dilated convolution block with residual projection."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, C, L]
        x_pad = F.pad(x, (self.left_pad, 0))
        out = self.conv(x_pad)
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        return F.relu(out + self.residual(x))


class ST_GNN(nn.Module):
    def __init__(self, num_nodes: int, in_channels: int = 3, hidden_channels: int = 32, out_channels: int = 3, seq_len: int = 14, heads: int = 2):
        """
        Args:
            num_nodes: Total number of APMC markets (vertices).
            in_channels: Input channels per node (default 3: norm_log_price, norm_log_volume, is_observed).
            hidden_channels: Hidden feature dimensionality.
            out_channels: Target classes (0=Stable, 1=Crash, 2=Spike).
            seq_len: Historical window length (default 14 days).
            heads: Number of GATv2 attention heads.
        """
        super().__init__()

        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.hidden_channels = hidden_channels
        self.heads = heads

        # 1. Causal Dilated Temporal Convolutional Network (receptive field covers 14-day horizon)
        self.tcn_block1 = CausalConv1dBlock(in_channels, hidden_channels, kernel_size=3, dilation=1)
        self.tcn_block2 = CausalConv1dBlock(hidden_channels, hidden_channels, kernel_size=3, dilation=2)
        self.tcn_block3 = CausalConv1dBlock(hidden_channels, hidden_channels, kernel_size=3, dilation=4)

        # Combine final causal timestep with temporal mean summary (compact, seq_len-agnostic)
        self.temporal_proj = nn.Linear(hidden_channels * 2, hidden_channels)

        # 2. Spatial Block: Dynamic Graph Attention v2 (preserving explicit graph self-loops)
        self.gat = GATv2Conv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            heads=heads,
            concat=False,
            dropout=0.15,
            edge_dim=1,
            add_self_loops=False,
        )

        # 3. Classifier Head with residual skip from temporal summary
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, out_channels),
        )

    def _batch_graph(self, edge_index: torch.Tensor, edge_weight: torch.Tensor, batch_size: int):
        """Builds block-diagonal batched edge_index/edge_weight dynamically for any batch_size >= 1."""
        offsets = torch.arange(batch_size, device=edge_index.device, dtype=edge_index.dtype).view(batch_size, 1, 1) * self.num_nodes
        batched_edge_index = (edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1)
        batched_edge_weight = edge_weight.repeat(batch_size)
        return batched_edge_index, batched_edge_weight

    def _encode_temporal(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        t_in = x.reshape(batch_size * self.num_nodes, self.seq_len, self.in_channels).permute(0, 2, 1)
        t_h = self.tcn_block1(t_in)
        t_h = self.tcn_block2(t_h)
        t_h = self.tcn_block3(t_h)
        last_step = t_h[:, :, -1]
        mean_pool = t_h.mean(dim=-1)
        return F.relu(self.temporal_proj(torch.cat([last_step, mean_pool], dim=-1)))

    def forward_with_attention(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor):
        """Forward pass returning (logits, (att_edge_index, att_weights)) for XAI attribution."""
        batch_size = x.size(0)
        temporal_emb = self._encode_temporal(x)
        b_edge_index, b_edge_weight = self._batch_graph(edge_index, edge_weight, batch_size)
        gat_out, (att_edge_index, att_weights) = self.gat(
            temporal_emb, b_edge_index, edge_attr=b_edge_weight.unsqueeze(-1), return_attention_weights=True
        )
        spatial_emb = F.elu(gat_out)
        fused = torch.cat([temporal_emb, spatial_emb], dim=-1)
        logits = self.classifier(fused).reshape(batch_size, self.num_nodes, -1)
        return logits, (att_edge_index, att_weights)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor):
        """
        Trace-clean forward pass for training and dynamic-batch ONNX export.
        Args:
            x: [batch_size, num_nodes, seq_len, in_channels]
            edge_index: [2, num_edges]
            edge_weight: [num_edges]
        """
        batch_size = x.size(0)
        temporal_emb = self._encode_temporal(x)
        b_edge_index, b_edge_weight = self._batch_graph(edge_index, edge_weight, batch_size)
        spatial_emb = F.elu(self.gat(temporal_emb, b_edge_index, edge_attr=b_edge_weight.unsqueeze(-1)))
        fused = torch.cat([temporal_emb, spatial_emb], dim=-1)
        return self.classifier(fused).reshape(batch_size, self.num_nodes, -1)
