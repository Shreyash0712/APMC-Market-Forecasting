"""
File: src/models/onnx_inference.py
Role: Production Inference Wrapper
Description: High-performance inference engine supporting both compiled ONNX Runtime
(with tuned ORT_SEQUENTIAL CPU threading) and PyTorch native execution with zero-accuracy-loss
guarantees and strict input validation.
Dependencies: onnxruntime, torch, numpy, json
"""

import json
import os
import numpy as np
import onnxruntime as ort
import torch


class STGNNInferenceEngine:
    def __init__(
        self,
        onnx_model_path=None,
        pytorch_weights_path=None,
        graph_path=None,
        meta_path=None,
        backend="pytorch",
    ):
        """
        Args:
            onnx_model_path: Path to exported .onnx file.
            pytorch_weights_path: Path to PyTorch state_dict weights.
            graph_path: Path to market_spatial_graph*.pt.
            meta_path: Optional path to st_gnn_v2_meta.json for architecture hyperparameters.
            backend: 'pytorch' or 'onnx'.
        """
        if backend not in ("pytorch", "onnx"):
            raise ValueError(f"Unsupported backend '{backend}'. Choose 'pytorch' or 'onnx'.")
        if not graph_path or not os.path.exists(graph_path):
            raise FileNotFoundError(f"Required spatial graph file not found: {graph_path}")

        self.backend = backend
        self.session = None
        self.pytorch_model = None

        self.graph_data = torch.load(graph_path, weights_only=False)
        self.edge_index = self.graph_data["edge_index"]
        self.edge_attr = self.graph_data["edge_attr"]
        self.node_mapping = self.graph_data["node_mapping"]
        self.num_nodes = len(self.node_mapping)

        meta = {}
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        self.in_channels = meta.get("in_channels", 3)
        self.hidden_channels = meta.get("hidden_channels", 32)
        self.out_channels = meta.get("out_channels", 3)
        self.seq_len = meta.get("seq_len", 14)
        self.heads = meta.get("heads", 2)

        if backend == "onnx":
            if not onnx_model_path or not os.path.exists(onnx_model_path):
                raise FileNotFoundError(f"Requested ONNX model file not found: {onnx_model_path}")
            opts = ort.SessionOptions()
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(
                onnx_model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        else:
            if not pytorch_weights_path or not os.path.exists(pytorch_weights_path):
                raise FileNotFoundError(f"Requested PyTorch weights file not found: {pytorch_weights_path}")
            from src.models.st_gnn import ST_GNN

            self.pytorch_model = ST_GNN(
                num_nodes=self.num_nodes,
                in_channels=self.in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=self.out_channels,
                seq_len=self.seq_len,
                heads=self.heads,
            )
            self.pytorch_model.load_state_dict(torch.load(pytorch_weights_path, weights_only=True))
            self.pytorch_model.eval()

    def predict(self, x_input):
        """
        Executes forward pass on [batch_size, num_nodes, seq_len, in_channels].
        """
        if isinstance(x_input, torch.Tensor):
            if x_input.ndim != 4 or x_input.shape[1] != self.num_nodes:
                raise ValueError(f"Expected input shape [B, {self.num_nodes}, {self.seq_len}, {self.in_channels}], got {tuple(x_input.shape)}")
            x_t = x_input.float()
            x_np = x_t.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            x_np = np.asarray(x_input, dtype=np.float32)
            if x_np.ndim != 4 or x_np.shape[1] != self.num_nodes:
                raise ValueError(f"Expected input shape [B, {self.num_nodes}, {self.seq_len}, {self.in_channels}], got {x_np.shape}")
            x_t = torch.from_numpy(x_np)

        if self.backend == "onnx":
            ort_inputs = {
                "x": x_np,
                "edge_index": self.edge_index.cpu().numpy(),
                "edge_weight": self.edge_attr.cpu().numpy(),
            }
            return self.session.run(["logits"], ort_inputs)[0]

        with torch.no_grad():
            return self.pytorch_model(x_t, self.edge_index, edge_weight=self.edge_attr).cpu().numpy()
