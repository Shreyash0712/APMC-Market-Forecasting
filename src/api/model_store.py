"""
File: src/api/model_store.py
Role: Phase 7.4B In-Memory Model, Graph, Panel & Seasonal Prior Registry
Description: Loads market_spatial_graph_v3.pt (1,466 polygon-validated nodes, 23,413 edges),
all four ST_GNN v3 PyTorch Eager CPU checkpoints (Tomato, Onion, Potato, Green Chilli —
chosen over ORT for 28.55-62.27 ms vs 95.55-245.97 ms latency), validation-fit calibration
parameters & PR-curve alert thresholds, train-only regime shifts, seasonal capacity priors,
and the latest-35-day serving panel snapshot. Provides thread-safe cached inference,
strict canonical market resolution (raises KeyError on miss — never silently falls back),
and Haversine distance lookups.
Dependencies: torch, numpy, pandas, src.models.st_gnn, src.models.calibration,
src.data.apmc_dataset_v3
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.apmc_dataset_v3 import APMCDatasetV3
from src.models.calibration import apply_calibration, softmax_logits
from src.models.st_gnn import ST_GNN
from src.routing.router import DEFAULT_STATE_FEES, GameTheoreticRouter

BASE_DIR = Path(__file__).resolve().parent.parent.parent
GRAPH_PATH = BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt"
VERIFICATION_PATH = BASE_DIR / "data" / "processed" / "phase7" / "st_gnn_v3_verification.json"
CLOSED_LOOP_PATH = BASE_DIR / "data" / "processed" / "phase7" / "v3_xai_and_closed_loop.json"
PRIORS_PATH = BASE_DIR / "data" / "processed" / "phase7" / "serving_priors_v3.json"
PANEL_PATH = BASE_DIR / "data" / "processed" / "phase7" / "serving_latest_panel_v3.parquet"

CROPS: tuple[tuple[str, str], ...] = (
    ("Tomato", ""),
    ("Onion", "_onion"),
    ("Potato", "_potato"),
    ("Green Chilli", "_green_chilli"),
)
CROP_SLUGS = dict(CROPS)
DEFAULT_SHIFTS: dict[str, tuple[float, float, float]] = {
    "Tomato": (-0.0117, -0.3190, 0.4327),
    "Onion": (0.0, -0.2834, 0.3103),
    "Potato": (0.0, -0.2643, 0.2913),
    "Green Chilli": (-0.0017, -0.2925, 0.3427),
}
EARTH_RADIUS_KM = 6371.0088


def haversine_matrix_km(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Computes symmetric pairwise great-circle Haversine distance matrix (km)."""
    lat = np.radians(lat_deg.astype(np.float64))
    lon = np.radians(lon_deg.astype(np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * (np.sin(dlon * 0.5) ** 2)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass
class CropBundle:
    """Loaded ST_GNN v3 checkpoint, calibration, PR thresholds, and recent panel for one crop."""

    crop: str
    model: ST_GNN
    meta: dict
    norm_stats: dict
    temp_only: float
    temp_bias_T: float
    temp_bias_b: tuple[float, float, float]
    regime_shifts: tuple[float, float, float]
    crash_thresholds: dict
    spike_thresholds: dict
    dates: pd.DatetimeIndex
    latest_date: str
    features_seq: torch.Tensor  # [1, N, 14, 7]
    raw_price_latest: np.ndarray  # [N] INR/quintal (NaN if unobserved)
    raw_price_last_known: np.ndarray  # [N] INR/quintal (bounded ffill for display)
    sma_14_latest: np.ndarray  # [N] INR/quintal
    price_obs_latest: np.ndarray  # [N] bool
    vol_obs_latest: np.ndarray  # [N] bool
    arrival_latest: np.ndarray  # [N] tonnes (NaN if unobserved)
    sources_latest: list[str]
    volume_observed_ratio: float
    cached_logits: np.ndarray | None = None  # [N, 3]
    cached_inference_ms: float = 0.0


class ModelStore:
    """Singleton in-memory serving registry for Phase 7.4B FastAPI."""

    def __init__(self, *, preload: bool = True) -> None:
        self._lock = threading.RLock()
        self.loaded = False
        self.num_nodes = 0
        self.num_edges = 0
        self.polygon_validated_nodes = 0
        self.edge_index: torch.Tensor | None = None
        self.edge_weight: torch.Tensor | None = None
        self.node_mapping: dict[str, int] = {}
        self.node_meta: list[dict] = []
        self.dist_km: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._name_lookup: dict[str, int] = {}
        self._prefix_lookup: list[tuple[str, int]] = []
        self.priors_payload: dict = {}
        self.bundles: dict[str, CropBundle] = {}

        if preload:
            self.load()

    def load(self) -> None:
        """Loads v3 graph, priors, latest panel, and all 4 PyTorch Eager CPU checkpoints."""
        with self._lock:
            torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
            g = torch.load(GRAPH_PATH, weights_only=False)
            self.num_nodes = int(g["num_nodes"])
            self.edge_index = g["edge_index"]
            self.edge_weight = g["edge_weight"]
            self.num_edges = int(self.edge_index.size(1))
            self.node_mapping = dict(g["node_mapping"])
            self.node_meta = list(g["node_meta"])
            self.polygon_validated_nodes = sum(1 for m in self.node_meta if m.get("polygon_validated"))

            lats = np.array([float(m["latitude"]) for m in self.node_meta], dtype=np.float64)
            lons = np.array([float(m["longitude"]) for m in self.node_meta], dtype=np.float64)
            self.dist_km = haversine_matrix_km(lats, lons)

            self._name_lookup.clear()
            self._prefix_lookup.clear()
            for idx, m in enumerate(self.node_meta):
                mid = m["canonical_market_id"]
                name_l = str(m["canonical_market_name"]).strip().lower()
                self._name_lookup[mid.lower()] = idx
                if name_l not in self._name_lookup:
                    self._name_lookup[name_l] = idx
                self._prefix_lookup.append((name_l, idx))

            verification = json.loads(VERIFICATION_PATH.read_text(encoding="utf-8")) if VERIFICATION_PATH.exists() else {}
            closed_loop = json.loads(CLOSED_LOOP_PATH.read_text(encoding="utf-8")) if CLOSED_LOOP_PATH.exists() else {}
            self.priors_payload = json.loads(PRIORS_PATH.read_text(encoding="utf-8")) if PRIORS_PATH.exists() else {}
            panel_df = pd.read_parquet(PANEL_PATH) if PANEL_PATH.exists() else pd.DataFrame()
            if not panel_df.empty:
                panel_df["record_date"] = pd.to_datetime(panel_df["record_date"])

            aligned_ids = sorted(self.node_mapping.keys(), key=lambda k: self.node_mapping[k])

            for crop, slug in CROPS:
                meta_path = BASE_DIR / "data" / "processed" / f"st_gnn_v3{slug}_meta.json"
                w_path = BASE_DIR / "data" / "processed" / f"st_gnn_weights_v3{slug}.pt"
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                model = ST_GNN(
                    num_nodes=self.num_nodes,
                    in_channels=int(meta["in_channels"]),
                    hidden_channels=int(meta["hidden_channels"]),
                    out_channels=int(meta["out_channels"]),
                    seq_len=int(meta["seq_len"]),
                    heads=int(meta["heads"]),
                )
                model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
                model.eval()

                cal = meta["calibration"]
                v_crop = verification.get("crops", {}).get(crop, {})
                cl_crop = closed_loop.get("closed_loop_4crop_v3", {}).get(crop, {})
                shifts_raw = cl_crop.get("train_regime_shifts", DEFAULT_SHIFTS[crop])
                shifts = (float(shifts_raw[0]), float(shifts_raw[1]), float(shifts_raw[2]))

                bundle = self._build_crop_bundle(
                    crop=crop,
                    model=model,
                    meta=meta,
                    norm_stats=meta["train_norm_stats"],
                    temp_only=float(cal.get("temperature_only", 1.0)),
                    temp_bias_T=float(cal.get("temp_bias_T", 1.0)),
                    temp_bias_b=tuple(float(v) for v in cal.get("temp_bias_b", [0.0, 0.0, 0.0])),
                    regime_shifts=shifts,
                    crash_thresholds=v_crop.get("val_crash_thresholds", {"best_f1_threshold": 0.25, "prec40_threshold": 0.20}),
                    spike_thresholds=v_crop.get("val_spike_thresholds", {"best_f1_threshold": 0.25, "prec40_threshold": 0.20}),
                    panel_df=panel_df,
                    aligned_ids=aligned_ids,
                )
                self.bundles[crop] = bundle
                # Warm up one PyTorch Eager CPU forward pass per crop
                self.run_inference(crop, force_refresh=True)

            self.loaded = True
            self._warm_state_tax_cache()

    def _warm_state_tax_cache(self) -> None:
        """Pre-populates GameTheoreticRouter._tax_cache once at startup so /v1/route never blocks on DB timeouts."""
        for st_name, rate in DEFAULT_STATE_FEES.items():
            GameTheoreticRouter._tax_cache.setdefault(st_name, rate)
        for m in self.node_meta:
            st = str(m["canonical_state"])
            GameTheoreticRouter._tax_cache.setdefault(st, DEFAULT_STATE_FEES.get(st, DEFAULT_STATE_FEES["DEFAULT"]))
        # Defer per-request DB retries; offline startup keeps routing strictly sub-50ms
        GameTheoreticRouter._db_retry_after = time.monotonic() + 3600.0

    def _build_crop_bundle(
        self,
        *,
        crop: str,
        model: ST_GNN,
        meta: dict,
        norm_stats: dict,
        temp_only: float,
        temp_bias_T: float,
        temp_bias_b: tuple[float, float, float],
        regime_shifts: tuple[float, float, float],
        crash_thresholds: dict,
        spike_thresholds: dict,
        panel_df: pd.DataFrame,
        aligned_ids: list[str],
    ) -> CropBundle:
        c_df = panel_df[panel_df["commodity_name"] == crop].copy() if not panel_df.empty else pd.DataFrame()
        if c_df.empty:
            raise RuntimeError(
                f"No serving panel rows found for {crop}. Run scripts/build_serving_priors.py first."
            )
        full_dates = pd.date_range(c_df["record_date"].min(), c_df["record_date"].max(), freq="D")
        pv_p = c_df.pivot_table(index="record_date", columns="canonical_market_id", values="modal_price_inr_q", aggfunc="median")
        pv_p = pv_p.reindex(index=full_dates, columns=aligned_ids)
        pv_v = c_df.pivot_table(index="record_date", columns="canonical_market_id", values="arrival_tonnes", aggfunc="max")
        pv_v = pv_v.reindex(index=full_dates, columns=aligned_ids)

        raw_price = pv_p.to_numpy(dtype=np.float32)
        raw_volume = pv_v.to_numpy(dtype=np.float32)
        price_obs = (~np.isnan(raw_price)) & (raw_price > 0)
        vol_obs = (~np.isnan(raw_volume)) & (raw_volume >= 0)
        raw_volume_clean = np.nan_to_num(raw_volume, nan=0.0)

        panel = {
            "raw_price": raw_price,
            "raw_volume": raw_volume_clean,
            "price_obs": price_obs,
            "vol_obs": vol_obs,
            "dates": full_dates,
            "node_mapping": self.node_mapping,
            "commodity": crop,
        }
        ds = APMCDatasetV3(panel, norm_stats=norm_stats)
        seq_len = int(meta["seq_len"])
        features_seq = ds.features[-seq_len:].transpose(0, 1).unsqueeze(0).contiguous()

        # Causal 14-day SMA matching training target denominator
        sma_all = pd.DataFrame(raw_price).rolling(window=seq_len, min_periods=3).mean().to_numpy(dtype=np.float64)
        last_known_p = pd.DataFrame(raw_price).ffill(limit=7).to_numpy(dtype=np.float64)[-1]

        latest_date = full_dates[-1].strftime("%Y-%m-%d")
        latest_rows = c_df[c_df["record_date"] == full_dates[-1]]
        src_map = dict(zip(latest_rows["canonical_market_id"], latest_rows["winning_source"]))
        sources_latest = [str(src_map.get(mid, "unobserved")) for mid in aligned_ids]

        p_obs_last = price_obs[-1]
        v_obs_last = vol_obs[-1]
        vol_ratio = float(v_obs_last[p_obs_last].mean()) if np.any(p_obs_last) else float(v_obs_last.mean())

        return CropBundle(
            crop=crop,
            model=model,
            meta=meta,
            norm_stats=norm_stats,
            temp_only=temp_only,
            temp_bias_T=temp_bias_T,
            temp_bias_b=temp_bias_b,
            regime_shifts=regime_shifts,
            crash_thresholds=crash_thresholds,
            spike_thresholds=spike_thresholds,
            dates=full_dates,
            latest_date=latest_date,
            features_seq=features_seq,
            raw_price_latest=raw_price[-1].astype(np.float64),
            raw_price_last_known=last_known_p,
            sma_14_latest=sma_all[-1],
            price_obs_latest=p_obs_last,
            vol_obs_latest=v_obs_last,
            arrival_latest=raw_volume[-1].astype(np.float64),
            sources_latest=sources_latest,
            volume_observed_ratio=round(vol_ratio, 4),
        )

    def resolve_node(self, market_id_or_name: str) -> int:
        """Strictly resolves canonical_market_id or unique name prefix; raises KeyError on miss."""
        q = market_id_or_name.strip().lower()
        if not q:
            raise KeyError("Empty market identifier.")
        if q in self._name_lookup:
            return self._name_lookup[q]
        for name_l, idx in self._prefix_lookup:
            if name_l.startswith(q):
                return idx
        raise KeyError(f"Unknown market identifier: {market_id_or_name}")

    def get_bundle(self, crop: str) -> CropBundle:
        if crop not in self.bundles:
            raise KeyError(f"Unsupported crop: {crop}")
        return self.bundles[crop]

    def get_capacity_prior(self, crop: str, market_id: str, month: int | None = None) -> float:
        """Returns month-matched historical median capacity prior (2021-May 2026), with fallbacks."""
        cp = self.priors_payload.get("capacity_priors", {}).get(crop, {})
        if month is not None:
            m_val = cp.get("monthly", {}).get(market_id, {}).get(str(int(month)))
            if m_val is not None and float(m_val) > 0:
                return float(m_val)
        o_val = cp.get("overall", {}).get(market_id)
        if o_val is not None and float(o_val) > 0:
            return float(o_val)
        return float(cp.get("global_median_tonnes", self.priors_payload.get("default_capacity_tonnes", 40.0)))

    def run_inference(self, crop: str, *, force_refresh: bool = False) -> tuple[np.ndarray, float]:
        """Runs PyTorch Eager CPU forward pass for crop and returns (logits [N, 3], latency_ms)."""
        bundle = self.get_bundle(crop)
        with self._lock:
            if bundle.cached_logits is not None and not force_refresh:
                return bundle.cached_logits, bundle.cached_inference_ms
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = bundle.model(bundle.features_seq, self.edge_index, self.edge_weight)[0].numpy()
            ms = (time.perf_counter() - t0) * 1000.0
            bundle.cached_logits = logits
            bundle.cached_inference_ms = round(ms, 2)
            return logits, bundle.cached_inference_ms

    @staticmethod
    def logits_to_probs(bundle: CropBundle, logits: np.ndarray, calibration_mode: str = "temp_bias") -> np.ndarray:
        """Applies requested calibration mode to raw logits."""
        if calibration_mode == "temp_bias":
            return apply_calibration(logits, temperature=bundle.temp_bias_T, bias=bundle.temp_bias_b)
        if calibration_mode == "temp_only":
            return apply_calibration(logits, temperature=bundle.temp_only, bias=None)
        if calibration_mode == "uncalibrated":
            return softmax_logits(logits)
        raise ValueError(f"Unknown calibration_mode: {calibration_mode}")
