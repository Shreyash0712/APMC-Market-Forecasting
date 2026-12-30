"""
File: scripts/gh_daily_sync.py
Role: Self-Contained Daily Live Sync, ST_GNN v3 Inference & Prospective Grader (GitHub Actions)
Description: Lightweight CI-friendly runner requiring ONLY tracked artifacts (< 3 MB total,
no 3.5 GB historical CSVs, no Postgres/TimescaleDB, no FastAPI/Groq/Tavily):
  1. Reads the rolling 35-day serving_latest_panel_v3.parquet to find latest_date.
  2. Fetches missing days [latest_date+1 .. yesterday_ist] from data.gov.in using
     DATA_GOV_IN_API_KEY and runs the 7-gate sanitizer + v2 polygon-validated resolver.
  3. Appends clean daily medians into the rolling 35-day serving_latest_panel_v3.parquet.
  4. Runs all 4 ST_GNN v3 checkpoints on PyTorch Eager CPU and logs immutable daily
     predictions into data/processed/phase7/audit/predictions/.
  5. Auto-scores matured predictions (target_date <= latest_date) into scores.parquet and
     data/reports/prospective_scorecard.json.
Dependencies: torch, torch_geometric, pandas, pyarrow, numpy, scipy, scikit-learn,
pydantic, rapidfuzz, requests, python-dotenv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

from src.data.apmc_dataset_v3 import APMCDatasetV3
from src.data.entity_resolution import ScopedMarketResolver
from src.data.providers import DEFAULT_COMMODITIES, DataGovInProvider
from src.data.sanitizer import sanitize_batch
from src.models.calibration import apply_calibration
from src.models.st_gnn import ST_GNN
from src.monitoring.audit_store import AuditStore

IST = timezone(timedelta(hours=5, minutes=30))
GRAPH_PATH = BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt"
COORDS_V2 = BASE_DIR / "data" / "mappings" / "canonical_market_coords_v2.parquet"
VERIFY_PATH = BASE_DIR / "data" / "processed" / "phase7" / "st_gnn_v3_verification.json"
PANEL_PATH = BASE_DIR / "data" / "processed" / "phase7" / "serving_latest_panel_v3.parquet"
SCORECARD_PATH = BASE_DIR / "data" / "reports" / "prospective_scorecard.json"

CROPS = (
    ("Tomato", ""),
    ("Onion", "_onion"),
    ("Potato", "_potato"),
    ("Green Chilli", "_green_chilli"),
)
ROLLING_DAYS = 35


def _risk_badge(prob: float, thresholds: dict) -> str:
    high_thr = float(thresholds.get("best_f1_threshold") or 0.25)
    watch_thr = min(high_thr * 0.70, float(thresholds.get("prec40_threshold") or high_thr * 0.70))
    if prob >= high_thr:
        return "High"
    if prob >= watch_thr:
        return "Watch"
    return "Low"


def _sync_missing_days(
    panel_df: pd.DataFrame,
    node_ids: set[str],
    *,
    max_days: int = 10,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, dict]:
    today_ist = datetime.now(IST).date()
    yesterday_ist = today_ist - timedelta(days=1)
    latest_dt = pd.to_datetime(panel_df["record_date"]).max().date() if not panel_df.empty else (yesterday_ist - timedelta(days=1))

    info: dict = {"latest_before": latest_dt.isoformat(), "days_synced": [], "clean_rows_added": 0, "quarantine_flagged": 0}
    if dry_run or latest_dt >= yesterday_ist:
        return panel_df, info

    coords = pd.read_parquet(
        COORDS_V2,
        columns=["canonical_market_id", "canonical_state", "canonical_district", "canonical_market_name"],
    )
    resolver = ScopedMarketResolver(coords.to_dict("records"))
    provider = DataGovInProvider()

    start_d = latest_dt + timedelta(days=1)
    end_d = min(yesterday_ist, start_d + timedelta(days=max_days - 1))
    new_panels: list[pd.DataFrame] = []

    cur = start_d
    while cur <= end_d:
        artifact = provider.fetch_date_range(cur, cur, commodities=DEFAULT_COMMODITIES, archive_root=None)
        if artifact.records_prices:
            batch = sanitize_batch(
                batch_id=artifact.batch_id,
                source=artifact.source,
                raw_prices=artifact.records_prices,
                raw_arrivals=[],
                resolver=resolver,
                allow_new_markets=True,
            )
            info["quarantine_flagged"] += int(batch.health_report.get("quarantine_flagged", 0))
            df = batch.prices_df
            df = df[
                df["commodity_name"].isin(DEFAULT_COMMODITIES)
                & df["canonical_market_id"].isin(node_ids)
                & df["price_observed"]
                & (df["modal_price"] > 0)
            ].copy()
            if not df.empty:
                df["record_date"] = pd.to_datetime(df["record_date"])
                agg = (
                    df.groupby(["record_date", "canonical_market_id", "commodity_name"], as_index=False)
                    .agg(modal_price_inr_q=("modal_price", "median"))
                )
                agg["winning_source"] = "data_gov_in"
                agg["price_observed"] = True
                agg["arrival_tonnes"] = np.nan
                agg["volume_observed"] = False
                new_panels.append(agg)
                info["days_synced"].append(cur.isoformat())
                info["clean_rows_added"] += int(len(agg))
                print(f"  [sync] {cur}: {len(agg)} clean market-crop quotes", flush=True)
            else:
                print(f"  [sync] {cur}: 0 matched graph quotes", flush=True)
        else:
            print(f"  [sync] {cur}: 0 raw quotes (not published yet)", flush=True)
        cur += timedelta(days=1)

    if not new_panels:
        return panel_df, info

    combined = pd.concat([panel_df, *new_panels], ignore_index=True)
    combined["record_date"] = pd.to_datetime(combined["record_date"])
    combined = combined.drop_duplicates(["record_date", "canonical_market_id", "commodity_name"], keep="last")
    max_dt = combined["record_date"].max()
    cutoff = max_dt - pd.Timedelta(days=ROLLING_DAYS - 1)
    combined = combined[combined["record_date"] >= cutoff].sort_values(
        ["commodity_name", "record_date", "canonical_market_id"]
    ).reset_index(drop=True)
    combined.to_parquet(PANEL_PATH, index=False)
    info["latest_after"] = max_dt.strftime("%Y-%m-%d")
    return combined, info


def _score_and_log(panel_df: pd.DataFrame, graph: dict, *, dry_run: bool = False) -> tuple[str, dict, dict]:
    ei, ew = graph["edge_index"], graph["edge_weight"]
    node_mapping = graph["node_mapping"]
    node_meta = graph["node_meta"]
    aligned_ids = sorted(node_mapping.keys(), key=lambda k: node_mapping[k])
    n_nodes = int(graph["num_nodes"])
    verification = json.loads(VERIFY_PATH.read_text(encoding="utf-8")) if VERIFY_PATH.exists() else {}

    rows = []
    latest_dates = set()
    for crop, slug in CROPS:
        meta = json.loads((BASE_DIR / "data" / "processed" / f"st_gnn_v3{slug}_meta.json").read_text(encoding="utf-8"))
        model = ST_GNN(
            num_nodes=n_nodes,
            in_channels=int(meta["in_channels"]),
            hidden_channels=int(meta["hidden_channels"]),
            out_channels=int(meta["out_channels"]),
            seq_len=int(meta["seq_len"]),
            heads=int(meta["heads"]),
        )
        model.load_state_dict(
            torch.load(BASE_DIR / "data" / "processed" / f"st_gnn_weights_v3{slug}.pt", map_location="cpu", weights_only=True)
        )
        model.eval()

        c_df = panel_df[panel_df["commodity_name"] == crop].copy()
        full_dates = pd.date_range(c_df["record_date"].min(), c_df["record_date"].max(), freq="D")
        pv_p = c_df.pivot_table(index="record_date", columns="canonical_market_id", values="modal_price_inr_q", aggfunc="median").reindex(index=full_dates, columns=aligned_ids)
        pv_v = c_df.pivot_table(index="record_date", columns="canonical_market_id", values="arrival_tonnes", aggfunc="max").reindex(index=full_dates, columns=aligned_ids)
        raw_p = pv_p.to_numpy(dtype=np.float32)
        raw_v = pv_v.to_numpy(dtype=np.float32)
        p_obs = (~np.isnan(raw_p)) & (raw_p > 0)
        v_obs = (~np.isnan(raw_v)) & (raw_v >= 0)

        panel = {
            "raw_price": raw_p,
            "raw_volume": np.nan_to_num(raw_v, nan=0.0),
            "price_obs": p_obs,
            "vol_obs": v_obs,
            "dates": full_dates,
            "node_mapping": node_mapping,
            "commodity": crop,
        }
        seq_len = int(meta["seq_len"])
        ds = APMCDatasetV3(panel, norm_stats=meta["train_norm_stats"])
        x = ds.features[-seq_len:].transpose(0, 1).unsqueeze(0).contiguous()
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(x, ei, ew)[0].numpy()
        inf_ms = (time.perf_counter() - t0) * 1000.0
        cal = meta["calibration"]
        probs = apply_calibration(logits, cal["temp_bias_T"], cal["temp_bias_b"])
        sma_last = pd.DataFrame(raw_p).rolling(window=seq_len, min_periods=3).mean().to_numpy(dtype=np.float64)[-1]

        f_date = full_dates[-1].strftime("%Y-%m-%d")
        t_date = (full_dates[-1] + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        latest_dates.add(f_date)
        v_crop = verification.get("crops", {}).get(crop, {})
        c_thr = v_crop.get("val_crash_thresholds", {"best_f1_threshold": 0.25, "prec40_threshold": 0.20})
        s_thr = v_crop.get("val_spike_thresholds", {"best_f1_threshold": 0.25, "prec40_threshold": 0.20})
        print(f"  [infer] {crop:12s}: date={f_date}, active={int(p_obs[-1].sum()):3d}, {inf_ms:.1f} ms", flush=True)

        for idx, m in enumerate(node_meta):
            if not p_obs[-1, idx]:
                continue
            p_cr, p_sp = float(probs[idx, 1]), float(probs[idx, 2])
            sma_v = sma_last[idx]
            rows.append({
                "forecast_date": f_date,
                "target_date": t_date,
                "horizon_days": 7,
                "crop": crop,
                "canonical_market_id": m["canonical_market_id"],
                "model_version": "st_gnn_v3",
                "calibration_mode": "temp_bias",
                "sma_14_inr_q": float(sma_v) if np.isfinite(sma_v) and sma_v > 0 else np.nan,
                "latest_price_inr_q": float(raw_p[-1, idx]),
                "price_observed": True,
                "volume_observed": bool(v_obs[-1, idx]),
                "logit_stable": float(logits[idx, 0]),
                "logit_crash": float(logits[idx, 1]),
                "logit_spike": float(logits[idx, 2]),
                "p_stable": float(probs[idx, 0]),
                "p_crash": p_cr,
                "p_spike": p_sp,
                "crash_risk_badge": _risk_badge(p_cr, c_thr),
                "spike_risk_badge": _risk_badge(p_sp, s_thr),
            })

    forecast_date = max(latest_dates)
    if dry_run:
        return forecast_date, {"written": 0, "skipped_existing": 0, "dry_run_rows": len(rows)}, {"matured_groups_scored": 0, "pending_groups": 0, "scores": []}

    audit = AuditStore()
    log_res = audit.log_daily_predictions(pd.DataFrame(rows), forecast_date=forecast_date)
    score_res = audit.score_matured_forecasts(
        panel_df[["record_date", "canonical_market_id", "commodity_name", "modal_price_inr_q", "price_observed"]]
    )
    return forecast_date, log_res, score_res


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    parser = argparse.ArgumentParser(description="CI-friendly daily sync + ST_GNN v3 grader.")
    parser.add_argument("--dry-run", action="store_true", help="Skip API fetch and file writes.")
    parser.add_argument("--max-days", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    graph = torch.load(GRAPH_PATH, weights_only=False)
    node_ids = set(graph["node_mapping"].keys())
    panel_df = pd.read_parquet(PANEL_PATH)
    panel_df["record_date"] = pd.to_datetime(panel_df["record_date"])

    panel_df, sync_info = _sync_missing_days(panel_df, node_ids, max_days=args.max_days, dry_run=args.dry_run)
    forecast_date, log_res, score_res = _score_and_log(panel_df, graph, dry_run=args.dry_run)

    staleness = (datetime.now(IST).date() - date.fromisoformat(forecast_date)).days
    if not args.dry_run:
        scorecard = {
            "run_at_utc": datetime.now(timezone.utc).isoformat(),
            "runner": "gh_daily_sync",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "latest_forecast_date": forecast_date,
            "staleness_days": staleness,
            "sync": sync_info,
            "audit_log": log_res,
            "prospective_grading": score_res,
            "drift_alerts_count": sum(1 for s in score_res["scores"] if s.get("drift_status") == "significant"),
        }
        SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(
        f"[DONE] date={forecast_date}, staleness={staleness}d, synced={len(sync_info['days_synced'])}d, "
        f"logged={log_res}, scored={score_res['matured_groups_scored']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
