"""
File: scripts/daily_pipeline_7_4c.py
Role: Phase 7.4C Automated Daily Sync, Prediction Logger & Prospective 7-Day Grader
Description: End-to-end daily operational pipeline designed for manual runs, Windows Task
Scheduler, or /schedule automation:
  1. Detects the latest synced date in Silver data_gov_in partitions.
  2. Optionally fetches missing days [latest+1 .. yesterday_ist] via scripts/sync_live_data.py
     using canonical_market_coords_v2.parquet (100% polygon-validated registry).
  3. Refreshes the compact 35-day serving snapshot & seasonal capacity priors.
  4. Runs ST_GNN v3 (all 4 crops, PyTorch Eager CPU) and logs immutable predictions into
     forecast_audit_log (Parquet + optional TimescaleDB via --write-db).
  5. Auto-scores matured forecasts (target_date <= latest_available_date) for zero-leakage
     AP, ECE, Brier, and PSI drift, writing data/reports/prospective_scorecard.json.
Dependencies: pandas, numpy, torch, python-dotenv, src/api/model_store.py, src/monitoring/
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.api.model_store import CROPS, ModelStore
from src.api.service import _risk_badge
from src.monitoring.audit_store import AuditStore

IST = timezone(timedelta(hours=5, minutes=30))
DATA_GOV_SILVER = BASE_DIR / "data" / "silver" / "market_prices_daily" / "data_gov_in"
COORDS_V2 = BASE_DIR / "data" / "mappings" / "canonical_market_coords_v2.parquet"
SCORECARD_OUT = BASE_DIR / "data" / "reports" / "prospective_scorecard.json"


def _latest_synced_date() -> date | None:
    files = sorted(glob.glob(str(DATA_GOV_SILVER / "*.parquet")))
    if not files:
        return None
    # Inspect actual max record_date across newest partitions so empty trailing ranges never fool detection
    max_dt: date | None = None
    for fp in files[-5:]:
        df = pd.read_parquet(fp, columns=["record_date"])
        if not df.empty:
            cand = pd.to_datetime(df["record_date"]).max().date()
            if max_dt is None or cand > max_dt:
                max_dt = cand
    return max_dt


def _run_step(cmd: list[str], label: str) -> None:
    print(f"\n[STEP] {label}", flush=True)
    proc = subprocess.run(cmd, cwd=str(BASE_DIR), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def _build_prediction_frame(store: ModelStore, *, calibration_mode: str = "temp_bias") -> tuple[str, pd.DataFrame]:
    rows = []
    latest_dates = set()
    for crop, _ in CROPS:
        bundle = store.get_bundle(crop)
        f_date = bundle.latest_date
        latest_dates.add(f_date)
        t_date = (date.fromisoformat(f_date) + timedelta(days=7)).isoformat()
        logits, inf_ms = store.run_inference(crop)
        probs = store.logits_to_probs(bundle, logits, calibration_mode=calibration_mode)
        print(f"  [infer] {crop:12s}: date={f_date}, active={int(bundle.price_obs_latest.sum()):3d}, {inf_ms:.2f} ms", flush=True)

        for idx, m in enumerate(store.node_meta):
            p_obs = bool(bundle.price_obs_latest[idx])
            if not p_obs:
                continue
            p_cr = float(probs[idx, 1])
            p_sp = float(probs[idx, 2])
            sma_val = bundle.sma_14_latest[idx]
            raw_p = bundle.raw_price_latest[idx]
            rows.append({
                "forecast_date": f_date,
                "target_date": t_date,
                "horizon_days": 7,
                "crop": crop,
                "canonical_market_id": m["canonical_market_id"],
                "model_version": "st_gnn_v3",
                "calibration_mode": calibration_mode,
                "sma_14_inr_q": float(sma_val) if np.isfinite(sma_val) and sma_val > 0 else np.nan,
                "latest_price_inr_q": float(raw_p) if np.isfinite(raw_p) and raw_p > 0 else np.nan,
                "price_observed": p_obs,
                "volume_observed": bool(bundle.vol_obs_latest[idx]),
                "logit_stable": float(logits[idx, 0]),
                "logit_crash": float(logits[idx, 1]),
                "logit_spike": float(logits[idx, 2]),
                "p_stable": float(probs[idx, 0]),
                "p_crash": p_cr,
                "p_spike": p_sp,
                "crash_risk_badge": _risk_badge(p_cr, bundle.crash_thresholds),
                "spike_risk_badge": _risk_badge(p_sp, bundle.spike_thresholds),
            })
    forecast_date = max(latest_dates) if latest_dates else date.today().isoformat()
    return forecast_date, pd.DataFrame(rows)


def _load_recent_actuals(days_back: int = 45) -> pd.DataFrame:
    files = sorted(glob.glob(str(DATA_GOV_SILVER / "*.parquet")))
    panel_file = BASE_DIR / "data" / "processed" / "phase7" / "serving_latest_panel_v3.parquet"
    if panel_file.exists():
        df = pd.read_parquet(panel_file)
        if not df.empty:
            return df[["record_date", "canonical_market_id", "commodity_name", "modal_price_inr_q", "price_observed"]]
    if not files:
        return pd.DataFrame()
    recent = files[-days_back:]
    frames = [pd.read_parquet(fp, columns=["record_date", "canonical_market_id", "commodity_name", "modal_price", "price_observed"]) for fp in recent]
    out = pd.concat(frames, ignore_index=True).rename(columns={"modal_price": "modal_price_inr_q"})
    return out


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    parser = argparse.ArgumentParser(description="Phase 7.4C daily sync + prospective 7-day grader.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip live data.gov.in fetch.")
    parser.add_argument("--skip-priors", action="store_true", help="Skip rebuilding serving snapshot.")
    parser.add_argument("--write-db", action="store_true", help="Also upsert predictions/scores into TimescaleDB.")
    parser.add_argument("--max-days", type=int, default=14, help="Cap missing-day backfill per run.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    py = sys.executable
    today_ist = datetime.now(IST).date()
    yesterday_ist = today_ist - timedelta(days=1)

    sync_info: dict = {"skipped": bool(args.skip_sync), "synced_range": None}
    if not args.skip_sync:
        latest_on_disk = _latest_synced_date()
        start_d = (latest_on_disk + timedelta(days=1)) if latest_on_disk else yesterday_ist
        if start_d <= yesterday_ist:
            capped_end = min(yesterday_ist, start_d + timedelta(days=args.max_days - 1))
            day_cur = start_d
            synced_days = []
            while day_cur <= capped_end:
                d_str = day_cur.isoformat()
                cmd = [
                    py, "scripts/sync_live_data.py",
                    "--source", "data_gov_in",
                    "--from-date", d_str,
                    "--to-date", d_str,
                    "--registry", str(COORDS_V2),
                    "--write-silver",
                ]
                if args.write_db:
                    cmd.append("--write-db")
                _run_step(cmd, f"Sync data.gov.in {d_str}")
                synced_days.append(d_str)
                day_cur += timedelta(days=1)
            sync_info["synced_range"] = f"{start_d}..{capped_end}"
            sync_info["days_attempted"] = len(synced_days)
        else:
            print(f"[SYNC] Already up to date through {latest_on_disk}", flush=True)

    if not args.skip_priors:
        _run_step([py, "scripts/build_serving_priors.py"], "Refresh seasonal priors & 35-day serving snapshot")

    print("\n[STEP] Load ST_GNN v3 & log immutable daily predictions", flush=True)
    store = ModelStore(preload=True)
    forecast_date, pred_df = _build_prediction_frame(store)

    db_url = os.environ.get("DB_URL", "").strip() if args.write_db else None
    audit = AuditStore()
    log_res = audit.log_daily_predictions(pred_df, forecast_date=forecast_date, db_url=db_url)
    print(f"  [audit] forecast_date={forecast_date}: written={log_res['written']}, skipped_existing={log_res['skipped_existing']}", flush=True)

    print("\n[STEP] Score matured prospective forecasts (target_date <= latest available)", flush=True)
    actuals_df = _load_recent_actuals()
    score_res = audit.score_matured_forecasts(actuals_df, db_url=db_url)
    print(
        f"  [grade] matured_scored={score_res['matured_groups_scored']}, "
        f"pending={score_res['pending_groups']}, max_actual_date={score_res['max_actual_date']}",
        flush=True,
    )

    staleness = (today_ist - date.fromisoformat(forecast_date)).days
    drift_alerts = [s for s in score_res["scores"] if s["drift_status"] == "significant"]

    scorecard = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "latest_forecast_date": forecast_date,
        "staleness_days": staleness,
        "sync": sync_info,
        "audit_log": log_res,
        "prospective_grading": score_res,
        "drift_alerts_count": len(drift_alerts),
    }
    SCORECARD_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_OUT.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {SCORECARD_OUT.relative_to(BASE_DIR)} in {scorecard['elapsed_sec']:.2f}s (staleness={staleness}d)", flush=True)
    if drift_alerts:
        print(f"[ALERT] Significant PSI drift detected in {len(drift_alerts)} crop/date group(s)!", flush=True)


if __name__ == "__main__":
    main()
