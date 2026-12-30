"""
File: scripts/build_serving_priors.py
Role: Phase 7.4B Offline Seasonal Capacity Prior & Serving Snapshot Builder
Description: Computes leak-free historical seasonal capacity priors C_{m,j} (month-of-year and
overall median arrival_tonnes per canonical_market_id x commodity) from Silver
market_arrivals_daily (idp_old + idp_new, 2021-01-01 -> 2026-05-31), extracts a compact
latest-35-day serving panel snapshot (prices + arrivals + observation masks) for fast
< 2s FastAPI cold startup, and summarizes Silver quarantine counts for /v1/health/freshness.
Never modifies historical Silver/Bronze archives or v1/v2/v3 model artifacts.
Exports:
  - data/processed/phase7/serving_priors_v3.json
  - data/processed/phase7/serving_latest_panel_v3.parquet
Dependencies: pandas, numpy, torch, pyarrow
"""

from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
GRAPH_PATH = BASE_DIR / "data" / "processed" / "market_spatial_graph_v3.pt"
OUT_PRIORS = BASE_DIR / "data" / "processed" / "phase7" / "serving_priors_v3.json"
OUT_PANEL = BASE_DIR / "data" / "processed" / "phase7" / "serving_latest_panel_v3.parquet"

CROPS = ("Tomato", "Onion", "Potato", "Green Chilli")
DEFAULT_CAPACITY_TONNES = 40.0
MIN_CAPACITY_TONNES = 5.0
RECENT_WINDOW_DAYS = 35


def _load_valid_node_ids() -> list[str]:
    g = torch.load(GRAPH_PATH, weights_only=False)
    return sorted(g["node_mapping"].keys(), key=lambda k: g["node_mapping"][k])


def _read_partitions(pattern: str, columns: list[str]) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    frames = []
    for fp in files:
        try:
            df = pd.read_parquet(fp, columns=columns)
            if not df.empty:
                frames.append(df)
        except Exception as exc:
            print(f"[WARN] Skipping {fp}: {exc}", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def _count_quarantine() -> dict:
    files = sorted(glob.glob(str(BASE_DIR / "data" / "silver" / "quarantine_records" / "*" / "*.parquet")))
    total = 0
    by_source: dict[str, int] = {}
    by_rule: dict[str, int] = {}
    for fp in files:
        src = Path(fp).parent.name
        df = pd.read_parquet(fp)
        n = int(len(df))
        total += n
        by_source[src] = by_source.get(src, 0) + n
        for col in ("rule_code", "reason", "quality_flag"):
            if col in df.columns:
                for k, v in df[col].astype(str).value_counts().head(10).items():
                    by_rule[k] = by_rule.get(k, 0) + int(v)
                break
    return {"total_records": total, "by_source": by_source, "top_rules": by_rule, "files": len(files)}


def main() -> None:
    t0 = time.perf_counter()
    node_ids = set(_load_valid_node_ids())
    print(f"Loaded {len(node_ids)} canonical v3 graph nodes.", flush=True)

    # 1. Seasonal capacity priors from historical split-grain arrivals (2021-01 -> 2026-05)
    arr_frames = []
    for src in ("idp_old", "idp_new"):
        pat = str(BASE_DIR / "data" / "silver" / "market_arrivals_daily" / src / "*.parquet")
        sub = _read_partitions(
            pat,
            ["record_date", "canonical_market_id", "commodity_name", "source_rank", "arrival_tonnes", "volume_observed"],
        )
        if not sub.empty:
            sub = sub[
                sub["commodity_name"].isin(CROPS)
                & sub["canonical_market_id"].isin(node_ids)
                & sub["volume_observed"]
                & sub["arrival_tonnes"].notna()
                & (sub["arrival_tonnes"] > 0)
            ].copy()
            arr_frames.append(sub)

    arr_all = pd.concat(arr_frames, ignore_index=True) if arr_frames else pd.DataFrame()
    arr_best = pd.DataFrame()
    capacity_priors: dict[str, dict] = {}
    arr_max_date = None
    arr_min_date = None

    if not arr_all.empty:
        arr_all["record_date"] = pd.to_datetime(arr_all["record_date"])
        arr_best = (
            arr_all.sort_values("source_rank", ascending=False)
            .drop_duplicates(["record_date", "canonical_market_id", "commodity_name"])
            .copy()
        )
        arr_best["month"] = arr_best["record_date"].dt.month
        arr_min_date = arr_best["record_date"].min().strftime("%Y-%m-%d")
        arr_max_date = arr_best["record_date"].max().strftime("%Y-%m-%d")

        for crop in CROPS:
            c_df = arr_best[arr_best["commodity_name"] == crop]
            overall_med = (
                c_df.groupby("canonical_market_id")["arrival_tonnes"]
                .median()
                .clip(lower=MIN_CAPACITY_TONNES)
                .round(2)
            )
            monthly_med = (
                c_df.groupby(["canonical_market_id", "month"])["arrival_tonnes"]
                .median()
                .clip(lower=MIN_CAPACITY_TONNES)
                .round(2)
            )
            crop_overall = {mid: float(val) for mid, val in overall_med.items()}
            crop_monthly: dict[str, dict[str, float]] = {}
            for (mid, mo), val in monthly_med.items():
                crop_monthly.setdefault(mid, {})[str(int(mo))] = float(val)
            global_med = float(max(MIN_CAPACITY_TONNES, np.median(c_df["arrival_tonnes"]))) if not c_df.empty else DEFAULT_CAPACITY_TONNES
            capacity_priors[crop] = {
                "global_median_tonnes": round(global_med, 2),
                "markets_with_prior": len(crop_overall),
                "overall": crop_overall,
                "monthly": crop_monthly,
            }
            print(f"  [prior] {crop}: {len(crop_overall)} markets, global_med={global_med:.2f}t", flush=True)
    else:
        for crop in CROPS:
            capacity_priors[crop] = {
                "global_median_tonnes": DEFAULT_CAPACITY_TONNES,
                "markets_with_prior": 0,
                "overall": {},
                "monthly": {},
            }

    # 2. Latest-35-day serving panel (prices + arrivals + masks) across all 4 crops
    # Scan date range from data_gov_in first; fall back to idp_new/idp_old for tail continuity
    p_frames = []
    source_stats: dict[str, dict] = {}
    for src in ("data_gov_in", "idp_new", "idp_old"):
        pat = str(BASE_DIR / "data" / "silver" / "market_prices_daily" / src / "*.parquet")
        files = sorted(glob.glob(pat))
        if not files:
            continue
        # Only read newest partitions for large multi-year idp_old
        read_files = files[-6:] if src == "idp_old" else files
        sub_list = []
        for fp in read_files:
            df = pd.read_parquet(
                fp,
                columns=[
                    "record_date", "canonical_market_id", "commodity_name",
                    "source", "source_rank", "modal_price", "price_observed",
                ],
            )
            df = df[
                df["commodity_name"].isin(CROPS)
                & df["canonical_market_id"].isin(node_ids)
                & df["price_observed"]
                & (df["modal_price"] > 0)
            ]
            if not df.empty:
                sub_list.append(df)
        if sub_list:
            s_df = pd.concat(sub_list, ignore_index=True)
            s_df["record_date"] = pd.to_datetime(s_df["record_date"])
            source_stats[src] = {
                "rows_scanned": int(len(s_df)),
                "min_date": s_df["record_date"].min().strftime("%Y-%m-%d"),
                "max_date": s_df["record_date"].max().strftime("%Y-%m-%d"),
            }
            p_frames.append(s_df)

    p_all = pd.concat(p_frames, ignore_index=True)
    global_max_date = p_all["record_date"].max()
    cutoff_date = global_max_date - pd.Timedelta(days=RECENT_WINDOW_DAYS - 1)
    p_recent = p_all[p_all["record_date"] >= cutoff_date].copy()

    # Best source rank per (date, market, crop), median modal_price across varieties
    win_p = p_recent.groupby(["record_date", "canonical_market_id", "commodity_name"], as_index=False)["source_rank"].max()
    p_best = p_recent.merge(win_p, on=["record_date", "canonical_market_id", "commodity_name", "source_rank"], how="inner")
    p_agg = (
        p_best.groupby(["record_date", "canonical_market_id", "commodity_name"], as_index=False)
        .agg(modal_price_inr_q=("modal_price", "median"), winning_source=("source", "first"))
    )
    p_agg["price_observed"] = True

    if not arr_best.empty:
        a_recent = arr_best[arr_best["record_date"] >= cutoff_date][
            ["record_date", "canonical_market_id", "commodity_name", "arrival_tonnes", "volume_observed"]
        ].copy()
        panel_df = p_agg.merge(a_recent, on=["record_date", "canonical_market_id", "commodity_name"], how="outer")
    else:
        panel_df = p_agg.copy()
        panel_df["arrival_tonnes"] = np.nan
        panel_df["volume_observed"] = False

    panel_df["price_observed"] = panel_df["price_observed"].fillna(False).astype(bool)
    panel_df["volume_observed"] = panel_df["volume_observed"].fillna(False).astype(bool)
    panel_df["winning_source"] = panel_df["winning_source"].fillna("arrivals_only").astype(str)
    panel_df = panel_df.sort_values(["commodity_name", "record_date", "canonical_market_id"]).reset_index(drop=True)

    OUT_PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel_df.to_parquet(OUT_PANEL, index=False)

    quarantine_summary = _count_quarantine()
    payload = {
        "schema_version": "serving_priors_v3",
        "built_at_epoch": round(time.time(), 2),
        "arrivals_prior_window": {"min_date": arr_min_date, "max_date": arr_max_date},
        "panel_window": {
            "min_date": cutoff_date.strftime("%Y-%m-%d"),
            "max_date": global_max_date.strftime("%Y-%m-%d"),
            "days": RECENT_WINDOW_DAYS,
            "rows": int(len(panel_df)),
        },
        "source_stats": source_stats,
        "quarantine": quarantine_summary,
        "default_capacity_tonnes": DEFAULT_CAPACITY_TONNES,
        "capacity_priors": capacity_priors,
    }
    OUT_PRIORS.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] Wrote {OUT_PRIORS.name} & {OUT_PANEL.name} ({len(panel_df)} rows, "
        f"{cutoff_date.strftime('%Y-%m-%d')}..{global_max_date.strftime('%Y-%m-%d')}) in {elapsed:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
