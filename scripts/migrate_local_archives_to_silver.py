"""
File: scripts/migrate_local_archives_to_silver.py
Role: Phase 7.3 Fast Local Archive Migration (2021-01 -> 2026-05 Split-Grain Silver)
Description: Streams IDP_APMC_OLD (3.48 GB, 2021-01-01 -> 2025-10-26) and IDP_APMC_NEW
(82 MB, 2025-10-27 -> 2026-05-31) into clean, deduplicated Silver split-grain Parquet
partitions (market_prices_daily at variety grain; market_arrivals_daily at commodity grain)
keyed by canonical_market_id. Eliminates three empirically verified bugs:
  1. Repeated identical arrival_quantity across varieties (nunique==1 -> take max, not sum)
  2. Suspected 10x Quintals-vs-Tonnes duplicate rows (max/min in [9.5, 10.5] -> take min + flag)
  3. Zero/negative/inverted price rows (modal==0 masked price_observed=False; min>modal dropped)
Dependencies: pandas, numpy, pyarrow, src/data/entity_resolution.py, src/data/providers/base.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd

from src.data.entity_resolution import (
    ScopedMarketResolver,
    canonicalize_commodity,
    canonicalize_district,
    canonicalize_state,
    make_canonical_market_id,
)
from src.data.providers.base import SOURCE_RANKS

TARGET_CROPS_LOWER = {"tomato", "onion", "potato", "green chilli", "green chili", "green chillies"}


def _build_market_map(df: pd.DataFrame, st_col: str, dn_col: str, mk_col: str, resolver: ScopedMarketResolver | None) -> pd.DataFrame:
    """Resolves unique (state, district, market) triples once (vectorized join back)."""
    uniq = df[[st_col, dn_col, mk_col]].drop_duplicates().copy()
    mids, c_sts, c_dns, c_mks = [], [], [], []
    for st_r, dn_r, mk_r in uniq.itertuples(index=False, name=None):
        st = canonicalize_state(str(st_r))
        dn = canonicalize_district(str(dn_r), st)
        mk = str(mk_r).strip()
        if resolver is not None:
            dec = resolver.resolve(st_r, dn_r, mk_r)
            if dec.canonical_market_id is not None:
                mids.append(dec.canonical_market_id)
                c_sts.append(st)
                c_dns.append(dn)
                c_mks.append(dec.canonical_market_name or mk)
                continue
        mids.append(make_canonical_market_id(st, dn, mk))
        c_sts.append(st)
        c_dns.append(dn)
        c_mks.append(mk)
    uniq["canonical_market_id"] = mids
    uniq["canonical_state"] = c_sts
    uniq["canonical_district"] = c_dns
    uniq["canonical_market_name"] = c_mks
    return df.merge(uniq, on=[st_col, dn_col, mk_col], how="left")


def _sanitize_archive_frame(
    df: pd.DataFrame,
    *,
    source: str,
    date_col: str,
    st_col: str,
    dn_col: str,
    mk_col: str,
    crop_col: str,
    var_col: str,
    grade_col: str | None,
    arr_col: str,
    arr_unit: str,
    price_unit: str,
    resolver: ScopedMarketResolver | None,
    batch_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Converts one filtered archive DataFrame into split-grain prices & arrivals."""
    df = df.copy()
    for c in (st_col, dn_col, mk_col, crop_col, var_col):
        df[c] = df[c].fillna("").astype(str).str.strip()
    if grade_col:
        df[grade_col] = df[grade_col].fillna("unknown").astype(str).str.strip()

    df["commodity_name"] = df[crop_col].map(canonicalize_commodity)
    df = df[df["commodity_name"].notna()].copy()
    df["record_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
    df = df[df["record_date"].notna()].copy()

    for pc in ("min_price", "max_price", "modal_price", arr_col):
        df[pc] = pd.to_numeric(df[pc], errors="coerce")

    # Resolve unique markets cleanly
    df = _build_market_map(df, st_col, dn_col, mk_col, resolver)

    rank = SOURCE_RANKS[source]
    # --- Split Grain 1: Prices (variety grain) ---
    p_df = df.copy()
    neg_mask = (p_df["min_price"] < 0) | (p_df["max_price"] < 0) | (p_df["modal_price"] < 0)
    dropped_neg = int(neg_mask.sum())
    p_df = p_df[~neg_mask].copy()

    p_df["variety_norm"] = p_df[var_col].str.casefold().str.replace(r"\s+", " ", regex=True).replace("", "unknown")
    p_df["grade_norm"] = (
        p_df[grade_col].str.casefold().str.replace(r"\s+", " ", regex=True).replace("", "unknown")
        if grade_col else "unknown"
    )

    p_obs = p_df["modal_price"].notna() & (p_df["modal_price"] > 0)
    inv_mask = p_obs & (
        ((p_df["min_price"].notna()) & (p_df["min_price"] > p_df["modal_price"] * 1.01))
        | ((p_df["max_price"].notna()) & (p_df["max_price"] < p_df["modal_price"] * 0.99))
    )
    dropped_inv = int(inv_mask.sum())
    p_df = p_df[~inv_mask].copy()
    p_obs = p_df["modal_price"].notna() & (p_df["modal_price"] > 0)

    wide_mask = p_obs & p_df["min_price"].notna() & p_df["max_price"].notna() & (p_df["min_price"] > 0) & ((p_df["max_price"] / p_df["min_price"]) > 20.0)
    q_flag = np.where(~p_obs, "zero_price_unobs", np.where(wide_mask, "wide_spread", "ok"))

    prices_out = pd.DataFrame({
        "record_date": p_df["record_date"],
        "canonical_market_id": p_df["canonical_market_id"],
        "canonical_state": p_df["canonical_state"],
        "canonical_district": p_df["canonical_district"],
        "canonical_market_name": p_df["canonical_market_name"],
        "commodity_name": p_df["commodity_name"],
        "commodity_code": pd.Series([None] * len(p_df), index=p_df.index, dtype="object"),
        "variety_norm": p_df["variety_norm"],
        "grade_norm": p_df["grade_norm"],
        "source": source,
        "source_rank": np.int16(rank),
        "min_price": p_df["min_price"].astype("float64"),
        "max_price": p_df["max_price"].astype("float64"),
        "modal_price": p_df["modal_price"].astype("float64"),
        "price_unit_raw": price_unit,
        "price_observed": p_obs.astype(bool),
        "quality_flag": q_flag,
        "batch_id": batch_id,
    })
    prices_out = (
        prices_out.sort_values(["price_observed"], ascending=[False])
        .drop_duplicates(subset=["record_date", "canonical_market_id", "commodity_name", "variety_norm", "grade_norm"], keep="first")
        .reset_index(drop=True)
    )

    # --- Split Grain 2: Arrivals (commodity grain with duplicate & 10x-unit protection) ---
    a_raw = df[df[arr_col].notna() & (df[arr_col] >= 0)].copy()
    grp = a_raw.groupby(["record_date", "canonical_market_id", "commodity_name"], sort=False)[arr_col].agg(
        cnt="count", nunq="nunique", amin="min", amax="max", asum="sum"
    ).reset_index()

    is_dup_same = (grp["cnt"] > 1) & (grp["nunq"] == 1)
    is_10x = (grp["cnt"] > 1) & (grp["nunq"] > 1) & (grp["amin"] > 0) & ((grp["amax"] / grp["amin"]).between(9.5, 10.5))

    grp["arrival_tonnes"] = np.where(
        grp["cnt"] == 1, grp["amax"],
        np.where(is_dup_same, grp["amax"], np.where(is_10x, grp["amin"], grp["asum"])),
    )
    grp["quality_flag"] = np.where(
        is_10x, "suspected_10x_dup", np.where(is_dup_same, "dedup_identical_var", "ok")
    )
    arrivals_out = pd.DataFrame({
        "record_date": grp["record_date"],
        "canonical_market_id": grp["canonical_market_id"],
        "commodity_name": grp["commodity_name"],
        "commodity_code": pd.Series([None] * len(grp), index=grp.index, dtype="object"),
        "source": source,
        "source_rank": np.int16(rank),
        "arrival_tonnes": grp["arrival_tonnes"].astype("float64"),
        "arrival_unit_raw": arr_unit,
        "volume_observed": True,
        "quality_flag": grp["quality_flag"],
        "batch_id": batch_id,
    })

    stats = {
        "source": source,
        "batch_id": batch_id,
        "raw_filtered_rows": int(len(df)),
        "clean_prices": int(len(prices_out)),
        "clean_arrivals": int(len(arrivals_out)),
        "dropped_negative_price": dropped_neg,
        "dropped_inverted_price": dropped_inv,
        "zero_price_masked": int((~prices_out["price_observed"]).sum()),
        "wide_spread_flagged": int((prices_out["quality_flag"] == "wide_spread").sum()),
        "arrivals_dedup_identical_var": int(is_dup_same.sum()),
        "arrivals_suspected_10x_dup": int(is_10x.sum()),
        "min_date": str(prices_out["record_date"].min()) if not prices_out.empty else None,
        "max_date": str(prices_out["record_date"].max()) if not prices_out.empty else None,
        "unique_markets": int(prices_out["canonical_market_id"].nunique()) if not prices_out.empty else 0,
    }
    return prices_out, arrivals_out, stats


def _write_out(source: str, prices: pd.DataFrame, arrivals: pd.DataFrame) -> None:
    p_dir = BASE_DIR / "data" / "silver" / "market_prices_daily" / source
    a_dir = BASE_DIR / "data" / "silver" / "market_arrivals_daily" / source
    p_dir.mkdir(parents=True, exist_ok=True)
    a_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(p_dir / f"{source}_perishables.parquet", index=False)
    arrivals.to_parquet(a_dir / f"{source}_perishables.parquet", index=False)
    print(f"  wrote {len(prices):7d} prices & {len(arrivals):7d} arrivals for {source}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate IDP_APMC_NEW & IDP_APMC_OLD to Silver Parquet.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v2.parquet",
    )
    parser.add_argument("--skip-old", action="store_true")
    parser.add_argument("--chunksize", type=int, default=300_000)
    args = parser.parse_args()

    reg_path = args.registry if args.registry.exists() else (BASE_DIR / "data" / "mappings" / "canonical_market_coords_v1.parquet")
    resolver = None
    if reg_path.exists():
        reg_df = pd.read_parquet(reg_path, columns=["canonical_market_id", "canonical_state", "canonical_district", "canonical_market_name"])
        resolver = ScopedMarketResolver(reg_df.to_dict("records"))
        print(f"Loaded ScopedMarketResolver from {reg_path.name} ({len(reg_df)} markets)", flush=True)

    summary = []
    t0 = time.time()

    # 1. IDP_APMC_NEW (2025-10-27 -> 2026-05-31)
    new_path = BASE_DIR / "IDP_APMC_NEW" / "filtered_perishables.csv"
    print(f"Migrating {new_path.name}...", flush=True)
    df_new = pd.read_csv(
        new_path,
        usecols=["date", "state_name", "district_name", "market_center_name", "commodity_name", "variety", "grade", "arrival_quantity", "min_price", "max_price", "modal_price"],
        low_memory=False,
    )
    p_new, a_new, s_new = _sanitize_archive_frame(
        df_new,
        source="idp_new",
        date_col="date", st_col="state_name", dn_col="district_name", mk_col="market_center_name",
        crop_col="commodity_name", var_col="variety", grade_col="grade",
        arr_col="arrival_quantity", arr_unit="Metric Tonnes", price_unit="Rs./Quintal",
        resolver=resolver, batch_id=str(uuid.uuid4()),
    )
    _write_out("idp_new", p_new, a_new)
    summary.append(s_new)

    # 2. IDP_APMC_OLD (3.48 GB: 2021-01-01 -> 2025-10-26)
    old_path = BASE_DIR / "IDP_APMC_OLD" / "apmc-arrivals-and-prices-old-data.csv"
    if not args.skip_old and old_path.exists():
        print(f"Streaming & filtering {old_path.name} (3.48 GB)...", flush=True)
        chunks = []
        scanned = 0
        for ch in pd.read_csv(
            old_path,
            usecols=["report_date", "state_name", "district_name", "market_center", "commodity", "variety", "arrivals_tonnes", "min_price", "max_price", "modal_price"],
            chunksize=args.chunksize,
            low_memory=False,
        ):
            scanned += len(ch)
            mask = ch["commodity"].fillna("").astype(str).str.strip().str.casefold().isin(TARGET_CROPS_LOWER)
            if mask.any():
                chunks.append(ch.loc[mask].copy())
            if scanned % 1_500_000 == 0:
                print(f"  scanned {scanned:,} rows -> kept {sum(len(x) for x in chunks):,}", flush=True)
        df_old = pd.concat(chunks, ignore_index=True)
        print(f"  finished scan: {scanned:,} total -> {len(df_old):,} perishable rows", flush=True)
        p_old, a_old, s_old = _sanitize_archive_frame(
            df_old,
            source="idp_old",
            date_col="report_date", st_col="state_name", dn_col="district_name", mk_col="market_center",
            crop_col="commodity", var_col="variety", grade_col=None,
            arr_col="arrivals_tonnes", arr_unit="Tonnes", price_unit="INR/Quintal",
            resolver=resolver, batch_id=str(uuid.uuid4()),
        )
        _write_out("idp_old", p_old, a_old)
        s_old["total_rows_scanned"] = scanned
        summary.append(s_old)

    rep_dir = BASE_DIR / "data" / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / "silver_migration_summary.json"
    out = {"elapsed_sec": round(time.time() - t0, 1), "archives": summary}
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
