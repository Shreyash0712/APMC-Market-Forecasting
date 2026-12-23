"""
File: scripts/sync_live_data.py
Role: Phase 7.2 Live Ingestion, Sanitization & Silver Parquet Orchestrator
Description: Pulls daily APMC data from sanctioned API providers (data_gov_in for live 2026
prices; ceda for <= 2025-10-30 split-grain prices + arrivals), archives immutable Bronze raw
JSON with SHA-256 checksums, runs the 7-gate sanitizer with canonical entity resolution,
writes split-grain Silver Parquet partitions + quarantine logs + health SLA JSON reports,
and optionally executes idempotent ON CONFLICT upserts into TimescaleDB (--write-db).
Dependencies: pandas, pyarrow, python-dotenv, psycopg2 (optional --write-db),
src/data/providers/, src/data/entity_resolution.py, src/data/sanitizer.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from dotenv import load_dotenv

from src.data.entity_resolution import ScopedMarketResolver
from src.data.providers import (
    DEFAULT_COMMODITIES,
    CedaProvider,
    DataGovInProvider,
)
from src.data.sanitizer import sanitize_batch

IST = timezone(timedelta(hours=5, minutes=30))


def _load_resolver(registry_path: Path) -> ScopedMarketResolver | None:
    if not registry_path.exists():
        print(f"[WARN] Registry not found at {registry_path}; generating market IDs directly.")
        return None
    df = pd.read_parquet(
        registry_path,
        columns=["canonical_market_id", "canonical_state", "canonical_district", "canonical_market_name"],
    )
    return ScopedMarketResolver(df.to_dict("records"))


def _write_silver_parquet(batch, out_root: Path, source: str, tag: str) -> None:
    for sub, df in (
        ("market_prices_daily", batch.prices_df),
        ("market_arrivals_daily", batch.arrivals_df),
        ("quarantine_records", batch.quarantine_df),
    ):
        if df.empty:
            continue
        target_dir = out_root / sub / source
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / f"{tag}_{batch.health_report['batch_id'][:8]}.parquet"
        df.to_parquet(out_file, index=False)
        print(f"  wrote {len(df):6d} rows -> {out_file.relative_to(BASE_DIR)}")


def _upsert_to_timescaledb(artifact, batch, db_url: str) -> None:
    import psycopg2
    import psycopg2.extras

    with psycopg2.connect(db_url, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO raw_ingest_batches (
                    batch_id, source, dataset_ref, target_date_from, target_date_to,
                    http_status, row_count_raw, row_count_valid, row_count_quar,
                    archive_path, sha256_checksum, status
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'completed')
                ON CONFLICT (batch_id) DO NOTHING;
                """,
                (
                    artifact.batch_id, artifact.source, artifact.dataset_ref,
                    artifact.date_from, artifact.date_to, artifact.http_status,
                    len(artifact.records_prices) + len(artifact.records_arrivals),
                    len(batch.prices_df) + len(batch.arrivals_df),
                    len(batch.quarantine_df),
                    str(artifact.archive_path) if artifact.archive_path else None,
                    artifact.sha256_checksum,
                ),
            )
            if not batch.prices_df.empty:
                rows = [
                    (
                        r.record_date, r.canonical_market_id, r.commodity_name,
                        None if pd.isna(r.commodity_code) else int(r.commodity_code),
                        r.variety_norm, r.grade_norm, r.source, int(r.source_rank),
                        None if pd.isna(r.min_price) else float(r.min_price),
                        None if pd.isna(r.max_price) else float(r.max_price),
                        None if pd.isna(r.modal_price) else float(r.modal_price),
                        r.price_unit_raw, bool(r.price_observed), r.quality_flag, r.batch_id,
                    )
                    for r in batch.prices_df.itertuples(index=False)
                ]
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO market_prices_daily (
                        record_date, canonical_market_id, commodity_name, commodity_code,
                        variety_norm, grade_norm, source, source_rank,
                        min_price, max_price, modal_price, price_unit_raw,
                        price_observed, quality_flag, batch_id
                    ) VALUES %s
                    ON CONFLICT (record_date, canonical_market_id, commodity_name, variety_norm, grade_norm, source)
                    DO UPDATE SET
                        min_price = EXCLUDED.min_price,
                        max_price = EXCLUDED.max_price,
                        modal_price = EXCLUDED.modal_price,
                        price_observed = EXCLUDED.price_observed,
                        quality_flag = EXCLUDED.quality_flag,
                        batch_id = EXCLUDED.batch_id,
                        ingested_at = NOW();
                    """,
                    rows,
                    page_size=1000,
                )
            if not batch.arrivals_df.empty:
                rows = [
                    (
                        r.record_date, r.canonical_market_id, r.commodity_name,
                        None if pd.isna(r.commodity_code) else int(r.commodity_code),
                        r.source, int(r.source_rank),
                        None if pd.isna(r.arrival_tonnes) else float(r.arrival_tonnes),
                        r.arrival_unit_raw, bool(r.volume_observed), r.quality_flag, r.batch_id,
                    )
                    for r in batch.arrivals_df.itertuples(index=False)
                ]
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO market_arrivals_daily (
                        record_date, canonical_market_id, commodity_name, commodity_code,
                        source, source_rank, arrival_tonnes, arrival_unit_raw,
                        volume_observed, quality_flag, batch_id
                    ) VALUES %s
                    ON CONFLICT (record_date, canonical_market_id, commodity_name, source)
                    DO UPDATE SET
                        arrival_tonnes = EXCLUDED.arrival_tonnes,
                        volume_observed = EXCLUDED.volume_observed,
                        quality_flag = EXCLUDED.quality_flag,
                        batch_id = EXCLUDED.batch_id,
                        ingested_at = NOW();
                    """,
                    rows,
                    page_size=1000,
                )


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    yesterday_ist = datetime.now(IST).date() - timedelta(days=1)

    parser = argparse.ArgumentParser(description="Sync and sanitize APMC mandi data.")
    parser.add_argument("--source", choices=("data_gov_in", "ceda"), default="data_gov_in")
    parser.add_argument("--from-date", type=date.fromisoformat, default=yesterday_ist)
    parser.add_argument("--to-date", type=date.fromisoformat, default=yesterday_ist)
    parser.add_argument("--commodities", nargs="+", default=list(DEFAULT_COMMODITIES))
    parser.add_argument("--state", type=str, default=None, help="Optional state filter.")
    parser.add_argument("--district", type=str, default=None, help="Optional district filter (CEDA).")
    parser.add_argument(
        "--registry",
        type=Path,
        default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v1.parquet",
    )
    parser.add_argument("--write-silver", action="store_true", help="Write Silver Parquet & Bronze JSON.")
    parser.add_argument("--write-db", action="store_true", help="Upsert into TimescaleDB if reachable.")
    parser.add_argument("--strict-markets", action="store_true", help="Quarantine unknown markets.")
    args = parser.parse_args()

    archive_root = (BASE_DIR / "data" / "raw") if args.write_silver else None
    if args.source == "data_gov_in":
        provider = DataGovInProvider()
        artifact = provider.fetch_date_range(
            args.from_date, args.to_date,
            commodities=tuple(args.commodities),
            state=args.state,
            archive_root=archive_root,
        )
    else:
        provider = CedaProvider()
        artifact = provider.fetch_date_range(
            args.from_date, args.to_date,
            commodities=tuple(args.commodities),
            state_name=args.state,
            district_name=args.district,
            archive_root=archive_root,
        )

    resolver = _load_resolver(args.registry)
    batch = sanitize_batch(
        batch_id=artifact.batch_id,
        source=artifact.source,
        raw_prices=artifact.records_prices,
        raw_arrivals=artifact.records_arrivals,
        resolver=resolver,
        allow_new_markets=not args.strict_markets,
    )

    tag = f"{args.from_date.isoformat()}_to_{args.to_date.isoformat()}"
    if args.write_silver:
        _write_silver_parquet(batch, BASE_DIR / "data" / "silver", artifact.source, tag)
        rep_dir = BASE_DIR / "data" / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep_path = rep_dir / f"ingest_health_{artifact.source}_{tag}_{artifact.batch_id[:8]}.json"
        rep_path.write_text(json.dumps(batch.health_report, indent=2), encoding="utf-8")
        print(f"  wrote health report -> {rep_path.relative_to(BASE_DIR)}")

    if args.write_db:
        db_url = os.environ.get("DB_URL", "").strip()
        if not db_url:
            raise RuntimeError("--write-db requires DB_URL in .env.")
        _upsert_to_timescaledb(artifact, batch, db_url)
        print("  upserted into TimescaleDB.")

    print(json.dumps(batch.health_report, indent=2))


if __name__ == "__main__":
    main()
