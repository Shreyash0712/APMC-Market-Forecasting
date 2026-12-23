"""
File: scripts/load_silver_to_timescaledb.py
Role: Phase 7.3 High-Throughput TimescaleDB / PostGIS Loader
Description: Bulk-loads the canonical_markets coordinate registry (with PostGIS Point geometry)
and all split-grain Silver Parquet partitions (idp_old, idp_new, data_gov_in, quarantine_records)
into TimescaleDB using idempotent PostgreSQL COPY/execute_values upserts. Auto-registers
previously unseen markets discovered in live data_gov_in feeds with coord_precision='missing'
so foreign-key integrity holds without fabricating fake coordinates. Runs end-to-end
verification SQL against gold_mandi_commodity_daily.
Dependencies: pandas, pyarrow, psycopg2, python-dotenv
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv


def upsert_canonical_markets_clean(cur, reg_df: pd.DataFrame) -> int:
    rows = []
    for r in reg_df.itertuples(index=False):
        lat = None if pd.isna(r.latitude) else float(r.latitude)
        lon = None if pd.isna(r.longitude) else float(r.longitude)
        aliases = r.source_aliases_json if isinstance(r.source_aliases_json, str) else "{}"
        rows.append((
            r.canonical_market_id,
            r.canonical_state,
            r.canonical_district,
            r.canonical_market_name,
            lat, lon,
            r.coord_source,
            r.coord_precision,
            bool(r.polygon_validated),
            bool(r.geo_verified),
            aliases,
        ))
    psycopg2.extras.execute_values(
        cur,
        """
        INSERT INTO canonical_markets (
            canonical_market_id, canonical_state, canonical_district, canonical_market_name,
            latitude, longitude, coord_source, coord_precision,
            polygon_validated, geo_verified, source_aliases
        ) VALUES %s
        ON CONFLICT (canonical_market_id) DO UPDATE SET
            latitude = EXCLUDED.latitude,
            longitude = EXCLUDED.longitude,
            coord_source = EXCLUDED.coord_source,
            coord_precision = EXCLUDED.coord_precision,
            polygon_validated = EXCLUDED.polygon_validated,
            geo_verified = EXCLUDED.geo_verified,
            updated_at = NOW();
        """,
        rows,
        page_size=1000,
    )
    cur.execute(
        """
        UPDATE canonical_markets
        SET geom = ST_SetSRID(ST_MakePoint(longitude, latitude), 4326)
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL AND geom IS NULL;
        """
    )
    return len(rows)


def _register_missing_markets(cur, df: pd.DataFrame, known_ids: set[str]) -> int:
    if "canonical_state" not in df.columns:
        return 0
    new_sub = df[~df["canonical_market_id"].isin(known_ids)][
        ["canonical_market_id", "canonical_state", "canonical_district", "canonical_market_name"]
    ].drop_duplicates(subset=["canonical_market_id"])
    if new_sub.empty:
        return 0
    rows = [
        (r.canonical_market_id, r.canonical_state, r.canonical_district, r.canonical_market_name, "missing", "missing")
        for r in new_sub.itertuples(index=False)
    ]
    psycopg2.extras.execute_values(
        cur,
        """
        INSERT INTO canonical_markets (
            canonical_market_id, canonical_state, canonical_district, canonical_market_name,
            coord_source, coord_precision
        ) VALUES %s
        ON CONFLICT DO NOTHING;
        """,
        rows,
        page_size=1000,
    )
    known_ids.update(new_sub["canonical_market_id"].tolist())
    return len(rows)


def _load_prices_file(cur, df: pd.DataFrame, known_ids: set[str]) -> tuple[int, int]:
    added_mkts = _register_missing_markets(cur, df, known_ids)
    df = df[df["canonical_market_id"].isin(known_ids)]
    total = 0
    for start in range(0, len(df), 100_000):
        chunk = df.iloc[start : start + 100_000]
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
            for r in chunk.itertuples(index=False)
        ]
        if rows:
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
                DO NOTHING;
                """,
                rows,
                page_size=5000,
            )
            total += len(rows)
            if total % 500_000 == 0 or total == len(df):
                print(f"      prices progress: {total:,}/{len(df):,}", flush=True)
    return total, added_mkts


def _load_arrivals_file(cur, df: pd.DataFrame, known_ids: set[str]) -> int:
    df = df[df["canonical_market_id"].isin(known_ids)]
    total = 0
    for start in range(0, len(df), 100_000):
        chunk = df.iloc[start : start + 100_000]
        rows = [
            (
                r.record_date, r.canonical_market_id, r.commodity_name,
                None if pd.isna(r.commodity_code) else int(r.commodity_code),
                r.source, int(r.source_rank),
                None if pd.isna(r.arrival_tonnes) else float(r.arrival_tonnes),
                r.arrival_unit_raw, bool(r.volume_observed), r.quality_flag, r.batch_id,
            )
            for r in chunk.itertuples(index=False)
        ]
        if rows:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO market_arrivals_daily (
                    record_date, canonical_market_id, commodity_name, commodity_code,
                    source, source_rank, arrival_tonnes, arrival_unit_raw,
                    volume_observed, quality_flag, batch_id
                ) VALUES %s
                ON CONFLICT (record_date, canonical_market_id, commodity_name, source)
                DO NOTHING;
                """,
                rows,
                page_size=5000,
            )
            total += len(rows)
            if total % 500_000 == 0 or total == len(df):
                print(f"      arrivals progress: {total:,}/{len(df):,}", flush=True)
    return total


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    parser = argparse.ArgumentParser(description="Bulk load Silver Parquet into TimescaleDB.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v2.parquet",
    )
    parser.add_argument("--sources", nargs="+", default=["idp_old", "idp_new", "data_gov_in"])
    args = parser.parse_args()

    db_url = os.environ.get("DB_URL", "").strip()
    if not db_url:
        raise RuntimeError("DB_URL missing from .env.")

    reg_path = args.registry if args.registry.exists() else (BASE_DIR / "data" / "mappings" / "canonical_market_coords_v1.parquet")
    reg_df = pd.read_parquet(reg_path)
    t0 = time.time()

    with psycopg2.connect(db_url, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            # Ensure batch_id FK exists for bulk-loaded Silver files
            mkt_cnt = upsert_canonical_markets_clean(cur, reg_df)
            cur.execute("SELECT canonical_market_id FROM canonical_markets;")
            known_ids = {r[0] for r in cur.fetchall()}
            print(f"Upserted {mkt_cnt} canonical_markets from {reg_path.name} (total known={len(known_ids)})", flush=True)

            total_p = total_a = total_new_mkts = total_q = 0
            for src in args.sources:
                p_files = sorted(glob.glob(str(BASE_DIR / "data" / "silver" / "market_prices_daily" / src / "*.parquet")))
                a_files = sorted(glob.glob(str(BASE_DIR / "data" / "silver" / "market_arrivals_daily" / src / "*.parquet")))
                q_files = sorted(glob.glob(str(BASE_DIR / "data" / "silver" / "quarantine_records" / src / "*.parquet")))

                # Register all distinct batch_ids upfront so FK constraint passes cleanly
                all_bids = set()
                for fp in p_files + a_files + q_files:
                    bdf = pd.read_parquet(fp, columns=["batch_id"])
                    if not bdf.empty:
                        all_bids.update(bdf["batch_id"].dropna().unique().tolist())
                if all_bids:
                    psycopg2.extras.execute_values(
                        cur,
                        """
                        INSERT INTO raw_ingest_batches (batch_id, source, dataset_ref, status)
                        VALUES %s ON CONFLICT (batch_id) DO NOTHING;
                        """,
                        [(b, src, f"silver_parquet/{src}", "completed") for b in all_bids],
                    )

                src_p = src_a = src_nm = 0
                for fp in p_files:
                    df = pd.read_parquet(fp)
                    n_p, n_nm = _load_prices_file(cur, df, known_ids)
                    src_p += n_p
                    src_nm += n_nm
                for fp in a_files:
                    df = pd.read_parquet(fp)
                    src_a += _load_arrivals_file(cur, df, known_ids)
                for fp in q_files:
                    df = pd.read_parquet(fp)
                    if not df.empty:
                        q_rows = [
                            (r.batch_id, r.source, r.rule_code, r.severity, r.raw_payload)
                            for r in df.itertuples(index=False)
                        ]
                        psycopg2.extras.execute_values(
                            cur,
                            """
                            INSERT INTO quarantine_records (batch_id, source, rule_code, severity, raw_payload)
                            VALUES %s;
                            """,
                            q_rows,
                            page_size=2000,
                        )
                        total_q += len(q_rows)
                total_p += src_p
                total_a += src_a
                total_new_mkts += src_nm
                conn.commit()
                print(f"  [{src}] loaded prices={src_p:,}, arrivals={src_a:,}, new_unregistered_markets={src_nm:,}", flush=True)

            # Verify Gold view integrity
            cur.execute("""
                SELECT
                    COUNT(*) AS total_rows,
                    MIN(record_date) AS min_dt,
                    MAX(record_date) AS max_dt,
                    SUM(CASE WHEN price_observed THEN 1 ELSE 0 END) AS price_obs,
                    SUM(CASE WHEN volume_observed THEN 1 ELSE 0 END) AS vol_obs,
                    SUM(CASE WHEN price_observed AND volume_observed THEN 1 ELSE 0 END) AS both_obs
                FROM gold_mandi_commodity_daily;
            """)
            gold = cur.fetchone()
            cur.execute("SELECT COUNT(*), COUNT(latitude) FROM canonical_markets;")
            cm = cur.fetchone()
            summary = {
                "elapsed_sec": round(time.time() - t0, 1),
                "loaded_prices_rows": total_p,
                "loaded_arrivals_rows": total_a,
                "loaded_quarantine_rows": total_q,
                "auto_registered_live_markets": total_new_mkts,
                "canonical_markets_total": cm[0],
                "canonical_markets_geocoded": cm[1],
                "gold_view": {
                    "total_rows": gold[0],
                    "min_date": str(gold[1]),
                    "max_date": str(gold[2]),
                    "price_observed": gold[3],
                    "volume_observed": gold[4],
                    "both_observed": gold[5],
                },
            }
            rep_path = BASE_DIR / "data" / "reports" / "timescaledb_load_summary.json"
            rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
