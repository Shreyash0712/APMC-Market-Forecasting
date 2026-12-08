"""
File: scripts/ingest_to_db.py
Role: Data Ingestion Pipeline
Description: Loads the filtered perishables dataset using memory-safe Pandas casting,
sanitizes IEEE-754 NaN values to SQL NULL, and executes an idempotent bulk insert
into the local TimescaleDB instance with PostGIS geometry generation.
Dependencies: pandas, psycopg2, python-dotenv
"""

import os
import time
import pandas as pd
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FILE_PATH = os.path.join(BASE_DIR, "IDP_APMC_NEW", "filtered_perishables.csv")
DB_URL = os.environ.get("DB_URL")

REQUIRED_COLS = [
    "id", "date", "state_name", "district_name", "market_center_name",
    "latitude", "longitude", "commodity_name", "variety",
    "arrival_quantity", "min_price", "max_price", "modal_price",
]


def _clean_float(val):
    return None if pd.isna(val) else float(val)


def _clean_int(val):
    return None if pd.isna(val) else int(val)


def _clean_str(val):
    return None if pd.isna(val) else str(val).strip()


def load_apmc_data():
    print(f"Loading data from {FILE_PATH}...")
    dtypes = {
        "state_name": "category",
        "district_name": "category",
        "market_center_name": "category",
        "commodity_name": "category",
        "variety": "category",
        "arrival_quantity": "float32",
        "min_price": "float32",
        "max_price": "float32",
        "modal_price": "float32",
        "latitude": "float32",
        "longitude": "float32",
    }
    available_cols = pd.read_csv(FILE_PATH, nrows=0).columns.tolist()
    usecols = [c for c in REQUIRED_COLS if c in available_cols]
    return pd.read_csv(FILE_PATH, usecols=usecols, dtype=dtypes, parse_dates=["date"])


def _iter_sanitized_rows(df):
    has_id = "id" in df.columns
    for row in df.itertuples(index=False):
        lat = _clean_float(row.latitude)
        lon = _clean_float(row.longitude)
        yield (
            _clean_int(row.id) if has_id else None,
            row.date.date() if pd.notnull(row.date) else None,
            _clean_str(row.state_name),
            _clean_str(row.district_name),
            _clean_str(row.market_center_name),
            lat,
            lon,
            lon,
            lat,
            _clean_str(row.commodity_name),
            _clean_str(row.variety),
            _clean_float(row.arrival_quantity),
            _clean_float(row.min_price),
            _clean_float(row.max_price),
            _clean_float(row.modal_price),
        )


def ingest_data():
    if not DB_URL:
        raise RuntimeError("DB_URL environment variable is not set. Configure .env before running ingestion.")

    df = load_apmc_data()
    print(f"Data loaded into memory: {len(df)} rows.")

    insert_query = """
        INSERT INTO market_arrivals (
            id, record_date, state_name, district_name, market_center_name,
            latitude, longitude, geom, commodity_name, variety,
            arrival_quantity, min_price, max_price, modal_price
        ) VALUES %s
        ON CONFLICT DO NOTHING
    """
    template = """(
        %s, %s, %s, %s, %s,
        %s, %s,
        CASE WHEN %s IS NOT NULL AND %s IS NOT NULL
             THEN ST_SetSRID(ST_MakePoint(%s, %s), 4326)
             ELSE NULL END,
        %s, %s, %s, %s, %s, %s
    )"""

    def _row_generator():
        for rec in _iter_sanitized_rows(df):
            # rec[7], rec[8] are lon, lat for CASE + ST_MakePoint
            yield (
                rec[0], rec[1], rec[2], rec[3], rec[4],
                rec[5], rec[6], rec[7], rec[8], rec[7], rec[8],
                rec[9], rec[10], rec[11], rec[12], rec[13], rec[14],
            )

    print("Executing streaming bulk insertion into TimescaleDB...")
    start_time = time.perf_counter()

    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cursor:
            psycopg2.extras.execute_values(
                cursor, insert_query, _row_generator(), template=template, page_size=5000
            )
        conn.commit()

    elapsed = time.perf_counter() - start_time
    print(f"Ingestion successful! Time elapsed: {elapsed:.2f} seconds.")


if __name__ == "__main__":
    ingest_data()
