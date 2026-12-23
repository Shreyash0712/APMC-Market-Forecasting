/*
File: db_init/04_live_pipeline_schema.sql
Role: Phase 7 Medallion & Split-Grain Live Pipeline Schema Migration
Description: Extends the TimescaleDB/PostGIS database without modifying historical tables
(market_arrivals or 01-03_*.sql). Adds Bronze ingestion batch auditing, a permanent
geocoded canonical_markets master registry (with precision tiering and verification flags),
Silver split-grain fact tables (market_prices_daily at variety grain and
market_arrivals_daily at commodity grain to prevent multi-variety SUM double-counting),
quarantine_records for rejected rows, and a Gold joined view with explicit
price_observed / volume_observed masks.
Dependencies: 01_enable_extensions.sql, 02_schema.sql, 03_constraints_and_cagg.sql
*/

-- ---------------------------------------------------------------------------
-- 1. Bronze Layer: Ingestion Batch Audit Log
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS raw_ingest_batches (
    batch_id         UUID PRIMARY KEY,
    source           VARCHAR(40) NOT NULL,   -- 'data_gov_in' | 'ceda' | 'idp_new' | 'idp_old' | 'dmi_official'
    dataset_ref      VARCHAR(120) NOT NULL,  -- resource UUID or endpoint path
    target_date_from DATE,
    target_date_to   DATE,
    fetched_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    http_status      INTEGER,
    row_count_raw    INTEGER NOT NULL DEFAULT 0,
    row_count_valid  INTEGER NOT NULL DEFAULT 0,
    row_count_quar   INTEGER NOT NULL DEFAULT 0,
    archive_path     TEXT,
    sha256_checksum  CHAR(64),
    schema_version   VARCHAR(32) NOT NULL DEFAULT 'v1',
    status           VARCHAR(20) NOT NULL DEFAULT 'completed' -- 'completed' | 'partial' | 'failed'
);

CREATE INDEX IF NOT EXISTS ix_raw_ingest_batches_source_date
    ON raw_ingest_batches (source, fetched_at DESC);

-- ---------------------------------------------------------------------------
-- 2. Master Coordinate & Entity Registry (Immutable Cache for Live Syncs)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS canonical_markets (
    canonical_market_id   VARCHAR(128) PRIMARY KEY, -- stable hash/slug keyed on resolved (state, district, market)
    canonical_state       VARCHAR(100) NOT NULL,
    canonical_district    VARCHAR(100) NOT NULL,
    canonical_market_name VARCHAR(150) NOT NULL,
    latitude              DOUBLE PRECISION CHECK (latitude IS NULL OR (latitude BETWEEN 6.0 AND 38.0)),
    longitude             DOUBLE PRECISION CHECK (longitude IS NULL OR (longitude BETWEEN 68.0 AND 98.0)),
    geom                  GEOMETRY(Point, 4326),
    coord_source          VARCHAR(40) NOT NULL DEFAULT 'missing', -- 'idp_new' | 'idp_old' | 'idp_new_repaired' | 'osm_poi' | 'nominatim_town' | 'district_centroid' | 'manual_pin' | 'missing'
    coord_precision       VARCHAR(24) NOT NULL DEFAULT 'missing', -- 'yard' | 'town' | 'unverified_cluster' | 'district_centroid' | 'verified_pin' | 'missing'
    polygon_validated     BOOLEAN NOT NULL DEFAULT FALSE,
    geo_verified          BOOLEAN NOT NULL DEFAULT FALSE,
    apmc_fee_rate         DOUBLE PRECISION,
    source_aliases        JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"ceda_market_id": 172, "agmarknet_id": ..., "raw_names": [...]}
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (canonical_state, canonical_district, canonical_market_name)
);

CREATE INDEX IF NOT EXISTS ix_canonical_markets_geom
    ON canonical_markets USING GIST (geom);

CREATE INDEX IF NOT EXISTS ix_canonical_markets_state_dist
    ON canonical_markets (canonical_state, canonical_district);

-- ---------------------------------------------------------------------------
-- 3. Silver Layer: Split-Grain Fact Tables (Eliminates Multi-Variety Fan-Out)
-- ---------------------------------------------------------------------------
-- Variety-level price quotes (never stores arrival volume)
CREATE TABLE IF NOT EXISTS market_prices_daily (
    record_date         DATE NOT NULL,
    canonical_market_id VARCHAR(128) NOT NULL REFERENCES canonical_markets (canonical_market_id),
    commodity_name      VARCHAR(80) NOT NULL,
    commodity_code      INTEGER,
    variety_norm        VARCHAR(120) NOT NULL DEFAULT 'unknown',
    grade_norm          VARCHAR(80) NOT NULL DEFAULT 'unknown',
    source              VARCHAR(40) NOT NULL,
    source_rank         SMALLINT NOT NULL, -- higher wins: dmi_official=40, idp_new=30, ceda=25, data_gov_in=20, idp_old=15
    min_price           DOUBLE PRECISION CHECK (min_price IS NULL OR min_price >= 0),
    max_price           DOUBLE PRECISION CHECK (max_price IS NULL OR max_price >= 0),
    modal_price         DOUBLE PRECISION CHECK (modal_price IS NULL OR modal_price >= 0),
    price_unit_raw      VARCHAR(40),
    price_observed      BOOLEAN NOT NULL DEFAULT TRUE,
    quality_flag        VARCHAR(40) NOT NULL DEFAULT 'ok', -- 'ok' | 'zero_price_unobs' | 'wide_spread' | 'spatial_outlier'
    batch_id            UUID REFERENCES raw_ingest_batches (batch_id),
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (record_date, canonical_market_id, commodity_name, variety_norm, grade_norm, source)
);

SELECT create_hypertable('market_prices_daily', 'record_date', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS ix_prices_daily_comm_date
    ON market_prices_daily (commodity_name, record_date DESC);

-- Commodity-level arrival volumes (never duplicated across variety rows)
CREATE TABLE IF NOT EXISTS market_arrivals_daily (
    record_date         DATE NOT NULL,
    canonical_market_id VARCHAR(128) NOT NULL REFERENCES canonical_markets (canonical_market_id),
    commodity_name      VARCHAR(80) NOT NULL,
    commodity_code      INTEGER,
    source              VARCHAR(40) NOT NULL,
    source_rank         SMALLINT NOT NULL,
    arrival_tonnes      DOUBLE PRECISION CHECK (arrival_tonnes IS NULL OR arrival_tonnes >= 0),
    arrival_unit_raw    VARCHAR(40),
    volume_observed     BOOLEAN NOT NULL DEFAULT TRUE,
    quality_flag        VARCHAR(40) NOT NULL DEFAULT 'ok',
    batch_id            UUID REFERENCES raw_ingest_batches (batch_id),
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (record_date, canonical_market_id, commodity_name, source)
);

SELECT create_hypertable('market_arrivals_daily', 'record_date', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS ix_arrivals_daily_comm_date
    ON market_arrivals_daily (commodity_name, record_date DESC);

-- ---------------------------------------------------------------------------
-- 4. Quarantine Table (Never Silently Drop Corrupt/Anomalous Rows)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS quarantine_records (
    quarantine_id BIGSERIAL PRIMARY KEY,
    batch_id      UUID REFERENCES raw_ingest_batches (batch_id),
    source        VARCHAR(40) NOT NULL,
    rule_code     VARCHAR(64) NOT NULL,
    severity      VARCHAR(16) NOT NULL DEFAULT 'reject', -- 'reject' | 'flag'
    raw_payload   JSONB NOT NULL,
    detected_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_quarantine_rule_time
    ON quarantine_records (rule_code, detected_at DESC);

-- ---------------------------------------------------------------------------
-- 5. Gold Layer: Canonical Joined Daily Market-Commodity View
-- ---------------------------------------------------------------------------
-- Selects highest-ranked source per (date, market, commodity) and separates
-- price_observed vs volume_observed so price-only feeds never poison volumes.
CREATE OR REPLACE VIEW gold_mandi_commodity_daily AS
WITH ranked_prices AS (
    SELECT
        record_date,
        canonical_market_id,
        commodity_name,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY modal_price) AS modal_price_inr_q,
        MIN(min_price) AS min_price_inr_q,
        MAX(max_price) AS max_price_inr_q,
        COUNT(*) AS variety_quote_count,
        MAX(source_rank) AS price_source_rank,
        BOOL_OR(quality_flag <> 'ok') AS has_price_flag,
        ROW_NUMBER() OVER (
            PARTITION BY record_date, canonical_market_id, commodity_name
            ORDER BY MAX(source_rank) DESC, MAX(ingested_at) DESC
        ) AS rn
    FROM market_prices_daily
    WHERE price_observed = TRUE AND modal_price > 0
    GROUP BY record_date, canonical_market_id, commodity_name, source
),
ranked_arrivals AS (
    SELECT
        record_date,
        canonical_market_id,
        commodity_name,
        arrival_tonnes,
        source AS arrival_source,
        source_rank AS arrival_source_rank,
        quality_flag AS arrival_quality_flag,
        ROW_NUMBER() OVER (
            PARTITION BY record_date, canonical_market_id, commodity_name
            ORDER BY source_rank DESC, ingested_at DESC
        ) AS rn
    FROM market_arrivals_daily
    WHERE volume_observed = TRUE AND arrival_tonnes IS NOT NULL
)
SELECT
    COALESCE(p.record_date, a.record_date) AS record_date,
    COALESCE(p.canonical_market_id, a.canonical_market_id) AS canonical_market_id,
    COALESCE(p.commodity_name, a.commodity_name) AS commodity_name,
    m.canonical_state,
    m.canonical_district,
    m.canonical_market_name,
    m.latitude,
    m.longitude,
    m.coord_precision,
    m.polygon_validated,
    p.min_price_inr_q,
    p.max_price_inr_q,
    p.modal_price_inr_q,
    p.variety_quote_count,
    a.arrival_tonnes,
    (p.modal_price_inr_q IS NOT NULL) AS price_observed,
    (a.arrival_tonnes IS NOT NULL) AS volume_observed,
    COALESCE(p.has_price_flag, FALSE) AS has_price_flag,
    a.arrival_quality_flag
FROM (SELECT * FROM ranked_prices WHERE rn = 1) p
FULL OUTER JOIN (SELECT * FROM ranked_arrivals WHERE rn = 1) a
    ON p.record_date = a.record_date
   AND p.canonical_market_id = a.canonical_market_id
   AND p.commodity_name = a.commodity_name
JOIN canonical_markets m
    ON m.canonical_market_id = COALESCE(p.canonical_market_id, a.canonical_market_id);
