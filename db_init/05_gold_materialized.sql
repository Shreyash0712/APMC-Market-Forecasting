/*
File: db_init/05_gold_materialized.sql
Role: Indexed Materialized Gold Table for Fast Multi-Year Queries
Description: Materializes the split-grain gold join (market_prices_daily + market_arrivals_daily
+ canonical_markets) into an indexed table gold_mandi_commodity_mat with zero unbounded
FULL OUTER JOIN overhead during ST-GNN v3 training or FastAPI serving. Preserves the
existing gold_mandi_commodity_daily view and all 01-04_*.sql definitions untouched.
Dependencies: 04_live_pipeline_schema.sql (market_prices_daily, market_arrivals_daily, canonical_markets)
*/

CREATE MATERIALIZED VIEW IF NOT EXISTS gold_mandi_commodity_mat AS
WITH best_price_source AS (
    SELECT
        record_date,
        canonical_market_id,
        commodity_name,
        MAX(source_rank) AS win_rank
    FROM market_prices_daily
    WHERE price_observed = TRUE AND modal_price > 0
    GROUP BY record_date, canonical_market_id, commodity_name
),
agg_prices AS (
    SELECT
        p.record_date,
        p.canonical_market_id,
        p.commodity_name,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY p.modal_price) AS modal_price_inr_q,
        MIN(p.min_price) AS min_price_inr_q,
        MAX(p.max_price) AS max_price_inr_q,
        COUNT(*) AS variety_quote_count,
        b.win_rank AS price_source_rank,
        BOOL_OR(p.quality_flag <> 'ok') AS has_price_flag
    FROM market_prices_daily p
    JOIN best_price_source b
      ON p.record_date = b.record_date
     AND p.canonical_market_id = b.canonical_market_id
     AND p.commodity_name = b.commodity_name
     AND p.source_rank = b.win_rank
    WHERE p.price_observed = TRUE AND p.modal_price > 0
    GROUP BY p.record_date, p.canonical_market_id, p.commodity_name, b.win_rank
),
best_arr_source AS (
    SELECT
        record_date,
        canonical_market_id,
        commodity_name,
        MAX(source_rank) AS win_rank
    FROM market_arrivals_daily
    WHERE volume_observed = TRUE AND arrival_tonnes IS NOT NULL
    GROUP BY record_date, canonical_market_id, commodity_name
),
agg_arrivals AS (
    SELECT
        a.record_date,
        a.canonical_market_id,
        a.commodity_name,
        MAX(a.arrival_tonnes) AS arrival_tonnes,
        b.win_rank AS arrival_source_rank,
        MAX(a.quality_flag) AS arrival_quality_flag
    FROM market_arrivals_daily a
    JOIN best_arr_source b
      ON a.record_date = b.record_date
     AND a.canonical_market_id = b.canonical_market_id
     AND a.commodity_name = b.commodity_name
     AND a.source_rank = b.win_rank
    WHERE a.volume_observed = TRUE AND a.arrival_tonnes IS NOT NULL
    GROUP BY a.record_date, a.canonical_market_id, a.commodity_name, b.win_rank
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
    COALESCE(p.variety_quote_count, 0) AS variety_quote_count,
    a.arrival_tonnes,
    (p.modal_price_inr_q IS NOT NULL) AS price_observed,
    (a.arrival_tonnes IS NOT NULL) AS volume_observed,
    COALESCE(p.has_price_flag, FALSE) AS has_price_flag,
    a.arrival_quality_flag
FROM agg_prices p
FULL OUTER JOIN agg_arrivals a
  ON p.record_date = a.record_date
 AND p.canonical_market_id = a.canonical_market_id
 AND p.commodity_name = a.commodity_name
JOIN canonical_markets m
  ON m.canonical_market_id = COALESCE(p.canonical_market_id, a.canonical_market_id);

CREATE UNIQUE INDEX IF NOT EXISTS uq_gold_mat_key
    ON gold_mandi_commodity_mat (record_date, canonical_market_id, commodity_name);

CREATE INDEX IF NOT EXISTS ix_gold_mat_crop_date
    ON gold_mandi_commodity_mat (commodity_name, record_date DESC);

CREATE INDEX IF NOT EXISTS ix_gold_mat_market_crop
    ON gold_mandi_commodity_mat (canonical_market_id, commodity_name, record_date DESC);
