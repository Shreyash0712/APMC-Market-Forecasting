/*
File: db_init/03_constraints_and_cagg.sql
Role: Schema Hardening & TimescaleDB Continuous Aggregates
Description: Adds an idempotent unique composite index on market_arrivals (including
the hypertable partition column record_date) and creates a TimescaleDB Continuous Aggregate
for daily commodity momentum and rolling 14-day averages.
Dependencies: 02_schema.sql (market_arrivals hypertable)
*/

-- Deduplicating unique index compatible with TimescaleDB hypertable partitioning
CREATE UNIQUE INDEX IF NOT EXISTS uq_market_arrivals_natural_key
    ON market_arrivals (record_date, state_name, district_name, market_center_name, commodity_name, variety);

-- Daily Continuous Aggregate summarizing price and arrival momentum per canonical mandi
CREATE MATERIALIZED VIEW IF NOT EXISTS daily_mandi_commodity_agg
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 day', record_date) AS bucket_day,
    state_name,
    district_name,
    market_center_name,
    commodity_name,
    AVG(modal_price) AS avg_modal_price,
    SUM(arrival_quantity) AS total_arrival_qty,
    COUNT(*) AS observation_count
FROM market_arrivals
WHERE modal_price > 0
GROUP BY bucket_day, state_name, district_name, market_center_name, commodity_name
WITH NO DATA;

SELECT add_continuous_aggregate_policy(
    'daily_mandi_commodity_agg',
    start_offset => INTERVAL '30 days',
    end_offset => INTERVAL '1 day',
    schedule_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);
