/*
File: db_init/06_forecast_audit_log.sql
Role: Phase 7.4C Prospective Forecast Audit Log & Drift Monitoring Schema
Description: Serialized TimescaleDB schema migration (preserves 01-05_*.sql untouched) storing
immutable daily ST_GNN v3 predictions (forecast_audit_log) keyed on
(forecast_date, crop, canonical_market_id, model_version) and realized 7-day-later prospective
evaluation metrics including PSI drift (forecast_audit_scores). Enforces zero-leakage
prospective grading by freezing sma_14_inr_q and predicted probabilities at issuance time.
Dependencies: 04_live_pipeline_schema.sql (canonical_markets)
*/

-- ---------------------------------------------------------------------------
-- 1. Immutable Daily Forecast Audit Log (ON CONFLICT DO NOTHING)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS forecast_audit_log (
    forecast_date        DATE NOT NULL,
    target_date          DATE NOT NULL, -- strictly forecast_date + horizon_days
    horizon_days         SMALLINT NOT NULL DEFAULT 7,
    crop                 VARCHAR(40) NOT NULL,
    canonical_market_id  VARCHAR(128) NOT NULL REFERENCES canonical_markets (canonical_market_id),
    model_version        VARCHAR(32) NOT NULL DEFAULT 'st_gnn_v3',
    calibration_mode     VARCHAR(24) NOT NULL DEFAULT 'temp_bias',
    sma_14_inr_q         DOUBLE PRECISION,
    latest_price_inr_q   DOUBLE PRECISION,
    price_observed       BOOLEAN NOT NULL,
    volume_observed      BOOLEAN NOT NULL,
    logit_stable         DOUBLE PRECISION NOT NULL,
    logit_crash          DOUBLE PRECISION NOT NULL,
    logit_spike          DOUBLE PRECISION NOT NULL,
    p_stable             DOUBLE PRECISION NOT NULL CHECK (p_stable BETWEEN 0.0 AND 1.0),
    p_crash              DOUBLE PRECISION NOT NULL CHECK (p_crash BETWEEN 0.0 AND 1.0),
    p_spike              DOUBLE PRECISION NOT NULL CHECK (p_spike BETWEEN 0.0 AND 1.0),
    crash_risk_badge     VARCHAR(12) NOT NULL,
    spike_risk_badge     VARCHAR(12) NOT NULL,
    logged_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (forecast_date, crop, canonical_market_id, model_version)
);

CREATE INDEX IF NOT EXISTS ix_audit_log_target_date
    ON forecast_audit_log (target_date, crop, model_version);

-- ---------------------------------------------------------------------------
-- 2. Matured Prospective 7-Day Evaluation & PSI Drift Scores
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS forecast_audit_scores (
    forecast_date        DATE NOT NULL,
    target_date          DATE NOT NULL,
    crop                 VARCHAR(40) NOT NULL,
    model_version        VARCHAR(32) NOT NULL DEFAULT 'st_gnn_v3',
    n_valid              INTEGER NOT NULL,
    crash_base_rate      DOUBLE PRECISION,
    spike_base_rate      DOUBLE PRECISION,
    crash_ap             DOUBLE PRECISION,
    spike_ap             DOUBLE PRECISION,
    naive_crash_ap       DOUBLE PRECISION,
    naive_spike_ap       DOUBLE PRECISION,
    ece                  DOUBLE PRECISION,
    crash_ece            DOUBLE PRECISION,
    brier_score          DOUBLE PRECISION,
    macro_f1             DOUBLE PRECISION,
    psi_p_crash          DOUBLE PRECISION,
    drift_status         VARCHAR(20) NOT NULL DEFAULT 'ok', -- 'ok' | 'moderate' | 'significant'
    scored_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (forecast_date, crop, model_version)
);

CREATE INDEX IF NOT EXISTS ix_audit_scores_crop_date
    ON forecast_audit_scores (crop, forecast_date DESC);

-- ---------------------------------------------------------------------------
-- 3. Regularized Serving Snapshot Table (Optional Fast Incremental Refresh)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS gold_mandi_daily_recent (
    record_date          DATE NOT NULL,
    canonical_market_id  VARCHAR(128) NOT NULL,
    commodity_name       VARCHAR(80) NOT NULL,
    modal_price_inr_q    DOUBLE PRECISION,
    arrival_tonnes       DOUBLE PRECISION,
    price_observed       BOOLEAN NOT NULL DEFAULT FALSE,
    volume_observed      BOOLEAN NOT NULL DEFAULT FALSE,
    winning_source       VARCHAR(40),
    updated_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (record_date, canonical_market_id, commodity_name)
);
