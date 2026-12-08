/*
File: db_init/01_enable_extensions.sql
Role: Database Extensions Bootstrap
Description: Enables TimescaleDB, PostGIS, and pg_stat_statements extensions on the
PostgreSQL database instance before schema creation.
Dependencies: TimescaleDB-HA PostgreSQL 15+ image
*/

-- Enable TimescaleDB (time-series capabilities)
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- Enable PostGIS (spatial queries for market proximity)
CREATE EXTENSION IF NOT EXISTS postgis;

-- Enable pg_stat_statements (for query performance tuning and monitoring)
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

-- Verify extensions
SELECT extname, extversion FROM pg_extension;
