"""
File: src/api/__init__.py
Role: Phase 7.4B FastAPI Serving Layer Package
Description: Exports the create_app factory for the lightweight APMC Market Forecasting &
Game-Theoretic Routing API serving ST_GNN v3 (PyTorch Eager CPU), MultiOriginRouter
(Pairwise Frank-Wolfe + CartelAnomalyDetector + BayesianExogenousGate), slot-protected
farmer advisories, and pipeline freshness telemetry.
Dependencies: src.api.app
"""

from src.api.app import create_app

__all__ = ["create_app"]
