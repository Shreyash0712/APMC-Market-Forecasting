"""
File: src/api/app.py
Role: Phase 7.4B FastAPI Application Entry Point
Description: Exposes the lightweight APMC Market Forecasting & Game-Theoretic Routing API
with lifespan-managed ModelStore preloading (PyTorch Eager CPU), CORS support for local
research/farmer frontends, strict Pydantic v2 validation, and four versioned endpoints:
  - GET  /v1/mandis
  - POST /v1/route
  - GET  /v1/advisory/{market_id}
  - GET  /v1/health/freshness
Run locally:
  uvicorn src.api.app:app --host 127.0.0.1 --port 8000
Dependencies: fastapi, uvicorn, pydantic, src.api.model_store, src.api.schemas, src.api.service
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from src.api.model_store import ModelStore
from src.api.schemas import (
    AdvisoryResponse,
    CalibrationModeLiteral,
    CropLiteral,
    FreshnessHealthResponse,
    MandisResponse,
    RouteRequest,
    RouteResponse,
)
from src.api.service import compute_route, generate_advisory, get_freshness_health, list_mandis


def _get_store(request: Request) -> ModelStore:
    store: ModelStore | None = getattr(request.app.state, "store", None)
    if store is None or not store.loaded:
        raise HTTPException(status_code=503, detail="ModelStore not initialized.")
    return store


def create_app(*, store: ModelStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if store is not None:
            app_instance.state.store = store
        elif not getattr(app_instance.state, "store", None):
            app_instance.state.store = ModelStore(preload=True)
        yield

    application = FastAPI(
        title="APMC Market Forecasting & Routing API",
        version="0.7.4b",
        description=(
            "Phase 7.4B deterministic serving layer wrapping ST_GNN v3 (PyTorch Eager CPU), "
            "Pairwise Frank-Wolfe multi-origin Wardrop equilibrium, CartelAnomalyDetector, "
            "BayesianExogenousGate, and slot-protected GATv2 advisories."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/", tags=["meta"])
    def root() -> dict:
        return {
            "service": "apmc-forecast-routing-api",
            "version": "0.7.4b",
            "model_version": "st_gnn_v3",
            "runtime_backend": "pytorch_eager_cpu",
            "endpoints": ["/v1/mandis", "/v1/route", "/v1/advisory/{market_id}", "/v1/health/freshness"],
        }

    @application.get("/v1/mandis", response_model=MandisResponse, tags=["forecasts"])
    def v1_mandis(
        request: Request,
        crop: CropLiteral = Query("Tomato"),
        state: str | None = Query(None),
        district: str | None = Query(None),
        search: str | None = Query(None),
        risk_level: Literal["Low", "Watch", "High"] | None = Query(None),
        observed_only: bool = Query(True),
        sort_by: Literal["crash_risk", "spike_risk", "price_desc", "name"] = Query("crash_risk"),
        calibration_mode: CalibrationModeLiteral = Query("temp_bias"),
        refresh: bool = Query(False),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> MandisResponse:
        return list_mandis(
            _get_store(request),
            crop=crop,
            state=state,
            district=district,
            search=search,
            risk_level=risk_level,
            observed_only=observed_only,
            sort_by=sort_by,
            calibration_mode=calibration_mode,
            refresh=refresh,
            limit=limit,
            offset=offset,
        )

    @application.post("/v1/route", response_model=RouteResponse, tags=["routing"])
    def v1_route(request: Request, payload: RouteRequest) -> RouteResponse:
        try:
            return compute_route(_get_store(request), payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.get("/v1/advisory/{market_id}", response_model=AdvisoryResponse, tags=["advisory"])
    def v1_advisory(
        request: Request,
        market_id: str,
        crop: CropLiteral = Query("Tomato"),
        calibration_mode: CalibrationModeLiteral = Query("temp_bias"),
        supply_disruption: float = Query(0.0, ge=-1.0, le=1.0),
        road_accessibility: float = Query(1.0, ge=0.0, le=1.0),
        include_news: bool = Query(False),
        use_llm: bool = Query(False),
    ) -> AdvisoryResponse:
        try:
            return generate_advisory(
                _get_store(request),
                market_id=market_id,
                crop=crop,
                calibration_mode=calibration_mode,
                supply_disruption=supply_disruption,
                road_accessibility=road_accessibility,
                include_news=include_news,
                use_llm=use_llm,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/v1/health/freshness", response_model=FreshnessHealthResponse, tags=["health"])
    def v1_health_freshness(request: Request) -> FreshnessHealthResponse:
        return get_freshness_health(_get_store(request))

    return application


app = create_app()
