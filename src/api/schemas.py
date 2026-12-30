"""
File: src/api/schemas.py
Role: Strict Pydantic v2 API Contracts (Phase 7.4B)
Description: Defines immutable, strongly typed request and response schemas separating
deterministic model/optimizer outputs (prices, probabilities, Wardrop allocations, capacity
modes, latency telemetry) from natural-language advisory templates. Designed as the
hallucination-proof backend contract for the future Phase 8 22-language farmer PWA.
Dependencies: pydantic
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

CropLiteral = Literal["Tomato", "Onion", "Potato", "Green Chilli"]
RiskBadgeLiteral = Literal["Low", "Watch", "High"]
CalibrationModeLiteral = Literal["temp_bias", "temp_only", "uncalibrated"]
CapacityModeLiteral = Literal["observed", "seasonal_prior", "override"]


class MarketQuoteForecast(BaseModel):
    """Sanitized quote + calibrated ST_GNN v3 forecast for a single canonical mandi."""

    market_id: str
    market_name: str
    state: str
    district: str
    latitude: float
    longitude: float
    coord_precision: str
    polygon_validated: bool
    crop: CropLiteral
    record_date: str
    source: str
    latest_price_inr_quintal: float | None = None
    latest_price_inr_tonne: float | None = None
    sma_14_inr_quintal: float | None = None
    price_observed: bool
    volume_observed: bool
    arrival_tonnes: float | None = None
    seasonal_capacity_prior_tonnes: float
    capacity_mode: CapacityModeLiteral
    p_stable: float = Field(..., ge=0.0, le=1.0)
    p_crash: float = Field(..., ge=0.0, le=1.0)
    p_spike: float = Field(..., ge=0.0, le=1.0)
    calibration_mode: CalibrationModeLiteral
    crash_risk_badge: RiskBadgeLiteral
    spike_risk_badge: RiskBadgeLiteral
    crash_threshold_high: float
    spike_threshold_high: float


class MandisResponse(BaseModel):
    """Response contract for GET /v1/mandis."""

    crop: CropLiteral
    record_date: str
    model_version: str = "st_gnn_v3"
    runtime_backend: str = "pytorch_eager_cpu"
    calibration_mode: CalibrationModeLiteral = "temp_bias"
    total_matched: int
    returned: int
    inference_ms: float
    items: list[MarketQuoteForecast]


class DisruptionInput(BaseModel):
    """Optional verified exogenous disruption parameters for Bayesian gate + road impedance."""

    supply_disruption: float = Field(0.0, ge=-1.0, le=1.0, description="-1=glut, +1=supply destruction")
    road_accessibility: float = Field(1.0, ge=0.0, le=1.0, description="0=blocked, 1=open")


class OriginRequest(BaseModel):
    """Single dispatch origin node inside POST /v1/route."""

    market_id: str = Field(..., description="Canonical market ID or unique mandi name prefix")
    volume_tonnes: float = Field(..., gt=0.0, le=50000.0)


class DestinationOverride(BaseModel):
    """Optional destination mandi inside POST /v1/route."""

    market_id: str
    base_price_inr_tonne: float | None = Field(None, gt=0.0)
    capacity_tonnes: float | None = Field(None, gt=0.0)
    disruption: DisruptionInput | None = None


class RouteRequest(BaseModel):
    """Request contract for POST /v1/route."""

    crop: CropLiteral = "Tomato"
    origins: list[OriginRequest] = Field(..., min_length=1, max_length=10)
    destinations: list[DestinationOverride] = Field(..., min_length=2, max_length=20)
    adherence_rate: float = Field(1.0, ge=0.05, le=1.0)
    diesel_price_inr_litre: float | None = Field(None, ge=30.0, le=300.0)
    truck_mileage_kmpl: float | None = Field(None, ge=2.0, le=50.0)
    spoilage_rate_per_hour: float | None = Field(None, ge=0.0, le=0.1)
    elasticity_gamma: float | None = Field(None, ge=0.0, le=5.0)
    use_forecast: bool = True
    calibration_mode: CalibrationModeLiteral = "temp_bias"
    cvar_weight: float = Field(0.35, ge=0.0, le=2.0)
    enable_cartel_defense: bool = True
    divergence_threshold: float = Field(0.35, ge=0.05, le=2.0)

    @field_validator("destinations")
    @classmethod
    def check_unique_destinations(cls, dests: list[DestinationOverride]) -> list[DestinationOverride]:
        ids = [d.market_id for d in dests]
        if len(ids) != len(set(ids)):
            raise ValueError("destinations must not contain duplicate market_id entries.")
        return dests


class AllocationEntry(BaseModel):
    """Deterministic Wardrop allocation share for one origin -> destination edge."""

    market_id: str
    market_name: str
    distance_km: float
    allocated_tonnes: float
    percentage: float


class OriginRecommendation(BaseModel):
    """Dispatch split assigned to one origin hub."""

    origin_market_id: str
    origin_market_name: str
    volume_tonnes: float
    allocations: list[AllocationEntry]


class DestinationClearingState(BaseModel):
    """Post-routing clearing state & risk audit for one destination mandi."""

    market_id: str
    market_name: str
    state: str
    coord_precision: str
    reference_price_inr_tonne: float
    expected_base_price_inr_tonne: float | None = None
    risk_penalty_inr_tonne: float | None = None
    clearing_price_per_tonne: float
    total_arriving_tonnes: float
    capacity_tonnes: float
    capacity_mode: CapacityModeLiteral
    utilization_pct: float
    cartel_flagged: bool
    sanitized_price_inr_tonne: float
    divergence_pct: float
    bayesian_override_occurred: bool
    p_stable_prior: float | None = None
    p_crash_prior: float | None = None
    p_spike_prior: float | None = None
    p_stable_posterior: float | None = None
    p_crash_posterior: float | None = None
    p_spike_posterior: float | None = None


class RouteResponse(BaseModel):
    """Response contract for POST /v1/route."""

    crop: CropLiteral
    record_date: str
    model_version: str = "st_gnn_v3"
    runtime_backend: str = "pytorch_eager_cpu"
    state_fee_region: str
    state_fee_rate: float
    capacity_mode: CapacityModeLiteral
    calibration_mode: CalibrationModeLiteral
    use_forecast: bool
    cartel_defense_enabled: bool
    cvar_weight: float
    optimization_iterations: int
    inference_ms: float
    routing_ms: float
    total_ms: float
    warnings: list[str]
    origin_recommendations: list[OriginRecommendation]
    destination_market_states: list[DestinationClearingState]


class NeighborAttribution(BaseModel):
    """GATv2 dynamic spatial attention attribution for one neighboring mandi."""

    market_id: str
    market_name: str
    state: str
    attention_weight: float
    distance_km: float | None = None


class TemporalSaliency(BaseModel):
    """Autograd temporal gradient saliency for one historical lag day."""

    day_lag: int
    saliency_percent: float


class AdvisorySlots(BaseModel):
    """Deterministic, hallucination-proof entity/numeric slots for Phase 8 translation."""

    market_id: str
    market_name: str
    state: str
    district: str
    crop: CropLiteral
    record_date: str
    latest_price_inr_quintal: float | None = None
    sma_14_inr_quintal: float | None = None
    p_stable: float
    p_crash: float
    p_spike: float
    p_crash_pct: float
    p_spike_pct: float
    predicted_class: str
    risk_badge: RiskBadgeLiteral
    spike_badge: RiskBadgeLiteral
    top_neighbor_name: str | None = None
    top_neighbor_distance_km: float | None = None
    salient_day_lag: int | None = None
    capacity_mode: CapacityModeLiteral
    bayesian_override_occurred: bool = False


class AdvisoryResponse(BaseModel):
    """Response contract for GET /v1/advisory/{market_id}."""

    slots: AdvisorySlots
    advisory_text: str
    advisory_source: Literal["deterministic_template", "groq_lpu"]
    template_id: str = "apmc_advisory_v1"
    top_influential_neighbors: list[NeighborAttribution]
    most_salient_days: list[TemporalSaliency]
    news_snippets_used: int = 0
    calibration_mode: CalibrationModeLiteral = "temp_bias"
    runtime_backend: str = "pytorch_eager_cpu"
    explain_ms: float


class CropFreshnessStatus(BaseModel):
    """Freshness and runtime status for a single commodity checkpoint."""

    crop: CropLiteral
    latest_record_date: str
    staleness_days: int
    active_markets_latest_day: int
    volume_observed_ratio: float
    mean_p_crash: float
    mean_p_spike: float
    crash_threshold_best_f1: float
    spike_threshold_best_f1: float
    inference_ms: float
    test_a_crash_ap: float | None = None
    test_a_spike_ap: float | None = None
    test_b_live_crash_ap: float | None = None
    test_b_live_spike_ap: float | None = None


class FreshnessHealthResponse(BaseModel):
    """Response contract for GET /v1/health/freshness."""

    status: Literal["ok", "degraded"]
    model_version: str = "st_gnn_v3"
    runtime_backend: str = "pytorch_eager_cpu"
    graph_nodes: int
    graph_edges: int
    polygon_validated_nodes: int
    arrivals_prior_window: dict[str, str | None]
    panel_window: dict[str, str | int]
    quarantine_total_records: int
    quarantine_by_source: dict[str, int]
    sources: dict[str, dict]
    crops: list[CropFreshnessStatus]
