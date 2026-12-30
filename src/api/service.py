"""
File: src/api/service.py
Role: Phase 7.4B Deterministic Serving Business Logic
Description: Implements the four Phase 7.4B endpoint services on top of ModelStore:
  1. list_mandis: sanitized quotes + calibrated ST_GNN v3 probabilities + PR-threshold risk badges
  2. compute_route: MultiOriginRouter Wardrop equilibrium + CartelAnomalyDetector +
     BayesianExogenousGate + seasonal capacity prior tagging + coord_precision warnings
  3. generate_advisory: slot-protected template advisory backed by STGNNExplainer GATv2
     attention & temporal gradient saliency (optional Groq LPU verbalization & Tavily news)
  4. get_freshness_health: source lag, volume_observed_ratio, quarantine counts, and
     per-crop PyTorch Eager CPU latency telemetry
Dependencies: numpy, datetime, src.api.model_store, src.api.schemas,
src.routing.multi_origin_router, src.routing.forecast_coupling, src.explainability.graph_explainer,
src.explainability.exogenous_gate, src.explainability.advisory_generator, src.explainability.news_retriever
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

from src.api.model_store import CROPS, ModelStore
from src.api.schemas import (
    AdvisoryResponse,
    AdvisorySlots,
    AllocationEntry,
    CropFreshnessStatus,
    DestinationClearingState,
    FreshnessHealthResponse,
    MandisResponse,
    MarketQuoteForecast,
    NeighborAttribution,
    OriginRecommendation,
    RiskBadgeLiteral,
    RouteRequest,
    RouteResponse,
    TemporalSaliency,
)
from src.explainability.advisory_generator import AdvisoryGenerator
from src.explainability.exogenous_gate import BayesianExogenousGate
from src.explainability.graph_explainer import STGNNExplainer
from src.explainability.news_retriever import NewsRetriever
from src.routing.adversarial_defense import CartelAnomalyDetector
from src.routing.forecast_coupling import ClosedLoopForecastCoupler
from src.routing.multi_origin_router import MultiOriginRouter

CARTEL_SIGMA_KM = 180.0
DEFAULT_REF_PRICE_INR_Q = 2000.0


def _risk_badge(prob: float, thresholds: dict) -> RiskBadgeLiteral:
    high_thr = float(thresholds.get("best_f1_threshold") or 0.25)
    watch_thr = min(high_thr * 0.70, float(thresholds.get("prec40_threshold") or high_thr * 0.70))
    if prob >= high_thr:
        return "High"
    if prob >= watch_thr:
        return "Watch"
    return "Low"


def list_mandis(
    store: ModelStore,
    *,
    crop: str = "Tomato",
    state: str | None = None,
    district: str | None = None,
    search: str | None = None,
    risk_level: str | None = None,
    observed_only: bool = True,
    sort_by: str = "crash_risk",
    calibration_mode: str = "temp_bias",
    refresh: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> MandisResponse:
    bundle = store.get_bundle(crop)
    logits, inf_ms = store.run_inference(crop, force_refresh=refresh)
    probs = store.logits_to_probs(bundle, logits, calibration_mode=calibration_mode)
    month = int(bundle.dates[-1].month)

    crash_thr_high = float(bundle.crash_thresholds.get("best_f1_threshold") or 0.25)
    spike_thr_high = float(bundle.spike_thresholds.get("best_f1_threshold") or 0.25)

    state_l = state.strip().lower() if state else None
    dist_l = district.strip().lower() if district else None
    search_l = search.strip().lower() if search else None
    risk_l = risk_level.strip().capitalize() if risk_level else None

    items: list[MarketQuoteForecast] = []
    for idx, m in enumerate(store.node_meta):
        p_obs = bool(bundle.price_obs_latest[idx])
        if observed_only and not p_obs:
            continue
        if state_l and str(m["canonical_state"]).lower() != state_l:
            continue
        if dist_l and str(m["canonical_district"]).lower() != dist_l:
            continue
        if search_l and search_l not in str(m["canonical_market_name"]).lower():
            continue

        p_st, p_cr, p_sp = float(probs[idx, 0]), float(probs[idx, 1]), float(probs[idx, 2])
        c_badge = _risk_badge(p_cr, bundle.crash_thresholds)
        if risk_l and c_badge != risk_l:
            continue
        s_badge = _risk_badge(p_sp, bundle.spike_thresholds)

        mid = m["canonical_market_id"]
        v_obs = bool(bundle.vol_obs_latest[idx])
        arr_val = float(bundle.arrival_latest[idx]) if v_obs and np.isfinite(bundle.arrival_latest[idx]) else None
        cap_prior = store.get_capacity_prior(crop, mid, month=month)
        raw_p = bundle.raw_price_latest[idx]
        sma_p = bundle.sma_14_latest[idx]

        items.append(
            MarketQuoteForecast(
                market_id=mid,
                market_name=m["canonical_market_name"],
                state=m["canonical_state"],
                district=m["canonical_district"],
                latitude=round(float(m["latitude"]), 6),
                longitude=round(float(m["longitude"]), 6),
                coord_precision=str(m["coord_precision"]),
                polygon_validated=bool(m["polygon_validated"]),
                crop=crop,  # type: ignore[arg-type]
                record_date=bundle.latest_date,
                source=bundle.sources_latest[idx],
                latest_price_inr_quintal=round(float(raw_p), 2) if p_obs and np.isfinite(raw_p) else None,
                latest_price_inr_tonne=round(float(raw_p) * 10.0, 2) if p_obs and np.isfinite(raw_p) else None,
                sma_14_inr_quintal=round(float(sma_p), 2) if np.isfinite(sma_p) and sma_p > 0 else None,
                price_observed=p_obs,
                volume_observed=v_obs,
                arrival_tonnes=round(arr_val, 2) if arr_val is not None else None,
                seasonal_capacity_prior_tonnes=round(cap_prior, 2),
                capacity_mode="observed" if v_obs else "seasonal_prior",
                p_stable=round(p_st, 4),
                p_crash=round(p_cr, 4),
                p_spike=round(p_sp, 4),
                calibration_mode=calibration_mode,  # type: ignore[arg-type]
                crash_risk_badge=c_badge,
                spike_risk_badge=s_badge,
                crash_threshold_high=round(crash_thr_high, 4),
                spike_threshold_high=round(spike_thr_high, 4),
            )
        )

    if sort_by == "spike_risk":
        items.sort(key=lambda x: x.p_spike, reverse=True)
    elif sort_by == "price_desc":
        items.sort(key=lambda x: x.latest_price_inr_quintal or -1.0, reverse=True)
    elif sort_by == "name":
        items.sort(key=lambda x: x.market_name)
    else:
        items.sort(key=lambda x: x.p_crash, reverse=True)

    total = len(items)
    sliced = items[offset : offset + limit]
    return MandisResponse(
        crop=crop,  # type: ignore[arg-type]
        record_date=bundle.latest_date,
        calibration_mode=calibration_mode,  # type: ignore[arg-type]
        total_matched=total,
        returned=len(sliced),
        inference_ms=inf_ms,
        items=sliced,
    )


def compute_route(store: ModelStore, req: RouteRequest) -> RouteResponse:
    t_total = time.perf_counter()
    bundle = store.get_bundle(req.crop)
    month = int(bundle.dates[-1].month)
    warnings: list[str] = []

    origin_idxs = [store.resolve_node(o.market_id) for o in req.origins]
    dest_idxs = [store.resolve_node(d.market_id) for d in req.destinations]
    if len(set(dest_idxs)) != len(dest_idxs):
        raise ValueError("destinations resolved to duplicate canonical markets.")

    # Guard against district centroids being used for short-haul arbitrage
    centroid_markets = [
        store.node_meta[i]["canonical_market_name"]
        for i in set(origin_idxs + dest_idxs)
        if store.node_meta[i].get("coord_precision") == "district_centroid"
    ]
    if centroid_markets:
        warnings.append(
            f"district_centroid coordinate precision on {', '.join(centroid_markets)}: "
            "distances < 25 km are approximate."
        )

    # Resolve state statutory fee region from primary origin
    primary_state = str(store.node_meta[origin_idxs[0]]["canonical_state"])

    # Build origins & destinations arrays
    origins_payload = [
        {"name": store.node_meta[idx]["canonical_market_id"], "volume_tonnes": float(o.volume_tonnes)}
        for idx, o in zip(origin_idxs, req.origins)
    ]

    dest_payload = []
    dest_cap_modes: list[str] = []
    disruptions: dict[str, dict] = {}
    stale_markets: list[str] = []

    for idx, d in zip(dest_idxs, req.destinations):
        m = store.node_meta[idx]
        mid = m["canonical_market_id"]

        if d.base_price_inr_tonne is not None:
            ref_p_tonne = float(d.base_price_inr_tonne)
        elif np.isfinite(bundle.sma_14_latest[idx]) and bundle.sma_14_latest[idx] > 0:
            ref_p_tonne = float(bundle.sma_14_latest[idx]) * 10.0
        elif np.isfinite(bundle.raw_price_last_known[idx]) and bundle.raw_price_last_known[idx] > 0:
            ref_p_tonne = float(bundle.raw_price_last_known[idx]) * 10.0
            stale_markets.append(m["canonical_market_name"])
        else:
            ref_p_tonne = DEFAULT_REF_PRICE_INR_Q * 10.0
            stale_markets.append(m["canonical_market_name"])

        if d.capacity_tonnes is not None:
            cap_t = float(d.capacity_tonnes)
            cap_mode = "override"
        elif bool(bundle.vol_obs_latest[idx]) and np.isfinite(bundle.arrival_latest[idx]) and bundle.arrival_latest[idx] > 0:
            cap_t = max(5.0, float(bundle.arrival_latest[idx]))
            cap_mode = "observed"
        else:
            cap_t = store.get_capacity_prior(req.crop, mid, month=month)
            cap_mode = "seasonal_prior"
        dest_cap_modes.append(cap_mode)

        dest_payload.append({"name": mid, "base_price": ref_p_tonne, "capacity": cap_t})
        if d.disruption is not None:
            disruptions[mid] = {
                "supply_disruption": float(d.disruption.supply_disruption),
                "road_accessibility": float(d.disruption.road_accessibility),
            }

    if stale_markets:
        warnings.append(f"Fallback reference price used for: {', '.join(stale_markets[:5])}.")
    if "seasonal_prior" in dest_cap_modes:
        warnings.append(
            "Live arrival volume absent for one or more destinations; using historical 2021-May 2026 seasonal capacity priors."
        )

    # Aggregate top-level capacity_mode
    if all(cm == "observed" for cm in dest_cap_modes):
        agg_cap_mode = "observed"
    elif all(cm == "override" for cm in dest_cap_modes):
        agg_cap_mode = "override"
    else:
        agg_cap_mode = "seasonal_prior"

    dist_mat = store.dist_km[np.ix_(origin_idxs, dest_idxs)].copy()
    dist_mat = np.maximum(1.0, dist_mat)  # avoid exact 0 km self-collapse when origin==dest
    dest_dist_mat = store.dist_km[np.ix_(dest_idxs, dest_idxs)]
    W_cartel = np.exp(-(dest_dist_mat ** 2) / (2.0 * (CARTEL_SIGMA_KM ** 2)))
    np.fill_diagonal(W_cartel, 0.0)

    # Inference (PyTorch Eager CPU) if forecast coupling requested
    inf_ms = 0.0
    forecast_logits = None
    if req.use_forecast:
        all_logits, inf_ms = store.run_inference(req.crop)
        forecast_logits = all_logits[dest_idxs]

    # Select calibration parameters for ClosedLoopForecastCoupler
    if req.calibration_mode == "temp_bias":
        cal_t, cal_b, use_cal = bundle.temp_bias_T, bundle.temp_bias_b, True
    elif req.calibration_mode == "temp_only":
        cal_t, cal_b, use_cal = bundle.temp_only, None, True
    else:
        cal_t, cal_b, use_cal = 1.0, None, False

    coupler = ClosedLoopForecastCoupler(
        calibration_temperature=cal_t,
        calibration_bias=cal_b,
        regime_shifts=bundle.regime_shifts,
        cvar_weight=req.cvar_weight,
    )
    router = MultiOriginRouter(
        state=primary_state,
        enable_adversarial_defense=req.enable_cartel_defense,
        divergence_threshold=req.divergence_threshold,
        forecast_coupler=coupler,
    )

    t_rt = time.perf_counter()
    raw_dest_prices = np.array([d["base_price"] for d in dest_payload], dtype=np.float64)
    defense_audit = None
    if req.enable_cartel_defense:
        defense_audit = CartelAnomalyDetector(divergence_threshold=req.divergence_threshold).evaluate_spatial_consensus(
            raw_dest_prices, W_cartel
        )

    out = router.route_multiple_origins(
        origins=origins_payload,
        destinations=dest_payload,
        distance_matrix_km=dist_mat,
        disruptions=disruptions or None,
        adherence_rate=req.adherence_rate,
        spatial_weights=W_cartel if req.enable_cartel_defense else None,
        elasticity=req.elasticity_gamma,
        diesel_price=req.diesel_price_inr_litre,
        truck_mileage=req.truck_mileage_kmpl,
        forecast_logits=forecast_logits,
        use_calibration=use_cal,
        spoilage_rate=req.spoilage_rate_per_hour,
    )
    routing_ms = (time.perf_counter() - t_rt) * 1000.0
    coupled = router.last_coupling_output

    dest_meta_by_id = {store.node_meta[idx]["canonical_market_id"]: store.node_meta[idx] for idx in dest_idxs}
    dest_pos_by_id = {store.node_meta[idx]["canonical_market_id"]: k for k, idx in enumerate(dest_idxs)}

    origin_recs: list[OriginRecommendation] = []
    for o_i, o_idx in enumerate(origin_idxs):
        o_m = store.node_meta[o_idx]
        o_id = o_m["canonical_market_id"]
        alloc_dict = out["origin_recommendations"].get(o_id, {})
        entries = []
        for d_id, info in alloc_dict.items():
            d_pos = dest_pos_by_id[d_id]
            entries.append(
                AllocationEntry(
                    market_id=d_id,
                    market_name=dest_meta_by_id[d_id]["canonical_market_name"],
                    distance_km=round(float(store.dist_km[o_idx, dest_idxs[d_pos]]), 1),
                    allocated_tonnes=float(info["allocated_tonnes"]),
                    percentage=float(info["percentage"]),
                )
            )
        entries.sort(key=lambda e: e.percentage, reverse=True)
        origin_recs.append(
            OriginRecommendation(
                origin_market_id=o_id,
                origin_market_name=o_m["canonical_market_name"],
                volume_tonnes=float(req.origins[o_i].volume_tonnes),
                allocations=entries,
            )
        )

    dest_states: list[DestinationClearingState] = []
    for k, d_idx in enumerate(dest_idxs):
        m = store.node_meta[d_idx]
        mid = m["canonical_market_id"]
        ms = out["destination_market_states"][mid]
        flagged = bool(defense_audit["manipulation_flagged"][k]) if defense_audit is not None else False
        san_p = float(defense_audit["sanitized_prices"][k]) if defense_audit is not None else float(raw_dest_prices[k])
        div_pct = float(defense_audit["divergence_pct"][k]) if defense_audit is not None else 0.0
        dest_states.append(
            DestinationClearingState(
                market_id=mid,
                market_name=m["canonical_market_name"],
                state=m["canonical_state"],
                coord_precision=str(m["coord_precision"]),
                reference_price_inr_tonne=round(float(raw_dest_prices[k]), 2),
                expected_base_price_inr_tonne=round(float(coupled.expected_base_prices[k]), 2) if coupled else None,
                risk_penalty_inr_tonne=round(float(coupled.risk_penalties[k]), 2) if coupled else None,
                clearing_price_per_tonne=float(ms["clearing_price_per_tonne"]),
                total_arriving_tonnes=float(ms["total_arriving_tonnes"]),
                capacity_tonnes=float(ms["capacity_tonnes"]),
                capacity_mode=dest_cap_modes[k],  # type: ignore[arg-type]
                utilization_pct=float(ms["utilization_pct"]),
                cartel_flagged=flagged,
                sanitized_price_inr_tonne=round(san_p, 2),
                divergence_pct=round(div_pct, 2),
                bayesian_override_occurred=bool(coupled.override_flags[k]) if coupled else False,
                p_stable_prior=round(float(coupled.prior_probs[k, 0]), 4) if coupled else None,
                p_crash_prior=round(float(coupled.prior_probs[k, 1]), 4) if coupled else None,
                p_spike_prior=round(float(coupled.prior_probs[k, 2]), 4) if coupled else None,
                p_stable_posterior=round(float(coupled.posterior_probs[k, 0]), 4) if coupled else None,
                p_crash_posterior=round(float(coupled.posterior_probs[k, 1]), 4) if coupled else None,
                p_spike_posterior=round(float(coupled.posterior_probs[k, 2]), 4) if coupled else None,
            )
        )

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return RouteResponse(
        crop=req.crop,
        record_date=bundle.latest_date,
        state_fee_region=primary_state,
        state_fee_rate=round(float(router.state_fee_rate), 4),
        capacity_mode=agg_cap_mode,  # type: ignore[arg-type]
        calibration_mode=req.calibration_mode,
        use_forecast=req.use_forecast,
        cartel_defense_enabled=req.enable_cartel_defense,
        cvar_weight=req.cvar_weight,
        optimization_iterations=int(out["optimization_iterations"]),
        inference_ms=round(inf_ms, 2),
        routing_ms=round(routing_ms, 2),
        total_ms=round(total_ms, 2),
        warnings=warnings,
        origin_recommendations=origin_recs,
        destination_market_states=dest_states,
    )


def generate_advisory(
    store: ModelStore,
    market_id: str,
    *,
    crop: str = "Tomato",
    calibration_mode: str = "temp_bias",
    supply_disruption: float = 0.0,
    road_accessibility: float = 1.0,
    include_news: bool = False,
    use_llm: bool = False,
) -> AdvisoryResponse:
    t0 = time.perf_counter()
    node_idx = store.resolve_node(market_id)
    bundle = store.get_bundle(crop)
    m = store.node_meta[node_idx]
    mid = m["canonical_market_id"]

    explainer = STGNNExplainer(bundle.model, store.node_mapping, dist_matrix_km=store.dist_km)
    raw_exp = explainer.explain_node(bundle.features_seq, store.edge_index, store.edge_weight, target_node_idx=node_idx, top_k_neighbors=3)

    # Calibrate probabilities consistently with /v1/mandis
    logits, _ = store.run_inference(crop)
    cal_probs = store.logits_to_probs(bundle, logits[node_idx : node_idx + 1], calibration_mode=calibration_mode)[0]
    override_occurred = False
    if supply_disruption != 0.0 or road_accessibility < 1.0:
        gated = BayesianExogenousGate(sensitivity=1.5).update_probabilities(
            cal_probs,
            supply_disruption_index=supply_disruption,
            road_accessibility=road_accessibility,
        )
        up = gated["updated_probabilities"]
        cal_probs = np.array([up["Stable"], up["Crash"], up["Spike"]], dtype=np.float64)
        override_occurred = bool(gated["override_occurred"])

    p_st, p_cr, p_sp = float(cal_probs[0]), float(cal_probs[1]), float(cal_probs[2])
    cls_names = ("Stable", "Crash", "Spike")
    pred_lbl = cls_names[int(np.argmax(cal_probs))]
    crash_badge = _risk_badge(p_cr, bundle.crash_thresholds)
    spike_badge = _risk_badge(p_sp, bundle.spike_thresholds)

    neighbors: list[NeighborAttribution] = []
    for nb in raw_exp["top_influential_neighbors"]:
        nb_id = nb["mandi"]
        nb_idx = store.node_mapping.get(nb_id)
        nb_meta = store.node_meta[nb_idx] if nb_idx is not None else {"canonical_market_name": nb_id, "canonical_state": "Unknown"}
        neighbors.append(
            NeighborAttribution(
                market_id=nb_id,
                market_name=nb_meta["canonical_market_name"],
                state=nb_meta["canonical_state"],
                attention_weight=float(nb["attention_weight"]),
                distance_km=nb["distance_km"],
            )
        )

    salient_days = [
        TemporalSaliency(day_lag=int(d["day_lag"]), saliency_percent=float(d["saliency_percent"]))
        for d in raw_exp["most_salient_days"]
    ]

    p_obs = bool(bundle.price_obs_latest[node_idx])
    v_obs = bool(bundle.vol_obs_latest[node_idx])
    raw_p = float(bundle.raw_price_latest[node_idx]) if p_obs and np.isfinite(bundle.raw_price_latest[node_idx]) else None
    sma_p = float(bundle.sma_14_latest[node_idx]) if np.isfinite(bundle.sma_14_latest[node_idx]) and bundle.sma_14_latest[node_idx] > 0 else None

    slots = AdvisorySlots(
        market_id=mid,
        market_name=m["canonical_market_name"],
        state=m["canonical_state"],
        district=m["canonical_district"],
        crop=crop,  # type: ignore[arg-type]
        record_date=bundle.latest_date,
        latest_price_inr_quintal=round(raw_p, 2) if raw_p is not None else None,
        sma_14_inr_quintal=round(sma_p, 2) if sma_p is not None else None,
        p_stable=round(p_st, 4),
        p_crash=round(p_cr, 4),
        p_spike=round(p_sp, 4),
        p_crash_pct=round(p_cr * 100.0, 1),
        p_spike_pct=round(p_sp * 100.0, 1),
        predicted_class=pred_lbl,
        risk_badge=crash_badge,
        spike_badge=spike_badge,
        top_neighbor_name=neighbors[0].market_name if neighbors else None,
        top_neighbor_distance_km=neighbors[0].distance_km if neighbors else None,
        salient_day_lag=salient_days[0].day_lag if salient_days else None,
        capacity_mode="observed" if v_obs else "seasonal_prior",
        bayesian_override_occurred=override_occurred,
    )

    news_snippets = []
    if include_news:
        try:
            news_snippets = NewsRetriever().fetch_disruption_news(m["canonical_market_name"], m["canonical_state"], crop)
        except Exception:
            news_snippets = []

    advisory_source = "deterministic_template"
    if use_llm:
        gen = AdvisoryGenerator()
        if gen.client is not None:
            attr_payload = {
                "target_mandi": f"{m['canonical_market_name']} ({m['canonical_state']})",
                "predicted_class": pred_lbl,
                "confidence": float(max(p_st, p_cr, p_sp)),
                "top_influential_neighbors": [
                    {"mandi": n.market_name, "attention_weight": n.attention_weight, "distance_km": n.distance_km}
                    for n in neighbors
                ],
                "most_salient_days": [
                    {"day_lag": d.day_lag, "saliency_percent": d.saliency_percent}
                    for d in salient_days
                ],
            }
            text = gen.generate_advisory(attr_payload, news_snippets=news_snippets)
            advisory_source = "groq_lpu"
        else:
            text = _render_slot_template(slots)
    else:
        text = _render_slot_template(slots)

    explain_ms = (time.perf_counter() - t0) * 1000.0
    return AdvisoryResponse(
        slots=slots,
        advisory_text=text,
        advisory_source=advisory_source,  # type: ignore[arg-type]
        top_influential_neighbors=neighbors,
        most_salient_days=salient_days,
        news_snippets_used=len(news_snippets),
        calibration_mode=calibration_mode,  # type: ignore[arg-type]
        explain_ms=round(explain_ms, 2),
    )


def _render_slot_template(slots: AdvisorySlots) -> str:
    """Slot-protected deterministic English template (safe for Phase 8 IndicTrans2 prose translation)."""
    price_part = (
        f"Latest modal price is INR {slots.latest_price_inr_quintal:.0f}/q"
        if slots.latest_price_inr_quintal is not None
        else "No price quote was reported on the latest day"
    )
    nbr_part = (
        f"Primary spatial signal comes from {slots.top_neighbor_name}"
        + (f" ({slots.top_neighbor_distance_km:.0f} km away)." if slots.top_neighbor_distance_km is not None else ".")
        if slots.top_neighbor_name
        else "Signal reflects local price momentum."
    )
    cap_part = (
        " Arrival volumes are missing live, so routing uses seasonal historical capacity priors."
        if slots.capacity_mode == "seasonal_prior"
        else ""
    )
    return (
        f"{slots.market_name} ({slots.state}) — {slots.crop} ({slots.record_date}): "
        f"{price_part}. Calibrated 7-day risk is {slots.risk_badge} for Crash ({slots.p_crash_pct:.1f}%) "
        f"and {slots.spike_badge} for Spike ({slots.p_spike_pct:.1f}%). {nbr_part}{cap_part}"
    )


def get_freshness_health(store: ModelStore) -> FreshnessHealthResponse:
    today_utc = datetime.now(timezone.utc).date()
    crops_out: list[CropFreshnessStatus] = []
    degraded = False

    for crop, _ in CROPS:
        bundle = store.get_bundle(crop)
        logits, inf_ms = store.run_inference(crop)
        probs = store.logits_to_probs(bundle, logits, calibration_mode="temp_bias")
        active = bundle.price_obs_latest
        active_n = int(active.sum())
        latest_dt = datetime.strptime(bundle.latest_date, "%Y-%m-%d").date()
        staleness = max(0, (today_utc - latest_dt).days)
        if active_n == 0 or staleness > 30:
            degraded = True

        mean_cr = float(probs[active, 1].mean()) if active_n else 0.0
        mean_sp = float(probs[active, 2].mean()) if active_n else 0.0

        crops_out.append(
            CropFreshnessStatus(
                crop=crop,  # type: ignore[arg-type]
                latest_record_date=bundle.latest_date,
                staleness_days=staleness,
                active_markets_latest_day=active_n,
                volume_observed_ratio=bundle.volume_observed_ratio,
                mean_p_crash=round(mean_cr, 4),
                mean_p_spike=round(mean_sp, 4),
                crash_threshold_best_f1=round(float(bundle.crash_thresholds.get("best_f1_threshold") or 0.25), 4),
                spike_threshold_best_f1=round(float(bundle.spike_thresholds.get("best_f1_threshold") or 0.25), 4),
                inference_ms=inf_ms,
                test_a_crash_ap=bundle.meta.get("test_a_full_crash_ap"),
                test_a_spike_ap=bundle.meta.get("test_a_full_spike_ap"),
                test_b_live_crash_ap=bundle.meta.get("test_b_live_crash_ap"),
                test_b_live_spike_ap=bundle.meta.get("test_b_live_spike_ap"),
            )
        )

    quar = store.priors_payload.get("quarantine", {})
    return FreshnessHealthResponse(
        status="degraded" if degraded else "ok",
        graph_nodes=store.num_nodes,
        graph_edges=store.num_edges,
        polygon_validated_nodes=store.polygon_validated_nodes,
        arrivals_prior_window=store.priors_payload.get("arrivals_prior_window", {}),
        panel_window=store.priors_payload.get("panel_window", {}),
        quarantine_total_records=int(quar.get("total_records", 0)),
        quarantine_by_source=dict(quar.get("by_source", {})),
        sources=dict(store.priors_payload.get("source_stats", {})),
        crops=crops_out,
    )
