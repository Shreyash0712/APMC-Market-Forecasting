"""
File: src/data/sanitizer.py
Role: 7-Gate Data Sanitization, Unit Standardization & Quarantine Engine
Description: Sanitizes heterogeneous raw APMC price and commodity-level arrival batches into
clean split-grain Silver DataFrames (prices_df, arrivals_df) while capturing every rejected
or flagged anomaly in quarantine_df (never silently dropping rows). Implements:
  Gate 1: Pydantic schema contract (handles 'model_price' typo, required fields, target crops)
  Gate 2: Explicit per-source date parsing in IST (rejects future dates, no dayfirst guessing)
  Gate 3: Unit standardization to INR/Quintal and Metric Tonnes (quarantines ambiguous units)
  Gate 4: Physical invariant validation (min <= modal <= max, zero-price masking, 20x typo cap)
  Gate 5: Source-ranked natural-key deduplication (isolated split-grain fact tables)
  Gate 6: Robust MAD z-score + CartelAnomalyDetector spatial outlier flagging (flag, not erase)
  Gate 7: Freshness, completeness & observation-mask health SLA report
Dependencies: pandas, numpy, pydantic, src/data/entity_resolution.py,
src/data/providers/base.py, src/routing/adversarial_defense.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from src.data.entity_resolution import (
    ScopedMarketResolver,
    canonicalize_commodity,
    canonicalize_district,
    canonicalize_state,
    make_canonical_market_id,
)
from src.data.providers.base import SOURCE_RANKS
from src.routing.adversarial_defense import CartelAnomalyDetector

IST = timezone(timedelta(hours=5, minutes=30))

# Exact multiplicative factors converting raw units -> canonical INR/Quintal or Metric Tonnes
PRICE_UNIT_FACTORS: dict[str, float] = {
    "rs./quintal": 1.0,
    "rs/quintal": 1.0,
    "inr/quintal": 1.0,
    "inr / quintal": 1.0,
    "rs./kg": 100.0,
    "inr/kg": 100.0,
    "rs./tonne": 0.1,
    "inr/tonne": 0.1,
    "rs./metric tonne": 0.1,
}

ARRIVAL_UNIT_FACTORS: dict[str, float] = {
    "metric tonnes": 1.0,
    "metric tonne": 1.0,
    "tonnes": 1.0,
    "tonne": 1.0,
    "mt": 1.0,
    "quintals": 0.1,
    "quintal": 0.1,
    "kg": 0.001,
    "kgs": 0.001,
}


class RawPriceRowSchema(BaseModel):
    """Gate 1 strict schema for incoming price rows (aliases 'model_price' typo)."""

    model_config = ConfigDict(extra="allow")

    source: str
    date_raw: str
    date_format: str = "%Y-%m-%d"
    state_raw: str
    district_raw: str
    market_raw: str
    commodity_raw: str
    commodity_code: int | str | None = None
    variety_raw: str = "unknown"
    grade_raw: str = "unknown"
    min_price: float | str | None = None
    max_price: float | str | None = None
    modal_price: float | str | None = None
    price_unit_raw: str = "Rs./Quintal"


class RawArrivalRowSchema(BaseModel):
    """Gate 1 strict schema for incoming commodity-level arrival rows."""

    model_config = ConfigDict(extra="allow")

    source: str
    date_raw: str
    date_format: str = "%Y-%m-%d"
    state_raw: str
    district_raw: str
    market_raw: str
    commodity_raw: str
    commodity_code: int | str | None = None
    arrival_qty: float | str | None = None
    arrival_unit_raw: str = "Metric Tonnes"


@dataclass
class SanitizedBatch:
    """Split-grain sanitized outputs plus full quarantine audit and Gate 7 health metrics."""

    prices_df: pd.DataFrame
    arrivals_df: pd.DataFrame
    quarantine_df: pd.DataFrame
    health_report: dict[str, Any]


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(str(value).replace(",", "").strip())
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _parse_strict_date(date_raw: str, date_fmt: str, today_ist: date) -> tuple[date | None, str | None]:
    """Gate 2: explicit format parsing (zero dayfirst guessing) + future-date rejection."""
    text = str(date_raw).strip()
    try:
        parsed = datetime.strptime(text, date_fmt).date()
    except ValueError:
        return None, "invalid_date_format"
    if parsed > today_ist:
        return None, "future_date"
    if parsed < date(2000, 1, 1):
        return None, "date_before_2000"
    return parsed, None


def _record_quarantine(
    bag: list[dict[str, Any]],
    *,
    batch_id: str,
    source: str,
    rule_code: str,
    severity: str,
    payload: dict[str, Any],
) -> None:
    bag.append({
        "batch_id": batch_id,
        "source": source,
        "rule_code": rule_code,
        "severity": severity,
        "raw_payload": json.dumps(payload, ensure_ascii=False, default=str),
    })


def sanitize_batch(
    *,
    batch_id: str,
    source: str,
    raw_prices: list[dict[str, Any]],
    raw_arrivals: list[dict[str, Any]],
    resolver: ScopedMarketResolver | None = None,
    neighbor_weights: dict[str, dict[str, float]] | None = None,
    allow_new_markets: bool = True,
    today_ist: date | None = None,
) -> SanitizedBatch:
    """Runs Gates 1–7 over raw split-grain price and arrival lists."""
    ref_today = today_ist or datetime.now(IST).date()
    default_rank = SOURCE_RANKS.get(source, 10)
    quarantine: list[dict[str, Any]] = []
    clean_prices: list[dict[str, Any]] = []
    clean_arrivals: list[dict[str, Any]] = []
    unresolved_markets = 0

    def _resolve_market(st_raw: str, dn_raw: str, mk_raw: str) -> tuple[str | None, str, str, str]:
        nonlocal unresolved_markets
        st = canonicalize_state(st_raw)
        dn = canonicalize_district(dn_raw, st)
        if resolver is not None:
            dec = resolver.resolve(st_raw, dn_raw, mk_raw)
            if dec.canonical_market_id is not None:
                return dec.canonical_market_id, st, dn, dec.canonical_market_name or mk_raw
            unresolved_markets += 1
            if not allow_new_markets:
                return None, st, dn, mk_raw.strip()
        mid = make_canonical_market_id(st, dn, mk_raw)
        return mid, st, dn, mk_raw.strip()

    # --- Prices (variety grain) ---
    for item in raw_prices:
        row_in = dict(item)
        # Gate 1: tolerate & normalize Agmarknet 2.0's 'model_price' typo
        if "modal_price" not in row_in and "model_price" in row_in:
            row_in["modal_price"] = row_in["model_price"]
        try:
            parsed = RawPriceRowSchema.model_validate(row_in)
        except ValidationError:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="schema_invalid_price", severity="reject", payload=item,
            )
            continue

        canon_crop = canonicalize_commodity(parsed.commodity_raw)
        if canon_crop is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="non_target_commodity", severity="reject", payload=item,
            )
            continue

        rec_date, d_err = _parse_strict_date(parsed.date_raw, parsed.date_format, ref_today)
        if d_err is not None or rec_date is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code=d_err or "invalid_date", severity="reject", payload=item,
            )
            continue

        # Gate 3: unit conversion -> INR/Quintal
        unit_key = parsed.price_unit_raw.strip().casefold()
        factor = PRICE_UNIT_FACTORS.get(unit_key)
        if factor is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="unknown_price_unit", severity="reject", payload=item,
            )
            continue

        p_min = _to_float(parsed.min_price)
        p_max = _to_float(parsed.max_price)
        p_mod = _to_float(parsed.modal_price)
        if p_min is not None:
            p_min *= factor
        if p_max is not None:
            p_max *= factor
        if p_mod is not None:
            p_mod *= factor

        # Gate 4: physical invariants
        if any(v is not None and v < 0 for v in (p_min, p_max, p_mod)):
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="negative_price", severity="reject", payload=item,
            )
            continue

        if p_mod is None or p_mod == 0.0:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="zero_or_null_modal_price", severity="flag", payload=item,
            )
            price_observed = False
            q_flag = "zero_price_unobs"
        else:
            price_observed = True
            q_flag = "ok"
            if p_min is not None and p_min > p_mod * 1.01:
                _record_quarantine(
                    quarantine, batch_id=batch_id, source=source,
                    rule_code="min_gt_modal", severity="reject", payload=item,
                )
                continue
            if p_max is not None and p_max < p_mod * 0.99:
                _record_quarantine(
                    quarantine, batch_id=batch_id, source=source,
                    rule_code="modal_gt_max", severity="reject", payload=item,
                )
                continue
            if p_min is not None and p_max is not None and p_min > 0 and (p_max / p_min) > 20.0:
                _record_quarantine(
                    quarantine, batch_id=batch_id, source=source,
                    rule_code="extreme_price_spread_gt_20x", severity="flag", payload=item,
                )
                q_flag = "wide_spread"

        mid, st, dn, mname = _resolve_market(parsed.state_raw, parsed.district_raw, parsed.market_raw)
        if mid is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="unresolved_market", severity="reject", payload=item,
            )
            continue

        clean_prices.append({
            "record_date": rec_date,
            "canonical_market_id": mid,
            "canonical_state": st,
            "canonical_district": dn,
            "canonical_market_name": mname,
            "commodity_name": canon_crop,
            "commodity_code": int(parsed.commodity_code) if str(parsed.commodity_code or "").isdigit() else None,
            "variety_norm": " ".join(str(parsed.variety_raw or "unknown").strip().casefold().split()),
            "grade_norm": " ".join(str(parsed.grade_raw or "unknown").strip().casefold().split()),
            "source": parsed.source,
            "source_rank": SOURCE_RANKS.get(parsed.source, default_rank),
            "min_price": p_min,
            "max_price": p_max,
            "modal_price": p_mod,
            "price_unit_raw": parsed.price_unit_raw,
            "price_observed": price_observed,
            "quality_flag": q_flag,
            "batch_id": batch_id,
        })

    # --- Arrivals (commodity grain — NEVER duplicated across varieties) ---
    for item in raw_arrivals:
        try:
            parsed = RawArrivalRowSchema.model_validate(item)
        except ValidationError:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="schema_invalid_arrival", severity="reject", payload=item,
            )
            continue

        canon_crop = canonicalize_commodity(parsed.commodity_raw)
        if canon_crop is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="non_target_commodity", severity="reject", payload=item,
            )
            continue

        rec_date, d_err = _parse_strict_date(parsed.date_raw, parsed.date_format, ref_today)
        if d_err is not None or rec_date is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code=d_err or "invalid_date", severity="reject", payload=item,
            )
            continue

        unit_key = parsed.arrival_unit_raw.strip().casefold()
        factor = ARRIVAL_UNIT_FACTORS.get(unit_key)
        if factor is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="unknown_arrival_unit", severity="reject", payload=item,
            )
            continue

        qty = _to_float(parsed.arrival_qty)
        if qty is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="null_arrival_qty", severity="flag", payload=item,
            )
            vol_obs = False
            q_flag = "null_volume_unobs"
        elif qty < 0:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="negative_arrival_qty", severity="reject", payload=item,
            )
            continue
        else:
            qty *= factor
            vol_obs = True
            q_flag = "ok"

        mid, st, dn, mname = _resolve_market(parsed.state_raw, parsed.district_raw, parsed.market_raw)
        if mid is None:
            _record_quarantine(
                quarantine, batch_id=batch_id, source=source,
                rule_code="unresolved_market", severity="reject", payload=item,
            )
            continue

        clean_arrivals.append({
            "record_date": rec_date,
            "canonical_market_id": mid,
            "canonical_state": st,
            "canonical_district": dn,
            "canonical_market_name": mname,
            "commodity_name": canon_crop,
            "commodity_code": int(parsed.commodity_code) if str(parsed.commodity_code or "").isdigit() else None,
            "source": parsed.source,
            "source_rank": SOURCE_RANKS.get(parsed.source, default_rank),
            "arrival_tonnes": qty,
            "arrival_unit_raw": parsed.arrival_unit_raw,
            "volume_observed": vol_obs,
            "quality_flag": q_flag,
            "batch_id": batch_id,
        })

    prices_df = pd.DataFrame(clean_prices)
    arrivals_df = pd.DataFrame(clean_arrivals)
    quarantine_df = pd.DataFrame(quarantine)

    # Gate 5: deterministic source-ranked deduplication on natural keys
    if not prices_df.empty:
        prices_df = (
            prices_df.sort_values(["source_rank", "price_observed"], ascending=[False, False])
            .drop_duplicates(
                subset=["record_date", "canonical_market_id", "commodity_name", "variety_norm", "grade_norm"],
                keep="first",
            )
            .reset_index(drop=True)
        )
    if not arrivals_df.empty:
        arrivals_df = (
            arrivals_df.sort_values(["source_rank", "volume_observed"], ascending=[False, False])
            .drop_duplicates(
                subset=["record_date", "canonical_market_id", "commodity_name"],
                keep="first",
            )
            .reset_index(drop=True)
        )

    # Gate 6: Stratified MAD z-score + optional Byzantine spatial outlier flagging (flag, NEVER erase!)
    # Stratifies by (date, state, commodity, variety) so shallots / island prices are not misflagged.
    mad_flags = 0
    spatial_flags = 0
    if not prices_df.empty:
        obs_df = prices_df[prices_df["price_observed"]]
        for _, s_grp in obs_df.groupby(["record_date", "canonical_state", "commodity_name", "variety_norm"]):
            vals = s_grp["modal_price"].to_numpy(dtype=np.float64)
            if len(vals) >= 8:
                med = float(np.median(vals))
                mad = float(np.median(np.abs(vals - med)))
                if mad > 1e-6:
                    z = 0.6745 * np.abs(vals - med) / mad
                    for idx in s_grp.index[z > 6.0]:
                        prices_df.at[idx, "quality_flag"] = "mad_outlier"
                        mad_flags += 1

        # Fallback state+commodity MAD only for unflagged rows in thin variety groups (< 8 quotes)
        thin_df = prices_df[prices_df["price_observed"] & (prices_df["quality_flag"] == "ok")]
        for _, c_grp in thin_df.groupby(["record_date", "canonical_state", "commodity_name"]):
            vals = c_grp["modal_price"].to_numpy(dtype=np.float64)
            if len(vals) >= 10:
                med = float(np.median(vals))
                mad = float(np.median(np.abs(vals - med)))
                if mad > 1e-6:
                    z = 0.6745 * np.abs(vals - med) / mad
                    for idx in c_grp.index[z > 6.0]:
                        prices_df.at[idx, "quality_flag"] = "mad_outlier"
                        mad_flags += 1

        for _, grp in obs_df.groupby(["record_date", "commodity_name"]):
            if neighbor_weights and len(grp) >= 3:
                vals = grp["modal_price"].to_numpy(dtype=np.float64)
                mids = grp["canonical_market_id"].tolist()
                n = len(mids)
                w_mat = np.zeros((n, n), dtype=np.float64)
                for i, mi in enumerate(mids):
                    nbrs = neighbor_weights.get(mi, {})
                    for j, mj in enumerate(mids):
                        if i == j:
                            w_mat[i, j] = 1.0
                        elif mj in nbrs:
                            w_mat[i, j] = float(nbrs[mj])
                detector = CartelAnomalyDetector(divergence_threshold=0.50)
                cartel_res = detector.evaluate_spatial_consensus(vals, w_mat)
                for pos, is_flag in enumerate(cartel_res["manipulation_flagged"]):
                    if is_flag:
                        idx = grp.index[pos]
                        prices_df.at[idx, "quality_flag"] = "spatial_outlier"
                        spatial_flags += 1

    # Gate 7: Health & Freshness SLA Report
    reject_cnt = int((quarantine_df["severity"] == "reject").sum()) if not quarantine_df.empty else 0
    flag_cnt = int((quarantine_df["severity"] == "flag").sum()) if not quarantine_df.empty else 0
    health = {
        "batch_id": batch_id,
        "source": source,
        "evaluated_at_ist": datetime.now(IST).isoformat(),
        "raw_prices": len(raw_prices),
        "raw_arrivals": len(raw_arrivals),
        "clean_prices": int(len(prices_df)),
        "clean_arrivals": int(len(arrivals_df)),
        "price_observed_ratio": (
            float(prices_df["price_observed"].mean()) if not prices_df.empty else 0.0
        ),
        "volume_observed_ratio": (
            float(arrivals_df["volume_observed"].mean()) if not arrivals_df.empty else 0.0
        ),
        "quarantine_rejected": reject_cnt,
        "quarantine_flagged": flag_cnt,
        "quarantine_by_rule": (
            quarantine_df["rule_code"].value_counts().to_dict() if not quarantine_df.empty else {}
        ),
        "unresolved_market_hits": unresolved_markets,
        "mad_outlier_flags": mad_flags,
        "spatial_outlier_flags": spatial_flags,
        "max_price_date": str(prices_df["record_date"].max()) if not prices_df.empty else None,
        "max_arrival_date": str(arrivals_df["record_date"].max()) if not arrivals_df.empty else None,
        "states_covered": (
            int(prices_df["canonical_state"].nunique()) if not prices_df.empty else 0
        ),
    }
    return SanitizedBatch(prices_df=prices_df, arrivals_df=arrivals_df, quarantine_df=quarantine_df, health_report=health)
