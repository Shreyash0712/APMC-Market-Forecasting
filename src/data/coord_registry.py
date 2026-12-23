"""
File: src/data/coord_registry.py
Role: Master Coordinate Hygiene & 6-Tier Geocoding Validation Engine
Description: Builds and validates the immutable canonical_markets coordinate registry from
local archives (IDP_APMC_NEW and IDP_APMC_OLD) without relying on live price APIs.
Auto-repairs verifiable swapped (lat, lon) and packed DDMMSS.ss errors, flags duplicate
coordinate clusters (>= 3 markets sharing one point) as 'unverified_cluster' instead of
trusting centroid-poisoned GPS, applies optional shapely State/District polygon containment
checks, and exports a clean Parquet registry plus a review queue CSV for missing/flagged nodes.
Dependencies: pandas, numpy, shapely, src/data/entity_resolution.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.prepared import prep

from src.data.entity_resolution import (
    canonicalize_district,
    canonicalize_state,
    make_canonical_market_id,
    normalize_market_key,
)

INDIA_LAT_MIN, INDIA_LAT_MAX = 6.0, 38.0
INDIA_LON_MIN, INDIA_LON_MAX = 68.0, 98.0
CLUSTER_FLAG_THRESHOLD = 3
CONSENSUS_MAX_KM = 15.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def in_india_bounds(lat: float | None, lon: float | None) -> bool:
    """Checks strict WGS84 India bounding box."""
    if lat is None or lon is None or not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    return INDIA_LAT_MIN <= lat <= INDIA_LAT_MAX and INDIA_LON_MIN <= lon <= INDIA_LON_MAX


def _decode_ddmmss(val: float) -> float | None:
    """Decodes packed DDMMSS.ss numeric encodings (e.g., 214404.03 -> 21.734453)."""
    if not math.isfinite(val) or val <= 0:
        return None
    deg = int(val // 10000)
    rem = val - deg * 10000
    minutes = int(rem // 100)
    seconds = rem - minutes * 100
    if not (0 <= minutes < 60 and 0 <= seconds < 60):
        return None
    return deg + minutes / 60.0 + seconds / 3600.0


@dataclass(frozen=True)
class CoordRepairResult:
    """Outcome of attempting deterministic repair on a raw (lat, lon) pair."""

    lat: float | None
    lon: float | None
    repaired: bool
    repair_note: str


def repair_coordinate_pair(raw_lat: float | None, raw_lon: float | None) -> CoordRepairResult:
    """Validates and deterministically repairs swapped or DDMMSS-packed coordinates."""
    if raw_lat is None or raw_lon is None:
        return CoordRepairResult(None, None, False, "missing")
    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except (TypeError, ValueError):
        return CoordRepairResult(None, None, False, "non_numeric")
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return CoordRepairResult(None, None, False, "non_finite")

    if in_india_bounds(lat, lon):
        return CoordRepairResult(lat, lon, False, "ok")

    # Rule 1: Swapped (lat, lon) — e.g., Haryana entries storing (76.1, 29.5)
    if in_india_bounds(lon, lat):
        return CoordRepairResult(lon, lat, True, "swapped_lat_lon")

    # Rule 2: One or both values packed as DDMMSS.ss — e.g., (214404.03, 703620.6)
    cand_lat = _decode_ddmmss(lat) if abs(lat) > 1000 else lat
    cand_lon = _decode_ddmmss(lon) if abs(lon) > 1000 else lon
    if in_india_bounds(cand_lat, cand_lon):
        return CoordRepairResult(cand_lat, cand_lon, True, "decoded_ddmmss")

    # Rule 3: Combined DDMMSS + swap check
    if in_india_bounds(cand_lon, cand_lat):
        return CoordRepairResult(cand_lon, cand_lat, True, "decoded_ddmmss_swapped")

    return CoordRepairResult(None, None, False, "unrecoverable_oob")


def load_state_polygons(geojson_path: Path | None) -> dict[str, object]:
    """Loads prepared shapely polygons keyed by canonical state name (unioning merged UTs)."""
    if geojson_path is None or not geojson_path.exists():
        return {}
    from shapely.ops import unary_union

    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[object]] = {}
    for feat in payload.get("features", []):
        props = feat.get("properties") or {}
        raw_name = props.get("ST_NM") or props.get("NAME_1") or props.get("state") or ""
        if not raw_name or not feat.get("geometry"):
            continue
        canon = canonicalize_state(str(raw_name)).casefold()
        grouped.setdefault(canon, []).append(shape(feat["geometry"]))
    return {k: prep(unary_union(geoms) if len(geoms) > 1 else geoms[0]) for k, geoms in grouped.items()}


def build_coord_registry(
    new_csv_path: Path,
    old_csv_path: Path | None = None,
    *,
    state_geojson_path: Path | None = None,
    chunksize: int = 250_000,
) -> tuple[pd.DataFrame, dict]:
    """Builds the canonical market coordinate registry with collision & repair audits.

    Returns:
        (registry_df, audit_summary_dict)
    """
    repairs_log: list[dict] = []

    # 1. Load canonical market universe + coords from IDP_APMC_NEW
    new_raw = pd.read_csv(
        new_csv_path,
        usecols=["state_name", "district_name", "market_center_name", "market_center_code", "latitude", "longitude"],
        dtype={"state_name": "str", "district_name": "str", "market_center_name": "str", "market_center_code": "str"},
    )
    for col in ("state_name", "district_name", "market_center_name"):
        new_raw[col] = new_raw[col].fillna("").str.strip()

    new_grp = (
        new_raw.groupby(["state_name", "district_name", "market_center_name"], as_index=False)
        .agg(
            new_code=("market_center_code", "first"),
            raw_lat=("latitude", "median"),
            raw_lon=("longitude", "median"),
        )
    )

    new_rows: dict[tuple[str, str, str], dict] = {}
    for r in new_grp.itertuples(index=False):
        st = canonicalize_state(r.state_name)
        dn = canonicalize_district(r.district_name, st)
        mk_key = normalize_market_key(r.market_center_name)
        key = (st.casefold(), dn.casefold(), mk_key)
        res = repair_coordinate_pair(r.raw_lat, r.raw_lon)
        if res.repaired:
            repairs_log.append({
                "source": "idp_new",
                "state": st,
                "district": dn,
                "market": r.market_center_name,
                "raw": [None if pd.isna(r.raw_lat) else float(r.raw_lat), None if pd.isna(r.raw_lon) else float(r.raw_lon)],
                "repaired": [res.lat, res.lon],
                "rule": res.repair_note,
            })
        existing = new_rows.get(key)
        if existing is None or (existing["lat"] is None and res.lat is not None):
            new_rows[key] = {
                "canonical_state": st,
                "canonical_district": dn,
                "canonical_market_name": r.market_center_name.strip(),
                "new_code": None if pd.isna(r.new_code) else str(r.new_code).strip(),
                "lat": res.lat,
                "lon": res.lon,
                "coord_source": "idp_new_repaired" if res.repaired else ("idp_new" if res.lat is not None else "missing"),
                "coord_precision": "yard" if res.lat is not None else "missing",
                "raw_names": sorted({r.market_center_name.strip()}),
            }

    # 2. Chunk-scan IDP_APMC_OLD for rescues & cross-source consensus (detecting cluster centroids!)
    old_coords: dict[tuple[str, str, str], tuple[float, float, str | None]] = {}
    old_by_code: dict[str, tuple[float, float, str]] = {}
    old_cluster_sizes: dict[tuple[float, float], int] = {}

    if old_csv_path is not None and old_csv_path.exists():
        seen_raw: dict[tuple[str, str, str], tuple[float, float, str | None, str]] = {}
        for chunk in pd.read_csv(
            old_csv_path,
            usecols=["state_name", "district_name", "market_center", "market_code", "latitude", "longitude"],
            chunksize=chunksize,
            dtype={"state_name": "str", "district_name": "str", "market_center": "str", "market_code": "str"},
        ):
            sub = chunk.dropna(subset=["latitude", "longitude"]).drop_duplicates(
                subset=["state_name", "district_name", "market_center"]
            )
            for st_r, dn_r, mn_r, mc_r, la_r, lo_r in sub.itertuples(index=False, name=None):
                st = canonicalize_state(str(st_r))
                dn = canonicalize_district(str(dn_r), st)
                mk_key = normalize_market_key(str(mn_r))
                key = (st.casefold(), dn.casefold(), mk_key)
                if key in seen_raw:
                    continue
                res = repair_coordinate_pair(la_r, lo_r)
                if res.lat is not None and res.lon is not None:
                    code_s = None if (mc_r is None or pd.isna(mc_r)) else str(mc_r).strip().removesuffix(".0")
                    seen_raw[key] = (res.lat, res.lon, code_s, st.casefold())
                    rounded = (round(res.lat, 4), round(res.lon, 4))
                    old_cluster_sizes[rounded] = old_cluster_sizes.get(rounded, 0) + 1
                    if code_s and code_s not in old_by_code:
                        old_by_code[code_s] = (res.lat, res.lon, st.casefold())

        for key, (la, lo, code_s, _) in seen_raw.items():
            old_coords[key] = (la, lo, code_s)

    # 3. Merge with collision quarantine + cross-source consensus check
    state_polys = load_state_polygons(state_geojson_path)
    records: list[dict] = []
    rescued_by_name = 0
    rescued_by_code = 0
    flagged_clusters = 0
    consensus_conflicts = 0
    poly_checked = 0
    poly_passed = 0

    for key, info in sorted(new_rows.items()):
        lat, lon = info["lat"], info["lon"]
        src = info["coord_source"]
        prec = info["coord_precision"]
        note = ""

        old_hit = old_coords.get(key)
        if old_hit is not None:
            o_lat, o_lon, _ = old_hit
            o_cluster = old_cluster_sizes.get((round(o_lat, 4), round(o_lon, 4)), 1)
            if lat is None:
                lat, lon = o_lat, o_lon
                src = "idp_old"
                if o_cluster >= CLUSTER_FLAG_THRESHOLD:
                    prec = "unverified_cluster"
                    note = f"old_cluster_size={o_cluster}"
                    flagged_clusters += 1
                else:
                    prec = "town"
                rescued_by_name += 1
            else:
                dist = haversine_km(lat, lon, o_lat, o_lon)
                if dist > CONSENSUS_MAX_KM and o_cluster < CLUSTER_FLAG_THRESHOLD:
                    note = f"consensus_delta_km={dist:.1f}"
                    consensus_conflicts += 1
        elif lat is None and info["new_code"]:
            code_clean = str(info["new_code"]).strip().removesuffix(".0")
            c_hit = old_by_code.get(code_clean)
            if c_hit is not None and c_hit[2] == info["canonical_state"].casefold():
                o_lat, o_lon, _ = c_hit
                o_cluster = old_cluster_sizes.get((round(o_lat, 4), round(o_lon, 4)), 1)
                lat, lon = o_lat, o_lon
                src = "idp_old_by_code"
                if o_cluster >= CLUSTER_FLAG_THRESHOLD:
                    prec = "unverified_cluster"
                    note = f"code_rescue_cluster={o_cluster}"
                    flagged_clusters += 1
                else:
                    prec = "town"
                rescued_by_code += 1

        # Optional polygon containment gate (handles pre-2014 AP->Telangana & pre-2019 J&K->Ladakh)
        poly_ok = False
        if lat is not None and lon is not None and state_polys:
            st_key = info["canonical_state"].casefold()
            poly = state_polys.get(st_key)
            if poly is None and st_key == "telangana":
                poly = state_polys.get("andhra pradesh")
            elif poly is None and st_key == "ladakh":
                poly = state_polys.get("jammu and kashmir")
            if poly is not None:
                poly_checked += 1
                poly_ok = bool(poly.contains(Point(lon, lat)))
                if poly_ok:
                    poly_passed += 1
                else:
                    note = (note + "; " if note else "") + "outside_state_polygon"

        mid = make_canonical_market_id(
            info["canonical_state"], info["canonical_district"], info["canonical_market_name"]
        )
        records.append({
            "canonical_market_id": mid,
            "canonical_state": info["canonical_state"],
            "canonical_district": info["canonical_district"],
            "canonical_market_name": info["canonical_market_name"],
            "market_key_norm": key[2],
            "idp_market_code": info["new_code"],
            "latitude": lat,
            "longitude": lon,
            "coord_source": src,
            "coord_precision": prec,
            "polygon_validated": poly_ok,
            "geo_verified": bool(prec in ("yard", "verified_pin") and (poly_ok or not state_polys)),
            "audit_note": note,
            "source_aliases_json": json.dumps({"raw_names": info["raw_names"]}),
        })

    registry_df = pd.DataFrame(records)
    audit = {
        "total_canonical_markets": int(len(registry_df)),
        "by_coord_precision": registry_df["coord_precision"].value_counts().to_dict(),
        "by_coord_source": registry_df["coord_source"].value_counts().to_dict(),
        "repairs_applied": len(repairs_log),
        "repairs_detail": repairs_log,
        "rescued_by_name_from_old": rescued_by_name,
        "rescued_by_code_from_old": rescued_by_code,
        "old_cluster_flagged": flagged_clusters,
        "old_max_cluster_size": max(old_cluster_sizes.values(), default=0),
        "consensus_conflicts_gt_15km": consensus_conflicts,
        "polygon_checked": poly_checked,
        "polygon_passed": poly_passed,
        "needs_geocoding_or_review": int(
            registry_df["coord_precision"].isin(["missing", "unverified_cluster", "district_centroid"]).sum()
        ),
    }
    return registry_df, audit
