"""
File: scripts/geocode_review_queue.py
Role: Phase 7.3 Tier 1–2 OpenStreetMap Nominatim Geocoding & Misplaced-Market Repair
Description: Preserves data/mappings/canonical_market_coords_v1.parquet untouched (Rule 1)
and generates canonical_market_coords_v2.parquet by politely geocoding (1.05s rate limit,
proper User-Agent) ONLY the 3 problem sets:
  1. missing coordinates (81 markets)
  2. unverified_cluster duplicate-centroid coordinates from IDP_APMC_OLD (38 markets)
  3. severely misplaced points > 0.08 deg (~9 km) outside their state polygon (15 markets)
Validates every candidate against shapely State polygons (with 0.08 deg border tolerance)
and logs exact resolution tier ('yard', 'town', 'district_centroid', or 'unresolved').
Dependencies: pandas, pyarrow, requests, shapely, src/data/entity_resolution.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
import requests
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from src.data.entity_resolution import canonicalize_state

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
BORDER_TOLERANCE_DEG = 0.08  # ~8.9 km buffer for coarse coastline/border GeoJSON


def _load_raw_state_polygons(geojson_path: Path) -> dict[str, object]:
    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[object]] = {}
    for feat in payload.get("features", []):
        props = feat.get("properties") or {}
        rn = props.get("ST_NM") or props.get("NAME_1") or props.get("state") or ""
        if rn and feat.get("geometry"):
            grouped.setdefault(canonicalize_state(str(rn)).casefold(), []).append(shape(feat["geometry"]))
    return {k: (unary_union(v) if len(v) > 1 else v[0]) for k, v in grouped.items()}


def _get_poly(raw_polys: dict[str, object], canon_state: str):
    sk = canon_state.casefold()
    p = raw_polys.get(sk)
    if p is None and sk == "telangana":
        p = raw_polys.get("andhra pradesh")
    elif p is None and sk == "ladakh":
        p = raw_polys.get("jammu and kashmir")
    return p


def _clean_place_token(name: str) -> str:
    txt = re.sub(r"\([^)]*\)", " ", str(name))
    txt = re.sub(r"\b(apmc|market|mkt|amc|mandi|vfpck|rbz|f&v|veg|vegetable|grain|fruit|new|sub-yard|yard)\b", " ", txt, flags=re.I)
    txt = re.sub(r"[^A-Za-z0-9\s-]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip(" ,;-")


def _nominatim_lookup(session: requests.Session, query: str, poly, delay: float) -> tuple[float, float] | None:
    time.sleep(delay)
    try:
        resp = session.get(
            NOMINATIM_URL,
            params={"q": query, "format": "jsonv2", "limit": 5, "countrycodes": "in"},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        hits = resp.json()
    except Exception:
        return None
    for h in hits:
        try:
            la, lo = float(h["lat"]), float(h["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (6.0 <= la <= 38.0 and 68.0 <= lo <= 98.0):
            continue
        if poly is None or poly.distance(Point(lo, la)) <= BORDER_TOLERANCE_DEG:
            return la, lo
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Geocode missing, clustered, and misplaced APMC markets.")
    parser.add_argument("--in-parquet", type=Path, default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v1.parquet")
    parser.add_argument("--out-parquet", type=Path, default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v2.parquet")
    parser.add_argument("--geojson", type=Path, default=BASE_DIR / "data" / "mappings" / "india_states.geojson")
    parser.add_argument("--audit-out", type=Path, default=BASE_DIR / "data" / "mappings" / "canonical_coord_audit_v2.json")
    parser.add_argument("--delay", type=float, default=1.05, help="Nominatim politeness delay (seconds).")
    args = parser.parse_args()

    df = pd.read_parquet(args.in_parquet).copy()
    raw_polys = _load_raw_state_polygons(args.geojson) if args.geojson.exists() else {}

    # Identify targets: missing + unverified_cluster + severely misplaced (> 0.08 deg outside state)
    target_indices: list[tuple[int, str]] = []
    border_ok_count = 0
    for idx, r in df.iterrows():
        prec = str(r["coord_precision"])
        if prec == "missing":
            target_indices.append((idx, "missing"))
            continue
        if prec == "unverified_cluster":
            target_indices.append((idx, "unverified_cluster"))
            continue
        if pd.notna(r["latitude"]) and pd.notna(r["longitude"]) and raw_polys:
            poly = _get_poly(raw_polys, str(r["canonical_state"]))
            if poly is not None:
                dist = poly.distance(Point(float(r["longitude"]), float(r["latitude"])))
                if dist == 0.0:
                    df.at[idx, "polygon_validated"] = True
                elif dist <= BORDER_TOLERANCE_DEG:
                    df.at[idx, "polygon_validated"] = True
                    df.at[idx, "audit_note"] = (str(r["audit_note"]) + "; " if r["audit_note"] else "") + f"coastal_border_tol_{dist*111:.1f}km"
                    border_ok_count += 1
                else:
                    target_indices.append((idx, f"severe_outside_{dist*111:.1f}km"))

    print(f"Geocoding {len(target_indices)} markets (coastal/border tolerated={border_ok_count})...", flush=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "APMC-Market-Forecasting-Research/1.0 (academic project; contact local repo)"})

    stats = {"osm_yard": 0, "nominatim_town": 0, "district_centroid": 0, "unresolved": 0}
    repairs: list[dict] = []
    district_cache: dict[tuple[str, str], tuple[float, float] | None] = {}

    for pos, (idx, reason) in enumerate(target_indices, start=1):
        st = str(df.at[idx, "canonical_state"])
        dn = str(df.at[idx, "canonical_district"])
        mk = str(df.at[idx, "canonical_market_name"])
        poly = _get_poly(raw_polys, st)
        town = _clean_place_token(mk)

        found = None
        new_src = None
        new_prec = None

        # Tier 1: APMC / Mandi POI query
        if town:
            found = _nominatim_lookup(session, f"{town} APMC, {dn}, {st}, India", poly, args.delay)
            if found:
                new_src, new_prec = "osm_poi", "yard"

        # Tier 2: Town / Tehsil query
        if found is None and town:
            found = _nominatim_lookup(session, f"{town}, {dn}, {st}, India", poly, args.delay)
            if found:
                new_src, new_prec = "nominatim_town", "town"

        # Tier 3: District centroid fallback (cached per (state, district))
        if found is None:
            dk = (st.casefold(), dn.casefold())
            if dk not in district_cache:
                district_cache[dk] = _nominatim_lookup(session, f"{dn}, {st}, India", poly, args.delay)
            found = district_cache[dk]
            if found:
                new_src, new_prec = "district_centroid", "district_centroid"

        if found is not None:
            old_ll = [
                None if pd.isna(df.at[idx, "latitude"]) else round(float(df.at[idx, "latitude"]), 4),
                None if pd.isna(df.at[idx, "longitude"]) else round(float(df.at[idx, "longitude"]), 4),
            ]
            df.at[idx, "latitude"] = found[0]
            df.at[idx, "longitude"] = found[1]
            df.at[idx, "coord_source"] = new_src
            df.at[idx, "coord_precision"] = new_prec
            df.at[idx, "polygon_validated"] = bool(poly is not None)
            df.at[idx, "geo_verified"] = bool(new_prec in ("yard", "town"))
            df.at[idx, "audit_note"] = f"v2_geocoded_from={reason}"
            stats["osm_yard" if new_src == "osm_poi" else new_src] += 1
            repairs.append({"state": st, "district": dn, "market": mk, "reason": reason, "old": old_ll, "new": [round(found[0], 4), round(found[1], 4)], "precision": new_prec})
        else:
            stats["unresolved"] += 1
            df.at[idx, "audit_note"] = f"v2_unresolved_from={reason}"

        if pos % 20 == 0 or pos == len(target_indices):
            print(f"  [{pos}/{len(target_indices)}] stats={stats}", flush=True)

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_parquet, index=False)

    audit = {
        "total_canonical_markets": int(len(df)),
        "geocoding_targets": len(target_indices),
        "border_coastal_tolerated": border_ok_count,
        "resolution_stats": stats,
        "by_coord_precision": df["coord_precision"].value_counts().to_dict(),
        "by_coord_source": df["coord_source"].value_counts().to_dict(),
        "polygon_validated_true": int(df["polygon_validated"].sum()),
        "non_null_coords": int(df["latitude"].notna().sum()),
        "repairs_sample": repairs[:30],
    }
    args.audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved {args.out_parquet} & {args.audit_out}", flush=True)
    print(json.dumps({k: v for k, v in audit.items() if k != "repairs_sample"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
