"""
File: scripts/build_canonical_registry.py
Role: Phase 7.1 Master Coordinate & Alias Registry Builder
Description: Generates the versioned canonical_markets master registry from local archives
(IDP_APMC_NEW/filtered_perishables.csv and IDP_APMC_OLD/apmc-arrivals-and-prices-old-data.csv),
auto-repairing swapped/DDMMSS coordinates and flagging duplicate centroid clusters (>= 3).
Exports:
  - data/mappings/canonical_market_coords_v1.parquet
  - data/mappings/canonical_coord_audit_v1.json
  - data/mappings/coord_review_queue_v1.csv
Optionally validates entity-resolution match rate against live Agmarknet /filters (--check-live).
Dependencies: pandas, pyarrow, requests, src/data/coord_registry.py, src/data/entity_resolution.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import requests

from src.data.coord_registry import build_coord_registry
from src.data.entity_resolution import ScopedMarketResolver


def _check_live_filters_match_rate(registry_df) -> dict:
    """Measures how many geo-tagged canonical markets resolve against live Agmarknet /filters."""
    url = "https://api.agmarknet.gov.in/v1/daily-price-arrival/filters"
    headers = {
        "Accept": "application/json",
        "Origin": "https://agmarknet.gov.in",
        "Referer": "https://agmarknet.gov.in/",
        "User-Agent": "APMC-Market-Forecasting-Pipeline/1.0",
    }
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    data = resp.json()["data"]
    s_map = {s["state_id"]: s["state_name"] for s in data["state_data"]}
    d_map = {d["id"]: d["district_name"] for d in data["district_data"]}

    # Build resolver over our canonical geo-tagged markets
    geo_rows = registry_df.dropna(subset=["latitude", "longitude"]).to_dict("records")
    resolver = ScopedMarketResolver(geo_rows)

    # Index live markets by (state, district, market)
    live_rows = [
        (s_map.get(m["state_id"], ""), d_map.get(m["district_id"], ""), m["mkt_name"])
        for m in data["market_data"]
        if m["id"] != 100002
    ]
    matched_ids = set()
    method_counts = {"exact_norm": 0, "fuzzy_auto": 0, "review_required": 0, "unmatched": 0}
    for st, dn, mn in live_rows:
        dec = resolver.resolve(st, dn, mn)
        method_counts[dec.method] = method_counts.get(dec.method, 0) + 1
        if dec.canonical_market_id:
            matched_ids.add(dec.canonical_market_id)

    total_geo = len(geo_rows)
    return {
        "live_markets_total": len(live_rows),
        "geo_tagged_canonical_total": total_geo,
        "geo_tagged_matched_by_live": len(matched_ids),
        "geo_tagged_match_pct": round(100.0 * len(matched_ids) / max(1, total_geo), 2),
        "live_resolution_methods": method_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical APMC market coordinate registry.")
    parser.add_argument(
        "--new-csv",
        type=Path,
        default=BASE_DIR / "IDP_APMC_NEW" / "filtered_perishables.csv",
    )
    parser.add_argument(
        "--old-csv",
        type=Path,
        default=BASE_DIR / "IDP_APMC_OLD" / "apmc-arrivals-and-prices-old-data.csv",
    )
    parser.add_argument(
        "--state-geojson",
        type=Path,
        default=BASE_DIR / "data" / "mappings" / "india_states.geojson",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BASE_DIR / "data" / "mappings",
    )
    parser.add_argument("--skip-old", action="store_true", help="Skip 3.48 GB IDP_APMC_OLD scan.")
    parser.add_argument("--check-live", action="store_true", help="Check match rate vs live /filters.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    old_path = None if args.skip_old else args.old_csv
    geojson_path = args.state_geojson if args.state_geojson.exists() else None

    print(f"Building canonical registry from {args.new_csv.name} (old={old_path.name if old_path else 'skipped'})...")
    registry_df, audit = build_coord_registry(
        args.new_csv,
        old_path,
        state_geojson_path=geojson_path,
    )

    if args.check_live:
        print("Cross-checking entity resolution against live Agmarknet /filters...")
        audit["live_filters_match"] = _check_live_filters_match_rate(registry_df)

    pq_path = args.out_dir / "canonical_market_coords_v1.parquet"
    audit_path = args.out_dir / "canonical_coord_audit_v1.json"
    review_path = args.out_dir / "coord_review_queue_v1.csv"

    registry_df.to_parquet(pq_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    review_df = registry_df[
        registry_df["coord_precision"].isin(["missing", "unverified_cluster", "district_centroid"])
        | (registry_df["audit_note"].astype(str) != "")
    ][
        [
            "canonical_market_id", "canonical_state", "canonical_district",
            "canonical_market_name", "latitude", "longitude",
            "coord_source", "coord_precision", "audit_note",
        ]
    ]
    review_df.to_csv(review_path, index=False)

    print(f"Saved registry: {pq_path} ({len(registry_df)} markets)")
    print(f"Saved audit:    {audit_path}")
    print(f"Saved review:   {review_path} ({len(review_df)} rows)")
    print(json.dumps({k: v for k, v in audit.items() if k != "repairs_detail"}, indent=2))


if __name__ == "__main__":
    main()
