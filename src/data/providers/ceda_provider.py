"""
File: src/data/providers/ceda_provider.py
Role: CEDA Ashoka University Historical Agmarknet Provider Adapter
Description: Fetches clean split-grain historical prices (/agmarknet/prices) and commodity-level
arrivals (/agmarknet/quantities) separately from CEDA Ashoka API (verified 2005-01 through
2025-10-30; stops at the Agmarknet 2.0 cutover). Always passes district_id so CEDA returns
market-level rows (omitting district_id returns state averages), never merges arrivals onto
variety rows, archives Bronze JSON payloads, and fails loudly on HTTP/auth errors.
Dependencies: requests, src/data/providers/base.py
"""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import requests

from src.data.providers.base import (
    DEFAULT_COMMODITIES,
    RawBatchArtifact,
    archive_raw_json,
    build_retry_session,
)

BASE_URL = "https://api.ceda.ashoka.edu.in/v1"


class CedaProvider:
    """Split-grain historical backfill client for CEDA Ashoka Agmarknet API (<= 2025-10-30)."""

    source_name = "ceda"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        request_delay: float = 0.15,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("CEDA_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError(
                "CEDA_API_KEY is missing. Register at https://ceda.ashoka.edu.in/ "
                "and add CEDA_API_KEY to .env."
            )
        self.request_delay = float(request_delay)
        self.timeout = float(timeout)
        self.session = session or build_retry_session()
        self.session.headers.update({"Authorization": f"Bearer {self.api_key}"})
        self._commodities_cache: dict[str, int] | None = None
        self._geographies_cache: list[dict[str, Any]] | None = None
        self._markets_cache: dict[tuple[int, int, int], dict[int, str]] = {}

    def _get(self, path: str) -> list[dict[str, Any]]:
        if self.request_delay > 0:
            time.sleep(self.request_delay)
        resp = self.session.get(f"{BASE_URL}{path}", timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"CEDA GET {path} HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        return body.get("output", {}).get("data", [])

    def _post(self, path: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        if self.request_delay > 0:
            time.sleep(self.request_delay)
        resp = self.session.post(f"{BASE_URL}{path}", json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"CEDA POST {path} HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        return body.get("output", {}).get("data", [])

    def get_commodity_ids(self) -> dict[str, int]:
        if self._commodities_cache is None:
            rows = self._get("/agmarknet/commodities")
            self._commodities_cache = {
                str(r["commodity_name"]).strip().casefold(): int(r["commodity_id"]) for r in rows
            }
        return self._commodities_cache

    def get_geographies(self) -> list[dict[str, Any]]:
        if self._geographies_cache is None:
            self._geographies_cache = self._get("/agmarknet/geographies")
        return self._geographies_cache

    def get_market_names(self, commodity_id: int, state_id: int, district_id: int) -> dict[int, str]:
        key = (commodity_id, state_id, district_id)
        if key not in self._markets_cache:
            rows = self._post(
                "/agmarknet/markets",
                {
                    "commodity_id": commodity_id,
                    "state_id": state_id,
                    "district_id": district_id,
                    "indicator": "price",
                },
            )
            self._markets_cache[key] = {int(r["market_id"]): str(r["market_name"]).strip() for r in rows}
        return self._markets_cache[key]

    def fetch_date_range(
        self,
        date_from: date,
        date_to: date,
        *,
        commodities: tuple[str, ...] = DEFAULT_COMMODITIES,
        state_name: str | None = None,
        district_name: str | None = None,
        archive_root: Path | None = None,
    ) -> RawBatchArtifact:
        """Fetches market-level daily prices & commodity arrivals for targeted geographies."""
        if date_from > date_to:
            raise ValueError(f"date_from ({date_from}) > date_to ({date_to})")

        cmdt_map = self.get_commodity_ids()
        geos = self.get_geographies()
        if state_name:
            geos = [g for g in geos if state_name.casefold() in g["census_state_name"].casefold()]
        if district_name:
            geos = [g for g in geos if district_name.casefold() in g["census_district_name"].casefold()]
        if not geos:
            raise ValueError(f"No CEDA geographies matched state={state_name!r}, district={district_name!r}")

        price_records: list[dict[str, Any]] = []
        arrival_records: list[dict[str, Any]] = []

        for crop in commodities:
            cid = cmdt_map.get(crop.casefold())
            if cid is None:
                raise KeyError(f"Commodity {crop!r} not found in CEDA catalog.")
            for geo in geos:
                sid = int(geo["census_state_id"])
                did = int(geo["census_district_id"])
                sname = str(geo["census_state_name"]).strip()
                dname = str(geo["census_district_name"]).strip()
                mkt_names = self.get_market_names(cid, sid, did)
                payload = {
                    "commodity_id": cid,
                    "state_id": sid,
                    "district_id": did,
                    "calculation_type": "d",
                    "from_date": date_from.isoformat(),
                    "to_date": date_to.isoformat(),
                }
                for r in self._post("/agmarknet/prices", payload):
                    mid = int(r["market_id"])
                    price_records.append({
                        "source": "ceda",
                        "date_raw": str(r["date"])[:10],
                        "date_format": "%Y-%m-%d",
                        "state_raw": sname,
                        "district_raw": dname,
                        "market_raw": mkt_names.get(mid, f"ceda_market_{mid}"),
                        "commodity_raw": crop,
                        "commodity_code": cid,
                        "variety_raw": "all_varieties_agg",
                        "grade_raw": "all_grades_agg",
                        "min_price": r.get("min_price"),
                        "max_price": r.get("max_price"),
                        "modal_price": r.get("modal_price"),
                        "price_unit_raw": "Rs./Quintal",
                    })
                for r in self._post("/agmarknet/quantities", payload):
                    mid = int(r["market_id"])
                    arrival_records.append({
                        "source": "ceda",
                        "date_raw": str(r["date"])[:10],
                        "date_format": "%Y-%m-%d",
                        "state_raw": sname,
                        "district_raw": dname,
                        "market_raw": mkt_names.get(mid, f"ceda_market_{mid}"),
                        "commodity_raw": crop,
                        "commodity_code": cid,
                        "arrival_qty": r.get("quantity"),
                        "arrival_unit_raw": "Metric Tonnes",
                    })

        tag = f"{date_from.isoformat()}_to_{date_to.isoformat()}_{state_name or 'all'}"
        bid, arch_path, digest = archive_raw_json(
            archive_root,
            source=self.source_name,
            tag=tag,
            payload={
                "date_from": date_from.isoformat(),
                "date_to": date_to.isoformat(),
                "commodities": list(commodities),
                "prices": price_records,
                "arrivals": arrival_records,
            },
        )
        return RawBatchArtifact(
            batch_id=bid,
            source=self.source_name,
            dataset_ref="/v1/agmarknet/{prices,quantities}",
            date_from=date_from,
            date_to=date_to,
            http_status=200,
            records_prices=price_records,
            records_arrivals=arrival_records,
            archive_path=arch_path,
            sha256_checksum=digest,
        )
