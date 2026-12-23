"""
File: src/data/providers/datagov_provider.py
Role: Official data.gov.in OGD REST API Provider Adapter
Description: Fetches live daily variety-wise mandi prices from India's Open Government Data
platform (resource 35985678-0d79-46b4-9ed6-6f13308a1d24, verified 83.7M+ rows live through
2026-12-17/18, ZERO CAPTCHA). Explicitly emits price records only (never synthesizes zero
arrival quantities). Archives Bronze JSON payloads with SHA-256 checksums and fails loudly
on HTTP/auth/schema errors rather than swallowing 404/401 responses.
Dependencies: requests, src/data/providers/base.py
"""

from __future__ import annotations

import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from src.data.providers.base import (
    DEFAULT_COMMODITIES,
    RawBatchArtifact,
    archive_raw_json,
    build_retry_session,
)

VARIETY_DAILY_PRICE_UUID = "35985678-0d79-46b4-9ed6-6f13308a1d24"
CURRENT_DAILY_PRICE_UUID = "9ef84268-d588-465a-a308-a864a43d0070"
BASE_URL = "https://api.data.gov.in/resource"


class DataGovInProvider:
    """CAPTCHA-free client for official data.gov.in Agmarknet price feeds."""

    source_name = "data_gov_in"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        resource_id: str = VARIETY_DAILY_PRICE_UUID,
        page_limit: int = 1000,
        request_delay: float = 0.25,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("DATA_GOV_IN_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError(
                "DATA_GOV_IN_API_KEY is missing. Register at https://www.data.gov.in/user "
                "and add DATA_GOV_IN_API_KEY to .env."
            )
        self.resource_id = resource_id
        self.page_limit = int(page_limit)
        self.request_delay = float(request_delay)
        self.timeout = float(timeout)
        self.session = session or build_retry_session()

    def _fetch_page(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.request_delay > 0:
            time.sleep(self.request_delay)
        url = f"{BASE_URL}/{self.resource_id}"
        resp = self.session.get(url, params=params, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(
                f"data.gov.in HTTP {resp.status_code} for {self.resource_id}: {resp.text[:300]}"
            )
        payload = resp.json()
        if not isinstance(payload, dict) or "records" not in payload:
            raise RuntimeError(f"data.gov.in unexpected payload keys: {list(payload.keys())}")
        return payload

    def fetch_date_range(
        self,
        date_from: date,
        date_to: date,
        *,
        commodities: tuple[str, ...] = DEFAULT_COMMODITIES,
        state: str | None = None,
        archive_root: Path | None = None,
    ) -> RawBatchArtifact:
        """Fetches daily price quotes day-by-day (DD/MM/YYYY server filter) with pagination."""
        if date_from > date_to:
            raise ValueError(f"date_from ({date_from}) > date_to ({date_to})")

        price_records: list[dict[str, Any]] = []
        last_status = 200
        cur = date_from
        while cur <= date_to:
            ddmmyyyy = cur.strftime("%d/%m/%Y")
            for crop in commodities:
                offset = 0
                while True:
                    params: dict[str, Any] = {
                        "api-key": self.api_key,
                        "format": "json",
                        "limit": self.page_limit,
                        "offset": offset,
                        "filters[Arrival_Date]": ddmmyyyy,
                        "filters[Commodity]": crop,
                    }
                    if state:
                        params["filters[State]"] = state
                    data = self._fetch_page(params)
                    batch = data.get("records", [])
                    total = int(data.get("total", len(batch)) or 0)
                    for rec in batch:
                        price_records.append(self._normalize_raw_record(rec))
                    offset += len(batch)
                    if not batch or offset >= total or len(batch) < self.page_limit:
                        break
            cur += timedelta(days=1)

        tag = f"{date_from.isoformat()}_to_{date_to.isoformat()}"
        bid, arch_path, digest = archive_raw_json(
            archive_root,
            source=self.source_name,
            tag=tag,
            payload={
                "resource_id": self.resource_id,
                "date_from": date_from.isoformat(),
                "date_to": date_to.isoformat(),
                "commodities": list(commodities),
                "state": state,
                "records": price_records,
            },
        )
        return RawBatchArtifact(
            batch_id=bid,
            source=self.source_name,
            dataset_ref=self.resource_id,
            date_from=date_from,
            date_to=date_to,
            http_status=last_status,
            records_prices=price_records,
            records_arrivals=[],  # data.gov.in variety-wise feed carries NO arrival quantity
            archive_path=arch_path,
            sha256_checksum=digest,
        )

    @staticmethod
    def _normalize_raw_record(rec: dict[str, Any]) -> dict[str, Any]:
        """Normalizes key casing across 35985678 (Title_Case) and 9ef84268 (snake_case)."""
        return {
            "source": "data_gov_in",
            "date_raw": rec.get("Arrival_Date") or rec.get("arrival_date"),
            "date_format": "%d/%m/%Y",
            "state_raw": rec.get("State") or rec.get("state"),
            "district_raw": rec.get("District") or rec.get("district"),
            "market_raw": rec.get("Market") or rec.get("market"),
            "commodity_raw": rec.get("Commodity") or rec.get("commodity"),
            "commodity_code": rec.get("Commodity_Code") or rec.get("commodity_code"),
            "variety_raw": rec.get("Variety") or rec.get("variety") or "unknown",
            "grade_raw": rec.get("Grade") or rec.get("grade") or "unknown",
            "min_price": rec.get("Min_Price") if "Min_Price" in rec else rec.get("min_price"),
            "max_price": rec.get("Max_Price") if "Max_Price" in rec else rec.get("max_price"),
            "modal_price": rec.get("Modal_Price") if "Modal_Price" in rec else rec.get("modal_price"),
            "price_unit_raw": "Rs./Quintal",
        }
