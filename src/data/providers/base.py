"""
File: src/data/providers/base.py
Role: Provider Contract & Bronze Archive Helpers
Description: Defines the shared provider metadata contract, authoritative source-ranking
hierarchy (used for deterministic conflict resolution during idempotent upserts), bounded
retry HTTP session factory, and immutable SHA-256 Bronze JSON archival helper.
Dependencies: requests, urllib3, hashlib, json, uuid, pathlib, dataclasses
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_COMMODITIES: tuple[str, ...] = ("Tomato", "Onion", "Potato", "Green Chilli")

# Higher rank wins when multiple sources report the same (date, market, commodity) key.
SOURCE_RANKS: dict[str, int] = {
    "dmi_official": 40,
    "idp_new": 30,
    "ceda": 25,
    "data_gov_in": 20,
    "idp_old": 15,
}


@dataclass(frozen=True)
class RawBatchArtifact:
    """Metadata returned by a provider fetch covering one Bronze ingestion batch."""

    batch_id: str
    source: str
    dataset_ref: str
    date_from: date
    date_to: date
    http_status: int
    records_prices: list[dict[str, Any]]
    records_arrivals: list[dict[str, Any]]
    archive_path: Path | None
    sha256_checksum: str


def build_retry_session(
    *,
    retries: int = 4,
    backoff_factor: float = 1.0,
    user_agent: str = "APMC-Market-Forecasting-Pipeline/1.0",
) -> requests.Session:
    """Creates a polite, bounded-retry HTTP session (no spoofed browser headers)."""
    session = requests.Session()
    retry_cfg = Retry(
        total=retries,
        connect=3,
        read=3,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_cfg, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"Accept": "application/json", "User-Agent": user_agent})
    return session


def archive_raw_json(
    archive_root: Path | None,
    *,
    source: str,
    tag: str,
    payload: Any,
    batch_id: str | None = None,
) -> tuple[str, Path | None, str]:
    """Writes an immutable Bronze JSON snapshot and returns (batch_id, path, sha256)."""
    bid = batch_id or str(uuid.uuid4())
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(serialized).hexdigest()
    if archive_root is None:
        return bid, None, digest

    day_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = archive_root / source / day_str
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:80]
    out_path = out_dir / f"{safe_tag}_{bid[:8]}.json"
    out_path.write_bytes(serialized)
    return bid, out_path, digest
