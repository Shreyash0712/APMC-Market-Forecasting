"""
File: src/data/providers/__init__.py
Role: Market Data Provider Registry Package
Description: Exports provider interfaces and sanctioned API adapters for live and historical
APMC price/arrival ingestion (data.gov.in OGD, CEDA Ashoka, and optional DMI official token).
Dependencies: src/data/providers/base.py, datagov_provider.py, ceda_provider.py,
agmarknet_token_provider.py
"""

from src.data.providers.agmarknet_token_provider import AgmarknetTokenProvider
from src.data.providers.base import (
    DEFAULT_COMMODITIES,
    SOURCE_RANKS,
    RawBatchArtifact,
    archive_raw_json,
)
from src.data.providers.ceda_provider import CedaProvider
from src.data.providers.datagov_provider import DataGovInProvider

__all__ = [
    "AgmarknetTokenProvider",
    "CedaProvider",
    "DEFAULT_COMMODITIES",
    "DataGovInProvider",
    "RawBatchArtifact",
    "SOURCE_RANKS",
    "archive_raw_json",
]
