"""
File: src/data/providers/agmarknet_token_provider.py
Role: Future Official DMI / Agmarknet 2.0 Token Adapter (Stub)
Description: Placeholder provider for https://api.agmarknet.gov.in/v1/daily-price-arrival/report
that activates ONLY if DMI/NIC grants an official bearer token (AGMARKNET_OFFICIAL_TOKEN).
Explicitly refuses unauthenticated/CAPTCHA-bypass access per API terms and security policy.
Dependencies: os
"""

from __future__ import annotations

import os


class AgmarknetTokenProvider:
    """Sanctioned-token-only stub for Agmarknet 2.0 (zero CAPTCHA bypass)."""

    source_name = "dmi_official"

    def __init__(self, token: str | None = None) -> None:
        self.token = (token or os.environ.get("AGMARKNET_OFFICIAL_TOKEN", "")).strip()
        if not self.token:
            raise RuntimeError(
                "AGMARKNET_OFFICIAL_TOKEN is not configured. Direct calls to "
                "api.agmarknet.gov.in/v1/daily-price-arrival/report fail with HTTP 400 "
                "TOKEN_OR_CAPTCHA_REQUIRED. Do NOT bypass the CAPTCHA; use data_gov_in / "
                "ceda providers or request an official API token from DMI/NIC."
            )

    def fetch_date_range(self, *args, **kwargs):
        raise NotImplementedError(
            "Wire official DMI bearer-token header contract here once approved."
        )
