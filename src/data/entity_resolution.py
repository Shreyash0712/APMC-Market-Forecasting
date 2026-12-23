"""
File: src/data/entity_resolution.py
Role: Canonical Market & Commodity Entity Resolution
Description: Standardizes state, district, market, and commodity names across heterogeneous
Indian mandi data sources (IDP_APMC_NEW, IDP_APMC_OLD, CEDA Ashoka, data.gov.in OGD,
and Agmarknet 2.0 /filters). Uses deterministic official-rename/typo alias maps, careful
market-string normalization that preserves parenthetical sub-yard tags (e.g., 'Pune(Hadapsar)'
vs 'Pune(Khadiki)'), and intra-district rapidfuzz matching with an ambiguity margin guard so
distinct neighboring yards are never silently merged.
Dependencies: rapidfuzz, hashlib, re, dataclasses
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from rapidfuzz import fuzz, process

# Deterministic alias maps (casefolded normalized key -> canonical display name)
STATE_ALIASES: dict[str, str] = {
    "keralam": "Kerala",
    "kerala": "Kerala",
    "nct of delhi": "Delhi",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chattisgarh": "Chhattisgarh",
    "chhattisgarh": "Chhattisgarh",
    "andaman and nicobar": "Andaman and Nicobar Islands",
    "andaman and nicobar islands": "Andaman and Nicobar Islands",
    "andaman & nicobar": "Andaman and Nicobar Islands",
    "andaman & nicobar islands": "Andaman and Nicobar Islands",
    "jammu and kashmir": "Jammu and Kashmir",
    "jammu & kashmir": "Jammu and Kashmir",
    "pondicherry": "Puducherry",
    "puducherry": "Puducherry",
    "orissa": "Odisha",
    "odisha": "Odisha",
    "uttaranchal": "Uttarakhand",
    "uttarakhand": "Uttarakhand",
    "tamilnadu": "Tamil Nadu",
    "tamil nadu": "Tamil Nadu",
    "telengana": "Telangana",
    "telangana": "Telangana",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra & nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "west bengal": "West Bengal",
}

# Verified district renames, spacing differences, and recurring portal typos
DISTRICT_ALIASES: dict[tuple[str, str], str] = {
    ("andhra pradesh", "chittor"): "Chittoor",
    ("andhra pradesh", "chittoor"): "Chittoor",
    ("andhra pradesh", "ananthapuramu"): "Anantapur",
    ("andhra pradesh", "ananthapur"): "Anantapur",
    ("andhra pradesh", "ysr kadapa"): "Kadapa",
    ("andhra pradesh", "cuddapah"): "Kadapa",
    ("andhra pradesh", "spsr nellore"): "Nellore",
    ("gujarat", "banaskanth"): "Banaskantha",
    ("gujarat", "banas kantha"): "Banaskantha",
    ("gujarat", "sabar kantha"): "Sabarkantha",
    ("gujarat", "sabarkanth"): "Sabarkantha",
    ("gujarat", "panch mahals"): "Panchmahal",
    ("gujarat", "panchmahals"): "Panchmahal",
    ("gujarat", "chhota udaipur"): "Chhota Udepur",
    ("gujarat", "the dangs"): "Dang",
    ("karnataka", "bengaluru urban"): "Bangalore",
    ("karnataka", "bengaluru"): "Bangalore",
    ("karnataka", "bangalore urban"): "Bangalore",
    ("karnataka", "belagavi"): "Belgaum",
    ("karnataka", "kalaburagi"): "Gulbarga",
    ("karnataka", "mysuru"): "Mysore",
    ("karnataka", "shivamogga"): "Shimoga",
    ("karnataka", "vijayapura"): "Bijapur",
    ("karnataka", "tumakuru"): "Tumkur",
    ("karnataka", "ballari"): "Bellary",
    ("karnataka", "dakshina kannada"): "Dakshin Kannada",
    ("karnataka", "uttara kannada"): "Uttar Kannada",
    ("maharashtra", "ahilyanagar"): "Ahmednagar",
    ("maharashtra", "ahmednagar"): "Ahmednagar",
    ("maharashtra", "ahmadnagar"): "Ahmednagar",
    ("maharashtra", "chhatrapati sambhajinagar"): "Aurangabad",
    ("maharashtra", "aurangabad"): "Aurangabad",
    ("maharashtra", "dharashiv"): "Osmanabad",
    ("maharashtra", "osmanabad"): "Osmanabad",
    ("maharashtra", "mumbai suburban"): "Mumbai",
    ("maharashtra", "mumbai city"): "Mumbai",
    ("maharashtra", "buldhana"): "Buldana",
    ("maharashtra", "raigad"): "Raigad",
    ("maharashtra", "raigarh"): "Raigad",
    ("maharashtra", "gondia"): "Gondiya",
    ("telangana", "rangareddy"): "Ranga Reddy",
    ("telangana", "ranga reddy"): "Ranga Reddy",
    ("telangana", "medchal malkajgiri"): "Medchal-Malkajgiri",
    ("uttar pradesh", "prayagraj"): "Allahabad",
    ("uttar pradesh", "allahabad"): "Allahabad",
    ("uttar pradesh", "ayodhya"): "Faizabad",
    ("uttar pradesh", "faizabad"): "Faizabad",
    ("uttar pradesh", "gautam buddha nagar"): "Gautam Buddha Nagar",
    ("uttar pradesh", "gautam budh nagar"): "Gautam Buddha Nagar",
    ("uttar pradesh", "kanpur nagar"): "Kanpur",
    ("uttar pradesh", "lakhimpur kheri"): "Kheri",
    ("west bengal", "purba bardhaman"): "Bardhaman",
    ("west bengal", "paschim bardhaman"): "Bardhaman",
    ("west bengal", "north 24 parganas"): "North 24 Parganas",
    ("west bengal", "24 parganas north"): "North 24 Parganas",
    ("west bengal", "south 24 parganas"): "South 24 Parganas",
    ("west bengal", "24 parganas south"): "South 24 Parganas",
    ("west bengal", "hooghly"): "Hooghly",
    ("west bengal", "hugli"): "Hooghly",
    ("west bengal", "howrah"): "Howrah",
    ("west bengal", "haora"): "Howrah",
    ("west bengal", "cooch behar"): "Cooch Behar",
    ("west bengal", "koch bihar"): "Cooch Behar",
    ("haryana", "gurugram"): "Gurgaon",
    ("haryana", "gurgaon"): "Gurgaon",
    ("haryana", "nuh"): "Mewat",
    ("haryana", "mewat"): "Mewat",
    ("madhya pradesh", "narmadapuram"): "Hoshangabad",
    ("madhya pradesh", "hoshangabad"): "Hoshangabad",
    ("odisha", "balasore"): "Baleshwar",
    ("odisha", "baleshwar"): "Baleshwar",
    ("kerala", "thiruvananthapuram"): "Thiruvananthapuram",
    ("kerala", "trivandrum"): "Thiruvananthapuram",
    ("kerala", "kozhikode"): "Kozhikode",
    ("kerala", "calicut"): "Kozhikode",
    ("kerala", "thrissur"): "Thrissur",
    ("kerala", "trichur"): "Thrissur",
    ("kerala", "palakkad"): "Palakkad",
    ("kerala", "palghat"): "Palakkad",
    ("kerala", "kollam"): "Kollam",
    ("kerala", "quilon"): "Kollam",
    ("kerala", "alappuzha"): "Alappuzha",
    ("kerala", "alleppey"): "Alappuzha",
}

COMMODITY_ALIASES: dict[str, str] = {
    "tomato": "Tomato",
    "onion": "Onion",
    "potato": "Potato",
    "green chilli": "Green Chilli",
    "green chili": "Green Chilli",
    "green chillies": "Green Chilli",
}

# Suffixes removed only at the end of market names (preserving parenthetical sub-yards)
_TRAILING_MARKET_SUFFIXES = (
    "apmc market",
    "market yard",
    "krishi upaj mandi",
    "apmc",
    "market",
    "mkt",
    "amc",
    "mandi",
    "rbz",
)

_WHITESPACE_RE = re.compile(r"\s+")
_PAREN_SPACE_RE = re.compile(r"\s*\(\s*")
_CLOSE_PAREN_RE = re.compile(r"\s*\)\s*")


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", str(text or "").strip())


def canonicalize_state(raw_state: str) -> str:
    """Maps official renames, abbreviations, and spelling variants to canonical state name."""
    cleaned = _collapse_ws(raw_state)
    key = cleaned.casefold().replace("&", "and")
    key = _collapse_ws(key)
    return STATE_ALIASES.get(key, cleaned.title())


def canonicalize_district(raw_district: str, canonical_state: str) -> str:
    """Maps district renames/typos scoped to canonical state."""
    cleaned = _collapse_ws(raw_district)
    key = (canonical_state.casefold(), cleaned.casefold())
    if key in DISTRICT_ALIASES:
        return DISTRICT_ALIASES[key]
    return cleaned.title()


def canonicalize_commodity(raw_commodity: str) -> str | None:
    """Maps target perishable commodity variants to canonical names, else None."""
    cleaned = _collapse_ws(raw_commodity).casefold()
    return COMMODITY_ALIASES.get(cleaned)


def normalize_market_key(raw_market: str) -> str:
    """Normalizes market string for exact/fuzzy matching while preserving sub-yard tags.

    Examples:
        'Pune APMC'                   -> 'pune'
        'Pune(Hadapsar)'              -> 'pune (hadapsar)'
        'Chandigarh(Grain/Fruit) Apmc'-> 'chandigarh (grain/f&v)'
        'Vadakarapathy Market Market' -> 'vadakarapathy'
    """
    text = _collapse_ws(raw_market).casefold()
    text = text.replace("fruit & veg", "f&v").replace("fruits & veg", "f&v")
    text = text.replace("grain/fruit", "grain/f&v").replace("fruits and vegetables", "f&v")
    text = _PAREN_SPACE_RE.sub(" (", text)
    text = _CLOSE_PAREN_RE.sub(") ", text)
    text = text.strip(" ,;.")
    text = _collapse_ws(text)

    # Strip repeated trailing institutional suffixes (e.g., "Market Market", "APMC")
    changed = True
    while changed and text:
        changed = False
        for sfx in _TRAILING_MARKET_SUFFIXES:
            token = f" {sfx}"
            if text.endswith(token):
                text = text[: -len(token)].strip(" ,;.")
                changed = True
                break
    return text


def make_canonical_market_id(canonical_state: str, canonical_district: str, raw_market: str) -> str:
    """Generates a deterministic, collision-resistant ID from canonical location tuple."""
    norm_key = normalize_market_key(raw_market)
    sig = f"{canonical_state.casefold()}|{canonical_district.casefold()}|{norm_key}"
    digest = hashlib.blake2b(sig.encode("utf-8"), digest_size=8).hexdigest()
    slug = re.sub(r"[^a-z0-9]+", "_", f"{canonical_state[:2]}_{norm_key}")[:28].strip("_")
    return f"mkt_{slug}_{digest}"


def _extract_subyard_tag(norm_market: str) -> str:
    """Returns normalized parenthetical sub-yard qualifier, or '' if main yard."""
    m = re.search(r"\(([^)]+)\)", norm_market)
    return m.group(1).strip() if m else ""


@dataclass(frozen=True)
class MatchDecision:
    """Result of resolving one raw market record against a canonical market catalog."""

    canonical_market_id: str | None
    canonical_market_name: str | None
    method: str  # 'exact_norm' | 'fuzzy_auto' | 'review_required' | 'unmatched'
    score: float
    margin: float
    candidate_ids: tuple[str, ...] = ()


class ScopedMarketResolver:
    """Matches incoming market names against a canonical registry strictly inside (state, district).

    Never silently merges ambiguous sub-yards (requires score >= auto_threshold, matching
    sub-yard tag when present, and margin >= min_margin over the runner-up candidate).
    """

    def __init__(
        self,
        canonical_rows: list[dict],
        *,
        auto_threshold: float = 95.0,
        review_threshold: float = 82.0,
        min_margin: float = 10.0,
    ) -> None:
        self.auto_threshold = float(auto_threshold)
        self.review_threshold = float(review_threshold)
        self.min_margin = float(min_margin)
        self._exact_index: dict[tuple[str, str, str], dict] = {}
        self._by_district: dict[tuple[str, str], list[tuple[str, dict]]] = {}
        self._by_state: dict[str, list[tuple[str, dict]]] = {}

        for row in canonical_rows:
            st = row["canonical_state"]
            dn = row["canonical_district"]
            mk_norm = normalize_market_key(row["canonical_market_name"])
            self._exact_index[(st.casefold(), dn.casefold(), mk_norm)] = row
            self._by_district.setdefault((st.casefold(), dn.casefold()), []).append((mk_norm, row))
            self._by_state.setdefault(st.casefold(), []).append((mk_norm, row))

    def resolve(
        self,
        raw_state: str,
        raw_district: str,
        raw_market: str,
        *,
        allow_state_fallback: bool = False,
    ) -> MatchDecision:
        """Resolves one raw (state, district, market) triple with zero cross-state leakage."""
        st = canonicalize_state(raw_state)
        dn = canonicalize_district(raw_district, st)
        mk_norm = normalize_market_key(raw_market)

        exact = self._exact_index.get((st.casefold(), dn.casefold(), mk_norm))
        if exact is not None:
            return MatchDecision(
                canonical_market_id=exact["canonical_market_id"],
                canonical_market_name=exact["canonical_market_name"],
                method="exact_norm",
                score=100.0,
                margin=100.0,
            )

        pool = self._by_district.get((st.casefold(), dn.casefold()), [])
        if not pool and allow_state_fallback:
            pool = self._by_state.get(st.casefold(), [])
        if not pool:
            return MatchDecision(None, None, "unmatched", 0.0, 0.0)

        choices = [entry[0] for entry in pool]
        hits = process.extract(mk_norm, choices, scorer=fuzz.WRatio, limit=3)
        if not hits:
            return MatchDecision(None, None, "unmatched", 0.0, 0.0)

        _, top_score, top_idx = hits[0]
        second_score = hits[1][1] if len(hits) > 1 else 0.0
        margin = float(top_score - second_score)
        top_norm, top_row = pool[top_idx]

        # Guard: never auto-merge different parenthetical sub-yards (e.g., Hadapsar vs Khadiki)
        in_sub = _extract_subyard_tag(mk_norm)
        cand_sub = _extract_subyard_tag(top_norm)
        subyard_compatible = (in_sub == cand_sub)

        if top_score >= self.auto_threshold and margin >= self.min_margin and subyard_compatible:
            return MatchDecision(
                canonical_market_id=top_row["canonical_market_id"],
                canonical_market_name=top_row["canonical_market_name"],
                method="fuzzy_auto",
                score=float(top_score),
                margin=margin,
            )

        if top_score >= self.review_threshold:
            cand_ids = tuple(pool[h[2]][1]["canonical_market_id"] for h in hits)
            return MatchDecision(
                canonical_market_id=None,
                canonical_market_name=top_row["canonical_market_name"],
                method="review_required",
                score=float(top_score),
                margin=margin,
                candidate_ids=cand_ids,
            )

        return MatchDecision(None, None, "unmatched", float(top_score), margin)
