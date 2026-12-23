"""
File: scripts/test_live_pipeline.py
Role: Unit & Integration Tests for Phase 7 Live Pipeline Sanitization & Resolution
Description: Validates every critical bug guard engineered for Phase 7 using stdlib unittest:
  1. Official rename & typo canonicalization (Keralam, Chattisgarh, NCT of Delhi, Ahilyanagar).
  2. Parenthetical sub-yard non-collision ('Pune' vs 'Pune(Hadapsar)' vs 'Pune(Khadiki)').
  3. Coordinate auto-repair (swapped lat/lon and packed DDMMSS.ss).
  4. Gate 1 'model_price' typo normalization and non-target crop quarantine.
  5. Gate 2 strict date format parsing & future-date rejection (zero dayfirst guessing).
  6. Gate 3 unit conversion (Rs./Kg, Quintals, Kg) & ambiguous unit rejection ('Bags').
  7. Gate 4 physical invariants (negative rejection, min>modal rejection, 0-price masking).
  8. Gate 5 multi-variety split-grain protection (arrival volume NEVER multiplied by varieties)
     and source-rank deduplication.
  9. Gate 6 MAD + CartelAnomalyDetector spatial outlier flagging (flagged, not deleted).
Dependencies: unittest, datetime, src/data/entity_resolution.py, coord_registry.py, sanitizer.py
"""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data.coord_registry import haversine_km, repair_coordinate_pair
from src.data.entity_resolution import (
    ScopedMarketResolver,
    canonicalize_district,
    canonicalize_state,
    make_canonical_market_id,
    normalize_market_key,
)
from src.data.sanitizer import sanitize_batch


class TestEntityResolution(unittest.TestCase):
    def test_state_and_district_renames(self) -> None:
        self.assertEqual(canonicalize_state("Keralam"), "Kerala")
        self.assertEqual(canonicalize_state("Chattisgarh"), "Chhattisgarh")
        self.assertEqual(canonicalize_state("NCT of Delhi"), "Delhi")
        self.assertEqual(canonicalize_district("Chittor", "Andhra Pradesh"), "Chittoor")
        self.assertEqual(canonicalize_district("Ahilyanagar", "Maharashtra"), "Ahmednagar")
        self.assertEqual(canonicalize_district("Banaskanth", "Gujarat"), "Banaskantha")

    def test_subyard_preservation_and_non_collision(self) -> None:
        self.assertEqual(normalize_market_key("Pune APMC"), "pune")
        self.assertEqual(normalize_market_key("Pune(Hadapsar)"), "pune (hadapsar)")
        self.assertEqual(normalize_market_key("Chandigarh(Grain/Fruit) Apmc"), "chandigarh (grain/f&v)")
        self.assertNotEqual(
            make_canonical_market_id("Maharashtra", "Pune", "Pune(Hadapsar)"),
            make_canonical_market_id("Maharashtra", "Pune", "Pune(Khadiki)"),
        )
        canonical_rows = [
            {
                "canonical_market_id": "mkt_pune",
                "canonical_state": "Maharashtra",
                "canonical_district": "Pune",
                "canonical_market_name": "Pune",
            },
            {
                "canonical_market_id": "mkt_pune_hadapsar",
                "canonical_state": "Maharashtra",
                "canonical_district": "Pune",
                "canonical_market_name": "Pune(Hadapsar)",
            },
            {
                "canonical_market_id": "mkt_pune_khadiki",
                "canonical_state": "Maharashtra",
                "canonical_district": "Pune",
                "canonical_market_name": "Pune(Khadiki)",
            },
        ]
        res = ScopedMarketResolver(canonical_rows)
        self.assertEqual(res.resolve("Maharashtra", "Pune", "Pune APMC").canonical_market_id, "mkt_pune")
        self.assertEqual(res.resolve("Maharashtra", "Pune", "Pune(Hadapsar)").canonical_market_id, "mkt_pune_hadapsar")
        # Misspelled sub-yard must NEVER auto-merge onto the wrong sub-yard
        d_sub = res.resolve("Maharashtra", "Pune", "Pune(Hadaspar)")
        self.assertIn(d_sub.method, ("fuzzy_auto", "review_required"))
        self.assertNotEqual(d_sub.canonical_market_id, "mkt_pune_khadiki")


class TestCoordinateRepair(unittest.TestCase):
    def test_swapped_lat_lon(self) -> None:
        r = repair_coordinate_pair(76.107009, 29.587647)
        self.assertTrue(r.repaired)
        self.assertEqual(r.repair_note, "swapped_lat_lon")
        self.assertAlmostEqual(r.lat, 29.587647, places=5)
        self.assertAlmostEqual(r.lon, 76.107009, places=5)

    def test_ddmmss_repair(self) -> None:
        r = repair_coordinate_pair(214404.03, 703620.6)
        self.assertTrue(r.repaired)
        self.assertEqual(r.repair_note, "decoded_ddmmss")
        self.assertAlmostEqual(r.lat, 21.734453, places=4)
        self.assertAlmostEqual(r.lon, 70.605722, places=4)

    def test_partial_ddmmss_repair(self) -> None:
        r = repair_coordinate_pair(24.471361, 750819.3)
        self.assertTrue(r.repaired)
        self.assertAlmostEqual(r.lon, 75.138694, places=4)

    def test_haversine_sanity(self) -> None:
        # Pune to Mumbai ~118-125 km great-circle
        d = haversine_km(18.5204, 73.8567, 19.0760, 72.8777)
        self.assertTrue(110.0 < d < 130.0)


class TestSanitizerSevenGates(unittest.TestCase):
    def test_gates_and_split_grain_isolation(self) -> None:
        today = date(2026, 12, 18)
        raw_prices = [
            # Multi-variety quotes (3 varieties for same market/day/crop)
            {
                "source": "data_gov_in", "date_raw": "17/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Maharashtra", "district_raw": "Ahilyanagar", "market_raw": "Pune APMC",
                "commodity_raw": "Tomato", "variety_raw": "Hybrid", "grade_raw": "FAQ",
                "min_price": 1200, "max_price": 1800, "model_price": 1500,  # typo test!
                "price_unit_raw": "Rs./Quintal",
            },
            {
                "source": "data_gov_in", "date_raw": "17/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Maharashtra", "district_raw": "Ahilyanagar", "market_raw": "Pune APMC",
                "commodity_raw": "Tomato", "variety_raw": "Local", "grade_raw": "FAQ",
                "min_price": 10, "max_price": 16, "modal_price": 13,  # Rs./Kg -> x100!
                "price_unit_raw": "Rs./Kg",
            },
            # Higher-ranked source duplicate for same Hybrid key (ceda=25 beats data_gov_in=20)
            {
                "source": "ceda", "date_raw": "2026-12-17", "date_format": "%Y-%m-%d",
                "state_raw": "Maharashtra", "district_raw": "Ahmednagar", "market_raw": "Pune",
                "commodity_raw": "Tomato", "variety_raw": "Hybrid", "grade_raw": "FAQ",
                "min_price": 1250, "max_price": 1850, "modal_price": 1550,
                "price_unit_raw": "Rs./Quintal",
            },
            # Bad: future date
            {
                "source": "data_gov_in", "date_raw": "19/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Maharashtra", "district_raw": "Pune", "market_raw": "Pune",
                "commodity_raw": "Onion", "min_price": 1000, "max_price": 1500, "modal_price": 1200,
                "price_unit_raw": "Rs./Quintal",
            },
            # Bad: ambiguous date format mismatch (ISO passed when %d/%m/%Y expected)
            {
                "source": "data_gov_in", "date_raw": "2026-12-17", "date_format": "%d/%m/%Y",
                "state_raw": "Maharashtra", "district_raw": "Pune", "market_raw": "Pune",
                "commodity_raw": "Potato", "min_price": 1000, "max_price": 1500, "modal_price": 1200,
                "price_unit_raw": "Rs./Quintal",
            },
            # Bad: min > modal
            {
                "source": "data_gov_in", "date_raw": "17/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Keralam", "district_raw": "Ernakulam", "market_raw": "Broadway",
                "commodity_raw": "Onion", "min_price": 2500, "max_price": 3000, "modal_price": 2000,
                "price_unit_raw": "Rs./Quintal",
            },
            # Flagged (NOT rejected): zero modal price marked price_observed=False
            {
                "source": "data_gov_in", "date_raw": "17/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Chattisgarh", "district_raw": "Raipur", "market_raw": "Raipur",
                "commodity_raw": "Potato", "min_price": 0, "max_price": 0, "modal_price": 0,
                "price_unit_raw": "Rs./Quintal",
            },
            # Bad: non-target crop
            {
                "source": "data_gov_in", "date_raw": "17/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Maharashtra", "district_raw": "Pune", "market_raw": "Pune",
                "commodity_raw": "Cashewnuts", "min_price": 10000, "max_price": 12000, "modal_price": 11000,
                "price_unit_raw": "Rs./Quintal",
            },
        ]
        raw_arrivals = [
            # Exact commodity-level arrival (must stay 1 row = 12.5 MT, NEVER duplicated!)
            {
                "source": "ceda", "date_raw": "2026-12-17", "date_format": "%Y-%m-%d",
                "state_raw": "Maharashtra", "district_raw": "Ahilyanagar", "market_raw": "Pune APMC",
                "commodity_raw": "Tomato", "arrival_qty": 125.0, "arrival_unit_raw": "Quintals",
            },
            # Bad: ambiguous 'Bags' unit must be quarantined
            {
                "source": "ceda", "date_raw": "2026-12-17", "date_format": "%Y-%m-%d",
                "state_raw": "Maharashtra", "district_raw": "Pune", "market_raw": "Manchar",
                "commodity_raw": "Onion", "arrival_qty": 50.0, "arrival_unit_raw": "Bags",
            },
        ]
        batch = sanitize_batch(
            batch_id="test-batch-001",
            source="data_gov_in",
            raw_prices=raw_prices,
            raw_arrivals=raw_arrivals,
            today_ist=today,
        )
        # Hybrid deduped to CEDA (1550) + Local converted Kg->Q (1300) + Zero-price Potato masked = 3 rows
        self.assertEqual(len(batch.prices_df), 3)
        hybrid_row = batch.prices_df[batch.prices_df["variety_norm"] == "hybrid"].iloc[0]
        self.assertEqual(hybrid_row["source"], "ceda")
        self.assertAlmostEqual(hybrid_row["modal_price"], 1550.0)
        local_row = batch.prices_df[batch.prices_df["variety_norm"] == "local"].iloc[0]
        self.assertAlmostEqual(local_row["modal_price"], 1300.0)
        zero_row = batch.prices_df[batch.prices_df["commodity_name"] == "Potato"].iloc[0]
        self.assertFalse(bool(zero_row["price_observed"]))
        self.assertEqual(zero_row["canonical_state"], "Chhattisgarh")

        # Arrivals: strictly 1 clean row (125 Quintals = 12.5 Metric Tonnes)
        self.assertEqual(len(batch.arrivals_df), 1)
        self.assertAlmostEqual(batch.arrivals_df.iloc[0]["arrival_tonnes"], 12.5)
        self.assertEqual(batch.health_report["quarantine_by_rule"]["unknown_arrival_unit"], 1)
        self.assertEqual(batch.health_report["quarantine_by_rule"]["future_date"], 1)
        self.assertEqual(batch.health_report["quarantine_by_rule"]["invalid_date_format"], 1)
        self.assertEqual(batch.health_report["quarantine_by_rule"]["min_gt_modal"], 1)
        self.assertEqual(batch.health_report["quarantine_by_rule"]["non_target_commodity"], 1)

    def test_gate6_spatial_and_mad_outlier_flagging(self) -> None:
        today = date(2026, 12, 18)
        raw_prices = []
        nbrs: dict[str, dict[str, float]] = {}
        ids = [make_canonical_market_id("Maharashtra", "Pune", f"M{i}") for i in range(12)]
        for i in range(12):
            price = 2000.0 if i < 11 else 20000.0  # 10x decimal typo outlier!
            raw_prices.append({
                "source": "data_gov_in", "date_raw": "17/12/2026", "date_format": "%d/%m/%Y",
                "state_raw": "Maharashtra", "district_raw": "Pune", "market_raw": f"M{i}",
                "commodity_raw": "Tomato", "variety_raw": "Hybrid", "grade_raw": "FAQ",
                "min_price": price * 0.9, "max_price": price * 1.1, "modal_price": price,
                "price_unit_raw": "Rs./Quintal",
            })
            nbrs[ids[i]] = {ids[j]: 0.9 for j in range(12) if j != i}

        batch = sanitize_batch(
            batch_id="test-batch-002",
            source="data_gov_in",
            raw_prices=raw_prices,
            raw_arrivals=[],
            neighbor_weights=nbrs,
            today_ist=today,
        )
        # Outlier must be FLAGGED, never deleted
        self.assertEqual(len(batch.prices_df), 12)
        outlier_row = batch.prices_df[batch.prices_df["canonical_market_id"] == ids[11]].iloc[0]
        self.assertEqual(outlier_row["quality_flag"], "spatial_outlier")
        self.assertGreaterEqual(batch.health_report["spatial_outlier_flags"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
