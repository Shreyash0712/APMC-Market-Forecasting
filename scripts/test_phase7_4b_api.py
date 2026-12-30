"""
File: scripts/test_phase7_4b_api.py
Role: Phase 7.4B FastAPI Serving Layer Verification Suite
Description: End-to-end contract, scientific integrity, and latency verification for src/api/
using FastAPI TestClient against the real v3 graph, all 4 ST_GNN v3 PyTorch Eager CPU
checkpoints, serving_priors_v3.json, and live 2026-12-17 Silver panel:
  1. GET / & GET /v1/health/freshness (4 crops, 1,466 polygon-valid nodes, quarantine count)
  2. GET /v1/mandis (filtering, PR-threshold risk badges, simplex probs, calibration modes, refresh latency)
  3. POST /v1/route (Wardrop split sums to 100%, capacity_mode="seasonal_prior", calibration modes)
  4. POST /v1/route adversarial cartel spoof detection + Bayesian exogenous disruption override
  5. POST /v1/route district_centroid short-haul warning + 404/422 error guards
  6. GET /v1/advisory/{market_id} (slot-protected template, GATv2 neighbor attention, temporal saliency, 404 guard)
Exports: data/processed/phase7/api_phase7_4b_verification.json
Dependencies: fastapi, httpx, numpy, src.api.app, src.api.model_store
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.model_store import ModelStore

OUT_REPORT = BASE_DIR / "data" / "processed" / "phase7" / "api_phase7_4b_verification.json"


def main() -> None:
    t_boot = time.perf_counter()
    store = ModelStore(preload=True)
    boot_sec = time.perf_counter() - t_boot
    print(f"[BOOT] ModelStore loaded 4 crops + 1,466-node graph in {boot_sec:.2f}s", flush=True)

    app = create_app(store=store)
    report: dict = {"boot_sec": round(boot_sec, 2), "checks": {}}

    with TestClient(app) as client:
        # 1. Root & Freshness Health
        r_root = client.get("/")
        assert r_root.status_code == 200 and r_root.json()["runtime_backend"] == "pytorch_eager_cpu"

        r_health = client.get("/v1/health/freshness")
        assert r_health.status_code == 200, r_health.text
        h = r_health.json()
        assert h["graph_nodes"] == 1466 and h["graph_edges"] == 23413
        assert h["polygon_validated_nodes"] == 1466
        assert len(h["crops"]) == 4
        assert all(c["volume_observed_ratio"] == 0.0 for c in h["crops"]), "Expected live price-only vol_obs=0!"
        assert all(c["active_markets_latest_day"] > 200 for c in h["crops"])
        print(
            f"[PASS] /v1/health/freshness: status={h['status']}, quarantine={h['quarantine_total_records']}, "
            f"latest={h['crops'][0]['latest_record_date']}",
            flush=True,
        )
        report["checks"]["health"] = {
            "passed": True,
            "status": h["status"],
            "quarantine_total_records": h["quarantine_total_records"],
            "crops": h["crops"],
        }

        # 2. /v1/mandis across all 4 crops + live refresh latency
        mandis_summary = {}
        sample_markets = []
        for crop in ("Tomato", "Onion", "Potato", "Green Chilli"):
            r_m = client.get(f"/v1/mandis?crop={crop}&limit=10&sort_by=crash_risk")
            assert r_m.status_code == 200, r_m.text
            dm = r_m.json()
            assert dm["total_matched"] > 200 and dm["returned"] == 10
            assert dm["runtime_backend"] == "pytorch_eager_cpu"
            for it in dm["items"]:
                psum = it["p_stable"] + it["p_crash"] + it["p_spike"]
                assert abs(psum - 1.0) < 0.005, f"Bad simplex sum {psum}"
                assert it["capacity_mode"] == "seasonal_prior"
                assert it["volume_observed"] is False
                assert it["crash_risk_badge"] in ("Low", "Watch", "High")
            if crop == "Tomato":
                sample_markets = dm["items"]
            mandis_summary[crop] = {
                "total_matched": dm["total_matched"],
                "inference_ms": dm["inference_ms"],
                "top_market": dm["items"][0]["market_name"],
                "top_p_crash": dm["items"][0]["p_crash"],
                "top_badge": dm["items"][0]["crash_risk_badge"],
            }

        # Force refresh latency check (real PyTorch Eager CPU forward pass)
        r_ref = client.get("/v1/mandis?crop=Tomato&refresh=true&limit=5")
        assert r_ref.status_code == 200
        fresh_ms = r_ref.json()["inference_ms"]
        assert fresh_ms < 250.0, f"Tomato refresh latency too high: {fresh_ms} ms"
        # Calibration mode switch check
        r_unc = client.get("/v1/mandis?crop=Tomato&calibration_mode=uncalibrated&limit=1")
        assert r_unc.status_code == 200 and r_unc.json()["calibration_mode"] == "uncalibrated"
        # State filter check
        r_mh = client.get("/v1/mandis?crop=Tomato&state=Maharashtra&limit=10")
        assert r_mh.status_code == 200 and r_mh.json()["total_matched"] >= 5
        mh_items = r_mh.json()["items"]
        print(f"[PASS] /v1/mandis: 4 crops verified, Tomato fresh Eager CPU={fresh_ms:.2f} ms, MH={r_mh.json()['total_matched']}", flush=True)
        report["checks"]["mandis"] = {"passed": True, "fresh_tomato_ms": fresh_ms, "crops": mandis_summary}

        # 3. /v1/route standard live closed-loop routing (seasonal_prior)
        origin_id = mh_items[0]["market_id"]
        dest_ids = [it["market_id"] for it in mh_items[1:5]]
        t_rt = time.perf_counter()
        r_route = client.post(
            "/v1/route",
            json={
                "crop": "Tomato",
                "origins": [{"market_id": origin_id, "volume_tonnes": 100.0}],
                "destinations": [{"market_id": did} for did in dest_ids],
                "adherence_rate": 0.90,
                "calibration_mode": "temp_bias",
                "cvar_weight": 0.35,
            },
        )
        route_http_ms = (time.perf_counter() - t_rt) * 1000.0
        assert r_route.status_code == 200, r_route.text
        rt = r_route.json()
        assert rt["capacity_mode"] == "seasonal_prior"
        assert rt["calibration_mode"] == "temp_bias"
        assert any("seasonal" in w.lower() for w in rt["warnings"])
        pct_sum = sum(a["percentage"] for a in rt["origin_recommendations"][0]["allocations"])
        assert 98.0 <= pct_sum <= 101.0, f"Unexpected allocation pct sum: {pct_sum}"
        assert rt["total_ms"] < 200.0, f"Route total_ms too slow: {rt['total_ms']}"
        print(
            f"[PASS] /v1/route (live seasonal_prior): pct_sum={pct_sum:.1f}%, "
            f"routing_ms={rt['routing_ms']}, http_ms={route_http_ms:.2f}",
            flush=True,
        )

        # 4. /v1/route adversarial cartel spoof + Bayesian exogenous disruption override
        r_adv = client.post(
            "/v1/route",
            json={
                "crop": "Tomato",
                "origins": [{"market_id": origin_id, "volume_tonnes": 60.0}],
                "destinations": [
                    {"market_id": dest_ids[0], "base_price_inr_tonne": 18000.0, "capacity_tonnes": 80.0},
                    {"market_id": dest_ids[1], "base_price_inr_tonne": 18500.0, "capacity_tonnes": 80.0},
                    {"market_id": dest_ids[2], "base_price_inr_tonne": 17900.0, "capacity_tonnes": 80.0},
                    {
                        "market_id": dest_ids[3],
                        "base_price_inr_tonne": 45000.0,  # cartel spoof > 2.4x neighbor median
                        "capacity_tonnes": 80.0,
                        "disruption": {"supply_disruption": 0.90, "road_accessibility": 0.30},
                    },
                ],
                "enable_cartel_defense": True,
                "divergence_threshold": 0.35,
            },
        )
        assert r_adv.status_code == 200, r_adv.text
        adv = r_adv.json()
        spoof_state = adv["destination_market_states"][3]
        assert spoof_state["cartel_flagged"] is True, f"Expected cartel flag on spoof node: {spoof_state}"
        assert spoof_state["sanitized_price_inr_tonne"] < 25000.0
        assert spoof_state["p_spike_posterior"] > spoof_state["p_spike_prior"]
        print(
            f"[PASS] /v1/route (cartel + Bayesian gate): flagged={spoof_state['cartel_flagged']}, "
            f"sanitized={spoof_state['sanitized_price_inr_tonne']}, "
            f"p_spike {spoof_state['p_spike_prior']} -> {spoof_state['p_spike_posterior']}",
            flush=True,
        )

        # 5. Error guards (404 unknown market, 422 duplicate destination) + district_centroid warning
        r_404 = client.post(
            "/v1/route",
            json={
                "crop": "Tomato",
                "origins": [{"market_id": "nonexistent_mandi_xyz", "volume_tonnes": 10.0}],
                "destinations": [{"market_id": dest_ids[0]}, {"market_id": dest_ids[1]}],
            },
        )
        assert r_404.status_code == 404
        r_422 = client.post(
            "/v1/route",
            json={
                "crop": "Tomato",
                "origins": [{"market_id": origin_id, "volume_tonnes": 10.0}],
                "destinations": [{"market_id": dest_ids[0]}, {"market_id": dest_ids[0]}],
            },
        )
        assert r_422.status_code == 422

        centroid_m = next((m for m in store.node_meta if m.get("coord_precision") == "district_centroid"), None)
        centroid_warned = False
        if centroid_m is not None:
            r_c = client.post(
                "/v1/route",
                json={
                    "crop": "Tomato",
                    "origins": [{"market_id": centroid_m["canonical_market_id"], "volume_tonnes": 20.0}],
                    "destinations": [{"market_id": dest_ids[0]}, {"market_id": dest_ids[1]}],
                },
            )
            assert r_c.status_code == 200
            centroid_warned = any("district_centroid" in w for w in r_c.json()["warnings"])
            assert centroid_warned, "Expected district_centroid warning!"
        print(f"[PASS] Error guards (404/422) & district_centroid warning={centroid_warned}", flush=True)

        report["checks"]["route"] = {
            "passed": True,
            "live_routing_ms": rt["routing_ms"],
            "live_http_ms": round(route_http_ms, 2),
            "cartel_flagged": spoof_state["cartel_flagged"],
            "bayesian_spike_shift": [spoof_state["p_spike_prior"], spoof_state["p_spike_posterior"]],
            "centroid_warning_verified": centroid_warned,
        }

        # 6. /v1/advisory/{market_id} (deterministic slot-protected template)
        target_id = sample_markets[0]["market_id"]
        r_adv_get = client.get(f"/v1/advisory/{target_id}?crop=Tomato")
        assert r_adv_get.status_code == 200, r_adv_get.text
        ad = r_adv_get.json()
        assert ad["advisory_source"] == "deterministic_template"
        assert ad["slots"]["market_id"] == target_id
        assert ad["slots"]["capacity_mode"] == "seasonal_prior"
        assert len(ad["top_influential_neighbors"]) >= 1
        assert len(ad["most_salient_days"]) == 3
        assert str(ad["slots"]["p_crash_pct"]) in ad["advisory_text"]
        r_adv_404 = client.get("/v1/advisory/does_not_exist_999?crop=Tomato")
        assert r_adv_404.status_code == 404
        print(
            f"[PASS] /v1/advisory/{target_id}: explain_ms={ad['explain_ms']}, "
            f"top_nbr={ad['top_influential_neighbors'][0]['market_name']}",
            flush=True,
        )
        print(f"       Template: {ad['advisory_text']}", flush=True)
        report["checks"]["advisory"] = {
            "passed": True,
            "explain_ms": ad["explain_ms"],
            "market_id": target_id,
            "advisory_text": ad["advisory_text"],
            "top_neighbor": ad["top_influential_neighbors"][0],
        }

    report["all_passed"] = True
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ALL PASS] Saved {OUT_REPORT.relative_to(BASE_DIR)}", flush=True)


if __name__ == "__main__":
    main()
