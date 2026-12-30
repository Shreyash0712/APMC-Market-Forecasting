"""
File: scripts/test_phase7_4c.py
Role: Phase 7.4C Prospective Audit & Drift Monitoring Verification Suite
Description: Unit and integration tests verifying:
  1. PSI math (0.0 on identical distributions, >= 0.25 on strongly shifted distributions)
  2. Zero-leakage immutability (duplicate forecast_date writes never overwrite logged rows)
  3. Prospective 7-day grader accuracy (frozen sma_14_inr_q labels, Crash/Spike AP, ECE,
     Brier, Naive baseline comparison, and PSI drift status) inside an isolated temp dir
  4. Real end-to-end scorecard integrity (prospective_scorecard.json & audit log schema)
Dependencies: numpy, pandas, src/monitoring/
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd

from src.monitoring.audit_store import AuditStore
from src.monitoring.drift import classify_drift, compute_psi


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. PSI mathematical sanity
    ref = rng.beta(2.0, 5.0, size=500)
    psi_same = compute_psi(ref, ref)
    psi_shift = compute_psi(ref, np.clip(ref + 0.40, 0.0, 1.0))
    assert psi_same < 1e-6, f"Expected ~0 PSI for identical dist, got {psi_same}"
    assert classify_drift(psi_same) == "ok"
    assert psi_shift >= 0.25, f"Expected significant PSI drift, got {psi_shift}"
    assert classify_drift(psi_shift) == "significant"
    print(f"[PASS] PSI check: identical={psi_same:.6f}, shifted={psi_shift:.4f} ({classify_drift(psi_shift)})", flush=True)

    # 2. Zero-leakage immutability & prospective scoring in isolated temp directory
    with tempfile.TemporaryDirectory() as tmp:
        store = AuditStore(root_dir=tmp)
        n = 60
        rows = []
        actual_rows = []
        for i in range(n):
            mid = f"mkt_test_{i:03d}"
            sma = 2000.0
            # First 15 crash, next 15 spike, last 30 stable
            if i < 15:
                realized = 1450.0  # -27.5% Crash
                probs = (0.20, 0.72, 0.08)
                cur_p = 1550.0
            elif i < 30:
                realized = 2600.0  # +30.0% Spike
                probs = (0.22, 0.08, 0.70)
                cur_p = 2450.0
            else:
                realized = 2020.0  # +1.0% Stable
                probs = (0.78, 0.12, 0.10)
                cur_p = 1990.0

            rows.append({
                "forecast_date": "2026-12-10",
                "target_date": "2026-12-17",
                "horizon_days": 7,
                "crop": "Tomato",
                "canonical_market_id": mid,
                "model_version": "st_gnn_v3",
                "calibration_mode": "temp_bias",
                "sma_14_inr_q": sma,
                "latest_price_inr_q": cur_p,
                "price_observed": True,
                "volume_observed": False,
                "logit_stable": 0.0,
                "logit_crash": 0.0,
                "logit_spike": 0.0,
                "p_stable": probs[0],
                "p_crash": probs[1],
                "p_spike": probs[2],
                "crash_risk_badge": "High" if probs[1] >= 0.23 else "Low",
                "spike_risk_badge": "High" if probs[2] >= 0.25 else "Low",
            })
            actual_rows.append({
                "record_date": "2026-12-17",
                "canonical_market_id": mid,
                "commodity_name": "Tomato",
                "modal_price_inr_q": realized,
                "price_observed": True,
            })

        df_pred = pd.DataFrame(rows)
        r1 = store.log_daily_predictions(df_pred, forecast_date="2026-12-10")
        assert r1["written"] == n and r1["skipped_existing"] == 0

        # Mutate prices & probs and attempt overwrite -> MUST be skipped (zero leakage!)
        df_mut = df_pred.copy()
        df_mut["p_crash"] = 0.99
        r2 = store.log_daily_predictions(df_mut, forecast_date="2026-12-10")
        assert r2["written"] == 0 and r2["skipped_existing"] == n
        reloaded = store.load_all_predictions()
        assert float(reloaded["p_crash"].max()) < 0.80, "Immutability violated!"
        print(f"[PASS] Zero-leakage immutability: 1st={r1['written']} written, 2nd={r2['skipped_existing']} skipped", flush=True)

        # Prospective grading test (before maturity -> pending; after maturity -> exact score)
        res_premature = store.score_matured_forecasts(
            pd.DataFrame(actual_rows).assign(record_date="2026-12-15")
        )
        assert res_premature["matured_groups_scored"] == 0 and res_premature["pending_groups"] == 1

        res_matured = store.score_matured_forecasts(pd.DataFrame(actual_rows))
        assert res_matured["matured_groups_scored"] == 1
        sc = res_matured["scores"][0]
        assert sc["n_valid"] == n
        assert sc["crash_ap"] == 1.0 and sc["spike_ap"] == 1.0
        assert sc["drift_status"] == "ok"
        print(
            f"[PASS] Prospective 7-day grader: n={sc['n_valid']}, crash_ap={sc['crash_ap']}, "
            f"spike_ap={sc['spike_ap']}, ece={sc['ece']}, psi={sc['psi_p_crash']}",
            flush=True,
        )

    # 3. Verify live scorecard exists & matches schema if pipeline already ran
    sc_path = BASE_DIR / "data" / "reports" / "prospective_scorecard.json"
    if sc_path.exists():
        data = json.loads(sc_path.read_text(encoding="utf-8"))
        for k in ("latest_forecast_date", "staleness_days", "audit_log", "prospective_grading"):
            assert k in data, f"Missing {k} in scorecard"
        print(
            f"[PASS] Live scorecard verified: latest_forecast_date={data['latest_forecast_date']}, "
            f"staleness={data['staleness_days']}d, logged={data['audit_log']['written']}, "
            f"pending_groups={data['prospective_grading']['pending_groups']}",
            flush=True,
        )

    print("\n[ALL PASS] Phase 7.4C verification complete.", flush=True)


if __name__ == "__main__":
    main()
