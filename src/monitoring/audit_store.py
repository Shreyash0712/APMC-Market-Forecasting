"""
File: src/monitoring/audit_store.py
Role: Phase 7.4C Zero-Leakage Prospective Forecast Audit Log & Auto-Grader
Description: Persists immutable daily ST_GNN v3 predictions into partitioned Parquet files
(and optionally TimescaleDB forecast_audit_log / forecast_audit_scores when reachable),
never overwriting already-logged (forecast_date, crop, canonical_market_id, model_version)
keys. Auto-scores any matured forecast whose target_date = forecast_date + 7 has arrived
in Silver market_prices_daily, comparing strictly against the frozen sma_14_inr_q stored
at issuance time (zero lookahead) and flagging PSI distribution drift.
Dependencies: pandas, numpy, pyarrow, psycopg2 (optional DB), src.monitoring.drift
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.drift import (
    classify_drift,
    compute_prospective_metrics,
    compute_psi,
    compute_regime_labels,
)

DEFAULT_AUDIT_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "phase7" / "audit"


class AuditStore:
    """Immutable Parquet-backed (+ optional TimescaleDB) prospective audit store."""

    def __init__(self, root_dir: Path | str = DEFAULT_AUDIT_ROOT) -> None:
        self.root_dir = Path(root_dir)
        self.pred_dir = self.root_dir / "predictions"
        self.scores_path = self.root_dir / "scores.parquet"
        self.pred_dir.mkdir(parents=True, exist_ok=True)

    def _pred_file(self, forecast_date: str, model_version: str = "st_gnn_v3") -> Path:
        return self.pred_dir / f"forecast_{forecast_date}_{model_version}.parquet"

    def log_daily_predictions(
        self,
        records_df: pd.DataFrame,
        *,
        forecast_date: str,
        model_version: str = "st_gnn_v3",
        db_url: str | None = None,
    ) -> dict:
        """
        Writes immutable daily prediction records. If the partition already exists, preserves
        all previously logged (crop, canonical_market_id) rows (ON CONFLICT DO NOTHING).
        """
        if records_df.empty:
            return {"written": 0, "skipped_existing": 0, "path": None}

        out_path = self._pred_file(forecast_date, model_version)
        incoming = records_df.copy()
        incoming["logged_at"] = datetime.now(timezone.utc).isoformat()
        key_cols = ["forecast_date", "crop", "canonical_market_id", "model_version"]

        if out_path.exists():
            existing = pd.read_parquet(out_path)
            existing_keys = set(existing[key_cols].itertuples(index=False, name=None))
            keep_mask = [k not in existing_keys for k in incoming[key_cols].itertuples(index=False, name=None)]
            new_rows = incoming.loc[keep_mask].copy()
            if new_rows.empty:
                return {"written": 0, "skipped_existing": int(len(incoming)), "path": str(out_path)}
            combined = pd.concat([existing, new_rows], ignore_index=True)
            combined.to_parquet(out_path, index=False)
            written = int(len(new_rows))
            skipped = int(len(incoming) - written)
        else:
            new_rows = incoming
            incoming.to_parquet(out_path, index=False)
            written = int(len(incoming))
            skipped = 0

        if db_url and written > 0:
            self._insert_predictions_db(new_rows, db_url)

        return {"written": written, "skipped_existing": skipped, "path": str(out_path)}

    def _insert_predictions_db(self, df: pd.DataFrame, db_url: str) -> None:
        import psycopg2
        import psycopg2.extras

        rows = [
            (
                r.forecast_date, r.target_date, int(r.horizon_days), r.crop,
                r.canonical_market_id, r.model_version, r.calibration_mode,
                None if pd.isna(r.sma_14_inr_q) else float(r.sma_14_inr_q),
                None if pd.isna(r.latest_price_inr_q) else float(r.latest_price_inr_q),
                bool(r.price_observed), bool(r.volume_observed),
                float(r.logit_stable), float(r.logit_crash), float(r.logit_spike),
                float(r.p_stable), float(r.p_crash), float(r.p_spike),
                r.crash_risk_badge, r.spike_risk_badge,
            )
            for r in df.itertuples(index=False)
        ]
        with psycopg2.connect(db_url, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO forecast_audit_log (
                        forecast_date, target_date, horizon_days, crop,
                        canonical_market_id, model_version, calibration_mode,
                        sma_14_inr_q, latest_price_inr_q, price_observed, volume_observed,
                        logit_stable, logit_crash, logit_spike,
                        p_stable, p_crash, p_spike, crash_risk_badge, spike_risk_badge
                    ) VALUES %s
                    ON CONFLICT (forecast_date, crop, canonical_market_id, model_version) DO NOTHING;
                    """,
                    rows,
                    page_size=1000,
                )

    def load_all_predictions(self) -> pd.DataFrame:
        files = sorted(self.pred_dir.glob("forecast_*.parquet"))
        if not files:
            return pd.DataFrame()
        return pd.concat([pd.read_parquet(fp) for fp in files], ignore_index=True)

    def score_matured_forecasts(
        self,
        actuals_df: pd.DataFrame,
        *,
        reference_p_crash_by_crop: dict[str, np.ndarray] | None = None,
        db_url: str | None = None,
    ) -> dict:
        """
        Scores every logged (forecast_date, crop, model_version) whose target_date has
        arrived in actuals_df (columns: record_date, canonical_market_id, commodity_name,
        modal_price_inr_q, price_observed).
        """
        preds_all = self.load_all_predictions()
        if preds_all.empty or actuals_df.empty:
            return {"matured_groups_scored": 0, "pending_groups": int(len(preds_all.groupby(["forecast_date", "crop", "model_version"]))) if not preds_all.empty else 0, "scores": []}

        act = actuals_df[actuals_df["price_observed"] & (actuals_df["modal_price_inr_q"] > 0)].copy()
        act["record_date"] = pd.to_datetime(act["record_date"]).dt.strftime("%Y-%m-%d")
        act_agg = (
            act.groupby(["record_date", "canonical_market_id", "commodity_name"], as_index=False)["modal_price_inr_q"]
            .median()
            .rename(columns={"record_date": "target_date", "commodity_name": "crop", "modal_price_inr_q": "realized_price_inr_q"})
        )
        max_actual_date = str(act_agg["target_date"].max()) if not act_agg.empty else ""

        scored_rows: list[dict] = []
        pending_groups = 0
        now_iso = datetime.now(timezone.utc).isoformat()

        for (f_date, crop, m_ver), grp in preds_all.groupby(["forecast_date", "crop", "model_version"]):
            t_date = str(grp["target_date"].iloc[0])
            if not max_actual_date or t_date > max_actual_date:
                pending_groups += 1
                continue

            merged = grp.merge(act_agg, on=["target_date", "crop", "canonical_market_id"], how="inner")
            merged = merged[
                merged["sma_14_inr_q"].notna()
                & (merged["sma_14_inr_q"] > 0)
                & merged["realized_price_inr_q"].notna()
                & (merged["realized_price_inr_q"] > 0)
            ].copy()
            if merged.empty:
                pending_groups += 1
                continue

            y_true = compute_regime_labels(
                merged["realized_price_inr_q"].to_numpy(dtype=np.float64),
                merged["sma_14_inr_q"].to_numpy(dtype=np.float64),
            )
            probs = merged[["p_stable", "p_crash", "p_spike"]].to_numpy(dtype=np.float64)

            # Persistence / 7-day seasonal naive baseline: soft indicator using frozen issuance deviation
            naive_probs = None
            if "latest_price_inr_q" in merged.columns:
                lp = merged["latest_price_inr_q"].fillna(merged["sma_14_inr_q"]).to_numpy(dtype=np.float64)
                sma = merged["sma_14_inr_q"].to_numpy(dtype=np.float64)
                cur_rel = (lp - sma) / sma
                # Soft probability ranking consistent with current local deviation
                np_raw = np.zeros((len(lp), 3), dtype=np.float64)
                np_raw[:, 0] = 0.60
                np_raw[cur_rel <= -0.20] = [0.20, 0.75, 0.05]
                np_raw[cur_rel >= 0.20] = [0.20, 0.05, 0.75]
                mid = (cur_rel > -0.20) & (cur_rel < 0.20)
                np_raw[mid, 1] = np.clip(0.20 - 0.8 * cur_rel[mid], 0.05, 0.45)
                np_raw[mid, 2] = np.clip(0.20 + 0.8 * cur_rel[mid], 0.05, 0.45)
                np_raw[mid, 0] = np.maximum(0.05, 1.0 - np_raw[mid, 1] - np_raw[mid, 2])
                naive_probs = np_raw / np_raw.sum(axis=1, keepdims=True)

            metrics = compute_prospective_metrics(y_true, probs, naive_probs=naive_probs)

            ref_arr = (reference_p_crash_by_crop or {}).get(str(crop))
            if ref_arr is not None and len(ref_arr) >= 20:
                psi_val = compute_psi(ref_arr, probs[:, 1])
            else:
                # Baseline against the earliest logged forecast distribution for the same crop
                earliest_f = str(preds_all[preds_all["crop"] == crop]["forecast_date"].min())
                base_probs = preds_all[(preds_all["crop"] == crop) & (preds_all["forecast_date"] == earliest_f)]["p_crash"].to_numpy(dtype=np.float64)
                psi_val = compute_psi(base_probs, probs[:, 1]) if earliest_f != str(f_date) else 0.0

            row = {
                "forecast_date": str(f_date),
                "target_date": t_date,
                "crop": str(crop),
                "model_version": str(m_ver),
                **metrics,
                "psi_p_crash": round(float(psi_val), 4),
                "drift_status": classify_drift(float(psi_val)),
                "scored_at": now_iso,
            }
            scored_rows.append(row)

        if scored_rows:
            scores_df = pd.DataFrame(scored_rows).sort_values(["forecast_date", "crop"]).reset_index(drop=True)
            scores_df.to_parquet(self.scores_path, index=False)
            if db_url:
                self._upsert_scores_db(scores_df, db_url)

        return {
            "matured_groups_scored": len(scored_rows),
            "pending_groups": pending_groups,
            "max_actual_date": max_actual_date,
            "scores": scored_rows,
        }

    def _upsert_scores_db(self, df: pd.DataFrame, db_url: str) -> None:
        import psycopg2
        import psycopg2.extras

        rows = [
            (
                r.forecast_date, r.target_date, r.crop, r.model_version, int(r.n_valid),
                r.crash_base_rate, r.spike_base_rate, r.crash_ap, r.spike_ap,
                r.naive_crash_ap, r.naive_spike_ap, r.ece, r.crash_ece,
                r.brier_score, r.macro_f1, r.psi_p_crash, r.drift_status,
            )
            for r in df.itertuples(index=False)
        ]
        with psycopg2.connect(db_url, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO forecast_audit_scores (
                        forecast_date, target_date, crop, model_version, n_valid,
                        crash_base_rate, spike_base_rate, crash_ap, spike_ap,
                        naive_crash_ap, naive_spike_ap, ece, crash_ece,
                        brier_score, macro_f1, psi_p_crash, drift_status
                    ) VALUES %s
                    ON CONFLICT (forecast_date, crop, model_version) DO UPDATE SET
                        n_valid = EXCLUDED.n_valid,
                        crash_ap = EXCLUDED.crash_ap,
                        spike_ap = EXCLUDED.spike_ap,
                        ece = EXCLUDED.ece,
                        crash_ece = EXCLUDED.crash_ece,
                        brier_score = EXCLUDED.brier_score,
                        macro_f1 = EXCLUDED.macro_f1,
                        psi_p_crash = EXCLUDED.psi_p_crash,
                        drift_status = EXCLUDED.drift_status,
                        scored_at = NOW();
                    """,
                    rows,
                    page_size=500,
                )
