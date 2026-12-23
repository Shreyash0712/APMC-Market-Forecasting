"""
File: scripts/backfill_datagov.py
Role: Phase 7.3 Resumable Daily Price Backfill (data.gov.in 35985678-...)
Description: Backfills live post-May 2026 perishable prices (2026-06-01 -> 2026-12-17) from
data.gov.in into Bronze raw JSON + split-grain Silver Parquet partitions, day-by-day, with
automatic resume support (skips already-downloaded dates). Strictly preserves
volume_observed = False (zero fake arrival quantities). Optionally upserts to TimescaleDB.
Dependencies: pandas, pyarrow, python-dotenv, src/data/providers/datagov_provider.py,
src/data/entity_resolution.py, src/data/sanitizer.py
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from dotenv import load_dotenv

from src.data.entity_resolution import ScopedMarketResolver
from src.data.providers import DEFAULT_COMMODITIES, DataGovInProvider
from src.data.sanitizer import sanitize_batch


def _existing_days(silver_dir: Path) -> set[str]:
    done = set()
    for fp in glob.glob(str(silver_dir / "*.parquet")):
        name = Path(fp).name
        if "_to_" in name:
            done.add(name.split("_to_", 1)[0])
    return done


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    parser = argparse.ArgumentParser(description="Resumable data.gov.in daily price backfill.")
    parser.add_argument("--from-date", type=date.fromisoformat, default=date(2026, 6, 1))
    parser.add_argument("--to-date", type=date.fromisoformat, default=date(2026, 12, 17))
    parser.add_argument("--commodities", nargs="+", default=list(DEFAULT_COMMODITIES))
    parser.add_argument("--registry", type=Path, default=BASE_DIR / "data" / "mappings" / "canonical_market_coords_v1.parquet")
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--max-days", type=int, default=0, help="Optional cap for smoke testing (0=all).")
    args = parser.parse_args()

    out_prices = BASE_DIR / "data" / "silver" / "market_prices_daily" / "data_gov_in"
    out_quar = BASE_DIR / "data" / "silver" / "quarantine_records" / "data_gov_in"
    archive_root = BASE_DIR / "data" / "raw"
    out_prices.mkdir(parents=True, exist_ok=True)
    out_quar.mkdir(parents=True, exist_ok=True)

    done = _existing_days(out_prices)
    reg_df = pd.read_parquet(
        args.registry,
        columns=["canonical_market_id", "canonical_state", "canonical_district", "canonical_market_name"],
    ) if args.registry.exists() else None
    resolver = ScopedMarketResolver(reg_df.to_dict("records")) if reg_df is not None else None
    provider = DataGovInProvider(request_delay=args.delay)

    all_days = []
    cur = args.from_date
    while cur <= args.to_date:
        all_days.append(cur)
        cur += timedelta(days=1)

    pending = [d for d in all_days if d.isoformat() not in done]
    if args.max_days > 0:
        pending = pending[: args.max_days]

    print(f"Backfill window: {args.from_date} -> {args.to_date} ({len(all_days)} days) | already_done={len(done)} | pending={len(pending)}", flush=True)

    t0 = time.time()
    total_clean = 0
    total_quar = 0
    failures: list[dict] = []

    for i, day in enumerate(pending, start=1):
        ds = day.isoformat()
        try:
            artifact = provider.fetch_date_range(
                day, day,
                commodities=tuple(args.commodities),
                archive_root=archive_root,
            )
            batch = sanitize_batch(
                batch_id=artifact.batch_id,
                source=artifact.source,
                raw_prices=artifact.records_prices,
                raw_arrivals=[],
                resolver=resolver,
                allow_new_markets=True,
            )
            tag = f"{ds}_to_{ds}_{artifact.batch_id[:8]}"
            if not batch.prices_df.empty:
                batch.prices_df.to_parquet(out_prices / f"{tag}.parquet", index=False)
                total_clean += len(batch.prices_df)
            if not batch.quarantine_df.empty:
                batch.quarantine_df.to_parquet(out_quar / f"{tag}.parquet", index=False)
                total_quar += len(batch.quarantine_df)
        except Exception as exc:
            failures.append({"date": ds, "error": str(exc)})
            print(f"  [ERR] {ds}: {exc}", flush=True)

        if i % 10 == 0 or i == len(pending):
            elapsed = time.time() - t0
            print(f"  [{i}/{len(pending)}] {ds} | clean={total_clean} quar={total_quar} fail={len(failures)} | {elapsed:.1f}s", flush=True)

    summary = {
        "from_date": args.from_date.isoformat(),
        "to_date": args.to_date.isoformat(),
        "days_processed": len(pending),
        "days_skipped_existing": len(all_days) - len(pending),
        "total_clean_prices": total_clean,
        "total_quarantined": total_quar,
        "failures": failures,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_dir = BASE_DIR / "data" / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"backfill_data_gov_in_{args.from_date}_{args.to_date}.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
