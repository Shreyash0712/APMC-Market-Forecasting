<!--
File: docs/PHASE_7_LIVE_DATA_AND_FARMER_PORTAL_PLAN.md
Role: Serialized Forward Engineering Roadmap (Phases 7–8)
Description: Records the empirical audit of PyPI package agmarknet==0.2.2 and the live
AGMARKNET 2.0 REST API (2026-12-19), defines the sanctioned multi-source ingestion and
7-stage sanitization/quarantine pipeline (Phase 7), and outlines the future accessible,
voice-first, 22-language farmer portal (Phase 8). Preserves docs/PLAN.md and Phases 1–6.
Dependencies: db_init/02_schema.sql, db_init/03_constraints_and_cagg.sql, scripts/build_graph.py,
src/data/apmc_dataset.py, data/processed/st_gnn_v2_meta.json, docs/KNOWLEDGE_CHART.md
-->

# Phase 7–8 Engineering Roadmap: Live Data Pipeline, Sanitization & Accessible Farmer Portal

> **Context:** Phases **1–6 (6A–6E)** are complete and verified on the static `217`-day (`2025-10-27` → `2026-05-31`) dataset in `IDP_APMC_NEW/filtered_perishables.csv` (`481,123` rows across Tomato, Onion, Potato, Green Chilli; `1,054` canonical nodes in `market_spatial_graph_v2.pt`).
> **Core Gap:** No automated live feed currently bridges `2026-06-01` → present (`2026-12-18`, a `6.5`-month staleness gap) or unlocks multi-year Kharif/Rabi training. Note that `Kaggle_2001-2026_Dataset/2026.csv` only spans `2025-12-30` → `2026-04-21` and lacks `arrival_quantity`.

---

## 1. Empirical Audit: Can We Use PyPI `agmarknet==0.2.2`?

**Verdict: NO — do NOT use `agmarknet==0.2.2` in production ingestion.**

We inspected the published wheel (`agmarknet-0.2.2-py3-none-any.whl`, uploaded `2026-07-14`, MIT, author Manojkumar Patil) and probed the exact backend endpoints it calls on `2026-12-19 IST`.

### 1.1 Hard Blockers (Showstoppers)
1. **Live API is CAPTCHA/Token-Gated:** `agmarknet` posts to `https://api.agmarknet.gov.in/v1/daily-price-arrival/report`. Every live query tested (`2026-12-16..18` `both`, explicit district/market `both`, `2025-10-27..11-06` `both`/`price`/`arrival`, and `2021-01-01..05` `price`/`arrival`) returned:
   ```json
   HTTP 400 {"detail":"Captcha key and captcha value are required.","code":"TOKEN_OR_CAPTCHA_REQUIRED"}
   ```
   The package has **zero** support for official bearer tokens or CAPTCHA flows. (We must **never** bypass or solve CAPTCHAs — only sanctioned token/API pathways are allowed.)
2. **Upstream Repo is Dead:** The homepage listed on PyPI (`https://github.com/agmarknet/agmarknet`) currently returns **HTTP 404 Not Found**, meaning zero upstream fixes or security patches.
3. **Only `/filters` Remains Open:** `GET https://api.agmarknet.gov.in/v1/daily-price-arrival/filters` still returns `HTTP 200` (`0.37 s`, `526,764` bytes), revealing authoritative IDs and date bounds (`both`: `2025-11-07` → `2026-12-18`; `price`/`arrival`: `2021-01-01` → `2026-12-18`, 1-year max query window).

### 1.2 Architectural & Data-Integrity Defects Found in `agmarknet==0.2.2` Source
Even if DMI later grants an official token, the wrapper itself has **8 concrete flaws** unsuitable for `ST_GNN v2` + `market_arrivals`:

| # | Defect (Exact Module) | Impact on Our Pipeline |
| :--- | :--- | :--- |
| 1 | **Multi-Variety Arrival Double-Counting** (`client.py:438-537`) | API `note_data` confirms `arrival_qty` is **commodity-level**, while prices are **variety-level**. `_merge_price_and_arrival()` left-joins commodity `arrival_qty` onto every variety row. Our `daily_mandi_commodity_agg` (`db_init/03_constraints_and_cagg.sql:24`) runs `SUM(arrival_quantity)` — silently 2x–5x inflating volumes, breaking capacity `C_j` and Frank-Wolfe routing! |
| 2 | **Schema Mismatch (`model_price` typo)** (`client.py:463`) | Returns `model_price` instead of `modal_price`, plus `cmdt_name`/`market_name`/`arrival_qty` instead of our canonical column names. |
| 3 | **Missing Coordinates** (`/filters` & `/report`) | `market_data` keys are strictly `['id', 'mkt_name', 'state_id', 'district_id']` — zero `latitude`/`longitude`. Breaks PostGIS `geom` and Haversine graph construction without an external geocoded master table. |
| 4 | **Stale Bundled `filters.json`** (`client.py:247`) | Static July 2026 snapshot has already drifted vs live Dec 2026: districts `+11` (`740`→`751`), markets `+2` (`4178`→`4180`), commodities `+5` (`604`→`609`), varieties `+2` (`2152`→`2154`). |
| 5 | **Dangerous Date Coercion** (`historical.py:843-847`) | Hardcodes `pd.to_datetime(..., errors="coerce", dayfirst=True)` — risks silent `NaT` drops or DD/MM transposition on ISO date strings. |
| 6 | **Naive Deduplication** (`historical.py:831`) | `drop_duplicates(ignore_index=True)` across all columns leaves conflicting revisions of the same natural key. |
| 7 | **Silent Error Swallowing** (`client.py:409-436`) | Converts HTTP `404` into an empty `DataFrame` with no telemetry, masking upstream route/schema breakages as "zero arrivals". |
| 8 | **Unscoped Fuzzy Lookup & Heavy Retry Defaults** (`lookup.py:1142`, `session.py:48-55`) | `SequenceMatcher` (`cutoff=0.72`) can misbind collisions; `max_retries=10, backoff_factor=3` stalls pipelines, while spoofing `Chrome/149` + `Origin`/`Referer` headers violates clean API hygiene. |

---

## 2. Recommended Multi-Source Data Acquisition Strategy

Instead of depending on a fragile unofficial wrapper, build a **provider-agnostic ingestion interface** (`src/data/providers/`) backed by sanctioned, CAPTCHA-free sources:

| Priority | Source | Endpoint / Access | Prices | Arrivals | Status (Verified 2026-12-19) | Role in Pipeline |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **P0 (Fresh Live 2026 Feed)** | **data.gov.in OGD API** | `9ef84268-d588-465a-a308-a864a43d0070` (Current Daily) & `35985678-0d79-46b4-9ed6-6f13308a1d24` (Variety-wise) | Yes | Partial / verify | Live (`HTTP 400 Authorization missing`, pending `DATA_GOV_IN_API_KEY`) | **Primary candidate for `2026-06-01` → today** (verify arrival-qty presence & freshness once key is added). |
| **P0 (Multi-Year Backfill, Historical Only)** | **CEDA Ashoka API** | `https://api.ceda.ashoka.edu.in/v1/agmarknet/{prices,quantities,markets,geographies,commodities}` | Yes | **Yes** | **Verified `HTTP 200` (`CEDA_API_KEY` set)** — covers **`2005` → `2025-10-30`** (`len=0` from `2025-11-01` onward!) | Clean split-grain historical backfill (no 2026 live data; stalled at Agmarknet 2.0 cutover!). Note: must pass `district_id` for market-level rows (state-only returns averages) and no lat/lon returned. |
| **Local Archive (Coordinates + Bridge)** | **`IDP_APMC_OLD` + `IDP_APMC_NEW`** | On disk (`3.48 GB` → `2025-10-26`, `5,679` markets; `82 MB` `2025-10-27` → `2026-05-31`, `3,231` markets) | Yes | **Yes** (`Tonnes` / `MT`) | Verified on disk (codebooks confirm Agmarknet 1.0 → 2.0 handoff) | **Only sources with `latitude`/`longitude`**; essential coordinate master + `2025-10-27` → `2026-05-31` bridge! |
| **P1 (Optional Authoritative)** | **DMI / Agmarknet 2.0 Official Token** | Contact DMI/NIC to request authorized API token for `TOKEN_OR_CAPTCHA_REQUIRED` | Yes | Yes | Blocked without official token | Drop-in `AgmarknetTokenProvider` if approved; never bypass CAPTCHA. |
| **P2 (Regional Fill)** | **State Mandi Boards & Weather/News** | MSAMB (MH), Krishi Maratavahini (KA), eNAM portals (where ToS allows) + IMD weather API + existing Tavily | Varies | Varies | Secondary | High-frequency state gap-filling and exogenous flood/strike signals for `BayesianExogenousGate`. |

> [!CAUTION]
> **Critical Modeling Warning (`ST_GNN v2` Input Integrity):** `st_gnn_v2_meta.json` consumes 3 channels: normalized `log(1+price)`, `log(1+volume)`, and `is_observed`. Feeding price-only rows from `data.gov.in` with `arrival_quantity = 0` will **poison** `log(1+volume)` and make normal mandis look like zero-supply shocks. Keep separate observation flags (`price_observed`, `volume_observed`) and impute/mask missing arrivals explicitly.

---

## 3. Seven-Stage Sanitization, Entity Resolution & Storage Architecture

### 3.1 Medallion Schema Evolution (Serialize via `db_init/04_live_pipeline_schema.sql`)
Do **not** modify `01–03_*.sql` or destroy historical `market_arrivals`. Add serialized migration `db_init/04_live_pipeline_schema.sql`:

1. **Bronze (`raw_ingest_batches` + immutable Parquet archive):** Store raw JSON/CSV payloads under `data/raw/{source}/{YYYY-MM-DD}/` with SHA-256 checksum, HTTP status, fetch timestamp, and API schema version for replayability and audit.
2. **Silver Split-Grain Fact Tables** (fixes the variety vs. commodity double-counting bug permanently!):
   - `market_prices_daily`: grain `(record_date, canonical_market_id, commodity_id, variety_norm, grade_norm, source)` → `min_price`, `max_price`, `modal_price`, `price_unit_raw`, `price_inr_per_quintal`.
   - `market_arrivals_daily`: grain `(record_date, canonical_market_id, commodity_id, source)` → `arrival_qty_raw`, `arrival_unit_raw`, `arrival_tonnes`, `volume_observed`.
   - `canonical_markets`: `canonical_market_id`, `canonical_state`, `canonical_district`, `canonical_market_name`, `lat`, `lon`, `geom`, `source_aliases` (JSONB), `geo_source` (`idp_csv` | `nominatim_verified` | `manual`), `apmc_fee_rate`.
   - `quarantine_records`: rejected rows with `batch_id`, `rule_code`, `raw_payload`, `detected_at` — **never silently drop**.
3. **Gold Views:** Replace `SUM(arrival_quantity)` across variety rows with a `LEFT JOIN` of `market_prices_daily` aggregates (volume-agnostic median/mean modal price) and `market_arrivals_daily` (exact commodity-level tonnes), feeding `apmc_dataset.py` v3 and `GameTheoreticRouter`.

### 3.2 Empirical Entity Resolution Findings (Local CSV vs. Live `/filters`)
Testing our `1,064` geo-tagged local markets against live Agmarknet 2.0 `/filters` revealed only:
- **Exact `(state, district, market)` match:** `628 / 1,064` (**59.0%**)
- **Suffix-normalized (`APMC` / `Market` / `Mkt`) match:** `650 / 1,064` (**61.1%**)

Root causes observed in the `414` unmatched markets (top states: Kerala `102`, Maharashtra `84`, Uttar Pradesh `69`, West Bengal `20`, Haryana `17`, Tamil Nadu `17`):
- **State renames / typos:** Live uses `Keralam` (vs `Kerala`), `NCT of Delhi` (vs `Delhi`), `Chattisgarh` (spelling typo vs `Chhattisgarh`), `Andaman and Nicobar`, `Jammu and Kashmir`.
- **District renames & spelling drift:** e.g. `Chittoor` vs `Chittor`, `Banas Kantha` vs `Banaskanth`, Maharashtra district renames (`Ahmednagar`→`Ahilyanagar`, `Aurangabad`→`Chhatrapati Sambhajinagar`, `Osmanabad`→`Dharashiv`).
- **Parenthetical / abbreviation drift:** e.g. `Chandigarh(Grain/Fruit) Apmc` vs `Chandigarh (Grain/F&V) APMC`.

**Required Resolution Strategy:** Build a versioned `data/mappings/canonical_market_aliases_v1.json` (deterministic state/district alias map + token-normalized market key preserving parenthetical sub-yards + intra-district `rapidfuzz` queue with `top1 - top2 >= 10` margin guard and **no silent auto-binding** below `0.95`).

### 3.2b Master Coordinate Hygiene Audit & 6-Tier Geocoding Waterfall
Empirical scan (`2026-12-19`) across local archives proved **why blind coordinate merging fails**:
- **`IDP_APMC_NEW/filtered_perishables.csv` (`1,466` markets):** `1,054` valid (`1,043` distinct 4dp coords; `11` legit co-located pairs; `0` drift), `402` null, and `10` recoverable out-of-bounds (`Narwana`, `Safidon`, `Cheeka` **swapped `(lat, lon)`**; `Jetpur(Dist.Rajkot)`, `Manasa` **packed `DDMMSS.ss`**).
- **`IDP_APMC_OLD` (`4,272` unique geocoded markets; actual column `arrivals_tonnes`, not `arrival_quantity`):** `0` out-of-bounds and rescues **`134 / 412`** missing `IDP_APMC_NEW` markets via exact-name match alone — **HOWEVER**, it contains **`237` duplicate-coord clusters** (up to **`64` markets** sharing `(26.1332, 87.4582)`, plus clusters of `13` at `(10.4408, 76.2744)`, `11` at `(19.0951, 74.7477)`, `11` at `(19.6569, 78.5518)`, and `9` at `(10.7732, 76.6618)`).
- **Rule:** Cluster size `>= 3` in `IDP_APMC_OLD` is tagged `unverified_cluster` (NOT trusted as yard GPS!) and routed through the waterfall: **Tier 0** (`IDP_APMC_NEW` + non-clustered `IDP_APMC_OLD` + logged swap/DMS repair) → **Tier 1** (OSM `Overpass`/`Nominatim` POI inside district `viewbox`) → **Tier 2** (town/tehsil geocoding) → **Tier 3** (secondary cross-check `Photon`/`Mappls`/Google) → **Tier 4** (`datameet/maps` district centroid, quarantined from `< 25 km` arbitrage) → **Tier 5** (one-time human pin review). Enforce 5 gates: India bounds, `shapely` State-polygon + `20 km` District-buffer containment, `≤ 15 km` cross-source consensus, cross-district collision guard, and permanent immutable cache in `canonical_markets`.

### 3.3 Seven Sanitization Gates (Vectorized + Quarantine)
1. **Schema & Field Contract Gate (Pydantic / Pandera):** Normalize `model_price` → `modal_price`; reject missing required keys or unexpected enum shifts; fail loudly on 0-row / schema-drift anomalies (alert instead of swallowing `404`).
2. **Strict Date & Timezone Gate:** Parse explicitly per source format (`%Y-%m-%d` ISO or `%d-%m-%Y` where declared — never mixed `dayfirst=True` guessing); convert to `IST`; quarantine future dates (`> today_ist`) and stale unexpected backfills.
3. **Unit Standardization Gate:** Map all price units to **`INR / Quintal`** (`Rs./Kg × 100`, `Rs./Tonne ÷ 10`, quarantine unknown like `Rs./100 Nos`) and arrivals to **`Metric Tonnes`** (`Quintals ÷ 10`, `Kg ÷ 1000`, quarantine ambiguous `Bags`). Note: `filtered_perishables.csv` is 100% `Rs./Quintal` and `Metric Tonnes` today, so live unit drift is a silent killer.
4. **Domain & Physical Invariant Gate:** Reject `price < 0`, `arrival_qty < 0`, `min_price > modal_price` or `modal_price > max_price` (flag/quarantine `> 1%` tolerance violations; separate `modal_price == 0` as unobserved, never a real Crash!), and `max_price / min_price > 20x` typo spikes (e.g., decimal-point shifts).
5. **Cross-Source & Temporal Deduplication Gate:** Enforce natural-key upsert (`ON CONFLICT DO UPDATE` only when incoming revision timestamp or source reliability rank dominates — e.g. `DMI_official > CEDA > data.gov.in > state_scraper`). Keep commodity-level `arrival_qty` isolated from variety rows.
6. **Robust Statistical & Byzantine Spatial Check:** Reuse `CartelAnomalyDetector` (`src/routing/adversarial_defense.py`, 50% breakdown point weighted median) plus rolling MAD z-score (`|z| > 6`) to **flag** (not silently erase!) genuine shocks vs data-entry typos (e.g. `₹20,000/q` instead of `₹2,000/q`); cross-verify extremes against `NewsRetriever` (Tavily) before routing!
7. **Freshness, Completeness & Drift SLA Gate:** Track per-state reporting coverage, `volume_observed` ratio, schema drift, and source lag. Trigger retraining alerts only after validated distribution shift (`PSI` / `ECE` drift against `st_gnn_v2_meta.json`).

---

## 4. Phased Technical Execution Plan (Before Building Farmer UI)

### Phase 7.0 — API Keys & Source Feasibility Check *(DONE — 2026-12-19)*
- Both `DATA_GOV_IN_API_KEY` and `CEDA_API_KEY` verified live in `.env` (documented in `.env.example`).
- **`data.gov.in` `35985678-0d79-46b4-9ed6-6f13308a1d24`:** **`83,790,083` rows live through `2026-12-17`** (`2,398` perishable quotes/day across 27 states; **price-only, no `arrival_quantity`**). `9ef84268-...` returned `total: 0` overnight during refresh.
- **`CEDA` API:** split-grain prices + arrivals verified **`2005-01` → `2025-10-30`** (stops at Agmarknet 2.0 cutover; `district_id` required for market-level rows).

### Phase 7.1 — Serialized Split-Grain DB, Coordinate Registry & Entity Resolution *(DONE — 2026-12-19)*
- Added `db_init/04_live_pipeline_schema.sql` (`raw_ingest_batches`, `canonical_markets`, `market_prices_daily`, `market_arrivals_daily`, `quarantine_records`, `gold_mandi_commodity_daily`).
- Built `src/data/entity_resolution.py`, `src/data/coord_registry.py`, and `scripts/build_canonical_registry.py`:
  - **`1,466` canonical markets:** `1,385` geocoded (**`94.5%`**, up from `71.9%` / `1,054`), `1,063` `yard` (`1,054` + **`9` auto-repaired** swapped/DDMMSS including Darjeeling, Siliguri, Karsiyang(Matigara), Narwana, Safidon, Cheeka, Ibrahimputnam, Jetpur, Manasa), `284` `town` (of **`322` rescued** from `IDP_APMC_OLD`), `38` `unverified_cluster` quarantined, `81` `missing`, `104` cross-source conflicts `> 15 km` queued in `data/mappings/coord_review_queue_v1.csv` (`223` rows).
  - **`shapely` State-polygon check:** **`1,361 / 1,385` (`98.3%`)** inside state polygon! Caught real homonym bugs already inside `IDP_APMC_NEW` (e.g., `Haryana | Pipli Apmc` at `(20.1136, 85.8315)` Odisha; `Kerala | Omalloor` & `Mattathur` in Tamil Nadu!).
  - **Live `/filters` match rate:** jumped `61.1%` → **`70.54%`** (`977 / 1,385`, plus `315` `review_required`).

### Phase 7.2 — Provider Adapters & 7-Gate Sanitization Engine *(DONE — 2026-12-19)*
- Built `src/data/providers/` (`base.py`, `datagov_provider.py`, `ceda_provider.py`, `agmarknet_token_provider.py`), `src/data/sanitizer.py`, `scripts/sync_live_data.py`, and `scripts/test_live_pipeline.py` (**`8/8` tests passing in `0.352 s`**).
- Verified live end-to-end sync (`2026-12-17`): **`2,398`** quotes pulled across **`27` states**, `volume_observed_ratio = 0.0` (zero fake zero-arrivals), **`3` typos flagged** (incl. **`MP | Morena | Sabalgarh` Potato `max=700700`** and two `min=100` missing-zero Onion quotes), **`21` `mad_outlier` rows flagged without erasing** (remote Andaman/Tripura chillies & Kerala small-onion shallots), and **`1,639 / 2,398` (`68.3%`)** resolved immediately (`1,615` `exact_norm`, `24` `fuzzy_auto`, `135` `review_required`).
- **Refinement queued for Phase 7.3:** Stratify Gate 6 MAD checks by `(state, commodity, variety)` (plus `CartelAnomalyDetector` spatial consensus) and add `~0.05°` coastal tolerance to polygon checks.

### Phase 7.3 — Coordinate v2, Full 2021–2026 TimescaleDB Load & Backfill *(DATA COMPLETE — 2026-12-19)*
- **Coordinate Registry `v2` (`data/mappings/canonical_market_coords_v2.parquet`):** Preserved `v1` untouched; ran polite `1.05 s/req` OSM Nominatim geocoding (`scripts/geocode_review_queue.py`) on `134` targets (`81` missing + `38` `unverified_cluster` + `15` severely misplaced `> 0.08°` outside state polygon, incl. `Haryana | Pipli Apmc` `1,266.4 km` away in Odisha → `[29.9767, 76.8924]` Kurukshetra, `Manipur | Bishenpur` `638.3 km` away in WB, `MP | Sagar` `223.0 km` away in UP, `Kerala | Mattathur`/`Omalloor` in TN) + final 3 parenthetical-district fixes (`Khargone`, `Sanawad`, `Nawan Shahar`).
  - **Final `v2` result:** **`1,466 / 1,466` (`100.00%`) geocoded and `1,466 / 1,466` State-polygon validated** (`1,048` `yard`, `359` `town`, `56` `district_centroid`, `0` missing!).
- **Local Archive Migration (`scripts/migrate_local_archives_to_silver.py`, `181.7 s`):**
  - Scanned `22,642,741` rows from `IDP_APMC_OLD` + `481,123` rows from `IDP_APMC_NEW` into split-grain Silver Parquet.
  - Caught & fixed **`4,675` repeated-variety arrival duplicates** (`2,573` `idp_new` + `2,102` `idp_old`), **`172` suspected 10× Quintals-vs-Tonnes cutover duplicates** (e.g., `Sirsa` `2025-11-05`), and **`293` inverted prices**.
- **Live `data.gov.in` Backfill (`scripts/backfill_datagov.py`, `1,239.4 s`, `0` failures):**
  - Pulled all **`200 / 200` days (`2026-06-01` → `2026-12-17`)** with **`528,612` clean quotes** and **`779` quarantined/flagged anomalies** (`volume_observed = False` — zero fake zero-arrivals!).
- **TimescaleDB Load (`scripts/load_silver_to_timescaledb.py`, verified in `apmc_timescaledb`):**
  - `canonical_markets`: **`2,905` total** (`1,466` polygon-validated geocoded; `930` historical `idp_old` + `509` new live `data_gov_in` registered cleanly with `coord_precision='missing'`).
  - `market_prices_daily` (**`4,636,822` contiguous rows**, ZERO gap days!):
    - `idp_old`: **`3,627,101`** (`2021-01-01` → `2025-10-26`)
    - `idp_new`: **`481,109`** (`2025-10-27` → `2026-05-31`)
    - `data_gov_in`: **`528,612`** (`2026-06-01` → `2026-12-17`)
  - `market_arrivals_daily`: **`4,095,616` rows** (`2021-01-01` → `2026-05-31`).
  - Legacy `market_arrivals` (`481,123` rows) and `v1`/`v2` model artifacts remain completely untouched.
- **Phase 7.3B — `ST_GNN v3` Multi-Year Retraining & Live Deployment Eval *(DONE — 2026-12-19, [PHASE_7_3B_ST_GNN_V3_SUMMARY.md](PHASE_7_3B_ST_GNN_V3_SUMMARY.md))*:**
  - Built `market_spatial_graph_v3.pt` (`1,466` polygon-validated nodes, `23,413` edges), stratified Gate 6 MAD checks (`8/8` unit tests passing), authored `db_init/05_gold_materialized.sql`, `src/data/apmc_dataset_v3.py` (`7` split-masked channels incl. `sin`/`cos` seasonality + `local_rel_dev` + `p=0.25` volume Modality Dropout), and `scripts/train_v3.py` (phase-shifted `stride=4`).
  - **Verified Held-Out Results (`Tomato`, `T+b` calibrated):** `Test A` (`n=99,175`) Crash AP **`0.5446`**, Spike AP **`0.5702`**, **ECE `0.0058`** (beats `7-Day Seasonal Naive`: `0.5204 / 0.5006 / 0.1657`); live `data.gov.in` `Test B` (`n=80,668`) Crash AP **`0.4290`**, Spike AP **`0.2701`**, **ECE `0.0194`** (beats Seasonal Naive: `0.4094 / 0.2570 / 0.2597`); dropping volume costs only `-0.0064` Crash / `-0.0082` Spike AP (**`98.6–98.8%` retained**).
  - **ONNX parity:** `9.54e-7` max delta, `0 / 1,466` mismatches; **PyTorch Eager CPU = `62.27 ms`** (recommended serving backend vs `245.97 ms` ORT).
- **Next Technical Step:** **Phase 7.4** — lightweight FastAPI serving layer (`/v1/mandis`, `/v1/route`, `/v1/advisory`, `/v1/health/freshness`) separating deterministic PyTorch + Frank-Wolfe outputs from natural-language templates (and optionally extending `ST_GNN v3` to `Onion`, `Potato`, `Green Chilli`!).

### Phase 7.4 — Serving Layer, Prospective Live Scoring & Targeted Model Rigor *(7.4A, 7.4B & 7.4C DONE — PHASE 7 COMPLETE)*

#### 7.4A — Core `ST_GNN v3` Proofs & Verification *(DONE — 2026-12-24, [PHASE_7_4A_V3_CORE_VALIDATION.md](PHASE_7_4A_V3_CORE_VALIDATION.md))*
- **`scripts/test_st_gnn_v3.py` (All Pass):** Graph hygiene (`1,466` nodes, `23,413` edges, 100% self-loops & polygon-valid), `B=2` equivariance (`Δ ≤ 4.17e-7`), modality-drop MAD (`0.0147–0.0279`), validation-derived PR thresholds, live `2026-12-17` smoke latency (`38.5–84.5 ms`).
- **6-Year `TemporalCausalTCN` (No-Graph) Ablation (`s=42`):** Without the graph, `CausalTCN` ties Naive on `Test A` (`0.5205 / 0.4940`) and loses on live `Test B` (`0.3886 / 0.2574`). `GATv2` (`ST_GNN v3`, `s=42`) adds **`+0.0241 / +0.0762`** (`Test A`) and **`+0.0404 / +0.0127`** (`Test B`).
- **3-Seed Variance (`{42, 123, 2026}`):** `Test A` **`0.5407 ± 0.0145` / `0.5567 ± 0.0157`** (`3/3` beat Naive); `Test B Live` **`0.4045 ± 0.0234` / `0.2661 ± 0.0036`** (all 3 beat Naive on Spike AP, only `s=42` beat Naive `0.4094` on Crash AP — flags live Crash variance for weather/ensemble work).
- **Decomposed XAI Fidelity (`45` nodes, `22` states):** `spatial_all_nbrs` jumped **`18.75×`** vs `v2` (`0.0012 → 0.0225`, uncal `0.0304`), `Fidelity- = 0.0412`. Diagnosed `temporal_top3 = -0.0038` as `44 / 45` `Stable` predictions (`mean_baseline` moves deviating nodes toward `Stable`, whereas `1 Crash` node gave `+0.2606`).
- **4-Crop Closed-Loop `ST_GNN v3 → PFW` (`7,112` dispatches, `16` hubs, `8` states, `41.4–88.9 ms`):** `Cal v3+PFW` wins **`16 / 16`** regimes over `Static PFW (SMA_14)` on **both** profit (`+0.6` to `+579.1 INR/t`) and lower Crash Exposure (`-0.07` to `-1.55 pp`), and beats `Herding` by `+7,510` to `+25,001 INR/t`. Honest finding: `Uncal v3+PFW` edged `Cal v3+PFW` by `+22` to `+158 INR/t` in `15 / 16` regimes because `T+b` biases damp risk penalties (`cvar_weight=0.35`).
- **Optional Future `v4` Upgrades (Deferred Until After 7.4B/C):** Exogenous weather/rainfall & festival features (Ch 7–9), validation-tuned `cvar_weight` / `b=0` routing coupling, and multi-task cross-crop graphs.

#### 7.4B — Lightweight FastAPI Serving Layer (`src/api/`) *(DONE — 2026-12-31)*
- Built modular `src/api/` (`schemas.py`, `model_store.py`, `service.py`, `app.py`), `scripts/build_serving_priors.py` (`serving_priors_v3.json` + `serving_latest_panel_v3.parquet`, `59,126` rows `2026-11-13` → `2026-12-17`, monthly/overall capacity priors across `1,118–1,259` markets/crop), and `scripts/test_phase7_4b_api.py` (**all checks passing**, saved `data/processed/phase7/api_phase7_4b_verification.json`).
- **Verified cold boot & latency:** `ModelStore` loads all 4 `ST_GNN v3` checkpoints + `1,466`-node graph in **`1.41 s`** (statutory tax cache pre-warmed at startup to avoid `2 s` offline DB timeouts):
  - `GET /v1/mandis` — 4 crops (`337–427` active markets on `2026-12-17`), `T+b` calibrated probabilities + PR-threshold `Low`/`Watch`/`High` badges, warm PyTorch Eager CPU = **`38.79–55.95 ms`** (`159.14 ms` first JIT-less pass).
  - `POST /v1/route` — `MultiOriginRouter` (`100.0%` split sum, **`4.41 ms` solve / `8.79 ms` HTTP**), `capacity_mode="seasonal_prior"`, `CartelAnomalyDetector` spoof flagging (`45,000 → 19,085.77`), `BayesianExogenousGate` spike shift (`0.1796 → 0.9421`), `district_centroid` short-haul warnings, and `404`/`422` guards.
  - `GET /v1/advisory/{market_id}` — slot-protected deterministic template (`AdvisorySlots`) + `STGNNExplainer` `GATv2` attention & autograd temporal saliency (`168.16 ms`, optional Groq LPU & Tavily flags).
  - `GET /v1/health/freshness` — `status="ok"`, `quarantine_total_records=779`, `volume_observed_ratio=0.0`, `staleness_days=13`, per-crop latency & AP telemetry.
- **Serving backend:** **PyTorch Eager CPU (`38.79–55.95 ms` warm)**, NOT ONNX Runtime (`95.55–245.97 ms`).
- **Run locally:** `.\.venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000` (Swagger UI at `/docs`).

#### 7.4C — Automated Daily Sync & Prospective 7-Day Live Grader *(DONE — 2026-12-31)*
- Built serialized migration `db_init/06_forecast_audit_log.sql` (`forecast_audit_log`, `forecast_audit_scores`, `gold_mandi_daily_recent` — leaves `01–05_*.sql` untouched), modular `src/monitoring/` (`drift.py`, `audit_store.py`), daily orchestrator `scripts/daily_pipeline_7_4c.py` (reads actual max `record_date` across Parquet partitions, syncs day-by-day using `canonical_market_coords_v2.parquet`, refreshes serving snapshot, logs immutable predictions, auto-scores matured forecasts), and `scripts/test_phase7_4c.py` (**all checks passing**).
- **Live Sync Executed (`2026-12-18` → `2026-12-29`):** Synced **`12` real live days** (`29,364` raw quotes, **`29,246` clean prices**, `29` flagged, `0` rejected; `2026-12-30` cleanly returned `0` pending overnight publish), closing API staleness from `13 d` → **`2 d`** (`quarantine_total_records` `779 → 808`).
- **First Immutable Live Cohort Logged:** **`1,417` predictions** issued for `forecast_date=2026-12-29` (`Tomato=394`, `Onion=339`, `Potato=382`, `Green Chilli=302`, target date **`2027-01-05`**) saved to `data/processed/phase7/audit/predictions/forecast_2026-12-29_st_gnn_v3.parquet` + `data/reports/prospective_scorecard.json` (`pending=4`, `matured_scored=0` until `2027-01-05` actuals land).
- **Post-Sync API Regression:** `scripts/test_phase7_4b_api.py` **ALL PASS** on fresh `2026-12-29` snapshot (`boot=2.43 s`, `routing_ms=7.57 ms`, `http_ms=15.31 ms`).
- **Automation Ready:** Run daily via `/schedule` or Windows Task Scheduler: `.\.venv\Scripts\python.exe scripts/daily_pipeline_7_4c.py`.

---

## 5. Future Scope: Phase 8 — Accessible, Multilingual Farmer Portal

> **Deferred until Phase 7.4 is live.** Keep separate from the archival research paper SPA (`web/`). Build as a dedicated mobile-first **PWA** (e.g., `farmer-web/` or `apps/farmer/`) targeting low-end Android phones on intermittent 2G/3G networks.

### 5.1 Scientific Design Critique (Avoid Common "AI Chatbot for Farmers" Pitfalls)
- **Do NOT let an LLM compute or translate numeric routing advice directly:** Free-form LLM generation in 22 languages risks hallucinating ₹/quintal prices, swapping mandi names, or flipping percentages. **Architecture:** Compute prices, spoilage, freight, and Wardrop split strictly in deterministic backend code → render structured template slots (`{mandi}`, `{price_inr}`, `{share_pct}`, `{net_profit}`) → translate *template prose only* (and preserve digits/proper nouns).
- **Do NOT rely solely on typing/reading:** Rural smartphone users with varied literacy need **voice-first, tap-first, icon-first** flows (3 big actions: *My Crop*, *Sell Today*, *Ask Assistant*), WCAG 2.2 AA+ high-contrast typography, large touch targets (`≥ 48 px`), audio read-aloud on every card, and offline-cached last-known mandi prices.

### 5.2 All 22 Scheduled Indian Languages Stack (Voice + Text)
Use India's Digital Public Good stack — **BHASHINI** (`bhashini.gov.in`) / **AI4Bharat** open models — supporting all 22 scheduled languages (Assamese, Bengali, Bodo, Dogri, Gujarati, Hindi, Kannada, Kashmiri, Konkani, Maithili, Malayalam, Manipuri, Marathi, Nepali, Odia, Punjabi, Sanskrit, Santali, Sindhi, Tamil, Telugu, Urdu):
- **ASR (Speech-to-Text):** `IndicConformer` / BHASHINI ASR (trained on rural accents & dialects).
- **NMT (Translation):** `IndicTrans2` / BHASHINI NMT (with protected entity placeholders for mandi names & ₹ values).
- **TTS (Text-to-Speech):** `Indic-TTS` / BHASHINI TTS (instant audio playback of routing advice).
- **Reasoning + Safety:** Tool-calling grounded strictly on our FastAPI `/v1/route` + `/v1/advisory` outputs, Groq cloud LPU for rapid dialog, and deterministic offline/localized templates when APIs fail.
- **Last-Mile Extension (Phase 8+):** Optional **WhatsApp Business / IVR voice** gateway once web PWA works, since feature-phone / WhatsApp penetration exceeds standalone web app adoption in many rural clusters.
