/**
 * File: web/src/components/paper/Section7BPhase7V3.tsx
 * Role: Section 7B (Phase 7) — Live 6-Year Data Pipeline, Coordinate Hygiene & ST-GNN v3
 * Description: Presents the verified Phase 7 engineering upgrade (2021-01-01 -> 2026-12-17
 * unbroken split-grain TimescaleDB pipeline, 1,466/1,466 polygon-validated coordinate registry,
 * 4-crop ST-GNN v3 benchmarks with Figure 13 infographic, honest model limitations, and the
 * Phase 7.4 -> 8 roadmap). Preserves Sections 1–8 untouched.
 * Dependencies: react, ../../data/paperData.ts, ./PaperPrimitives.tsx
 */

import React from 'react';
import {
  PHASE_7_4A_CORE_ROWS,
  PHASE_7_4_ROADMAP_ROWS,
  PHASE_7_V3_ROWS,
} from '../../data/paperData';
import { AuditNote, PaperFigure } from './PaperPrimitives';

export const Section7BPhase7V3: React.FC = () => {
  return (
    <section id="sec-7b-phase7" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">7B. Phase 7: Live Data Pipeline &amp; Four-Crop ST-GNN v3</h2>

      <div className="paper-prose paper-column">
        <p>
          To address the single-season, single-commodity boundary of Phases 1&ndash;6, Phase 7
          audited the unofficial <code>agmarknet==0.2.2</code> PyPI wrapper (blocked by{' '}
          <code>TOKEN_OR_CAPTCHA_REQUIRED</code> and carrying a multi-variety arrival
          double-counting defect), transitioned live daily ingestion to the sanctioned,
          CAPTCHA-free <code>data.gov.in</code> OGD API (resource{' '}
          <code>35985678-0d79-46b4-9ed6-6f13308a1d24</code>, 83.79M+ rows), and fused six
          contiguous years (<code>2021-01-01</code>&ndash;<code>2026-12-17</code>) inside a
          split-grain TimescaleDB/PostGIS Medallion schema (<code>4.64M</code> price rows,{' '}
          <code>4.10M</code> commodity-level arrival rows, zero gap days).
        </p>
        <p>
          Coordinate auditing caught and repaired 9 swapped/<code>DDMMSS.ss</code> entries,
          quarantined 38 duplicate-centroid clusters from historical archives, and resolved 15
          severely misplaced yards (e.g., Haryana&rsquo;s <em>Pipli APMC</em> placed 1,266 km away
          in Odisha) via polygon-gated OpenStreetMap Nominatim lookup&mdash;reaching{' '}
          <strong>1,466 / 1,466 (100%) State-polygon-validated markets</strong>. Augmenting{' '}
          <code>ST_GNN</code> to <strong>7 split-masked channels</strong> (adding{' '}
          <code>sin</code>/<code>cos</code> seasonality, causal{' '}
          <code>(P_t &minus; SMA_14) / SMA_14</code> local relative deviation, and{' '}
          <code>p = 0.25</code> volume Modality Dropout) lifts performance over{' '}
          <code>7-Day Seasonal Naive</code> on <strong>15 / 16 AP comparisons (93.75%)</strong>{' '}
          and reduces ECE by <strong>10&times;&ndash;42&times;</strong> across all four
          perishable crops.
        </p>
      </div>

      <PaperFigure
        number="13"
        src="/visuals/13_phase7_st_gnn_v3_infographic.png"
        alt="Four-panel Phase 7 infographic showing the 2021-2026 split-grain data pipeline, coordinate hygiene jump to 100%, ST-GNN v3 vs 7-Day Seasonal Naive AP across 4 crops, ECE calibration reduction, volume-dropout resilience, and CPU inference latency."
        caption="Phase 7 live data pipeline and ST-GNN v3 four-crop benchmark (691,835 embargoed held-out observations). Panel A: Unbroken 6-year split-grain archive plus data.gov.in live prices and 1,466/1,466 polygon-validated coordinates. Panel B: ST-GNN v3 vs. 7-Day Seasonal Naive AP across Test A (Nov 2025–May 2026, full-channel) and Test B* (Jun–Dec 2026, live price-only). Panel C: Validation-fit Temperature+Bias ECE reduction. Panel D: Volume-dropout AP deltas (max -0.0126) and PyTorch Eager vs. ONNX Runtime CPU latencies."
      />

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 6B.</strong> Held-out embargoed evaluation of{' '}
          <code>ST_GNN v3</code> (<code>T+b</code> calibrated) across Tomato, Onion, Potato, and
          Green Chilli. <em>Test A</em> spans Nov 3, 2025&ndash;May 31, 2026 (full-channel);{' '}
          <em>Test B*</em> spans Jun 8&ndash;Dec 17, 2026 (live price-only{' '}
          <code>data.gov.in</code>, zero arrival volumes). All ONNX exports achieve{' '}
          <code>0 / 1,466</code> argmax mismatches (<code>&le; 9.54e-7</code> logit delta).
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Crop</th>
              <th>Split</th>
              <th className="num">Valid n</th>
              <th className="num">Crash AP (Naive)</th>
              <th className="num">Spike AP (Naive)</th>
              <th className="num">No-Vol C/S AP</th>
              <th className="num">ECE (Naive)</th>
              <th className="num">CPU ms</th>
            </tr>
          </thead>
          <tbody>
            {PHASE_7_V3_ROWS.map((r) => (
              <tr key={`${r.crop}-${r.split}`}>
                <td>{r.crop}</td>
                <td>{r.split}</td>
                <td className="num">{r.validN}</td>
                <td className="num">
                  {r.winCrash ? <strong>{r.crashAp}</strong> : r.crashAp} ({r.naiveCrashAp})
                </td>
                <td className="num">
                  <strong>{r.spikeAp}</strong> ({r.naiveSpikeAp})
                </td>
                <td className="num">{r.noVolAp}</td>
                <td className="num">
                  <strong>{r.ece}</strong> ({r.naiveEce})
                </td>
                <td className="num">{r.latency}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 6D.</strong> Phase 7.4A core scientific validation of{' '}
          <code>ST_GNN v3</code>: spatial graph ablation, multi-seed variance, decomposed XAI
          fidelity, and 4-crop closed-loop Pairwise Frank-Wolfe routing across both full-channel{' '}
          <em>Test A</em> and live price-only <em>Test B*</em>.
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Validation Proof</th>
              <th>Scope</th>
              <th>Primary Verified Result</th>
              <th>Honest Caveat / Nuance</th>
            </tr>
          </thead>
          <tbody>
            {PHASE_7_4A_CORE_ROWS.map((row) => (
              <tr key={row.proof}>
                <td>
                  <strong>{row.proof}</strong>
                </td>
                <td>{row.scope}</td>
                <td>{row.keyResult}</td>
                <td>{row.statusNote}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-prose paper-column">
        <AuditNote label="Honest Model Critique &amp; Next-Phase Focus">
          <code>Phase 7.4A</code> confirms two core hypotheses and surfaces two real boundaries:
          the <code>GATv2</code> spatial graph drives gains over <code>7-Day Seasonal Naive</code>{' '}
          (<code>TemporalCausalTCN</code> loses on live Crash AP), and closed-loop{' '}
          <code>Cal v3+PFW</code> wins <strong>16 / 16</strong> crop&ndash;split&ndash;load regimes
          (+0.6 to +579.1 INR/t, lower Crash exposure in 16 / 16) within 41.4&ndash;88.9 ms.
          However: (1) on live price-only <em>Test B*</em> Tomato Crash AP, 3-seed mean is{' '}
          <code>0.4045 &plusmn; 0.0234</code> (only seed 42 beat naive <code>0.4094</code>),
          highlighting exogenous weather/arrival need; and (2) uncalibrated <code>v3+PFW</code>{' '}
          slightly edged <code>Cal v3+PFW</code> in 15 / 16 regimes (+22 to +158 INR/t) because{' '}
          <code>T+b</code> negative class biases damp <code>cvar_weight = 0.35</code> risk
          penalties. Display calibrated probabilities to farmers and tune routing{' '}
          <code>cvar_weight</code> strictly on validation data in Phase 7.4B.
        </AuditNote>

        <h3 className="paper-h3">7B.1 Next Execution Roadmap (Phase 7.4 &rarr; Phase 8)</h3>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 6C.</strong> Planned sequence from verified <code>ST_GNN v3</code>{' '}
          checkpoints to FastAPI serving, live prospective scoring, and the accessible farmer PWA.
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Stage</th>
              <th>Focus</th>
              <th>Key Deliverable</th>
            </tr>
          </thead>
          <tbody>
            {PHASE_7_4_ROADMAP_ROWS.map((row) => (
              <tr key={row.step}>
                <td>
                  <strong>{row.step}</strong>
                </td>
                <td>{row.focus}</td>
                <td>{row.deliverable}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
