/**
 * File: web/src/components/paper/Section8DeploymentReferences.tsx
 * Role: Section 8 — Operational Deployment, Limitations, Ethics & Bibliography
 * Description: Summarizes verified CPU/ONNX/VI runtime latency budgets (< 200 ms),
 * states the four explicit scope limitations and ethical safeguards from
 * docs/paper/sections/06_deployment_ethics.tex, and renders the numbered [1]–[14]
 * academic reference list.
 * Dependencies: react, ../../data/paperData.ts, ./PaperPrimitives.tsx
 */

import React from 'react';
import { LATENCY_BUDGET_ROWS, PAPER_REFERENCES } from '../../data/paperData';

export const Section8DeploymentReferences: React.FC = () => {
  return (
    <>
      <section id="sec-8-deploy" style={{ scrollMarginTop: '4.5rem' }}>
        <h2 className="paper-h2">8. Operational Deployment, Scope Limitations &amp; Ethics</h2>

        <div className="paper-prose paper-column">
          <h3 className="paper-h3">8.1 Offline Resilience &amp; Interactive Latency Budget</h3>
          <p>
            The production architecture persists canonical Agmarknet arrivals and PostGIS geometries
            inside PostgreSQL 15 / TimescaleDB with statutory APMC tax tables, while maintaining
            complete deterministic offline fallback whenever database connections or Tavily/Groq API
            keys are unavailable. Specifically, <code>advisory_generator.py</code> strips
            prompt-injection markers from external news snippets and reverts seamlessly to an
            attribution-grounded deterministic template offline. On CPU servers, native PyTorch
            inference (38.06 ms) paired with Gauss&ndash;Seidel Multi-Origin PFW (20.99 ms) delivers
            end-to-end recommendations in under 70 ms, comfortably inside the 150&ndash;200 ms
            interactive decision budget (Table 7).
          </p>
        </div>

        <div className="booktabs-wrap">
          <div className="booktabs-caption">
            <strong>Table 7.</strong> End-to-end verified CPU latency budget across neural
            forecasting, ONNX Runtime portability, and Frank&ndash;Wolfe equilibrium solvers.
          </div>
          <table className="booktabs">
            <thead>
              <tr>
                <th>System Component</th>
                <th className="num">Measured Latency</th>
                <th>Verification Notes</th>
              </tr>
            </thead>
            <tbody>
              {LATENCY_BUDGET_ROWS.map((r) => (
                <tr key={r.component}>
                  <td>{r.component}</td>
                  <td className="num">{r.latency}</td>
                  <td>{r.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="paper-prose paper-column">
          <h3 className="paper-h3">8.2 Explicit Scope Boundaries &amp; Limitations</h3>
          <ol>
            <li>
              <strong>Single-Season, Single-Commodity Evaluation:</strong> Although raw ingestion
              spans 481,123 perishable records across crops, neural forecasting, calibration, and
              closed-loop real-data dispatch evaluations are scoped to the contiguous 217-day Tomato
              panel (October 27, 2025&ndash;May 31, 2026) and controlled Mesa stress scenarios.
              Multi-year Kharif/Rabi generalization across Onion and Potato remains future work.
            </li>
            <li>
              <strong>Agmarknet Reporting Latency &amp; Sparsity:</strong> Public mandi bulletins
              frequently lag by 1&ndash;3 days or omit holiday sessions. While{' '}
              <code>IGNORE_INDEX = -100</code> protects training from missing-day artifacts, live
              dispatch relies on timely morning arrivals or Farmer Producer Organization (FPO)
              telemetry.
            </li>
            <li>
              <strong>Ongoing Extreme Crash Recall Gap:</strong> As shown in Section 7.1,{' '}
              <code>ST_GNN v2</code> leads on overall Spike AP (0.4427) and Emergent Spikes
              (0.3165), whereas <code>7-Day Seasonal Naive</code> remains stronger on Ongoing Extreme
              Crashes (0.6270 vs. 0.5415). Augmenting <code>log(1+P)</code> channels with explicit
              local <code>(P_t - SMA_14) / SMA_14</code> deviations is a direct architectural next
              step.
            </li>
            <li>
              <strong>Byzantine Majority Boundary:</strong> Theorem 2 guarantees exact cartel
              sanitization whenever corrupted neighbor weight satisfies{' '}
              <code>&alpha;_i &le; 0.50</code>. In sparse border regions where a strict majority of
              neighboring terminals collude simultaneously, statutory price bounds or external
              telemetry must supplement spatial consensus.
            </li>
          </ol>

          <h3 className="paper-h3">8.3 Ethical Safeguards &amp; Smallholder Equity</h3>
          <p>
            Coordinated commission agents could attempt to exploit equilibrium routing either by
            spoofing posted auction quotes (neutralized up to 50% neighbor weight by Theorem 2) or by
            reverse-engineering public dispatch targets to front-run diverted arrivals. Issuing
            randomized FPO-level batch allocations rather than publishing raw aggregate tonnage
            targets mitigates front-running risk. Furthermore, mixed-strategy Wardrop recommendations
            must remain strictly advisory and be delivered via low-bandwidth vernacular channels (SMS,
            IVR, or FPO coordinators) so digitally underserved smallholders are not systematically
            left in congested local mandis while connected actors capture distant arbitrage margins.
          </p>
        </div>
      </section>

      <section
        id="references"
        style={{
          marginTop: '3.25rem',
          paddingTop: '1.5rem',
          borderTop: '2px solid var(--paper-rule-strong)',
          scrollMarginTop: '4.5rem',
        }}
      >
        <h2 className="paper-h2" style={{ marginTop: 0, borderBottom: 'none', paddingBottom: 0 }}>
          References
        </h2>
        <ol
          style={{
            fontFamily: 'var(--font-serif)',
            fontSize: '0.94rem',
            lineHeight: 1.65,
            color: 'var(--ink-body)',
            paddingLeft: '1.5rem',
            maxWidth: 'var(--measure-prose)',
          }}
        >
          {PAPER_REFERENCES.map((ref) => (
            <li key={ref.key} style={{ marginBottom: '0.55rem' }}>
              {ref.citation}
            </li>
          ))}
        </ol>

        <footer
          style={{
            marginTop: '2.5rem',
            paddingTop: '1rem',
            borderTop: '1px solid var(--paper-rule)',
            fontFamily: 'var(--font-sans)',
            fontSize: '0.78rem',
            color: 'var(--ink-muted)',
            display: 'flex',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '0.5rem',
          }}
        >
          <span>APMC Market Forecasting &amp; Game-Theoretic Routing · Research Companion (Phases 1–6E)</span>
          <span>Modular LaTeX Source: docs/paper/main.tex</span>
        </footer>
      </section>
    </>
  );
};
