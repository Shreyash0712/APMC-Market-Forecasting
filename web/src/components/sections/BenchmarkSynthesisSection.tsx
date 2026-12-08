/**
 * File: web/src/components/sections/BenchmarkSynthesisSection.tsx
 * Role: Scientific Verification Suite & System Architecture Synthesis
 * Description: Final section consolidating live-verified benchmark results across
 * XAI Fidelity, the Compliance Trust Spectrum, flood rerouting, and production pipeline
 * specifications with transparent reporting of passing and moderate metrics.
 * Dependencies: react, lucide-react, ../common/SectionHeader.tsx, ../common/MetricCard.tsx,
 * ../common/ImageModal.tsx, ../../data/researchConstants.ts
 */

import React, { useState } from 'react';
import { ShieldCheck, CheckCircle2, Maximize2, GitBranch, Terminal } from 'lucide-react';
import { SectionHeader } from '../common/SectionHeader';
import { MetricCard } from '../common/MetricCard';
import { ImageModal } from '../common/ImageModal';
import { TRUST_SPECTRUM_DATA } from '../../data/researchConstants';

export const BenchmarkSynthesisSection: React.FC = () => {
  const [modalSrc, setModalSrc] = useState<string | null>(null);

  return (
    <section id="benchmarks" className="section-wrapper" style={{ borderBottom: 'none' }}>
      <div className="container">
        <SectionHeader
          chapterKicker="Epilogue • Synthesis"
          badge="Empirical Verification Suite"
          badgeColor="moss"
          title="Verification Benchmarks & Production Pipeline"
          subtitle="Systematic verification across Mathematical XAI Fidelity, the Compliance Trust Spectrum, and zero-loss CPU deployment guarantees."
        />

        {/* Verification KPI Grid */}
        <div className="grid-4" style={{ marginBottom: '2.5rem' }}>
          <MetricCard
            label="XAI Fidelity+"
            value="+0.1566"
            delta="Moderate (Target > 0.20)"
            deltaType="warning"
            subtext="Positive comprehensiveness shift"
            accentColor="indigo"
            badge="Graph Attribution"
          />
          <MetricCard
            label="XAI Fidelity-"
            value="+0.0459"
            delta="Sufficiency Passed (< 0.30)"
            deltaType="positive"
            subtext="Salient subgraph retains signal"
            accentColor="cyan"
            badge="GATv2 Attributions"
          />
          <MetricCard
            label="Full Equilibrium PDI"
            value="0.1466"
            delta="-80.24% Collapse"
            deltaType="positive"
            subtext="vs 0.7420 baseline herding"
            accentColor="emerald"
            badge="Macro Integration"
          />
          <MetricCard
            label="Explainable AI Profit"
            value="₹17,785 / day"
            delta="Peak Farmer Profit"
            deltaType="positive"
            subtext="85% adherence equilibrium"
            accentColor="emerald"
            badge="Trust Shield"
          />
        </div>

        {/* The Compliance Trust Spectrum Table */}
        <div className="editorial-card" style={{ marginBottom: '2.5rem', overflowX: 'auto' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '0.75rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <ShieldCheck size={20} color="var(--accent-moss)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)', margin: 0 }}>
                The Compliance Trust Spectrum (800 Synthetic Farmers over 25 Days)
              </h3>
            </div>
            <button
              type="button"
              onClick={() => setModalSrc('/visuals/02_compliance_trust_spectrum.png')}
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Trust Spectrum Chart
            </button>
          </div>

          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem', textAlign: 'left' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-medium)', background: 'var(--bg-surface-elevated)' }}>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-primary)', fontWeight: 700 }}>Compliance Regime</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)' }}>Price Dispersion Index (PDI)</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)' }}>25-Day Mean Farmer Profit</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--accent-turmeric-light)' }}>Macroeconomic Finding</th>
              </tr>
            </thead>
            <tbody>
              {TRUST_SPECTRUM_DATA.map((row, idx) => (
                <tr
                  key={row.compliance}
                  style={{
                    borderBottom: '1px solid var(--border-subtle)',
                    background: idx % 2 === 0 ? 'transparent' : 'rgba(14, 22, 38, 0.4)',
                  }}
                >
                  <td style={{ padding: '0.75rem 1rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                    {row.compliance}
                  </td>
                  <td style={{ padding: '0.75rem 1rem', fontFamily: 'JetBrains Mono, monospace', fontWeight: 600 }}>
                    {row.pdi.toFixed(4)}
                  </td>
                  <td style={{ padding: '0.75rem 1rem', fontFamily: 'JetBrains Mono, monospace', fontWeight: 700, color: row.profit > 0 ? 'var(--accent-moss-light)' : 'var(--accent-tomato-light)' }}>
                    {row.profit >= 0 ? `+₹${row.profit.toLocaleString()}` : `-₹${Math.abs(row.profit).toLocaleString()}`}
                  </td>
                  <td style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)', fontSize: '0.825rem' }}>
                    {row.outcome}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* End-to-End System Pipeline Card */}
        <div className="editorial-card editorial-card-indigo" style={{ padding: '2rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1.25rem' }}>
            <GitBranch size={20} color="var(--accent-indigo)" />
            <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
              End-to-End Production Operations Pipeline
            </h3>
          </div>

          <div className="grid-4" style={{ gap: '1rem', marginBottom: '1.5rem' }}>
            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--accent-cyan-light)', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Tier 1: Data Ingestion
              </div>
              <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                PostGIS &amp; TimescaleDB
              </h4>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                Continuous aggregates (`daily_mandi_commodity_agg`) and canonical `(state, district, market)` keys prevent entity collisions.
              </p>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--accent-emerald-light)', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Tier 2: Prediction
              </div>
              <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                ST-GNN v2 &amp; ONNX Runtime
              </h4>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                Causal dilated TCN + GATv2 running on CPU in 38–47 ms (PyTorch) with 7.2e-7 ONNX parity across 1,054 mandis.
              </p>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--accent-amber-light)', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Tier 3: Defense &amp; Overrides
              </div>
              <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                Bayesian Gate &amp; Consensus
              </h4>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                Two-pass spatial consensus sanitizes cartel price baits; log-odds Bayesian Gate overrides false crash priors during floods.
              </p>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--accent-indigo-light)', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Tier 4: Routing Optimization
              </div>
              <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                Pairwise Frank-Wolfe
              </h4>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                Solves single-origin (~4 ms) and multi-origin (~46 ms) Wardrop equilibrium, preventing herding gluts.
              </p>
            </div>
          </div>

          <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Terminal size={16} color="var(--accent-cyan)" />
              <span style={{ fontSize: '0.825rem', color: 'var(--text-secondary)' }}>
                Zero external cloud API credits consumed during offline verification benchmark suite.
              </span>
            </div>
            <span className="badge badge-emerald" style={{ fontSize: '0.7rem' }}>
              <CheckCircle2 size={12} /> Offline Verification Suite Audited
            </span>
          </div>
        </div>

        <ImageModal
          isOpen={modalSrc !== null}
          imageSrc={modalSrc || ''}
          title="Farmer Trust Spectrum & Compliance Regime"
          subtitle="Impact of behavioral trust adherence on macroeconomic price dispersion and 25-day mean farmer profit"
          onClose={() => setModalSrc(null)}
        />
      </div>
    </section>
  );
};
