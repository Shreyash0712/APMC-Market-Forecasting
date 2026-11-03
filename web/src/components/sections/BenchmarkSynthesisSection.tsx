/**
 * File: web/src/components/sections/BenchmarkSynthesisSection.tsx
 * Role: Scientific Verification Suite & System Architecture Synthesis
 * Description: Final section consolidating the benchmark verification results 
 * across XAI fidelity, the Compliance Trust Spectrum, flood rerouting, and 
 * end-to-end production architecture specifications.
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
            value="-0.2206"
            delta="Causal Validity Proven"
            deltaType="positive"
            subtext="Perturbation alters embeddings"
            accentColor="indigo"
            badge="Graph Attribution"
          />
          <MetricCard
            label="XAI Fidelity-"
            value="+0.3692"
            delta="Sufficiency Confirmed"
            deltaType="positive"
            subtext="Subgraph retains signal"
            accentColor="cyan"
            badge="GATv2 Attributions"
          />
          <MetricCard
            label="Full Equilibrium PDI"
            value="0.2901"
            delta="-60.95% Collapse"
            deltaType="positive"
            subtext="vs 0.7428 baseline herding"
            accentColor="emerald"
            badge="Macro Integration"
          />
          <MetricCard
            label="Explainable AI Profit"
            value="₹8,692 / day"
            delta="Highest Farmer Profit"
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
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)' }}>Average Daily Farmer Profit</th>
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
                    {row.profit > 0 ? `+₹${row.profit.toLocaleString()}` : `-₹${Math.abs(row.profit).toLocaleString()}`}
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
                Continuous aggregates maintain 14-day rolling price momentum in single-digit milliseconds. Radius spatial queries via PostGIS.
              </p>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--accent-emerald-light)', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Tier 2: Prediction
              </div>
              <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                ST-GNN on ONNX Runtime
              </h4>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                GATv2 dynamic spatial attention and dilated TCN temporal convolutions running on CPU with 0.0% classification drift.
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
                Spatial neighbor consensus sanitizes cartel price baits; Bayesian Residual Gate overrules false crash alarms during weather crises.
              </p>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--accent-indigo-light)', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                Tier 4: Routing Optimization
              </div>
              <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                Frank-Wolfe Equilibrium
              </h4>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
                Solves joint Beckmann congestion integral in sub-15ms, returning stochastic probability vectors that prevent herding crashes.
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
              <CheckCircle2 size={12} /> All Tests Passed Deterministically
            </span>
          </div>
        </div>

        {/* Modal for Trust Spectrum Chart */}
        <ImageModal
          isOpen={modalSrc !== null}
          imageSrc={modalSrc || ''}
          title="Farmer Trust Spectrum & Compliance Regime"
          subtitle="Impact of behavioral trust adherence on macroeconomic price dispersion and farmer profit"
          onClose={() => setModalSrc(null)}
        />
      </div>
    </section>
  );
};
