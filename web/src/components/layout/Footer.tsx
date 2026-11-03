/**
 * File: web/src/components/layout/Footer.tsx
 * Role: Research Citations & Architecture Credits
 * Description: Renders publication citations, mathematical framework references 
 * (Wardrop 1952, Frank & Wolfe 1956, Kahneman & Tversky 1979), license terms, 
 * and reproducibility instructions for the APMC research portal.
 * Dependencies: react, lucide-react
 */

import React from 'react';
import { BookOpen, ShieldCheck, Terminal, Layers } from 'lucide-react';

export const Footer: React.FC = () => {
  return (
    <footer
      style={{
        backgroundColor: 'var(--bg-base)',
        borderTop: '1px solid var(--border-subtle)',
        paddingTop: '4rem',
        paddingBottom: '3rem',
        marginTop: '2rem',
      }}
    >
      <div className="container">
        <div className="grid-4" style={{ marginBottom: '3rem' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
              <Layers size={18} color="var(--accent-cyan)" />
              <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)' }}>APMC Spatial Platform</h4>
            </div>
            <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', lineHeight: 1.7 }}>
              A hybrid Operations Research and Spatio-Temporal Graph AI architecture resolving the performative 
              prediction paradox and herding dilemma across 1,058 Indian APMC mandis.
            </p>
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
              <BookOpen size={18} color="var(--accent-emerald)" />
              <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)' }}>Theoretical Foundations</h4>
            </div>
            <ul style={{ listStyle: 'none', padding: 0, margin: 0, fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              <li>• Wardrop User Equilibrium (Wardrop, 1952)</li>
              <li>• Conditional Gradient Algorithm (Frank & Wolfe, 1956)</li>
              <li>• Prospect Theory & Loss Aversion (Kahneman & Tversky, 1979)</li>
              <li>• Performative Prediction (Perdomo et al., 2020)</li>
            </ul>
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
              <ShieldCheck size={18} color="var(--accent-indigo)" />
              <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)' }}>Integrity & Verification</h4>
            </div>
            <ul style={{ listStyle: 'none', padding: 0, margin: 0, fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              <li>• Zero-Loss ONNX Graph Compilation</li>
              <li>• Spatial Gaussian Neighbor Anomaly Gate</li>
              <li>• Bayesian Residual Disruption Override</li>
              <li>• Mesa Synthetic Multi-Agent ABM Benchmark</li>
            </ul>
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
              <Terminal size={18} color="var(--accent-amber)" />
              <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)' }}>Reproducibility</h4>
            </div>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 1.7 }}>
              Run the full verification suite locally:
            </p>
            <code className="break-code" style={{ display: 'block', padding: '0.5rem 0.75rem', background: 'var(--bg-surface-elevated)', borderRadius: 'var(--radius-sm)', fontSize: '0.75rem', color: 'var(--accent-cyan-light)', marginTop: '0.5rem', overflowWrap: 'anywhere', wordBreak: 'break-all' }}>
              python scripts/run_all_benchmarks.py
            </code>
          </div>
        </div>

        <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '2rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
          <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
            © 2026 APMC Market Forecasting & Game-Theoretic Routing Project. Single-page scientific research architecture.
          </p>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            <span className="badge badge-emerald" style={{ fontSize: '0.7rem' }}>
              Production Grade
            </span>
            <span className="badge badge-cyan" style={{ fontSize: '0.7rem' }}>
              React 19 + TypeScript + Vite
            </span>
          </div>
        </div>
      </div>
    </footer>
  );
};
