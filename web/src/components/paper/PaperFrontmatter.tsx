/**
 * File: web/src/components/paper/PaperFrontmatter.tsx
 * Role: Research Paper Title Block, Abstract & Interactive Phase Chronicle
 * Description: Renders the LaTeX-style manuscript frontmatter (title, metadata,
 * abstract, keywords) followed by an interactive Phase 1–6E engineering & research
 * progression table summarizing every milestone achieved in the project.
 * Dependencies: react, ../../data/paperData.ts, ./PaperPrimitives.tsx
 */

import React, { useState } from 'react';
import { PHASE_CHRONICLE } from '../../data/paperData';
import { Cite } from './PaperPrimitives';

export const PaperFrontmatter: React.FC = () => {
  const [selectedPhaseIdx, setSelectedPhaseIdx] = useState<number>(0);
  const selected = PHASE_CHRONICLE[selectedPhaseIdx];

  return (
    <section id="abstract" style={{ scrollMarginTop: '4.5rem' }}>
      <div className="paper-column">
        <div
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.74rem',
            letterSpacing: '0.06em',
            textTransform: 'uppercase',
            color: 'var(--ink-muted)',
            marginBottom: '0.7rem',
          }}
        >
          Research Monograph &amp; Interactive Companion · Phases 1–6E
        </div>

        <h1 className="paper-title">
          Resolving the Performative Prediction Paradox in Indian APMC Markets: Spatio-Temporal
          Graph Forecasting, Byzantine-Resilient Wardrop Routing, and Prospect-Theoretic Validation
        </h1>

        <div
          style={{
            marginTop: '1rem',
            display: 'flex',
            flexWrap: 'wrap',
            gap: '0.5rem 1.25rem',
            fontFamily: 'var(--font-sans)',
            fontSize: '0.82rem',
            color: 'var(--ink-secondary)',
          }}
        >
          <span>
            <strong>Corpus:</strong> 481,123 Agmarknet records (119,983 Tomato quotes, 217 days)
          </span>
          <span>
            <strong>Topology:</strong> 1,054 canonical mandis · 16,805 spatial edges
          </span>
          <span>
            <strong>Runtime:</strong> 38.06 ms ST-GNN v2 · 20.99 ms Multi-Origin VI
          </span>
        </div>

        <div className="paper-abstract">
          <div className="paper-abstract-label">Abstract</div>
          <p
            style={{
              fontFamily: 'var(--font-serif)',
              fontSize: '1.01rem',
              lineHeight: 1.72,
              color: 'var(--ink-body)',
              margin: '0 0 0.75rem',
            }}
          >
            Broadcasting agricultural price forecasts directly to smallholder farmers triggers a
            classic <em>Performative Prediction</em> failure <Cite ids={[8]} />: when an advisory
            platform highlights a high-price terminal market without accounting for arrival
            congestion, uncoordinated farmers herd toward that terminal, collapsing clearing prices
            while starving neighboring regional markets. We close the loop from spatio-temporal
            forecasting to game-theoretic dispatch across India&rsquo;s Agricultural Produce Market
            Committee (APMC) network through a unified four-layer framework: (1) a leak-free Causal
            Dilated TCN + <code>GATv2</code> model (<code>ST_GNN v2</code>) over 1,054 canonically
            disambiguated markets trained with missing-day masking, (2) validation-fit temperature
            and class-bias calibration paired with a Bayesian log-odds exogenous disruption gate and
            saliency-grounded advisories, (3) a Byzantine-resilient Multi-Origin Pairwise
            Frank&ndash;Wolfe Variational Inequality (VI) solver grounded in primary Reserve Bank of
            India (RBI) and NABCONS parameters, and (4) a <code>Mesa 3.5</code> agent-based
            simulator incorporating Kahneman&ndash;Tversky Prospect Theory (&lambda; = 2.25) and
            non-circular simulator&ndash;planner misspecification. Across 6,233 held-out embargoed
            Tomato targets, <code>ST_GNN v2</code> achieves peak Spike Average Precision (0.4427) and
            +0.0443 Crash AP over its no-graph backbone, while calibration reduces Crash ECE by
            80.1%. In closed-loop experiments, greedy price-chasing destroys 23.9% of status-quo
            farmer profit, whereas Wardrop routing raises profit by +65.43% and lowers price
            dispersion by 65.42% even under severe misspecification, alongside exact 50% Byzantine
            cartel immunity.
          </p>
          <div
            style={{
              fontFamily: 'var(--font-sans)',
              fontSize: '0.78rem',
              color: 'var(--ink-secondary)',
            }}
          >
            <strong>Keywords:</strong> Performative Prediction · Spatio-Temporal Graph Neural
            Networks · Pairwise Frank&ndash;Wolfe · Variational Inequality · Byzantine Spatial
            Consensus · Prospect Theory · Agricultural Supply Chains
          </div>
        </div>
      </div>

      {/* Interactive Phase Progression Map */}
      <div className="interactive-panel">
        <div className="interactive-panel-header">
          <div>
            <div className="interactive-kicker">Research Progression Chronicle</div>
            <h4 className="interactive-title">
              Nine Iterative Research &amp; Engineering Phases (Phases 1 &rarr; 6E)
            </h4>
            <p
              style={{
                fontFamily: 'var(--font-sans)',
                fontSize: '0.8rem',
                color: 'var(--ink-secondary)',
                margin: '0.2rem 0 0',
              }}
            >
              Select any phase below to inspect its modules, core finding, and jump directly to its
              detailed section in the manuscript.
            </p>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '0.4rem',
            marginBottom: '1rem',
          }}
        >
          {PHASE_CHRONICLE.map((item, idx) => (
            <button
              key={item.phase}
              type="button"
              onClick={() => setSelectedPhaseIdx(idx)}
              className={`paper-btn ${idx === selectedPhaseIdx ? 'active' : ''}`}
            >
              {item.phase}
            </button>
          ))}
        </div>

        <div
          style={{
            padding: '0.9rem 1rem',
            background: 'var(--paper-tint)',
            border: '1px solid var(--paper-rule)',
            borderRadius: '4px',
            display: 'grid',
            gridTemplateColumns: 'minmax(0, 1fr) auto',
            gap: '1rem',
            alignItems: 'center',
          }}
        >
          <div>
            <div
              style={{
                fontFamily: 'var(--font-serif)',
                fontSize: '1.05rem',
                fontWeight: 600,
                color: 'var(--ink-primary)',
                marginBottom: '0.25rem',
              }}
            >
              {selected.phase}: {selected.title}
            </div>
            <div style={{ fontSize: '0.83rem', color: 'var(--ink-body)', marginBottom: '0.35rem' }}>
              {selected.breakthrough}
            </div>
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                gap: '0.4rem 1.1rem',
                fontSize: '0.76rem',
                color: 'var(--ink-secondary)',
              }}
            >
              <span>
                <strong>Modules:</strong> <code>{selected.modules}</code>
              </span>
              <span>
                <strong>Verified Result:</strong>{' '}
                <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-forest)' }}>
                  {selected.keyMetric}
                </span>
              </span>
            </div>
          </div>
          <a
            href={`#${selected.anchor}`}
            className="paper-btn"
            style={{ textDecoration: 'none', whiteSpace: 'nowrap' }}
          >
            Read Section &rarr;
          </a>
        </div>
      </div>
    </section>
  );
};
