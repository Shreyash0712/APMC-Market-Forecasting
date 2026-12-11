/**
 * File: web/src/components/paper/Section5Phase4Explainability.tsx
 * Role: Section 5 (Phase 4) — Neuro-Symbolic Explainability & Bayesian Disruption Gate
 * Description: Covers the 3-tier XAI pipeline (GATv2 attention + input saliency,
 * Tavily retrieval, Groq Qwen3.8-27b with deterministic offline fallback), Fidelity+/-
 * verification, Compliance Trust Spectrum, Flood Disruption Shield, and an
 * interactive Bayesian Log-Odds Gate playground.
 * Dependencies: react, ../../services/bayesianGate.ts, ../../data/researchConstants.ts,
 * ../common/MathBlock.tsx, ./PaperPrimitives.tsx
 */

import React, { useMemo, useState } from 'react';
import { SHOCK_SCENARIOS, TRUST_SPECTRUM_DATA } from '../../data/researchConstants';
import { evaluateBayesianGate } from '../../services/bayesianGate';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { Cite, InteractivePanel, PaperFigure } from './PaperPrimitives';

export const Section5Phase4Explainability: React.FC = () => {
  const [selectedId, setSelectedId] = useState<string>('monsoon_flood_2023');
  const active = SHOCK_SCENARIOS.find((s) => s.id === selectedId) ?? SHOCK_SCENARIOS[0];
  const [shockS, setShockS] = useState<number>(active.shockSignal);
  const [accessR, setAccessR] = useState<number>(active.accessibilityRatio);

  const pickScenario = (id: string) => {
    setSelectedId(id);
    const found = SHOCK_SCENARIOS.find((s) => s.id === id);
    if (found) {
      setShockS(found.shockSignal);
      setAccessR(found.accessibilityRatio);
    }
  };

  const gate = useMemo(
    () => evaluateBayesianGate({ Stable: 0.1, Crash: 0.85, Spike: 0.05 }, shockS, accessR, 1.5),
    [shockS, accessR]
  );

  return (
    <section id="sec-5-phase4" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">
        5. Phase 4: Neuro-Symbolic Explainability &amp; Bayesian Disruption Overrides
      </h2>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">
          5.1 Three-Tier XAI Architecture &amp; Fidelity Verification
        </h3>
        <p>
          Loss-averse smallholders reject black-box routing alerts. Phase 4 introduced a three-tier
          neuro-symbolic pipeline: (1) <code>src/explainability/graph_explainer.py</code> calls{' '}
          <code>ST_GNN.forward_with_attention()</code> directly (zero forward-pass duplication) to
          extract <code>GATv2</code> edge attention coefficients <InlineMath math="\alpha_{ij}" />{' '}
          and multi-channel input gradient saliency via <code>torch.autograd.grad</code> without
          mutating parameter <code>.grad</code> buffers; (2){' '}
          <code>src/explainability/news_retriever.py</code> queries Tavily Search for localized
          weather or strike disruptions (returning <code>[]</code> cleanly offline); and (3){' '}
          <code>src/explainability/advisory_generator.py</code> synthesizes grounded 2&ndash;3
          sentence farmer bulletins via Groq (<code>qwen/qwen3.8-27b</code>, stripping
          prompt-injection markers) while reverting automatically to an attribution-grounded
          deterministic template when APIs are unavailable.
        </p>

        <p>
          Auditing explanation faithfulness via Pope et al. <Cite ids={[13]} /> perturbation metrics
          (<code>scripts/test_fidelity.py</code>) yields{' '}
          <strong>
            <code>Fidelity-</code> (Sufficiency) = 0.0459
          </strong>{' '}
          (passing the <code>&lt; 0.30</code> threshold) and{' '}
          <strong>
            <code>Fidelity+</code> (Comprehensiveness) = +0.1566
          </strong>{' '}
          (classified as moderate against <code>&gt; 0.20</code>; Section 7.1 decomposes this exact
          root cause via temporal skip connections and self-loops). In 25-day{' '}
          <code>800</code>-farmer Mesa simulations (<code>scripts/test_trust_simulation.py</code>),
          raising explainable-AI compliance collapses PDI from <strong>0.7420</strong> (0% herding,
          INR 689.56/day) to <strong>0.1883</strong> at 85% explainable trust (peak profit{' '}
          <strong>INR 17,785.28/day</strong>) and <strong>0.1466</strong> at 100% equilibrium (
          <strong>&minus;80.24%</strong> volatility reduction), while dynamic flood rerouting (
          <code>R_access = 0.15</code> on Market A) shields <strong>+7.83%</strong> daily farmer
          profit (INR 14,128.50 &rarr; INR 15,234.86).
        </p>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 2a.</strong> Phase 4 Compliance Trust Spectrum (800 synthetic farmers, 25-day
          mean, <code>scripts/test_trust_simulation.py</code>).
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Compliance Regime</th>
              <th className="num">Mean PDI</th>
              <th className="num">Mean Farmer Profit (INR/d)</th>
              <th>Macroeconomic Regime Interpretation</th>
            </tr>
          </thead>
          <tbody>
            {TRUST_SPECTRUM_DATA.map((row) => (
              <tr
                key={row.compliance}
                className={row.compliance.includes('85%') ? 'row-highlight' : ''}
              >
                <td style={{ fontWeight: 600 }}>{row.compliance}</td>
                <td className="num">{row.pdi.toFixed(4)}</td>
                <td className="num">+{row.profit.toLocaleString()}</td>
                <td>{row.outcome}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">5.2 Bayesian Log-Odds Exogenous Disruption Gate</h3>
        <p>
          Because historical price series cannot anticipate physical shocks before they appear in
          auction logs, <code>src/explainability/exogenous_gate.py</code> fuses verified supply
          disruption <InlineMath math="S \in [-1, 1]" /> (from <code>-1</code> bumper glut to{' '}
          <code>+1</code> supply destruction) and corridor accessibility{' '}
          <InlineMath math="R \in [0, 1]" /> into effective shock{' '}
          <InlineMath math="S_{\text{eff}} = \mathrm{clip}(S + 0.4(1 - R), -1, 1)" /> and updates
          the neural prior <InlineMath math="\mathbf{p}_{\text{prior}}" /> over{' '}
          <code>[Stable, Crash, Spike]</code> in log-odds space:
        </p>

        <MathBlock
          math="\mathbf{p}_{\text{post}} = \mathrm{softmax}\!\left(\log \mathbf{p}_{\text{prior}} + \beta S_{\text{eff}} \mathbf{L}(S_{\text{eff}})\right), \qquad \beta = 1.5."
          caption="Equation (5): Bayesian log-odds gate with asymmetric likelihood ratios L = [-0.6, -2.5, +2.2] (disruption) or [-0.5, +2.0, -2.2] (glut)."
        />
      </div>

      <InteractivePanel
        kicker="Interactive Gate · Phase 4 Bayesian Log-Odds Override"
        title="Exogenous Shock Override Lab (Prior: 85.0% Crash, 10.0% Stable, 5.0% Spike)"
        description="Select a verified historical shock fixture or scrub supply disruption S and road accessibility R to observe real-time log-odds posterior overrides."
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.9rem' }}>
          {SHOCK_SCENARIOS.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => pickScenario(s.id)}
              className={`paper-btn ${selectedId === s.id ? 'active' : ''}`}
            >
              {s.title.split(' (')[0]}
            </button>
          ))}
        </div>

        <div className="paper-control-grid">
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Supply Disruption S</span>
              <span className="paper-control-val">{shockS.toFixed(2)}</span>
            </div>
            <input
              type="range"
              aria-label="Supply Disruption S"
              min={-1.0}
              max={1.0}
              step={0.05}
              value={shockS}
              onChange={(e) => setShockS(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Road Accessibility R</span>
              <span className="paper-control-val">{(accessR * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              aria-label="Road Accessibility R"
              min={0.05}
              max={1.0}
              step={0.05}
              value={accessR}
              onChange={(e) => setAccessR(Number(e.target.value))}
            />
          </div>
          <div className="paper-control" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
            <div className="paper-stat-label">Gate Decision</div>
            <div
              className="paper-stat-value"
              style={{
                color: gate.overrideOccurred ? 'var(--accent-cobalt)' : 'var(--accent-ochre)',
              }}
            >
              {gate.originalPrediction} &rarr; {gate.updatedPrediction}{' '}
              ({gate.overrideOccurred ? 'OVERRULED' : 'CONFIRMED'})
            </div>
          </div>
        </div>

        <div className="paper-stat-strip" style={{ marginBottom: 0 }}>
          {(['Stable', 'Crash', 'Spike'] as const).map((cls) => {
            const p = gate.updatedProbs[cls] * 100;
            const isTop = gate.updatedPrediction === cls;
            return (
              <div key={cls} className="paper-stat-cell">
                <div className="paper-stat-label">
                  Posterior P({cls}) {isTop ? '· Dominant' : ''}
                </div>
                <div className="paper-stat-value">{p.toFixed(2)}%</div>
                <div
                  style={{
                    marginTop: '0.35rem',
                    height: '5px',
                    width: '100%',
                    background: '#e2dfd7',
                    borderRadius: '2px',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, p)}%`,
                      height: '100%',
                      background:
                        cls === 'Crash'
                          ? 'var(--accent-crimson)'
                          : cls === 'Spike'
                            ? 'var(--accent-ochre)'
                            : 'var(--accent-forest)',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </InteractivePanel>

      <div className="paper-grid-2">
        <PaperFigure
          number="3"
          src="/visuals/02_compliance_trust_spectrum.png"
          alt="Phase 4 compliance trust spectrum across 800 synthetic farmers"
          caption="Compliance trust spectrum (800 farmers, 25 days): PDI declines from 0.7420 (0% herding) to 0.1466 (100% equilibrium), while mean profit peaks at INR 17,785.28/day under 85% explainable trust."
        />
        <PaperFigure
          number="4"
          src="/visuals/03_flood_disruption_rerouting.png"
          alt="Phase 4 dynamic flood disruption rerouting protecting farmer profits"
          caption="Dynamic flood disruption shield (R_access = 0.15 on Market A): distance impedance scaling d_eff = d / max(0.05, R) reroutes arrivals to Markets B/C and protects +7.83% daily profit."
        />
      </div>
    </section>
  );
};
