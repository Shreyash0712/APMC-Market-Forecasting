/**
 * File: web/src/components/paper/Section4Phase3Simulation.tsx
 * Role: Section 4 (Phase 3) — Mesa 3.5 Agent-Based Modeling & Prospect Theory
 * Description: Details the Mesa 3.5 multi-agent simulation (1,000 heterogeneous
 * farmers, Kahneman-Tversky loss aversion lambda=2.25, Price Dispersion Index),
 * reports verified Phase 3 metrics (-79.50% PDI collapse), and embeds an
 * interactive SVG trajectory explorer powered by mesaSimulationEngine.ts.
 * Dependencies: react, ../../services/mesaSimulationEngine.ts,
 * ../common/MathBlock.tsx, ./PaperPrimitives.tsx
 */

import React, { useMemo, useState } from 'react';
import { runAgentBasedSimulation } from '../../services/mesaSimulationEngine';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { Cite, InteractivePanel, PaperFigure } from './PaperPrimitives';

export const Section4Phase3Simulation: React.FC = () => {
  const [numAgents, setNumAgents] = useState<number>(500);
  const [horizonDays, setHorizonDays] = useState<number>(30);
  const [adherencePct, setAdherencePct] = useState<number>(100);

  const sim = useMemo(
    () =>
      runAgentBasedSimulation({
        numAgents,
        horizonDays,
        adherenceRatePct: adherencePct,
      }),
    [numAgents, horizonDays, adherencePct]
  );

  // Minimalist SVG Plot Dimensions
  const W = 760;
  const H = 220;
  const pad = { top: 18, right: 20, bottom: 30, left: 54 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;

  const getX = (day: number) =>
    pad.left + ((day - 1) / Math.max(1, horizonDays - 1)) * iw;
  const getYPdi = (pdi: number) =>
    pad.top + ih - (Math.min(1.0, Math.max(0.0, pdi)) / 1.0) * ih;
  const getYPrice = (price: number) =>
    pad.top + ih - (Math.min(28000, Math.max(0, price)) / 28000) * ih;

  const pathPdiBase = sim.records
    .map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPdi(r.pdiBase).toFixed(1)}`)
    .join(' ');
  const pathPdiWardrop = sim.records
    .map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPdi(r.pdiWardrop).toFixed(1)}`)
    .join(' ');
  const pathPriceABase = sim.records
    .map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketAPriceBase).toFixed(1)}`)
    .join(' ');
  const pathPriceAWardrop = sim.records
    .map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketAPriceWardrop).toFixed(1)}`)
    .join(' ');

  return (
    <section id="sec-4-phase3" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">
        4. Phase 3: Agent-Based Simulation (<code>Mesa 3.5</code>) &amp; Prospect Theory
      </h2>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">4.1 Heterogeneous Farmers &amp; Kahneman&ndash;Tversky Loss Aversion</h3>
        <p>
          Static equilibrium solvers cannot by themselves prove stability when human farmers react
          adaptively to yesterday&rsquo;s auction prices. In Phase 3, we built{' '}
          <code>APMCMesaModel</code> and <code>FarmerAgent</code> inside <code>Mesa 3.5.1</code>{' '}
          <Cite ids={[14]} /> (<code>src/simulation/model.py</code>, <code>agents.py</code>,{' '}
          <code>metrics.py</code>). Each of <strong>1,000 autonomous agents</strong> draws a
          heterogeneous daily harvest load (<InlineMath math="1.0\text{--}5.0\text{ t}" />, totaling
          ~3,000 t/day against <code>[500, 300, 200]</code> t regional capacities) using isolated
          deterministic Mesa RNGs (<code>seed=42</code>).
        </p>

        <p>
          Rather than assuming robotic risk neutrality, compliant farmers modulate the Wardrop
          probability vector using <strong>Kahneman&ndash;Tversky Prospect Theory</strong>{' '}
          <Cite ids={[5]} /> with loss-aversion multiplier <InlineMath math="\lambda = 2.25" /> and
          diminishing sensitivity exponent <InlineMath math="\alpha = \beta = 0.88" /> against each
          mandi&rsquo;s rolling downside crash risk, while non-compliant fraction{' '}
          <InlineMath math="1 - \theta" /> herds toward the highest prior clearing price (explicitly
          buffered in the router via <code>background_volumes</code>). Crucially, routing queries
          pass pre-congestion <code>baseline_price</code> rather than yesterday&rsquo;s congested
          price to prevent double inverse-demand decay. Regional stabilization is quantified by the{' '}
          <strong>Price Dispersion Index (PDI)</strong>, defined as the spatial coefficient of
          variation:
        </p>

        <MathBlock
          math="\mathrm{PDI}(t) = \frac{\sigma(P_1(t), \dots, P_M(t))}{\mu(P_1(t), \dots, P_M(t))}, \qquad v(\Delta r) = \begin{cases} (\Delta r)^{0.88} & \Delta r \ge 0 \\ -\lambda (-\Delta r)^{0.88} & \Delta r < 0 \end{cases}."
          caption="Equation (4): Spatial Price Dispersion Index (PDI) and Prospect Theory value weighting (lambda = 2.25)."
        />

        <h3 className="paper-h3">4.2 Verified 30-Day Simulation Efficacy (<code>seed=42</code>)</h3>
        <p>
          Across a deterministic 30-day run of 1,000 farmers (<code>scripts/run_simulation.py</code>
          ), uncoordinated herding induces violent 2-day cobweb crashes between Markets A and B
          while completely starving Market C (0 t arriving, nominal INR 10,000 untouched). Wardrop +
          Prospect Theory routing collapses <strong>PDI by &minus;79.50%</strong> (from{' '}
          <strong>0.7858</strong> to <strong>0.1611</strong>) and lifts mean daily farmer profit from
          a net loss of <strong>&minus;INR 891.63/day</strong> to{' '}
          <strong>+INR 10,834.55/day</strong>.
        </p>
      </div>

      <InteractivePanel
        kicker="Interactive Simulator · Phase 3 Mesa 3.5 Runtime"
        title="Client-Side Agent-Based Simulation (Herding vs. Wardrop + Prospect Theory)"
        description="Adjust synthetic farmer count, simulation horizon, and equilibrium compliance rate to execute the browser-native ABM loop and compare Market A clearing stability and regional PDI."
      >
        <div className="paper-control-grid">
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Farmer Agents</span>
              <span className="paper-control-val">{numAgents}</span>
            </div>
            <input
              type="range"
              aria-label="Farmer Agents"
              min={100}
              max={1000}
              step={100}
              value={numAgents}
              onChange={(e) => setNumAgents(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Horizon Days</span>
              <span className="paper-control-val">{horizonDays} days</span>
            </div>
            <input
              type="range"
              aria-label="Horizon Days"
              min={10}
              max={60}
              step={5}
              value={horizonDays}
              onChange={(e) => setHorizonDays(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Equilibrium Adherence</span>
              <span className="paper-control-val">{adherencePct}%</span>
            </div>
            <input
              type="range"
              aria-label="Equilibrium Adherence"
              min={0}
              max={100}
              step={5}
              value={adherencePct}
              onChange={(e) => setAdherencePct(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="paper-stat-strip">
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Baseline Herding PDI</div>
            <div className="paper-stat-value" style={{ color: 'var(--accent-crimson)' }}>
              {sim.meanPdiBase.toFixed(4)}
            </div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Wardrop Intervention PDI</div>
            <div className="paper-stat-value" style={{ color: 'var(--accent-cobalt)' }}>
              {sim.meanPdiWardrop.toFixed(4)} (-{sim.volatilityReductionPct}%)
            </div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Baseline Mean Profit</div>
            <div className="paper-stat-value" style={{ color: 'var(--accent-crimson)' }}>
              INR {sim.meanProfitBase.toLocaleString()}/d
            </div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Wardrop Mean Profit</div>
            <div className="paper-stat-value" style={{ color: 'var(--accent-forest)' }}>
              INR {sim.meanProfitWardrop.toLocaleString()}/d
            </div>
          </div>
        </div>

        <div className="paper-grid-2" style={{ marginTop: '0.85rem' }}>
          <div style={{ background: 'var(--paper-tint)', padding: '0.75rem', borderRadius: '4px', border: '1px solid var(--paper-rule)' }}>
            <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--ink-primary)', marginBottom: '0.35rem' }}>
              Market A Clearing Price Trajectory (INR/t)
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
              {[0, 7000, 14000, 21000, 28000].map((v) => (
                <g key={v}>
                  <line
                    x1={pad.left}
                    x2={W - pad.right}
                    y1={getYPrice(v)}
                    y2={getYPrice(v)}
                    stroke="#e2dfd7"
                    strokeWidth={1}
                  />
                  <text
                    x={pad.left - 6}
                    y={getYPrice(v) + 3}
                    textAnchor="end"
                    fontSize={10}
                    fill="#71717a"
                  >
                    {(v / 1000).toFixed(0)}k
                  </text>
                </g>
              ))}
              <path d={pathPriceABase} fill="none" stroke="#991b1b" strokeWidth={1.6} strokeDasharray="4 3" opacity={0.85} />
              <path d={pathPriceAWardrop} fill="none" stroke="#1e40af" strokeWidth={2.2} />
            </svg>
            <div style={{ fontSize: '0.7rem', color: 'var(--ink-secondary)', marginTop: '0.25rem' }}>
              <span style={{ color: '#991b1b', fontWeight: 600 }}>--- Herding</span> &nbsp;|&nbsp;{' '}
              <span style={{ color: '#1e40af', fontWeight: 600 }}>&#8212; Wardrop UE</span>
            </div>
          </div>

          <div style={{ background: 'var(--paper-tint)', padding: '0.75rem', borderRadius: '4px', border: '1px solid var(--paper-rule)' }}>
            <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--ink-primary)', marginBottom: '0.35rem' }}>
              Daily Price Dispersion Index (PDI = CV)
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
              {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
                <g key={v}>
                  <line
                    x1={pad.left}
                    x2={W - pad.right}
                    y1={getYPdi(v)}
                    y2={getYPdi(v)}
                    stroke="#e2dfd7"
                    strokeWidth={1}
                  />
                  <text
                    x={pad.left - 6}
                    y={getYPdi(v) + 3}
                    textAnchor="end"
                    fontSize={10}
                    fill="#71717a"
                  >
                    {v.toFixed(2)}
                  </text>
                </g>
              ))}
              <path d={pathPdiBase} fill="none" stroke="#991b1b" strokeWidth={1.6} strokeDasharray="4 3" opacity={0.85} />
              <path d={pathPdiWardrop} fill="none" stroke="#166534" strokeWidth={2.2} />
            </svg>
            <div style={{ fontSize: '0.7rem', color: 'var(--ink-secondary)', marginTop: '0.25rem' }}>
              <span style={{ color: '#991b1b', fontWeight: 600 }}>--- Herding PDI</span> &nbsp;|&nbsp;{' '}
              <span style={{ color: '#166534', fontWeight: 600 }}>&#8212; Wardrop PDI</span>
            </div>
          </div>
        </div>
      </InteractivePanel>

      <PaperFigure
        number="2"
        src="/visuals/01_simulation_herding_vs_wardrop.png"
        alt="Phase 3 Mesa 3.5 simulation comparing Herding vs Wardrop Equilibrium over 30 days"
        caption="Phase 3 Mesa 3.5 deterministic run (1,000 farmers, 30 days, seed=42): uncoordinated herding triggers 2-day cobweb crashes (PDI 0.7858, profit -INR 891.63/day), whereas Wardrop + Prospect Theory routing collapses PDI by -79.50% to 0.1611 and recovers +INR 10,834.55/day."
      />
    </section>
  );
};
