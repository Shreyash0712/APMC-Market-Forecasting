/**
 * File: web/src/components/paper/Section1Introduction.tsx
 * Role: Section 1 — Introduction & The Performative Prediction Paradox
 * Description: Frames the Indian TOP horticultural volatility problem, explains the
 * Performative Prediction herding paradox, summarizes the four core technical
 * challenges, and provides an interactive 2-day cobweb vs. Wardrop explorer.
 * Dependencies: react, ../../services/mesaSimulationEngine.ts, ../common/MathBlock.tsx,
 * ./PaperPrimitives.tsx
 */

import React, { useMemo, useState } from 'react';
import { runAgentBasedSimulation } from '../../services/mesaSimulationEngine';
import { InlineMath } from '../common/MathBlock';
import { Cite, InteractivePanel, PaperFigure } from './PaperPrimitives';

export const Section1Introduction: React.FC = () => {
  const [regimeMode, setRegimeMode] = useState<'herding' | 'wardrop'>('herding');
  const [selectedDay, setSelectedDay] = useState<number>(15);

  const sim = useMemo(
    () =>
      runAgentBasedSimulation({
        numAgents: 500,
        horizonDays: 30,
        adherenceRatePct: regimeMode === 'wardrop' ? 100 : 0,
      }),
    [regimeMode]
  );

  const dayRecord = sim.records[Math.min(sim.records.length - 1, Math.max(0, selectedDay - 1))];

  return (
    <section id="sec-1-intro" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">1. Introduction &amp; The Performative Prediction Paradox</h2>

      <div className="paper-prose paper-column">
        <p>
          Extreme price volatility across India&rsquo;s Tomato, Onion, and Potato (TOP) supply chains
          creates recurring distress for smallholder producers and sharp retail inflation for
          consumers <Cite ids={[2]} />. Across regional Agricultural Produce Market Committees (APMCs,
          commonly known as <em>mandis</em>), localized oversupply routinely pushes farm-gate
          clearing prices below harvesting and transport costs at one wholesale hub while
          neighboring districts experience acute shortages and price spikes. Perishability magnifies
          this spatial mismatch: national post-harvest audits by NABCONS document <strong>11.62%</strong>{' '}
          cumulative losses for tomatoes&mdash;comprising 8.37% during farm-level handling and 3.25%
          during market transit and auctioning <Cite ids={[3]} />. Meanwhile, Reserve Bank of India
          (RBI) value-chain decompositions show tomato farmers capture only <strong>33.5%</strong>{' '}
          of the final consumer rupee <Cite ids={[2]} />.
        </p>

        <p>
          Most existing agricultural advisory tools treat price forecasting as a passive supervised
          learning task: predict next week&rsquo;s modal price at each market from historical logs
          and recommend the single highest-paying destination to farmers. Viewed through the lens of{' '}
          <em>Performative Prediction</em> <Cite ids={[8]} />, this design is mathematically
          self-defeating. Wholesale mandi prices are not exogenous constants; they decay steeply once
          arriving tonnage exceeds physical buyer absorption and cold-storage capacity. When
          thousands of farmers receive the same &ldquo;best market&rdquo; alert, they herd toward a
          single terminal, triggering severe arrival gluts and two-day cobweb boom-and-bust cycles.
          As our agent-based experiments confirm in Section 7.2, broadcasting uncoordinated price
          forecasts leaves farmers <strong>23.9% to 54.3% worse off</strong> than dispatching
          blindly to their nearest local market.
        </p>

        <h3 className="paper-h3">1.1 Four Interconnected Research Challenges</h3>
        <ol>
          <li>
            <strong>Missing-Data Artifacts &amp; Probability Miscalibration:</strong> Public
            Agmarknet feeds exhibit frequent holidays and intermittent non-reporting. Imputing missing
            days with zeros fabricates artificial &ldquo;zero-price crash&rdquo; labels that inflate
            apparent accuracy, while inverse-frequency loss weighting skews predicted probabilities
            and corrupts downstream risk penalties.
          </li>
          <li>
            <strong>Exogenous Shock Blindness &amp; Behavioral Abandonment:</strong> Historical price
            series cannot foresee monsoon corridor floods or transporter strikes. Furthermore, under
            Kahneman&ndash;Tversky Prospect Theory (<InlineMath math="\lambda = 2.25" />{' '}
            <Cite ids={[5]} />
            ), loss-averse farmers abandon an advisory system once false-alarm losses cross a
            critical precision boundary <InlineMath math="q^*(\lambda)" />, even when the
            system&rsquo;s expected monetary return is strictly positive.
          </li>
          <li>
            <strong>Asymmetric Multi-Origin Congestion &amp; Cartel Spoofing:</strong> When multiple
            production clusters ship concurrently to shared terminal mandis, corridor-specific
            transit spoilage breaks Beckmann potential symmetry, requiring a Variational Inequality
            (VI) formulation. Simultaneously, colluding intermediaries can spoof posted auction
            prices to bait farmers into congested arrival traps.
          </li>
          <li>
            <strong>Circular Validation Bias:</strong> Testing an equilibrium router inside a
            simulator governed by the exact deterministic demand parameters used by the optimizer
            creates a circular feedback loop that overstates real-world robustness.
          </li>
        </ol>
      </div>

      <InteractivePanel
        kicker="Interactive Demonstration · Performative Feedback"
        title="Uncoordinated Herding (2-Day Cobweb) vs. Wardrop User Equilibrium"
        description="Toggle the broadcast regime and scrub across days 1–30 (500 heterogeneous farmers, 1–5 t/day) to observe how single-target broadcasting induces cobweb crashes while mixed-strategy Wardrop routing equalizes clearing prices."
        action={
          <div style={{ display: 'flex', gap: '0.4rem' }}>
            <button
              type="button"
              className={`paper-btn ${regimeMode === 'herding' ? 'active' : ''}`}
              onClick={() => setRegimeMode('herding')}
            >
              Uncoordinated Herding
            </button>
            <button
              type="button"
              className={`paper-btn ${regimeMode === 'wardrop' ? 'active' : ''}`}
              onClick={() => setRegimeMode('wardrop')}
            >
              Wardrop Equilibrium
            </button>
          </div>
        }
      >
        <div className="paper-control" style={{ marginBottom: '0.85rem' }}>
          <div className="paper-control-label">
            <span>Inspect Trading Day</span>
            <span className="paper-control-val">Day {selectedDay} / 30</span>
          </div>
          <input
            type="range"
            aria-label="Inspect Trading Day"
            min={1}
            max={30}
            value={selectedDay}
            onChange={(e) => setSelectedDay(Number(e.target.value))}
          />
        </div>

        <div className="paper-stat-strip">
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Market A Clearing (Day {selectedDay})</div>
            <div className="paper-stat-value">
              INR{' '}
              {(regimeMode === 'wardrop'
                ? dayRecord.marketAPriceWardrop
                : dayRecord.marketAPriceBase
              ).toLocaleString()}
              /t
            </div>
            <div className="paper-stat-sub">Baseline price: INR 25,000/t</div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Market B Clearing (Day {selectedDay})</div>
            <div className="paper-stat-value">
              INR{' '}
              {(regimeMode === 'wardrop'
                ? dayRecord.marketBPriceWardrop
                : dayRecord.marketBPriceBase
              ).toLocaleString()}
              /t
            </div>
            <div className="paper-stat-sub">Baseline price: INR 15,000/t</div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">30-Day Mean PDI (CV)</div>
            <div
              className="paper-stat-value"
              style={{
                color: regimeMode === 'wardrop' ? 'var(--accent-forest)' : 'var(--accent-crimson)',
              }}
            >
              {(regimeMode === 'wardrop' ? sim.meanPdiWardrop : sim.meanPdiBase).toFixed(4)}
            </div>
            <div className="paper-stat-sub">
              {regimeMode === 'wardrop'
                ? `-${sim.volatilityReductionPct}% dispersion vs herding`
                : 'Severe 2-day cobweb oscillation'}
            </div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Mean Daily Farmer Profit</div>
            <div
              className="paper-stat-value"
              style={{
                color:
                  (regimeMode === 'wardrop' ? sim.meanProfitWardrop : sim.meanProfitBase) >= 0
                    ? 'var(--accent-forest)'
                    : 'var(--accent-crimson)',
              }}
            >
              INR{' '}
              {(regimeMode === 'wardrop'
                ? sim.meanProfitWardrop
                : sim.meanProfitBase
              ).toLocaleString()}
            </div>
            <div className="paper-stat-sub">Net of freight, spoilage &amp; 2% fee</div>
          </div>
        </div>
      </InteractivePanel>

      <PaperFigure
        number="1"
        src="/visuals/07_spatial_mandi_network.png"
        alt="Canonical Indian APMC spatial mandi network with 1,054 nodes and 16,805 edges"
        caption="Canonical Indian APMC spatial network (N = 1,054 disambiguated markets, E = 16,805 sparse Haversine Gaussian edges at sigma = 100 km, top-16 pruning) constructed in Phase 1 to model regional supply contagion."
      />
    </section>
  );
};
