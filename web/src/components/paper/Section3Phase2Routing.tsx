/**
 * File: web/src/components/paper/Section3Phase2Routing.tsx
 * Role: Section 3 (Phase 2) — Literature-Grounded Economics & Wardrop Equilibrium Routing
 * Description: Presents the primary-literature Parameter Provenance Table (Table 1),
 * the RBI inverse-price-flexibility vs. demand-elasticity audit, piecewise-exponential
 * inverse demand, Beckmann potential, Pairwise Frank-Wolfe, and an interactive
 * single-origin Wardrop equilibrium explorer.
 * Dependencies: react, ../../data/paperData.ts, ../../services/frankWolfeSolver.ts,
 * ../common/MathBlock.tsx, ./PaperPrimitives.tsx
 */

import React, { useMemo, useState } from 'react';
import { PARAMETER_PROVENANCE_ROWS } from '../../data/paperData';
import {
  calculateTransportCost,
  computeSpoilageFactor,
  inverseDemandFunction,
  solveSingleOriginWardrop,
} from '../../services/frankWolfeSolver';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { AuditNote, Cite, InteractivePanel } from './PaperPrimitives';

const SINGLE_ORIGIN_MANDIS = [
  { name: 'Market A (Premium)', basePrice: 25000, capacity: 200, distanceKm: 120 },
  { name: 'Market B (Standard)', basePrice: 15000, capacity: 150, distanceKm: 40 },
  { name: 'Market C (Local)', basePrice: 10000, capacity: 100, distanceKm: 10 },
];

export const Section3Phase2Routing: React.FC = () => {
  const [supplyTonnes, setSupplyTonnes] = useState<number>(500);
  const [dieselPrice, setDieselPrice] = useState<number>(90);
  const [gamma, setGamma] = useState<number>(0.721);
  const [apmcFeePct, setApmcFeePct] = useState<number>(2.0);

  const wardropResult = useMemo(() => {
    const basePrices = SINGLE_ORIGIN_MANDIS.map((m) => m.basePrice);
    const caps = SINGLE_ORIGIN_MANDIS.map((m) => m.capacity);
    const dists = SINGLE_ORIGIN_MANDIS.map((m) => m.distanceKm);
    const fee = apmcFeePct / 100;

    const split = solveSingleOriginWardrop(
      basePrices,
      caps,
      dists,
      supplyTonnes,
      fee,
      dieselPrice,
      15.0,
      gamma
    );

    return SINGLE_ORIGIN_MANDIS.map((m, idx) => {
      const allocTonnes = split[idx] * supplyTonnes;
      const clearPrice = inverseDemandFunction(m.basePrice, allocTonnes, m.capacity, gamma);
      const spoil = computeSpoilageFactor(m.distanceKm);
      const freight = calculateTransportCost(m.distanceKm, 1.0, dieselPrice, 15.0);
      const netPayoff = clearPrice * spoil * (1 - fee) - freight;
      return {
        ...m,
        sharePct: split[idx] * 100,
        allocTonnes,
        clearPrice,
        spoilageLossPct: (1 - spoil) * 100,
        freightPerTonne: freight,
        netPayoff,
      };
    });
  }, [supplyTonnes, dieselPrice, gamma, apmcFeePct]);

  return (
    <section id="sec-3-phase2" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">
        3. Phase 2: Literature-Grounded Economics &amp; Wardrop Equilibrium Routing
      </h2>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">3.1 Primary Literature Provenance &amp; Elasticity Audit</h3>
        <p>
          To eliminate arbitrary magic constants, Phase 2 (later audited against primary PDFs in
          Phase 6D) grounded every economic parameter in Reserve Bank of India (RBI), NABCONS,
          Kumar et al., and state APMC statutory schedules (Table 1). Trucks operating at{' '}
          <InlineMath math="\bar{v} = 40\text{ km/h}" /> incur corridor transit time{' '}
          <InlineMath math="t_{oj} = d_{oj}^{\text{eff}} / \bar{v}" /> and linear perishability{' '}
          <InlineMath math="s_{oj} = \mathrm{clip}(1 - t_{oj}\delta, 0, 1)" /> with{' '}
          <InlineMath math="\delta = 0.001\text{/hr}" />, reproducing NABCONS&rsquo;s{' '}
          <strong>3.25%</strong> market-level tomato transit shrinkage <Cite ids={[3]} /> while
          recognizing that <strong>8.37%</strong> farm-operation loss occurs prior to dispatch.
          Freight combines RBI&rsquo;s loading overhead (INR 500/load, matching INR 9.02/q on a
          5&ndash;6t consignment <Cite ids={[2]} />) with diesel haulage (INR 90/L at 15 km/L light
          pickup or 4.0 km/L heavy highway freight), while <code>scripts/init_tax_db.py</code>{' '}
          seeds statutory APMC cess schedules into PostgreSQL (Punjab 8.5%, Haryana 6.5%, MP 3.5%,
          Maharashtra 2.0%, Gujarat 1.5%).
        </p>

        <AuditNote label="Econometric Distinction (RBI Price Flexibility vs. Demand Elasticity)">
          In RBI Working Paper WPS (DEPR): 08/2024 <Cite ids={[2]} /> (Table 6, p. 38),{' '}
          <code>-0.721**</code> (SE 0.364, <InlineMath math="p < 0.05" />) is the long-run{' '}
          <code>ARDL(2,2,0,0)</code> <em>inverse price flexibility</em>{' '}
          <InlineMath math="\partial \ln \text{CPI} / \partial \ln \text{AVU}" /> with respect to
          availability-to-usage, distinct from consumer own-price quantity demand elasticity{' '}
          <InlineMath math="\varepsilon_d \in \{-0.515, -0.917\}" /> in Kumar et al.{' '}
          <Cite ids={[1]} /> and Motkuri <Cite ids={[4]} />. Because the right-derivative of
          Equation (2) at capacity saturation equals{' '}
          <InlineMath math="\partial \ln P_j / \partial \ln(y_j/C_j)|_{1^+} = -\gamma = -0.721" />,
          our inverse demand matches RBI&rsquo;s empirical flexibility locally while Section 7.3
          sweeps <InlineMath math="\gamma \in [0.40, 1.20]" />.
        </AuditNote>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 1.</strong> Primary literature parameter provenance and Phase 6C sensitivity
          bounds (<code>docs/PARAMETER_PROVENANCE.md</code>).
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Default</th>
              <th>Category</th>
              <th>Primary Source</th>
              <th>Audit / Sensitivity Sweep</th>
            </tr>
          </thead>
          <tbody>
            {PARAMETER_PROVENANCE_ROWS.map((r) => (
              <tr key={r.param}>
                <td style={{ fontWeight: 600 }}>{r.param}</td>
                <td className="mono-code" style={{ whiteSpace: 'nowrap' }}>
                  {r.value}
                </td>
                <td>{r.category}</td>
                <td>{r.source}</td>
                <td>{r.notes}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">
          3.2 Piecewise-Exponential Inverse Demand &amp; Pairwise Frank&ndash;Wolfe
        </h3>
        <p>
          In <code>src/routing/payoff_functions.py</code>, wholesale clearing prices remain flat
          below daily yard capacity <InlineMath math="C_j" /> and decay exponentially once total
          arrivals <InlineMath math="y_j = b_j + v_j" /> (including exogenous rogue-herder background
          flow <InlineMath math="b_j" />) saturate capacity:
        </p>

        <MathBlock
          math="P_j(y_j) = P_{0,j} \exp\!\left(-\gamma \max\!\left(0,\, \frac{y_j}{C_j} - 1\right)\right), \qquad \Pi_j(y_j) = (1 - \tau_{\text{state}}) s_j P_j(y_j) - \left(500 + \frac{D}{\mu_{\text{km/L}}} d_j\right)."
          caption="Equation (2): Piecewise-exponential congestion clearing price and net realized payoff per tonne."
        />

        <p>
          To compute a mixed-strategy <strong>Wardrop User Equilibrium</strong> <Cite ids={[10]} />{' '}
          in which no farmer can strictly raise net payoff by unilaterally switching destinations,{' '}
          <code>src/routing/frank_wolfe.py</code> maximizes the analytical concave{' '}
          <strong>Beckmann Potential</strong> via projection-free{' '}
          <strong>Pairwise Frank&ndash;Wolfe (PFW)</strong> <Cite ids={[6]} /> with exact 1D
          scalar root-finding:
        </p>

        <MathBlock
          math="\max_{v \ge 0,\; \sum_j v_j = V} \Phi(v) = \sum_{j=1}^M s_j(1 - \tau_{\text{state}}) \int_{0}^{b_j + v_j} P_j(w)\,dw - \sum_{j=1}^M c_j v_j."
          caption="Equation (3): Concave Beckmann potential with anticipatory rogue-herder buffering b_j."
        />

        <p>
          On the canonical Phase 2 benchmark (<code>scripts/test_routing.py</code>: 500 tonnes across
          Markets A/B/C at distances 120/40/10 km, prices INR 25,000/15,000/10,000/t, capacities
          200/150/100t, Maharashtra 2% fee), PFW converges in <strong>4.15 ms</strong> to a{' '}
          <strong>68.45% / 31.55% / 0.00%</strong> split, equalizing marginal net payoffs at{' '}
          <strong>INR 13,406.83/t</strong> (Market A) vs. <strong>INR 13,408.31/t</strong>{' '}
          (Market B)&mdash;an equilibrium spread of just <strong>INR 1.48/t</strong>.
        </p>
      </div>

      <InteractivePanel
        kicker="Interactive Solver · Phase 2 Pairwise Frank-Wolfe"
        title="Single-Origin Wardrop Equilibrium & Marginal Payoff Equalizer"
        description="Adjust dispatch tonnage, diesel tariff, RBI congestion sensitivity, and state APMC tax to solve the concave Beckmann potential live in your browser."
      >
        <div className="paper-control-grid">
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Harvest Volume V</span>
              <span className="paper-control-val">{supplyTonnes} t</span>
            </div>
            <input
              type="range"
              aria-label="Harvest Volume"
              min={100}
              max={1200}
              step={50}
              value={supplyTonnes}
              onChange={(e) => setSupplyTonnes(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Diesel Price D</span>
              <span className="paper-control-val">INR {dieselPrice}/L</span>
            </div>
            <input
              type="range"
              aria-label="Diesel Price"
              min={70}
              max={150}
              step={5}
              value={dieselPrice}
              onChange={(e) => setDieselPrice(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>RBI Sensitivity gamma</span>
              <span className="paper-control-val">{gamma.toFixed(3)}</span>
            </div>
            <input
              type="range"
              aria-label="RBI Congestion Sensitivity"
              min={0.4}
              max={1.2}
              step={0.02}
              value={gamma}
              onChange={(e) => setGamma(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>APMC Statutory Fee</span>
              <span className="paper-control-val">{apmcFeePct.toFixed(1)}%</span>
            </div>
            <input
              type="range"
              aria-label="APMC Statutory Fee"
              min={1.0}
              max={8.5}
              step={0.5}
              value={apmcFeePct}
              onChange={(e) => setApmcFeePct(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="booktabs-wrap" style={{ margin: '0.5rem 0 0' }}>
          <table className="booktabs">
            <thead>
              <tr>
                <th>Terminal Mandi</th>
                <th className="num">Dist (km)</th>
                <th className="num">Cap (t)</th>
                <th className="num">Wardrop Share</th>
                <th className="num">Volume (t)</th>
                <th className="num">Clearing (INR/t)</th>
                <th className="num">Net Payoff (INR/t)</th>
              </tr>
            </thead>
            <tbody>
              {wardropResult.map((row) => (
                <tr key={row.name} className={row.sharePct > 0.5 ? 'row-highlight' : ''}>
                  <td>{row.name}</td>
                  <td className="num">{row.distanceKm}</td>
                  <td className="num">{row.capacity}</td>
                  <td className="num">{row.sharePct.toFixed(2)}%</td>
                  <td className="num">{row.allocTonnes.toFixed(1)}</td>
                  <td className="num">{Math.round(row.clearPrice).toLocaleString()}</td>
                  <td className="num">{Math.round(row.netPayoff).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </InteractivePanel>
    </section>
  );
};
