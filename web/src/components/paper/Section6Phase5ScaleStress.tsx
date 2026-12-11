/**
 * File: web/src/components/paper/Section6Phase5ScaleStress.tsx
 * Role: Section 6 (Phase 5) — ONNX Compilation, Multi-Origin VI & Stress Testing
 * Description: Details zero-loss ONNX portability (7.2e-7 parity), Multi-Origin
 * distributed Wardrop equilibrium (Nashik/Sangli/Satara -> Pune/Vashi/Kolhapur/Solapur),
 * Two-Pass Cartel Defense (+60% Pune bait neutralization), and Diesel Bifurcation
 * (D*=110 INR/L), paired with a unified 3-tab interactive laboratory.
 * Dependencies: react, ../../services/frankWolfeSolver.ts, ../../services/cartelDetector.ts,
 * ../../data/researchConstants.ts, ../common/MathBlock.tsx, ./PaperPrimitives.tsx
 */

import React, { useMemo, useState } from 'react';
import {
  DESTINATION_MANDIS,
  PRODUCTION_BELTS,
} from '../../data/researchConstants';
import { evaluateCartelConsensus } from '../../services/cartelDetector';
import {
  solveMultiOriginEquilibrium,
  solveSingleOriginWardrop,
} from '../../services/frankWolfeSolver';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { AuditNote, InteractivePanel, PaperFigure } from './PaperPrimitives';

type LabTab = 'multi' | 'cartel' | 'diesel';

export const Section6Phase5ScaleStress: React.FC = () => {
  const [activeTab, setActiveTab] = useState<LabTab>('multi');

  // Tab 1: Multi-Origin Dispatch Controls
  const [nashikT, setNashikT] = useState<number>(1200);
  const [sangliT, setSangliT] = useState<number>(900);
  const [sataraT, setSataraT] = useState<number>(600);
  const multiSol = useMemo(
    () => solveMultiOriginEquilibrium([nashikT, sangliT, sataraT]),
    [nashikT, sangliT, sataraT]
  );

  // Tab 2: Cartel Defense Controls
  const [pumpPct, setPumpPct] = useState<number>(60);
  const [tauPct, setTauPct] = useState<number>(35);
  const cartelSol = useMemo(() => evaluateCartelConsensus(pumpPct, tauPct), [pumpPct, tauPct]);

  // Tab 3: Heavy-Truck Diesel Bifurcation (4.0 km/L)
  const [dieselInr, setDieselInr] = useState<number>(110);
  const dieselSol = useMemo(() => {
    const baseP = [24500, 25200, 26800];
    const caps = [500, 400, 600];
    const dists = [90, 135, 175];
    const std = solveSingleOriginWardrop(baseP, caps, dists, 400, 0.03, dieselInr, 4.0, 0.721);
    const surge = solveSingleOriginWardrop(baseP, caps, dists, 600, 0.03, dieselInr, 4.0, 0.721);
    return {
      labels: ['Pune (90 km, 500t)', 'Nashik (135 km, 400t)', 'Vashi (175 km, 600t)'],
      std: std.map((v) => v * 100),
      surge: surge.map((v) => v * 100),
    };
  }, [dieselInr]);

  const vashiCoord = multiSol.destinationStates['Vashi (Mumbai) APMC'];
  const vashiUncoordPrice = multiSol.uncoordinatedPrices['Vashi (Mumbai) APMC'] ?? 7725.79;
  const vashiUncoordVol = multiSol.uncoordinatedArrivals['Vashi (Mumbai) APMC'] ?? 2593.4;

  return (
    <section id="sec-6-phase5" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">
        6. Phase 5: ONNX Portability, Multi-Origin Game Theory &amp; Adversarial Stress Tests
      </h2>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">6.1 Zero-Loss ONNX Compilation &amp; CPU Runtime Audit</h3>
        <p>
          To ensure portable edge deployment beyond Python environments,{' '}
          <code>scripts/export_to_onnx.py</code> compiled <code>ST_GNN v2</code> (1,054 nodes,
          16,805 edges, dynamic batch axis) into <code>data/processed/st_gnn_v2.onnx</code>.
          Verification across all 1,054 nodes records a maximum absolute <code>B=1</code> logit
          discrepancy of <strong>7.2 &times; 10<sup>&minus;7</sup></strong> (threshold{' '}
          <code>&lt; 10^-4</code>), <strong>0 / 1,054</strong> class prediction mismatches (0.00%
          drift), and <code>B=2</code> batch equivariance of{' '}
          <strong>5.96 &times; 10<sup>&minus;8</sup></strong>.
        </p>

        <AuditNote label="Transparent CPU Latency Finding">
          Tuning ONNX Runtime (<code>ORT_SEQUENTIAL</code>, <code>inter_op_num_threads=1</code>,{' '}
          <code>ORT_ENABLE_ALL</code>, <code>allow_spinning=0</code>) achieved a{' '}
          <strong>10.3&times; speedup</strong> over untuned v1 ONNX Runtime (1,292 ms &rarr;{' '}
          <strong>125.77 ms</strong>). However, native PyTorch eager CPU execution remains faster at{' '}
          <strong>38.06 ms</strong> due to scatter/gather kernel overhead in ONNX Runtime CPU, so
          PyTorch CPU is preferred for local servers while ONNX provides cross-platform / GPU
          portability.
        </AuditNote>

        <h3 className="paper-h3">
          6.2 Multi-Origin Distributed Routing (3 Belts &rarr; 4 Shared Mandis)
        </h3>
        <p>
          Single-origin equilibrium ignores cross-district externalities: when Nashik (1,200 t),
          Sangli (900 t), and Satara (600 t) optimize independently, all three rush Vashi APMC,
          dumping <strong>2,593.4 t</strong> into a 900 t yard (<strong>288.2%</strong> utilization)
          and collapsing Vashi&rsquo;s clearing price to <strong>INR 7,725.79/t</strong>. Coupling
          origins inside <code>src/routing/multi_origin_frank_wolfe.py</code> coordinates the
          joint dispatch matrix <InlineMath math="X \in \mathbb{R}_{\ge 0}^{O \times M}" /> over
          the product polytope <InlineMath math="\mathcal{K} = \prod_o V_o \Delta_{M-1}" />:
        </p>

        <MathBlock
          math="\langle F(X^*), X - X^* \rangle \ge 0 \;\; \forall X \in \mathcal{K}, \qquad F_{oj}(X) = \tau_{oj} + r_j - s_{oj}(1 - f) P_j\!\left(b_j + \sum_{o'=1}^O X_{o'j}\right)."
          caption="Equation (6): Multi-Origin Wardrop Variational Inequality accounting for origin-specific transit spoilage s_oj."
        />

        <p>
          Joint coordination cuts Vashi utilization from <strong>288.2% to 137.0%</strong> (1,233.4 t),
          recovering clearing price by <strong>+197.3%</strong> to <strong>INR 22,967.98/t</strong>{' '}
          while collapsing regional PDI by <strong>&minus;78.71%</strong> (0.3637 &rarr; 0.0774) in{' '}
          <strong>45.64 ms</strong> (later reduced to <strong>20.99 ms</strong> via Phase 6C
          Gauss&ndash;Seidel updates).
        </p>

        <h3 className="paper-h3">
          6.3 Two-Pass Cartel Defense &amp; Heavy-Freight Diesel Bifurcation
        </h3>
        <p>
          To defend against strategic intermediary price spoofing,{' '}
          <code>src/routing/adversarial_defense.py</code> implements a two-pass spatial consensus
          filter (<InlineMath math="\sigma_{\text{cons}} = 180\text{ km}" />,{' '}
          <InlineMath math="W_{ii} = 0" />
          ). Pass 1 isolates anomalies exceeding neighbor weighted medians by{' '}
          <InlineMath math="\tau = 35\%" />; Pass 2 masks flagged manipulators out of all neighbor
          weights before computing clean weighted means and clamping quotes to{' '}
          <InlineMath math="(1 + 0.15\tau)\bar{p}_i^{(2)}" />. When Pune traders spoof a{' '}
          <strong>+60%</strong> price bait (INR 25,000 &rarr; INR 40,000/t), Naive routing sends
          100% of 900 t to Pune and crashes clearing price by <strong>&minus;30.3%</strong> (INR
          17,433.19/t), whereas the defended router flags Pune at +70.2% divergence, clamps it to INR
          24,742/t, and splits 40.9% Pune / 59.1% Vashi (clearing at INR 25,000.00/t). Finally,
          sweeping heavy-truck diesel tariffs (<InlineMath math="4.0\text{ km/L}" />,{' '}
          <InlineMath math="D \in [70, 150]\text{ INR/L}" />) reveals a sharp phase transition at{' '}
          <strong>
            D* = INR 110/L
          </strong>{' '}
          where standard harvests lock 100% locally into Pune, while surge harvests (600 t &gt; 500 t
          capacity) maintain a 6.0%&ndash;15.2% distant safety valve.
        </p>
      </div>

      <InteractivePanel
        kicker="Interactive Laboratory · Phase 5 Multi-Origin & Stress Suite"
        title="Joint Equilibrium, Two-Pass Cartel Defense & Diesel Bifurcation"
        action={
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
            <button
              type="button"
              className={`paper-btn ${activeTab === 'multi' ? 'active' : ''}`}
              onClick={() => setActiveTab('multi')}
            >
              Multi-Origin VI
            </button>
            <button
              type="button"
              className={`paper-btn ${activeTab === 'cartel' ? 'active' : ''}`}
              onClick={() => setActiveTab('cartel')}
            >
              Cartel Defense
            </button>
            <button
              type="button"
              className={`paper-btn ${activeTab === 'diesel' ? 'active' : ''}`}
              onClick={() => setActiveTab('diesel')}
            >
              Diesel Bifurcation
            </button>
          </div>
        }
      >
        {activeTab === 'multi' && (
          <div>
            <div className="paper-control-grid">
              <div className="paper-control">
                <div className="paper-control-label">
                  <span>Nashik Supply</span>
                  <span className="paper-control-val">{nashikT} t</span>
                </div>
                <input
                  type="range"
                  aria-label="Nashik Supply"
                  min={200}
                  max={2400}
                  step={50}
                  value={nashikT}
                  onChange={(e) => setNashikT(Number(e.target.value))}
                />
              </div>
              <div className="paper-control">
                <div className="paper-control-label">
                  <span>Sangli Supply</span>
                  <span className="paper-control-val">{sangliT} t</span>
                </div>
                <input
                  type="range"
                  aria-label="Sangli Supply"
                  min={200}
                  max={2400}
                  step={50}
                  value={sangliT}
                  onChange={(e) => setSangliT(Number(e.target.value))}
                />
              </div>
              <div className="paper-control">
                <div className="paper-control-label">
                  <span>Satara Supply</span>
                  <span className="paper-control-val">{sataraT} t</span>
                </div>
                <input
                  type="range"
                  aria-label="Satara Supply"
                  min={200}
                  max={2000}
                  step={50}
                  value={sataraT}
                  onChange={(e) => setSataraT(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="paper-stat-strip">
              <div className="paper-stat-cell">
                <div className="paper-stat-label">Uncoordinated Vashi</div>
                <div className="paper-stat-value" style={{ color: 'var(--accent-crimson)' }}>
                  {vashiUncoordVol.toFixed(0)} t ({((vashiUncoordVol / 900) * 100).toFixed(1)}%)
                </div>
                <div className="paper-stat-sub">INR {vashiUncoordPrice.toLocaleString()}/t</div>
              </div>
              <div className="paper-stat-cell">
                <div className="paper-stat-label">Coordinated Vashi</div>
                <div className="paper-stat-value" style={{ color: 'var(--accent-forest)' }}>
                  {vashiCoord?.totalArrivingTonnes ?? 0} t ({vashiCoord?.capacityUtilizationPct ?? 0}%)
                </div>
                <div className="paper-stat-sub">
                  INR {(vashiCoord?.clearingPrice ?? 0).toLocaleString()}/t
                </div>
              </div>
              <div className="paper-stat-cell">
                <div className="paper-stat-label">Regional PDI Collapse</div>
                <div className="paper-stat-value" style={{ color: 'var(--accent-cobalt)' }}>
                  {multiSol.uncoordinatedPDI.toFixed(4)} &rarr; {multiSol.coordinatedPDI.toFixed(4)}
                </div>
                <div className="paper-stat-sub">
                  {multiSol.iterations} iters · {multiSol.solveTimeMs} ms
                </div>
              </div>
            </div>

            <div className="booktabs-wrap" style={{ margin: '0.5rem 0 0' }}>
              <table className="booktabs">
                <thead>
                  <tr>
                    <th>Origin \ Mandi</th>
                    {DESTINATION_MANDIS.map((d) => (
                      <th key={d.id} className="num">
                        {d.name.replace(' (Mumbai)', '').replace(' APMC', '')}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {PRODUCTION_BELTS.map((o) => (
                    <tr key={o.id}>
                      <td style={{ fontWeight: 600 }}>{o.name}</td>
                      {DESTINATION_MANDIS.map((d) => {
                        const cell = multiSol.allocations.find(
                          (a) => a.origin === o.name && a.destination === d.name
                        );
                        return (
                          <td key={d.id} className="num">
                            {cell ? `${cell.allocatedTonnes} t (${cell.percentage}%)` : '0 t'}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {activeTab === 'cartel' && (
          <div>
            <div className="paper-control-grid">
              <div className="paper-control">
                <div className="paper-control-label">
                  <span>Pune Cartel Price Pump</span>
                  <span className="paper-control-val">+{pumpPct}%</span>
                </div>
                <input
                  type="range"
                  aria-label="Pune Cartel Price Pump"
                  min={10}
                  max={100}
                  step={5}
                  value={pumpPct}
                  onChange={(e) => setPumpPct(Number(e.target.value))}
                />
              </div>
              <div className="paper-control">
                <div className="paper-control-label">
                  <span>Divergence Threshold tau</span>
                  <span className="paper-control-val">{tauPct}%</span>
                </div>
                <input
                  type="range"
                  aria-label="Divergence Threshold"
                  min={15}
                  max={50}
                  step={5}
                  value={tauPct}
                  onChange={(e) => setTauPct(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="paper-stat-strip">
              <div className="paper-stat-cell">
                <div className="paper-stat-label">Naive Allocation to Pune</div>
                <div className="paper-stat-value" style={{ color: 'var(--accent-crimson)' }}>
                  {cartelSol.naivePuneAllocPct}%
                </div>
                <div className="paper-stat-sub">
                  Clearing: INR {cartelSol.naivePuneClearingPrice.toLocaleString()}/t (
                  {cartelSol.naiveCrashPct}%)
                </div>
              </div>
              <div className="paper-stat-cell">
                <div className="paper-stat-label">Defended Allocation to Pune</div>
                <div className="paper-stat-value" style={{ color: 'var(--accent-forest)' }}>
                  {cartelSol.defendedPuneAllocPct}%
                </div>
                <div className="paper-stat-sub">
                  Clearing: INR {cartelSol.defendedPuneClearingPrice.toLocaleString()}/t
                </div>
              </div>
            </div>

            <div className="booktabs-wrap" style={{ margin: '0.5rem 0 0' }}>
              <table className="booktabs">
                <thead>
                  <tr>
                    <th>Mandi</th>
                    <th className="num">Reported (INR/t)</th>
                    <th className="num">Clean Consensus</th>
                    <th className="num">Divergence</th>
                    <th className="num">Sanitized (INR/t)</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {cartelSol.marketNames.map((name, i) => (
                    <tr key={name} className={cartelSol.flags[i] ? 'row-highlight' : ''}>
                      <td>{name}</td>
                      <td className="num">{cartelSol.reportedPrices[i].toLocaleString()}</td>
                      <td className="num">{cartelSol.consensusPrices[i].toLocaleString()}</td>
                      <td className="num">
                        {cartelSol.divergencePcts[i] > 0 ? '+' : ''}
                        {cartelSol.divergencePcts[i]}%
                      </td>
                      <td className="num">{cartelSol.sanitizedPrices[i].toLocaleString()}</td>
                      <td
                        style={{
                          fontWeight: 600,
                          color: cartelSol.flags[i]
                            ? 'var(--accent-crimson)'
                            : 'var(--accent-forest)',
                        }}
                      >
                        {cartelSol.flags[i] ? 'FLAGGED & CLAMPED' : 'HONEST'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {activeTab === 'diesel' && (
          <div>
            <div className="paper-control" style={{ marginBottom: '0.85rem' }}>
              <div className="paper-control-label">
                <span>Heavy Commercial Diesel Tariff (4.0 km/L freight)</span>
                <span className="paper-control-val">INR {dieselInr} / L</span>
              </div>
              <input
                type="range"
                aria-label="Heavy Commercial Diesel Tariff"
                min={70}
                max={150}
                step={5}
                value={dieselInr}
                onChange={(e) => setDieselInr(Number(e.target.value))}
              />
            </div>

            <div className="booktabs-wrap" style={{ margin: '0.25rem 0 0' }}>
              <table className="booktabs">
                <thead>
                  <tr>
                    <th>Destination Corridor</th>
                    <th className="num">Standard Harvest (400 t &le; 500 t Cap)</th>
                    <th className="num">Surge Harvest (600 t &gt; 500 t Cap)</th>
                  </tr>
                </thead>
                <tbody>
                  {dieselSol.labels.map((lbl, idx) => (
                    <tr key={lbl}>
                      <td>{lbl}</td>
                      <td className="num">{dieselSol.std[idx].toFixed(1)}%</td>
                      <td className="num">{dieselSol.surge[idx].toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </InteractivePanel>

      <div className="paper-grid-2">
        <PaperFigure
          number="5"
          src="/visuals/04_multi_origin_dispatch_equilibrium.png"
          alt="Multi-origin Nashik, Sangli, Satara dispatch equilibrium flow diagram"
          caption="Phase 5 Multi-Origin dispatch (2,700 t across 3 origins and 4 terminals): neutralizes Vashi overload (288.2% -> 137.0%) and collapses regional PDI by -78.71%."
        />
        <PaperFigure
          number="6"
          src="/visuals/05_adversarial_cartel_defense.png"
          alt="Two-pass spatial consensus defense against +60% Pune price pump"
          caption="Two-pass spatial consensus neutralizing a +60% Pune cartel price pump, preventing -30.3% arrival collapse."
        />
      </div>
      <PaperFigure
        number="7"
        src="/visuals/06_diesel_bifurcation_phase_transition.png"
        alt="Macro diesel bifurcation phase transition at D* = INR 110/L"
        caption="Macro diesel sensitivity sweep (4.0 km/L heavy truck): standard harvests undergo sharp local lock-in at D* = INR 110/L, whereas surge harvests retain a 6.0%–15.2% distant safety valve."
      />
    </section>
  );
};
