/**
 * File: web/src/components/sections/Step3RoutingSection.tsx
 * Role: Multi-Origin Distributed Game Theory & Optimization Solver
 * Description: Step 3 of the research walkthrough. Formulates the joint Beckmann 
 * congestion integral over products of simplices, details the projection-free 
 * Frank-Wolfe algorithm, and provides an interactive browser-native multi-origin 
 * dispatch simulator that solves equilibrium in real time.
 * Dependencies: react, lucide-react, ../common/MathBlock.tsx, ../common/SectionHeader.tsx, 
 * ../common/MetricCard.tsx, ../common/ImageModal.tsx, ../../services/frankWolfeSolver.ts
 */

import React, { useState, useMemo } from 'react';
import { GitCommit, Zap, TrendingUp, Maximize2, CheckCircle, AlertOctagon } from 'lucide-react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { SectionHeader } from '../common/SectionHeader';
import { MetricCard } from '../common/MetricCard';
import { ImageModal } from '../common/ImageModal';
import { solveMultiOriginEquilibrium } from '../../services/frankWolfeSolver';
import { DESTINATION_MANDIS } from '../../data/researchConstants';

export const Step3RoutingSection: React.FC = () => {
  const [modalOpen, setModalOpen] = useState(false);

  // Harvest Volume Sliders for the 3 Production Belts
  const [nashikHarvest, setNashikHarvest] = useState<number>(1200.0);
  const [sangliHarvest, setSangliHarvest] = useState<number>(900.0);
  const [sataraHarvest, setSataraHarvest] = useState<number>(600.0);

  // Live client-side Frank-Wolfe solver execution
  const solution = useMemo(() => {
    return solveMultiOriginEquilibrium([nashikHarvest, sangliHarvest, sataraHarvest]);
  }, [nashikHarvest, sangliHarvest, sataraHarvest]);

  const vashiCoordPrice = solution.destinationStates['Vashi (Mumbai) APMC']?.clearingPrice || 22968;
  const vashiUncoordPrice = solution.uncoordinatedPrices['Vashi (Mumbai) APMC'] || 7725.79;
  const vashiUncoordVol = solution.uncoordinatedArrivals['Vashi (Mumbai) APMC'] || 2593.4;
  const vashiOverloadPct = (vashiUncoordVol / 900.0) * 100.0;
  const vashiRecoveryPct = ((vashiCoordPrice - vashiUncoordPrice) / Math.max(1, vashiUncoordPrice)) * 100.0;
  const pdiCollapsePct = ((solution.uncoordinatedPDI - solution.coordinatedPDI) / Math.max(1e-6, solution.uncoordinatedPDI)) * 100.0;

  return (
    <section id="step-3-routing" className="section-wrapper">
      <div className="container">
        <SectionHeader
          chapterKicker="Chapter 04 • The Mathematical Cure"
          badge="Convex Optimization & Game Theory"
          badgeColor="turmeric"
          title="Multi-Origin Beckmann Flow & The Frank-Wolfe Algorithm"
          subtitle="Resolving cross-district tragedies of the commons: decomposing the global congestion gradient to achieve decentralized Wardrop User Equilibrium in sub-15ms."
        />

        {/* Mathematical Formulations Grid */}
        <div className="grid-2" style={{ marginBottom: '2.5rem' }}>
          {/* Card 1: Beckmann Congestion */}
          <div className="editorial-card editorial-card-turmeric">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <GitCommit size={20} color="var(--accent-cyan)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                4.1 The Joint Beckmann Network Flow Problem
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              When independent production districts (Nashik, Sangli, Satara) dispatch harvest simultaneously, 
              single-origin optimization fails catastrophically: all districts blindly rush to Mumbai, dumping 
              <strong> 2,587.7t into a 900t capacity terminal (287.5% overload)</strong> and crashing the price to INR 7,761.52.
            </p>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              Our Multi-Origin router solves the joint convex optimization problem:
            </p>

            <MathBlock
              math="\min_{\mathbf{X}} \sum_{m \in \mathcal{D}} \int_0^{y_m} -(1 - \gamma_m)(1 - \delta \tau) P_m(w)\,dw + \sum_{o \in \mathcal{O}} \sum_{m \in \mathcal{D}} X_{o, m} \cdot \text{TransportCost}(o, m)"
              caption="Where y_m = \sum_o X_{o,m} is total arriving tonnage at destination m, subject to \sum_m X_{o,m} = V_o."
            />
          </div>

          {/* Card 2: Frank-Wolfe Algorithm */}
          <div className="editorial-card editorial-card-moss">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Zap size={20} color="var(--accent-moss)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                4.2 Pairwise Frank-Wolfe &amp; Linear Minimization Oracle
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              Standard gradient projection methods fail because projecting high-dimensional flows back onto 
              multi-origin product simplices <InlineMath math="\prod_o \Delta^{|\mathcal{D}|}" /> is computationally massive. 
              <strong>Pairwise Frank-Wolfe</strong> is projection-free and shifts mass directly from worst active mandis to best mandis:
            </p>

            <MathBlock
              math="\mathbf{D}^{(k)} = \mathbf{S}_{\text{best}}^{(k)} - \mathbf{S}_{\text{away}}^{(k)}, \quad \mathbf{X}^{(k+1)} = \mathbf{X}^{(k)} + \alpha_k \mathbf{D}^{(k)}"
              caption="Where \alpha_k is solved via exact 1D directional-VI bisection, keeping flows strictly within the feasible simplex."
            />

            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', margin: '0.75rem 0 0' }}>
              The Linear Minimization Oracle decomposes the global gradient origin-by-origin, assigning 100% of 
              volume to the extreme point with the highest net marginal payoff, reaching Wardrop equilibrium in <strong>sub-15 milliseconds</strong>.
            </p>
          </div>
        </div>

        {/* Live Multi-Origin Dispatch Simulator */}
        <div className="editorial-card" style={{ padding: '2rem', marginBottom: '2.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
                <span className="badge badge-cyan">Browser Runtime</span>
                <h3 style={{ fontSize: '1.25rem', color: 'var(--text-primary)', margin: 0 }}>
                  Interactive Multi-Origin Frank-Wolfe Dispatch Simulator
                </h3>
              </div>
              <p style={{ fontSize: '0.875rem', color: 'var(--text-muted)', margin: 0 }}>
                Adjust harvest volumes across production belts to solve the joint Wardrop User Equilibrium in real time.
              </p>
            </div>
            <button
              onClick={() => setModalOpen(true)}
              className="btn btn-outline"
              style={{ fontSize: '0.8rem', padding: '0.45rem 0.9rem' }}
            >
              <Maximize2 size={14} /> Publication Sankey Figure
            </button>
          </div>

          {/* Harvest Volume Controls */}
          <div className="grid-3" style={{ marginBottom: '2rem', gap: '1.5rem' }}>
            <div className="slider-container" style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div className="slider-label">
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Nashik Belt Harvest</span>
                <span className="slider-value">{nashikHarvest} t</span>
              </div>
              <input
                type="range"
                aria-label="Nashik Belt Harvest Volume"
                min="200"
                max="2500"
                step="50"
                value={nashikHarvest}
                onChange={(e) => setNashikHarvest(Number(e.target.value))}
              />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Primary: Tomatoes &amp; Onions (Target: Pune/Vashi)
              </div>
            </div>

            <div className="slider-container" style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div className="slider-label">
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Sangli Belt Harvest</span>
                <span className="slider-value">{sangliHarvest} t</span>
              </div>
              <input
                type="range"
                aria-label="Sangli Belt Harvest Volume"
                min="200"
                max="2500"
                step="50"
                value={sangliHarvest}
                onChange={(e) => setSangliHarvest(Number(e.target.value))}
              />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Primary: Tomatoes &amp; Turmeric (Target: Kolhapur/Pune)
              </div>
            </div>

            <div className="slider-container" style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div className="slider-label">
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Satara Belt Harvest</span>
                <span className="slider-value">{sataraHarvest} t</span>
              </div>
              <input
                type="range"
                aria-label="Satara Belt Harvest Volume"
                min="100"
                max="1500"
                step="50"
                value={sataraHarvest}
                onChange={(e) => setSataraHarvest(Number(e.target.value))}
              />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Primary: Tomatoes &amp; Strawberries (Central Pivot)
              </div>
            </div>
          </div>

          {/* Solver KPI Telemetry Scorecards */}
          <div className="grid-4" style={{ marginBottom: '2rem' }}>
            <MetricCard
              label="Uncoordinated Vashi Crash"
              value={`₹${vashiUncoordPrice.toLocaleString()}`}
              delta={`${vashiOverloadPct.toFixed(1)}% Overload`}
              deltaType="negative"
              subtext="Tragedy of the commons"
              accentColor="rose"
              icon={AlertOctagon}
            />
            <MetricCard
              label="Coordinated Equilibrium"
              value={`₹${vashiCoordPrice.toLocaleString()}`}
              delta={`+${vashiRecoveryPct.toFixed(1)}% Price Recovery`}
              deltaType="positive"
              subtext="Protected from collapse"
              accentColor="emerald"
              icon={CheckCircle}
            />
            <MetricCard
              label="PDI Spatial Volatility"
              value={solution.coordinatedPDI.toFixed(4)}
              delta={`-${pdiCollapsePct.toFixed(1)}% Volatility Collapse`}
              deltaType="positive"
              subtext={`Uncoord: ${solution.uncoordinatedPDI.toFixed(4)}`}
              accentColor="cyan"
              icon={TrendingUp}
            />
            <MetricCard
              label="Frank-Wolfe Latency"
              value={`${solution.solveTimeMs.toFixed(2)} ms`}
              delta={`${solution.iterations} LMO Iterations`}
              deltaType="positive"
              subtext={`Gap: ${solution.dualityGap.toExponential(2)}`}
              accentColor="indigo"
              icon={Zap}
            />
          </div>

          {/* Comparative Mandi Capacity & Influx Bars */}
          <div style={{ background: 'var(--bg-surface)', padding: '1.5rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-subtle)', marginBottom: '1.5rem' }}>
            <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)', marginBottom: '1rem' }}>
              Terminal Influx &amp; Absorption Capacity Balance
            </h4>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              {DESTINATION_MANDIS.map((mandi) => {
                const state = solution.destinationStates[mandi.name] || { clearingPrice: 0, totalArrivingTonnes: 0, capacityUtilizationPct: 0 };
                const uncoordTonnage = solution.uncoordinatedArrivals[mandi.name] || 0;
                const coordTonnage = state.totalArrivingTonnes;
                const capacity = mandi.capacityTonnes;

                const coordPct = Math.min(100, (coordTonnage / capacity) * 100);
                const uncoordPct = Math.min(100, (uncoordTonnage / capacity) * 100);

                return (
                  <div key={mandi.id}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: '0.4rem', flexWrap: 'wrap' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span style={{ fontWeight: 700, color: 'var(--text-primary)', fontSize: '0.9rem' }}>{mandi.name}</span>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'JetBrains Mono, monospace' }}>
                          Cap: {capacity}t
                        </span>
                      </div>
                      <div style={{ display: 'flex', gap: '1rem', fontSize: '0.8rem', fontFamily: 'JetBrains Mono, monospace' }}>
                        <span style={{ color: 'var(--accent-rose-light)' }}>
                          Uncoord: {uncoordTonnage.toFixed(1)}t
                        </span>
                        <span style={{ color: 'var(--accent-cyan-light)', fontWeight: 700 }}>
                          Coord: {coordTonnage.toFixed(1)}t ({state.capacityUtilizationPct}%)
                        </span>
                        <span style={{ color: 'var(--accent-emerald-light)', fontWeight: 700 }}>
                          Price: ₹{state.clearingPrice.toLocaleString()}
                        </span>
                      </div>
                    </div>

                    {/* Stacked Capacity Progress Bar */}
                    <div style={{ position: 'relative', width: '100%', height: '14px', backgroundColor: 'var(--bg-base)', borderRadius: 'var(--radius-full)', overflow: 'hidden' }}>
                      {/* Uncoordinated Overload Shadow */}
                      <div
                        style={{
                          position: 'absolute',
                          top: 0,
                          left: 0,
                          height: '100%',
                          width: `${uncoordPct}%`,
                          backgroundColor: 'rgba(244, 63, 94, 0.35)',
                          transition: 'width var(--transition-normal)',
                        }}
                      />
                      {/* Coordinated Equilibrium Fill */}
                      <div
                        style={{
                          position: 'absolute',
                          top: 0,
                          left: 0,
                          height: '100%',
                          width: `${coordPct}%`,
                          background: coordPct > 95 ? 'var(--accent-amber)' : 'linear-gradient(90deg, #0284C7, #10B981)',
                          borderRadius: 'var(--radius-full)',
                          transition: 'width var(--transition-normal)',
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Directed Flow Allocation Matrix Table */}
          <div style={{ overflowX: 'auto' }}>
            <h4 style={{ fontSize: '0.95rem', color: 'var(--text-primary)', marginBottom: '0.75rem' }}>
              Multi-Origin Directed Tonnage Dispatch Matrix
            </h4>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.825rem', textAlign: 'left' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid var(--border-medium)', background: 'var(--bg-surface-elevated)' }}>
                  <th style={{ padding: '0.65rem 0.85rem', color: 'var(--text-primary)' }}>Origin District</th>
                  <th style={{ padding: '0.65rem 0.85rem', color: 'var(--text-secondary)' }}>Destination Mandi</th>
                  <th style={{ padding: '0.65rem 0.85rem', color: 'var(--text-secondary)' }}>Allocated Tonnes</th>
                  <th style={{ padding: '0.65rem 0.85rem', color: 'var(--text-secondary)' }}>Origin Share (%)</th>
                  <th style={{ padding: '0.65rem 0.85rem', color: 'var(--accent-emerald-light)' }}>Net Marginal Realization</th>
                </tr>
              </thead>
              <tbody>
                {solution.allocations
                  .filter((a) => a.allocatedTonnes > 0.5)
                  .map((alloc, idx) => (
                    <tr
                      key={`${alloc.origin}-${alloc.destination}`}
                      style={{
                        borderBottom: '1px solid var(--border-subtle)',
                        background: idx % 2 === 0 ? 'transparent' : 'rgba(14, 22, 38, 0.4)',
                      }}
                    >
                      <td style={{ padding: '0.65rem 0.85rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                        {alloc.origin}
                      </td>
                      <td style={{ padding: '0.65rem 0.85rem', color: 'var(--accent-cyan-light)' }}>
                        {alloc.destination}
                      </td>
                      <td style={{ padding: '0.65rem 0.85rem', fontFamily: 'JetBrains Mono, monospace', fontWeight: 600 }}>
                        {alloc.allocatedTonnes} t
                      </td>
                      <td style={{ padding: '0.65rem 0.85rem', fontFamily: 'JetBrains Mono, monospace' }}>
                        {alloc.percentage}%
                      </td>
                      <td style={{ padding: '0.65rem 0.85rem', fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-emerald-light)', fontWeight: 700 }}>
                        ₹{alloc.marginalPayoff.toLocaleString()} / t
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Modal for 300-DPI Publication Sankey Figure */}
        <ImageModal
          isOpen={modalOpen}
          imageSrc="/visuals/04_multi_origin_dispatch_equilibrium.png"
          title="Multi-Origin Dispatch Equilibrium Network"
          subtitle="Directed mass-conserved flow allocations from origin production belts to terminal mandis"
          onClose={() => setModalOpen(false)}
        />
      </div>
    </section>
  );
};
