/**
 * File: web/src/components/sections/Step4SimulationSection.tsx
 * Role: Macroeconomic Agent-Based Simulation (Mesa ABM Runtime)
 * Description: Step 4 of the research walkthrough. Mathematical formulation of 
 * Kahneman-Tversky Prospect Theory loss aversion in autonomous agricultural agents, 
 * performative feedback loops, and an interactive browser-native simulation explorer 
 * executing day-by-day multi-market price dynamics and PDI trajectories.
 * Dependencies: react, lucide-react, ../common/MathBlock.tsx, ../common/SectionHeader.tsx,
 * ../common/MetricCard.tsx, ../common/ImageModal.tsx, ../../services/mesaSimulationEngine.ts
 */

import React, { useState, useMemo } from 'react';
import { Users, Maximize2, Activity, ShieldCheck } from 'lucide-react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { SectionHeader } from '../common/SectionHeader';
import { MetricCard } from '../common/MetricCard';
import { ImageModal } from '../common/ImageModal';
import { runAgentBasedSimulation } from '../../services/mesaSimulationEngine';

export const Step4SimulationSection: React.FC = () => {
  const [modalOpen, setModalOpen] = useState(false);

  // Simulation Controls
  const [simAgents, setSimAgents] = useState<number>(500);
  const [simDays, setSimDays] = useState<number>(30);
  const [simTrust, setSimTrust] = useState<number>(100);

  // Run simulation in real time
  const simResults = useMemo(() => {
    return runAgentBasedSimulation({
      numAgents: simAgents,
      horizonDays: simDays,
      adherenceRatePct: simTrust,
    });
  }, [simAgents, simDays, simTrust]);

  const {
    records,
    meanPdiBase,
    meanPdiWardrop,
    volatilityReductionPct,
    marketAMeanPriceBase,
    marketAMeanPriceWardrop,
    meanProfitBase,
    meanProfitWardrop,
  } = simResults;

  // SVG Dimensions for Chart 1: Price Dynamics
  const chartWidth = 900;
  const pChartHeight = 280;
  const pPadding = { top: 25, right: 30, bottom: 40, left: 65 };
  const pInnerWidth = chartWidth - pPadding.left - pPadding.right;
  const pInnerHeight = pChartHeight - pPadding.top - pPadding.bottom;

  // Scale calculations for Price Chart (0 to 30,000 INR)
  const pMinPrice = 0;
  const pMaxPrice = 30000;

  const getX = (day: number) => pPadding.left + ((day - 1) / Math.max(1, simDays - 1)) * pInnerWidth;
  const getYPrice = (price: number) => {
    const clamped = Math.min(pMaxPrice, Math.max(pMinPrice, price));
    return pPadding.top + pInnerHeight - ((clamped - pMinPrice) / (pMaxPrice - pMinPrice)) * pInnerHeight;
  };

  // Build SVG path strings for Price Chart (All 3 Mandis: A, B, and C)
  const pathMarketABase = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketAPriceBase).toFixed(1)}`).join(' ');
  const pathMarketAWardrop = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketAPriceWardrop).toFixed(1)}`).join(' ');
  const pathMarketBBase = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketBPriceBase).toFixed(1)}`).join(' ');
  const pathMarketBWardrop = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketBPriceWardrop).toFixed(1)}`).join(' ');
  const pathMarketCBase = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketCPriceBase).toFixed(1)}`).join(' ');
  const pathMarketCWardrop = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPrice(r.marketCPriceWardrop).toFixed(1)}`).join(' ');

  // SVG Dimensions for Chart 2: PDI Volatility Chart
  const pdiChartHeight = 200;
  const pdiPadding = { top: 25, right: 30, bottom: 40, left: 65 };
  const pdiInnerHeight = pdiChartHeight - pdiPadding.top - pdiPadding.bottom;

  const maxPdi = 1.0;
  const minPdi = 0.0;
  const getYPdi = (pdi: number) => {
    const clamped = Math.min(maxPdi, Math.max(minPdi, pdi));
    return pdiPadding.top + pdiInnerHeight - ((clamped - minPdi) / (maxPdi - minPdi)) * pdiInnerHeight;
  };

  const pathPdiBase = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPdi(r.pdiBase).toFixed(1)}`).join(' ');
  const pathPdiWardrop = records.map((r, i) => `${i === 0 ? 'M' : 'L'} ${getX(r.day).toFixed(1)} ${getYPdi(r.pdiWardrop).toFixed(1)}`).join(' ');

  return (
    <section id="step-4-simulation" className="section-wrapper">
      <div className="container">
        <SectionHeader
          chapterKicker="Chapter 05 • The Human Element"
          badge="Mesa ABM & Prospect Theory"
          badgeColor="moss"
          title="Behavioral Loss Aversion & Macroeconomic Agent Simulation"
          subtitle="Testing performative predictions against autonomous human farmers endowed with Kahneman-Tversky loss aversion. Proves that Wardrop equilibrium routing dampens regional price oscillation."
        />

        {/* Theoretical Behavioral Formulations Grid */}
        <div className="grid-2" style={{ marginBottom: '2.5rem' }}>
          {/* Prospect Theory Card */}
          <div className="editorial-card editorial-card-moss">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Users size={20} color="var(--accent-moss)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                5.1 Prospect Theory Loss Aversion in Farming Agents
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              Standard economic models assume farmers are robotic expected-utility maximizers. In reality, Nobel laureates 
              Daniel Kahneman and Amos Tversky proved that humans experience losses roughly <strong>2.25 times more intensely</strong> than equivalent gains:
            </p>

            <MathBlock
              math="v(x) = \begin{cases} x^\alpha & \text{if } x \ge 0 \\ -\lambda (-x)^\beta & \text{if } x < 0 \end{cases} \quad \text{where } \lambda \approx 2.25 \text{ (Loss Aversion Multiplier)}"
              caption="Prospect Theory value function applied to synthetic farmer routing decisions."
            />

            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', margin: '0.75rem 0 0' }}>
              In our Mesa simulation, synthetic agents penalize volatile high-risk routes, requiring explainable, 
              risk-buffered equilibrium guarantees before trusting spatial diversion recommendations.
            </p>
          </div>

          {/* Performative Dynamics Card */}
          <div className="editorial-card editorial-card-turmeric">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Activity size={20} color="var(--accent-turmeric)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                5.2 Price Dispersion Index &amp; Spatial Integration
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              Regional market stabilization is tracked continuously during the simulation using the 
              <strong> Price Dispersion Index (PDI)</strong>, calculated as the spatial Coefficient of Variation (<InlineMath math="\text{CV}" />):
            </p>

            <MathBlock
              math="\text{PDI}(t) = \frac{\sigma(t)}{\mu(t)} = \frac{\sqrt{\frac{1}{|\mathcal{D}|}\sum_{j \in \mathcal{D}} (P_j(t) - \bar{P}(t))^2}}{\bar{P}(t)}"
              caption="A lower PDI indicates tighter spatial market integration and the complete absence of localized gluts."
            />

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', marginTop: '0.85rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: 'var(--accent-moss-light)', fontWeight: 700, marginBottom: '0.25rem', fontSize: '0.825rem' }}>
                <ShieldCheck size={14} /> Macro Stabilization Proof
              </div>
              <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', margin: 0 }}>
                Under word-of-mouth herding, PDI oscillates wildly between 0.65 and 0.85. Under Wardrop equilibrium routing, 
                PDI collapses to <strong>0.08 - 0.28</strong>, representing a <strong>60% to 77.5% drop in macroeconomic price friction</strong>.
              </p>
            </div>
          </div>
        </div>

        {/* Live Mesa Simulation Interactive Console */}
        <div className="editorial-card" style={{ padding: '2rem', marginBottom: '2.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
                <span className="badge badge-emerald">Mesa Agent Runtime</span>
                <h3 style={{ fontSize: '1.25rem', color: 'var(--text-primary)', margin: 0 }}>
                  Interactive Macroeconomic Simulation Console
                </h3>
              </div>
              <p style={{ fontSize: '0.875rem', color: 'var(--text-muted)', margin: 0 }}>
                Adjust agent count, simulation horizon, and farmer trust adherence to observe dynamic boom-and-bust suppression.
              </p>
            </div>
            <button
              onClick={() => setModalOpen(true)}
              className="btn btn-outline"
              style={{ fontSize: '0.8rem', padding: '0.45rem 0.9rem' }}
            >
              <Maximize2 size={14} /> Publication 300-DPI Visual
            </button>
          </div>

          {/* Quick Simulation Presets */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1.25rem', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>Scientific Presets:</span>
            <button
              onClick={() => { setSimAgents(500); setSimDays(30); setSimTrust(100); }}
              className={`btn btn-sm ${simAgents === 500 && simDays === 30 && simTrust === 100 ? 'btn-primary' : 'btn-outline'}`}
              style={{ fontSize: '0.78rem', padding: '0.3rem 0.75rem' }}
            >
              Fig 1 Publication Baseline (500 Agents, 100% Wardrop)
            </button>
            <button
              onClick={() => { setSimAgents(800); setSimDays(25); setSimTrust(85); }}
              className={`btn btn-sm ${simAgents === 800 && simDays === 25 && simTrust === 85 ? 'btn-primary' : 'btn-outline'}`}
              style={{ fontSize: '0.78rem', padding: '0.3rem 0.75rem' }}
            >
              Explainable AI Trust Benchmark (800 Agents, 85% Adherence)
            </button>
            <button
              onClick={() => { setSimAgents(500); setSimDays(30); setSimTrust(0); }}
              className={`btn btn-sm ${simTrust === 0 ? 'btn-primary' : 'btn-outline'}`}
              style={{ fontSize: '0.78rem', padding: '0.3rem 0.75rem' }}
            >
              Uncoordinated Herding Chaos (0% Trust)
            </button>
          </div>

          {/* Interactive Sliders */}
          <div className="grid-3" style={{ marginBottom: '2rem', gap: '1.5rem' }}>
            <div className="slider-container" style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div className="slider-label">
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Farmer Agents</span>
                <span className="slider-value">{simAgents} agents</span>
              </div>
              <input
                type="range"
                aria-label="Number of Farmer Agents"
                min="100"
                max="1500"
                step="50"
                value={simAgents}
                onChange={(e) => setSimAgents(Number(e.target.value))}
              />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Total harvest volume: ~{(simAgents * 3).toLocaleString()} tonnes/day
              </div>
            </div>

            <div className="slider-container" style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div className="slider-label">
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Simulation Horizon</span>
                <span className="slider-value">{simDays} Days</span>
              </div>
              <input
                type="range"
                aria-label="Simulation Horizon Days"
                min="10"
                max="60"
                step="5"
                value={simDays}
                onChange={(e) => setSimDays(Number(e.target.value))}
              />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Multi-day consecutive trading cycle
              </div>
            </div>

            <div className="slider-container" style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div className="slider-label">
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Adherence Trust Rate</span>
                <span className="slider-value">{simTrust}%</span>
              </div>
              <input
                type="range"
                aria-label="Adherence Trust Rate Percentage"
                min="0"
                max="100"
                step="5"
                value={simTrust}
                onChange={(e) => setSimTrust(Number(e.target.value))}
              />
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Compliance with Wardrop probability splits
              </div>
            </div>
          </div>

          {/* Telemetry KPI Scorecards */}
          <div className="grid-4" style={{ marginBottom: '2rem' }}>
            <MetricCard
              label="Baseline Volatility (PDI)"
              value={meanPdiBase.toFixed(4)}
              delta="High Dispersion"
              deltaType="negative"
              subtext="Uncoordinated herding"
              accentColor="rose"
            />
            <MetricCard
              label="Wardrop Volatility (PDI)"
              value={meanPdiWardrop.toFixed(4)}
              delta={`-${volatilityReductionPct.toFixed(1)}% Reduction`}
              deltaType="positive"
              subtext="Smooth spatial integration"
              accentColor="emerald"
            />
            <MetricCard
              label="Mean Farmer Profit"
              value={`₹${meanProfitWardrop.toLocaleString()}`}
              delta={`vs ₹${meanProfitBase.toLocaleString()} Herding`}
              deltaType={meanProfitWardrop >= meanProfitBase ? 'positive' : 'negative'}
              subtext={`Market A avg: ₹${marketAMeanPriceWardrop.toLocaleString()} vs ₹${marketAMeanPriceBase.toLocaleString()}`}
              accentColor="cyan"
            />
            <MetricCard
              label="Trust Regime"
              value={simTrust >= 85 ? 'High Trust XAI' : simTrust >= 35 ? 'Partial Trust' : 'Distress Herding'}
              delta={`${simTrust}% Compliant`}
              deltaType={simTrust >= 85 ? 'positive' : simTrust >= 35 ? 'warning' : 'negative'}
              subtext="Prospect Theory (λ=2.25) active"
              accentColor="indigo"
            />
          </div>

          {/* Chart 1: Dynamic Market Clearing Price Trajectories */}
          <div style={{ background: 'var(--bg-surface)', padding: '1.5rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-subtle)', marginBottom: '1.5rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.5rem' }}>
              <div>
                <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)', margin: 0 }}>
                  Daily Market Price Dynamics: Boom-and-Bust vs Equilibrium Stabilization
                </h4>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Dashed lines indicate uncoordinated baseline herding; solid lines indicate Wardrop equilibrium routing.
                </p>
              </div>
              <div style={{ display: 'flex', gap: '1rem', fontSize: '0.78rem', fontFamily: 'JetBrains Mono, monospace', flexWrap: 'wrap' }}>
                <span style={{ color: '#D95F02', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '2px', borderTop: '2px dashed #D95F02' }} /> Market A (Herding)
                </span>
                <span style={{ color: '#D95F02', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '3px', background: '#D95F02' }} /> Market A (Wardrop)
                </span>
                <span style={{ color: '#7570B3', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '2px', borderTop: '2px dashed #7570B3' }} /> Market B (Herding)
                </span>
                <span style={{ color: '#7570B3', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '3px', background: '#7570B3' }} /> Market B (Wardrop)
                </span>
                <span style={{ color: '#1B9E77', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '2px', borderTop: '2px dashed #1B9E77' }} /> Market C (Base ₹10k)
                </span>
                <span style={{ color: '#1B9E77', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '3px', background: '#1B9E77' }} /> Market C (Wardrop)
                </span>
              </div>
            </div>

            {/* Responsive SVG Chart 1 */}
            <div style={{ width: '100%', overflowX: 'auto', background: '#0B0D0F', borderRadius: 'var(--radius-sm)', padding: '0.5rem 0' }}>
              <svg role="img" aria-label="Daily market price trajectories comparing herding oscillations against Wardrop stabilization" viewBox={`0 0 ${chartWidth} ${pChartHeight}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                <defs>
                  <linearGradient id="wardropAreaGradA" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#D95F02" stopOpacity="0.18" />
                    <stop offset="100%" stopColor="#D95F02" stopOpacity="0.0" />
                  </linearGradient>
                </defs>

                {/* Horizontal Grid lines */}
                {[5000, 10000, 15000, 20000, 25000, 30000].map((p) => {
                  const y = getYPrice(p);
                  return (
                    <g key={p}>
                      <line x1={pPadding.left} y1={y} x2={chartWidth - pPadding.right} y2={y} stroke="rgba(245, 242, 235, 0.08)" strokeDasharray="3 3" />
                      <text x={pPadding.left - 10} y={y + 4} fill="#8A8374" fontSize="11" textAnchor="end" fontFamily="JetBrains Mono, monospace">
                        ₹{p / 1000}k
                      </text>
                    </g>
                  );
                })}

                {/* Day Axis Line */}
                <line x1={pPadding.left} y1={pPadding.top + pInnerHeight} x2={chartWidth - pPadding.right} y2={pPadding.top + pInnerHeight} stroke="var(--border-medium)" />
                {[1, Math.round(simDays / 4), Math.round(simDays / 2), Math.round((simDays * 3) / 4), simDays].map((d) => (
                  <text key={d} x={getX(d)} y={pChartHeight - 14} fill="#8A8374" fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono, monospace">
                    Day {d}
                  </text>
                ))}

                {/* Area fill under Wardrop Market A */}
                <path
                  d={`${pathMarketAWardrop} L ${getX(simDays).toFixed(1)} ${(pPadding.top + pInnerHeight).toFixed(1)} L ${getX(1).toFixed(1)} ${(pPadding.top + pInnerHeight).toFixed(1)} Z`}
                  fill="url(#wardropAreaGradA)"
                />

                {/* Baseline Curves (Dashed Herding Cobweb Sawtooth) */}
                <path d={pathMarketABase} fill="none" stroke="#D95F02" strokeWidth="2.0" strokeDasharray="5 4" opacity="0.9" />
                <path d={pathMarketBBase} fill="none" stroke="#7570B3" strokeWidth="2.0" strokeDasharray="5 4" opacity="0.9" />
                <path d={pathMarketCBase} fill="none" stroke="#1B9E77" strokeWidth="2.0" strokeDasharray="5 4" opacity="0.9" />

                {/* Wardrop Equilibrium Curves (Solid Stabilized Trajectories) */}
                <path d={pathMarketAWardrop} fill="none" stroke="#D95F02" strokeWidth="2.8" />
                <path d={pathMarketBWardrop} fill="none" stroke="#7570B3" strokeWidth="2.6" />
                <path d={pathMarketCWardrop} fill="none" stroke="#1B9E77" strokeWidth="2.6" />
              </svg>
            </div>
          </div>

          {/* Chart 2: Regional Price Dispersion Index (PDI) */}
          <div style={{ background: 'var(--bg-surface)', padding: '1.5rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-subtle)', marginBottom: '1.5rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.75rem' }}>
              <div>
                <h4 style={{ fontSize: '1rem', color: 'var(--text-primary)', margin: 0 }}>
                  Regional Macroeconomic Volatility (Price Dispersion Index)
                </h4>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Spatial Coefficient of Variation across mandis (lower indicates tighter spatial economic integration).
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
                <span style={{ color: '#E41A1C', fontFamily: 'JetBrains Mono, monospace', fontSize: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '2px', borderTop: '2px dashed #E41A1C' }} /> Baseline Herding PDI ({meanPdiBase.toFixed(3)})
                </span>
                <span style={{ color: '#377EB8', fontFamily: 'JetBrains Mono, monospace', fontSize: '0.75rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                  <span style={{ width: '12px', height: '3px', background: '#377EB8' }} /> Wardrop Equilibrium ({meanPdiWardrop.toFixed(3)})
                </span>
                <span className="badge badge-moss">
                  -{volatilityReductionPct.toFixed(1)}% Volatility Reduction
                </span>
              </div>
            </div>

            {/* Responsive SVG Chart 2 */}
            <div style={{ width: '100%', overflowX: 'auto', background: '#0B0D0F', borderRadius: 'var(--radius-sm)', padding: '0.5rem 0' }}>
              <svg role="img" aria-label="Regional Price Dispersion Index trajectory comparing baseline herding against Wardrop equilibrium" viewBox={`0 0 ${chartWidth} ${pdiChartHeight}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
                <defs>
                  <linearGradient id="pdiWardropGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#377EB8" stopOpacity="0.25" />
                    <stop offset="100%" stopColor="#377EB8" stopOpacity="0.0" />
                  </linearGradient>
                </defs>

                {/* Horizontal PDI grid lines */}
                {[0.0, 0.2, 0.4, 0.6, 0.8, 1.0].map((v) => {
                  const y = getYPdi(v);
                  return (
                    <g key={v}>
                      <line x1={pdiPadding.left} y1={y} x2={chartWidth - pdiPadding.right} y2={y} stroke="rgba(245, 242, 235, 0.08)" strokeDasharray="3 3" />
                      <text x={pdiPadding.left - 10} y={y + 4} fill="#8A8374" fontSize="11" textAnchor="end" fontFamily="JetBrains Mono, monospace">
                        {v.toFixed(1)}
                      </text>
                    </g>
                  );
                })}

                {/* Day Axis Line */}
                <line x1={pdiPadding.left} y1={pdiPadding.top + pdiInnerHeight} x2={chartWidth - pdiPadding.right} y2={pdiPadding.top + pdiInnerHeight} stroke="var(--border-medium)" />
                {[1, Math.round(simDays / 4), Math.round(simDays / 2), Math.round((simDays * 3) / 4), simDays].map((d) => (
                  <text key={d} x={getX(d)} y={pdiChartHeight - 14} fill="#8A8374" fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono, monospace">
                    Day {d}
                  </text>
                ))}

                {/* Area fill under Wardrop PDI */}
                <path
                  d={`${pathPdiWardrop} L ${getX(simDays).toFixed(1)} ${(pdiPadding.top + pdiInnerHeight).toFixed(1)} L ${getX(1).toFixed(1)} ${(pdiPadding.top + pdiInnerHeight).toFixed(1)} Z`}
                  fill="url(#pdiWardropGrad)"
                />

                {/* Baseline PDI Curve (Dashed Sawtooth) */}
                <path d={pathPdiBase} fill="none" stroke="#E41A1C" strokeWidth="2.2" strokeDasharray="5 4" opacity="0.95" />

                {/* Wardrop Equilibrium PDI Curve (Solid) */}
                <path d={pathPdiWardrop} fill="none" stroke="#377EB8" strokeWidth="3" />
              </svg>
            </div>
          </div>
        </div>

        {/* Sensitivity & Economic Mechanics Explanation Card */}
        <div className="editorial-card editorial-card-moss" style={{ padding: '2rem', marginBottom: '2.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
            <Activity size={20} color="var(--accent-moss)" />
            <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)', margin: 0 }}>
              5.3 Sensitivity &amp; Economic Mechanics: Why Variables Reshape Graph Trajectories
            </h3>
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.925rem', lineHeight: 1.7, marginBottom: '1.25rem' }}>
            If the interactive curves differ from your initial expectations, it is because three foundational economic 
            parameters dictate the mathematical shape of both the clearing prices and PDI trajectories:
          </p>
          <div className="grid-3" style={{ gap: '1.25rem' }}>
            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#D95F02', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.4rem', fontFamily: 'JetBrains Mono, monospace' }}>
                1. The Cobweb Theorem (Alternating Sawtooth)
              </div>
              <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', lineHeight: 1.55, margin: 0 }}>
                Under uncoordinated herding, farmers make decisions based on yesterday's closing price. On Day 1, everyone herds to Market A (₹25k), crashing it to ₹5.9k. On Day 2, they flee to Market B (₹15k), crashing B to ₹839 while A resets to ₹25k. This creates an alternating 2-day sawtooth oscillation while Market C sits starved at ₹10k.
              </p>
            </div>
            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#377EB8', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.4rem', fontFamily: 'JetBrains Mono, monospace' }}>
                2. Volume vs. Regional Capacity (V / &Sigma;C)
              </div>
              <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', lineHeight: 1.55, margin: 0 }}>
                In Publication Fig 1, 500 agents dispatch 1,500t into 1,000t capacity (1.5&times; overload), yielding baseline PDI = 0.593. In the 800-agent compliance benchmark, harvest reaches 2,400t (2.4&times; overload), compounding inverse demand exponential decay and driving baseline PDI up to 0.7428.
              </p>
            </div>
            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', fontWeight: 700, color: '#1B9E77', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.4rem', fontFamily: 'JetBrains Mono, monospace' }}>
                3. Adherence Compliance (&rho;) &amp; Discrete Sampling
              </div>
              <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', lineHeight: 1.55, margin: 0 }}>
                At 100% adherence, the Frank-Wolfe router stabilizes arrivals so prices converge into an integrated corridor. Discrete truck arrivals (1-5t loads) naturally introduce &plusmn;5-10% auction noise around equilibrium, matching empirical APMC mandi trading.
              </p>
            </div>
          </div>
        </div>

        {/* Methodological Rigor & Execution Architecture Card */}
        <div className="editorial-card editorial-card-indigo">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem', flexWrap: 'wrap' }}>
            <Activity size={20} color="var(--accent-cyan)" />
            <h3 style={{ fontSize: '1.15rem', color: 'var(--text-heading)', margin: 0, overflowWrap: 'break-word' }}>
              Methodological Rigor: How Live Values &amp; Trajectories Are Computed
            </h3>
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.95rem', lineHeight: 1.75, marginBottom: '1.25rem' }}>
            To stay 100% faithful to the published research without superficial mockups, our web platform utilizes a 
            <strong> dual-engine scientific architecture</strong>:
          </p>
          <div className="grid-2" style={{ gap: '1.5rem' }}>
            <div style={{ background: 'var(--bg-surface)', padding: '1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', minWidth: 0 }}>
              <div style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--accent-turmeric-light)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.5rem', fontFamily: 'JetBrains Mono, monospace', overflowWrap: 'break-word' }}>
                1. Sub-Millisecond Client-Side Solvers (Interactive Tier)
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: 1.6, margin: 0, overflowWrap: 'break-word' }}>
                Every slider adjustment runs our browser-native V8 execution engine (<code className="break-code">web/src/services/</code>). 
                The <strong>Multi-Origin Frank-Wolfe Wardrop equilibrium</strong> and <strong>Mesa ABM Prospect Theory loop</strong> 
                are executed natively in TypeScript in <strong>sub-1 millisecond</strong>, evaluating the exact mathematical equations 
                from <code className="break-code">src/routing/multi_origin_frank_wolfe.py</code> and <code className="break-code">src/simulation/model.py</code> on-the-fly with 60fps responsiveness.
              </p>
            </div>
            <div style={{ background: 'var(--bg-surface)', padding: '1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', minWidth: 0 }}>
              <div style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--accent-moss-light)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.5rem', fontFamily: 'JetBrains Mono, monospace', overflowWrap: 'break-word' }}>
                2. Empirical Benchmark Verification (Ground-Truth Tier)
              </div>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: 1.6, margin: 0, overflowWrap: 'break-word' }}>
                For the heavy national-scale benchmarks (1,058 APMC mandis on PyTorch Geometric &amp; ONNX Runtime, 
                the 25-day 800-farmer Monte Carlo simulation runs, and the July 2023 Tomato Floods dataset), 
                values are pre-verified directly from our Python scripts (<code className="break-code">scripts/run_all_benchmarks.py</code>) 
                and embedded with zero-loss precision.
              </p>
            </div>
          </div>
        </div>

        {/* Modal for 300-DPI Publication Simulation Visual */}
        <ImageModal
          isOpen={modalOpen}
          imageSrc="/visuals/01_simulation_herding_vs_wardrop.png"
          title="Macroeconomic Simulation: Herding vs Wardrop Equilibrium"
          subtitle="Multi-day agent-based simulation comparing boom-and-bust herding cycles against Wardrop stabilization"
          onClose={() => setModalOpen(false)}
        />
      </div>
    </section>
  );
};
