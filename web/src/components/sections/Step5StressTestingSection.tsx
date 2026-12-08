/**
 * File: web/src/components/sections/Step5StressTestingSection.tsx
 * Role: Adversarial Defense, Macro Bifurcation & Bayesian Shocks
 * Description: Step 5 of the research walkthrough. Executes live client-side Gaussian
 * two-pass spatial consensus filtering, live diesel bifurcation Wardrop optimization
 * (commercial 4.0 km/L), and live Bayesian log-odds exogenous disruption gating.
 * Dependencies: react, lucide-react, ../common/MathBlock.tsx, ../common/SectionHeader.tsx,
 * ../common/ImageModal.tsx, ../../services/cartelDetector.ts, ../../services/frankWolfeSolver.ts,
 * ../../services/bayesianGate.ts, ../../data/researchConstants.ts
 */

import React, { useState, useMemo } from 'react';
import {
  ShieldAlert,
  Fuel,
  CloudRain,
  Maximize2,
  CheckCircle,
  AlertTriangle,
  TrendingDown,
} from 'lucide-react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { SectionHeader } from '../common/SectionHeader';
import { ImageModal } from '../common/ImageModal';
import { evaluateCartelConsensus } from '../../services/cartelDetector';
import { solveSingleOriginWardrop } from '../../services/frankWolfeSolver';
import { evaluateBayesianGate } from '../../services/bayesianGate';
import { SHOCK_SCENARIOS } from '../../data/researchConstants';

export const Step5StressTestingSection: React.FC = () => {
  const [modalConfig, setModalConfig] = useState<{
    isOpen: boolean;
    src: string;
    title: string;
    subtitle: string;
  }>({
    isOpen: false,
    src: '',
    title: '',
    subtitle: '',
  });

  // 6A: Live Cartel Defense Controls
  const [pumpPct, setPumpPct] = useState<number>(60);
  const [divergenceThreshold, setDivergenceThreshold] = useState<number>(35);
  const cartelResult = useMemo(
    () => evaluateCartelConsensus(pumpPct, divergenceThreshold),
    [pumpPct, divergenceThreshold]
  );

  // 6B: Live Diesel Bifurcation Solver (Commercial Freight 4.0 km/L)
  const [dieselPrice, setDieselPrice] = useState<number>(110);
  const dieselBifurcation = useMemo(() => {
    const basePrices = [24500.0, 25200.0, 26800.0];
    const caps = [500.0, 400.0, 600.0];
    const dists = [90.0, 135.0, 175.0];
    const stdSplit = solveSingleOriginWardrop(basePrices, caps, dists, 400.0, 0.03, dieselPrice, 4.0, 0.721);
    const surgeSplit = solveSingleOriginWardrop(basePrices, caps, dists, 600.0, 0.03, dieselPrice, 4.0, 0.721);
    return {
      std: stdSplit.map((v) => Math.round(v * 1000) / 10),
      surge: surgeSplit.map((v) => Math.round(v * 1000) / 10),
    };
  }, [dieselPrice]);

  // 6C: Live Bayesian Exogenous Gate Controls
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>('monsoon_flood_2023');
  const activeScenario = SHOCK_SCENARIOS.find((s) => s.id === selectedScenarioId) || SHOCK_SCENARIOS[0];
  const [customShockS, setCustomShockS] = useState<number>(activeScenario.shockSignal);
  const [customAccessR, setCustomAccessR] = useState<number>(activeScenario.accessibilityRatio);

  const selectScenario = (id: string) => {
    setSelectedScenarioId(id);
    const found = SHOCK_SCENARIOS.find((s) => s.id === id);
    if (found) {
      setCustomShockS(found.shockSignal);
      setCustomAccessR(found.accessibilityRatio);
    }
  };

  const gateResult = useMemo(
    () => evaluateBayesianGate({ Stable: 0.1, Crash: 0.85, Spike: 0.05 }, customShockS, customAccessR, 1.5),
    [customShockS, customAccessR]
  );

  return (
    <section id="step-5-stress" className="section-wrapper">
      <div className="container">
        <SectionHeader
          chapterKicker="Chapter 06 • Battle-Hardening"
          badge="Adversarial & Climate Resilience"
          badgeColor="tomato"
          title="Adversarial Cartel Defense & Exogenous Climate Shocks"
          subtitle="Evaluating system resilience against predatory cartel price-pump traps via two-pass spatial consensus, live diesel inflation bifurcation, and Bayesian log-odds weather overrides."
        />

        {/* SUBSECTION 6A: CARTEL DEFENSE */}
        <div className="editorial-card editorial-card-tomato" style={{ padding: '2rem', marginBottom: '3rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <ShieldAlert size={22} color="var(--accent-rose)" />
              <div>
                <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
                  6A. Predatory Cartel Price-Pump Spoofing &amp; Two-Pass Consensus Filter
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Trader cartels advertise an inflated modal price to lure farmers into an orchestrated supply glut trap.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                setModalConfig({
                  isOpen: true,
                  src: '/visuals/05_adversarial_cartel_defense.png',
                  title: 'Cartel Defense & Consensus Sanitization',
                  subtitle: 'Two-pass spatial neighbor consensus neutralizing uncorroborated price pumps',
                })
              }
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Benchmark Chart
            </button>
          </div>

          <MathBlock
            math="\hat{P}_i = \sum_{j \in \mathcal{N}(i) \setminus \mathcal{F}} \frac{W_{ij}}{\sum_k W_{ik}} P_j, \qquad W_{ij} = \exp\!\left(-\frac{d_{ij}^2}{2\sigma^2}\right)"
            caption="Two-pass outlier-masked consensus: Pass 1 isolates anomalies via weighted median; Pass 2 computes clean neighbor mean excluding flagged manipulators."
          />

          <div className="grid-2" style={{ gap: '2rem', marginTop: '1.5rem' }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div className="slider-container">
                <div className="slider-label">
                  <span>Pune Reported Cartel Pump</span>
                  <span className="slider-value" style={{ color: 'var(--accent-rose-light)' }}>+{pumpPct}%</span>
                </div>
                <input
                  type="range"
                  aria-label="Pune Reported Cartel Pump Percentage"
                  min="10"
                  max="100"
                  step="5"
                  value={pumpPct}
                  onChange={(e) => setPumpPct(Number(e.target.value))}
                />
              </div>

              <div className="slider-container">
                <div className="slider-label">
                  <span>Anomaly Divergence Threshold</span>
                  <span className="slider-value">{divergenceThreshold}%</span>
                </div>
                <input
                  type="range"
                  aria-label="Anomaly Divergence Threshold Percentage"
                  min="15"
                  max="50"
                  step="5"
                  value={divergenceThreshold}
                  onChange={(e) => setDivergenceThreshold(Number(e.target.value))}
                />
              </div>

              <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Spatial Neighbor Consensus for Pune:</div>
                <div style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
                  ₹{cartelResult.consensusPrices[0].toLocaleString()} / tonne
                </div>
                <div style={{ marginTop: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                  {cartelResult.flags[0] ? (
                    <span className="badge badge-rose" style={{ fontSize: '0.7rem' }}>
                      <AlertTriangle size={12} /> Manipulation Flagged (+{cartelResult.divergencePcts[0]}% Div)
                    </span>
                  ) : (
                    <span className="badge badge-emerald" style={{ fontSize: '0.7rem' }}>
                      <CheckCircle size={12} /> Verified Authentic Quote (+{cartelResult.divergencePcts[0]}% Div)
                    </span>
                  )}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--accent-cyan-light)', marginTop: '0.55rem' }}>
                  Sanitized Quote: <strong>₹{cartelResult.sanitizedPrices[0].toLocaleString()} / t</strong> • Clearing Price:{' '}
                  <strong>₹{cartelResult.defendedPuneClearingPrice.toLocaleString()} / t</strong> (vs Naive ₹
                  {cartelResult.naivePuneClearingPrice.toLocaleString()} / t, {cartelResult.naiveCrashPct}%)
                </div>
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-primary)', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '0.75rem' }}>
                Pune Market Quote &amp; Clearing Price State
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Authentic Baseline:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-emerald-light)' }}>₹25,000 / t</span>
                  </div>
                  <div style={{ width: '100%', height: '8px', background: 'var(--bg-base)', borderRadius: 'var(--radius-full)' }}>
                    <div style={{ width: '50%', height: '100%', background: 'var(--accent-emerald)', borderRadius: 'var(--radius-full)' }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Reported Cartel Bait ({cartelResult.naivePuneAllocPct}% naive flow):</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-rose-light)' }}>
                      ₹{cartelResult.reportedPrices[0].toLocaleString()} / t (+{pumpPct}%)
                    </span>
                  </div>
                  <div style={{ width: '100%', height: '8px', background: 'var(--bg-base)', borderRadius: 'var(--radius-full)' }}>
                    <div style={{ width: `${Math.min(100, (cartelResult.reportedPrices[0] / 50000) * 100)}%`, height: '100%', background: 'var(--accent-rose)', borderRadius: 'var(--radius-full)' }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Consensus Sanitized ({cartelResult.defendedPuneAllocPct}% defended flow):</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-cyan-light)', fontWeight: 700 }}>
                      ₹{cartelResult.sanitizedPrices[0].toLocaleString()} / t
                    </span>
                  </div>
                  <div style={{ width: '100%', height: '8px', background: 'var(--bg-base)', borderRadius: 'var(--radius-full)' }}>
                    <div style={{ width: `${Math.min(100, (cartelResult.sanitizedPrices[0] / 50000) * 100)}%`, height: '100%', background: 'var(--accent-cyan)', borderRadius: 'var(--radius-full)' }} />
                  </div>
                </div>
              </div>
              <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', margin: '1rem 0 0' }}>
                Two-pass consensus excludes flagged manipulators when scoring neighbor mandis, neutralizing bait premiums.
              </p>
            </div>
          </div>
        </div>

        {/* SUBSECTION 6B: LIVE DIESEL FUEL SENSITIVITY */}
        <div className="editorial-card editorial-card-turmeric" style={{ padding: '2rem', marginBottom: '3rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <Fuel size={22} color="var(--accent-turmeric)" />
              <div>
                <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
                  6B. Diesel Tariff Inflation &amp; Macroeconomic Bifurcation (<InlineMath math="D^*" />)
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Live Wardrop solver across commercial freight (4.0 km/L) for Standard (400t) and Surge (600t) harvests.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                setModalConfig({
                  isOpen: true,
                  src: '/visuals/06_diesel_bifurcation_phase_transition.png',
                  title: 'Diesel Bifurcation & Phase Transition',
                  subtitle: 'Live-computed Wardrop equilibrium transition at D* = INR 110/L',
                })
              }
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Bifurcation Curve
            </button>
          </div>

          <MathBlock
            math="c(d) = F_0 + \left(\frac{D_{\text{diesel}}}{\text{mileage}}\right) \cdot d \quad \implies \quad D^* = \text{₹}110/\text{L} \quad (\text{Phase Transition Tipping Point})"
            caption="Computed live using solveSingleOriginWardrop() with 4.0 km/L commercial medium freight mileage."
          />

          <div className="grid-2" style={{ gap: '2rem', marginTop: '1.5rem' }}>
            <div className="slider-container">
              <div className="slider-label">
                <span>Active Diesel Pump Tariff</span>
                <span className="slider-value" style={{ color: 'var(--accent-turmeric-light)' }}>₹{dieselPrice} / L</span>
              </div>
              <input
                type="range"
                aria-label="Active Diesel Pump Tariff INR per Liter"
                min="70"
                max="150"
                step="5"
                value={dieselPrice}
                onChange={(e) => setDieselPrice(Number(e.target.value))}
              />
              <div style={{ marginTop: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                {dieselBifurcation.std[2] < 0.5 ? (
                  <span className="badge badge-turmeric" style={{ fontSize: '0.75rem' }}>
                    <TrendingDown size={12} /> Standard Harvest: Localized Lock-in Active
                  </span>
                ) : (
                  <span className="badge badge-moss" style={{ fontSize: '0.75rem' }}>
                    <CheckCircle size={12} /> Standard Harvest: Long-Haul Arbitrage Viable
                  </span>
                )}
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', fontSize: '0.825rem', fontFamily: 'JetBrains Mono, monospace' }}>
              <div style={{ fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.6rem', fontFamily: 'Plus Jakarta Sans, sans-serif' }}>
                Live Solver Dispatch Splits at ₹{dieselPrice}/L
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem', color: 'var(--text-secondary)' }}>
                <span>Standard (400t):</span>
                <span>Pune {dieselBifurcation.std[0]}% | Nashik {dieselBifurcation.std[1]}% | Vashi {dieselBifurcation.std[2]}%</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--accent-emerald-light)' }}>
                <span>Surge (600t):</span>
                <span>Pune {dieselBifurcation.surge[0]}% | Nashik {dieselBifurcation.surge[1]}% | Vashi {dieselBifurcation.surge[2]}%</span>
              </div>
            </div>
          </div>
        </div>

        {/* SUBSECTION 6C: LIVE BAYESIAN RESIDUAL DISRUPTION GATE */}
        <div className="editorial-card editorial-card-indigo" style={{ padding: '2rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <CloudRain size={22} color="var(--accent-cyan)" />
              <div>
                <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
                  6C. Exogenous Weather Overrides &amp; Bayesian Log-Odds Gate
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Modulating ST-GNN priors with real-time disruption telemetry using log-odds Bayesian belief updates.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                setModalConfig({
                  isOpen: true,
                  src: '/visuals/03_flood_disruption_rerouting.png',
                  title: 'Flood Disruption & AI Dynamic Rerouting',
                  subtitle: 'Dynamic highway impedance rerouting under monsoon flood stress',
                })
              }
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Flood Visual
            </button>
          </div>

          <MathBlock
            math="\log P(c \mid S_{\text{eff}}) \propto \log P_{\text{gnn}}(c) + \beta \cdot S_{\text{eff}} \cdot L_c"
            caption="Where S_eff = clip(S + 0.4(1 - R), -1, 1) fuses physical crop disruption S and highway accessibility R."
          />

          <div style={{ marginTop: '1.5rem' }}>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '1.25rem' }}>
              {SHOCK_SCENARIOS.map((scenario) => (
                <button
                  type="button"
                  key={scenario.id}
                  onClick={() => selectScenario(scenario.id)}
                  className={`btn ${selectedScenarioId === scenario.id ? 'btn-primary' : 'btn-outline'}`}
                  style={{ fontSize: '0.8rem', padding: '0.45rem 0.85rem' }}
                >
                  {scenario.title}
                </button>
              ))}
            </div>

            <div className="grid-2" style={{ gap: '1.25rem', marginBottom: '1.25rem' }}>
              <div className="slider-container">
                <div className="slider-label">
                  <span>Supply Disruption Signal (S)</span>
                  <span className="slider-value">{customShockS >= 0 ? `+${customShockS.toFixed(2)}` : customShockS.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  aria-label="Supply Disruption Signal S"
                  min="-1.0"
                  max="1.0"
                  step="0.05"
                  value={customShockS}
                  onChange={(e) => setCustomShockS(Number(e.target.value))}
                />
              </div>
              <div className="slider-container">
                <div className="slider-label">
                  <span>Highway Accessibility (R)</span>
                  <span className="slider-value">{(customAccessR * 100).toFixed(0)}%</span>
                </div>
                <input
                  type="range"
                  aria-label="Highway Accessibility Ratio R"
                  min="0.0"
                  max="1.0"
                  step="0.05"
                  value={customAccessR}
                  onChange={(e) => setCustomAccessR(Number(e.target.value))}
                />
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1.5rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-medium)' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                <span className="badge badge-cyan">{activeScenario.badge}</span>
                <span className={`badge ${gateResult.overrideOccurred ? 'badge-rose' : 'badge-emerald'}`}>
                  {gateResult.overrideOccurred
                    ? `OVERRULED: ${gateResult.originalPrediction} → ${gateResult.updatedPrediction}`
                    : `CONFIRMED: ${gateResult.updatedPrediction}`}
                </span>
              </div>

              <h4 style={{ fontSize: '1.1rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                {activeScenario.title}
              </h4>
              <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
                {activeScenario.historicalEvent}
              </p>

              <div className="grid-3" style={{ gap: '1rem' }}>
                <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>GNN Prior (Baseline):</div>
                  <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-rose-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                    {gateResult.originalPrediction} ({(gateResult.originalProbs[gateResult.originalPrediction] * 100).toFixed(1)}%)
                  </div>
                </div>

                <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Bayesian Posterior:</div>
                  <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-emerald-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                    {gateResult.updatedPrediction} ({(gateResult.updatedProbs[gateResult.updatedPrediction] * 100).toFixed(1)}%)
                  </div>
                </div>

                <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Effective Shock (S_eff):</div>
                  <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-cyan-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                    {gateResult.effectiveShock >= 0 ? `+${gateResult.effectiveShock.toFixed(2)}` : gateResult.effectiveShock.toFixed(2)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <ImageModal
          isOpen={modalConfig.isOpen}
          imageSrc={modalConfig.src}
          title={modalConfig.title}
          subtitle={modalConfig.subtitle}
          onClose={() => setModalConfig((prev) => ({ ...prev, isOpen: false }))}
        />
      </div>
    </section>
  );
};
