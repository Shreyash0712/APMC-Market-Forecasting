/**
 * File: web/src/components/sections/Step5StressTestingSection.tsx
 * Role: Adversarial Defense, Macro Bifurcation & Bayesian Shocks
 * Description: Step 5 of the research walkthrough. Covers Gaussian spatial consensus 
 * filtering against predatory cartels, diesel fuel elasticity tipping points (D* = INR 110/L), 
 * and Bayesian Residual Disruption Gating overruling false alarms during weather crises.
 * Dependencies: react, lucide-react, ../common/MathBlock.tsx, ../common/SectionHeader.tsx,
 * ../common/MetricCard.tsx, ../common/ImageModal.tsx, ../../services/cartelDetector.ts, ../../data/researchConstants.ts
 */

import React, { useState, useMemo } from 'react';
import { 
  ShieldAlert, 
  Fuel, 
  CloudRain, 
  Maximize2, 
  CheckCircle, 
  AlertTriangle, 
  TrendingDown
} from 'lucide-react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { SectionHeader } from '../common/SectionHeader';
import { ImageModal } from '../common/ImageModal';
import { evaluateCartelConsensus } from '../../services/cartelDetector';
import { SHOCK_SCENARIOS } from '../../data/researchConstants';

export const Step5StressTestingSection: React.FC = () => {
  // Active Image Modal State
  const [modalConfig, setModalConfig] = useState<{ isOpen: boolean; src: string; title: string; subtitle: string }>({
    isOpen: false,
    src: '',
    title: '',
    subtitle: '',
  });

  // Test 5A: Cartel Defense Controls
  const [pumpPct, setPumpPct] = useState<number>(60);
  const [divergenceThreshold, setDivergenceThreshold] = useState<number>(35);

  const cartelResult = useMemo(() => {
    return evaluateCartelConsensus(pumpPct, divergenceThreshold);
  }, [pumpPct, divergenceThreshold]);

  // Test 5B: Diesel Sensitivity Controls
  const [dieselPrice, setDieselPrice] = useState<number>(110);

  // Test 5C: Shock Scenario Selection
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>('monsoon_flood_2023');
  const activeScenario = SHOCK_SCENARIOS.find((s) => s.id === selectedScenarioId) || SHOCK_SCENARIOS[0];

  return (
    <section id="step-5-stress" className="section-wrapper">
      <div className="container">
        <SectionHeader
          chapterKicker="Chapter 06 • Battle-Hardening"
          badge="Adversarial & Climate Resilience"
          badgeColor="tomato"
          title="Adversarial Cartel Defense & Exogenous Climate Shocks"
          subtitle="Evaluating system resilience against predatory cartel price-pump traps via spatial consensus, mapping diesel inflation phase transitions, and overruling false crash alarms during weather crises."
        />

        {/* ========================================================= */}
        {/* SUBSECTION 5A: CARTEL DEFENSE */}
        {/* ========================================================= */}
        <div className="editorial-card editorial-card-tomato" style={{ padding: '2rem', marginBottom: '3rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <ShieldAlert size={22} color="var(--accent-rose)" />
              <div>
                <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
                  6A. Predatory Cartel Price-Pump Spoofing &amp; Spatial Consensus Filter
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Trader cartels advertise an inflated modal price (+60%) to lure farmers into an orchestrated supply glut trap.
                </p>
              </div>
            </div>
            <button
              onClick={() => setModalConfig({
                isOpen: true,
                src: '/visuals/05_adversarial_cartel_defense.png',
                title: 'Cartel Defense & Consensus Sanitization',
                subtitle: 'Spatial neighbor consensus filter neutralizing uncorroborated price pumps',
              })}
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Benchmark Chart
            </button>
          </div>

          <p style={{ color: 'var(--text-secondary)', fontSize: '0.925rem', marginBottom: '1rem' }}>
            Candidate mandi quotes are evaluated against a distance-decayed <strong>Gaussian Spatial Neighbor Consensus</strong>:
          </p>

          <MathBlock
            math="\hat{P}_i = \sum_{j \in \mathcal{N}(i)} \frac{W_{ij}}{\sum_k W_{ik}} P_j, \qquad W_{ij} = \exp\left(-\frac{d_{ij}^2}{2\sigma^2}\right)"
            caption="If reported divergence (P_i - \hat{P}_i) / \hat{P}_i exceeds the threshold, the quote is flagged as an anomaly."
          />

          {/* Interactive Cartel Sandbox */}
          <div className="grid-2" style={{ gap: '2rem', marginTop: '1.5rem' }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div className="slider-container">
                <div className="slider-label">
                  <span>Pune Reported Cartel Pump</span>
                  <span className="slider-value" style={{ color: 'var(--accent-rose-light)' }}>+{pumpPct}%</span>
                </div>
                <input
                  type="range"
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
                  ₹23,508 / tonne
                </div>
                <div style={{ marginTop: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  {cartelResult.flags[0] ? (
                    <span className="badge badge-rose" style={{ fontSize: '0.7rem' }}>
                      <AlertTriangle size={12} /> Manipulation Flagged (+{cartelResult.divergencePcts[0]}% Div)
                    </span>
                  ) : (
                    <span className="badge badge-emerald" style={{ fontSize: '0.7rem' }}>
                      <CheckCircle size={12} /> Verified Authentic Quote
                    </span>
                  )}
                </div>
                {cartelResult.flags[0] && (
                  <div style={{ fontSize: '0.8rem', color: 'var(--accent-cyan-light)', marginTop: '0.5rem' }}>
                    Sanitized Quote: <strong>₹{cartelResult.sanitizedPrices[0].toLocaleString()} / t</strong> (Shields farmers from -30.3% crash trap)
                  </div>
                )}
              </div>
            </div>

            {/* Price Comparison Bars */}
            <div style={{ background: 'var(--bg-surface)', padding: '1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-primary)', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '0.75rem' }}>
                Pune Market Quote Sanitization State
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Authentic Baseline:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-emerald-light)' }}>₹25,000 / t</span>
                  </div>
                  <div style={{ width: '100%', height: '8px', background: 'var(--bg-base)', borderRadius: 'var(--radius-full)' }}>
                    <div style={{ width: '62.5%', height: '100%', background: 'var(--accent-emerald)', borderRadius: 'var(--radius-full)' }} />
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Reported Cartel Bait:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-rose-light)' }}>
                      ₹{cartelResult.reportedPrices[0].toLocaleString()} / t (+{pumpPct}%)
                    </span>
                  </div>
                  <div style={{ width: '100%', height: '8px', background: 'var(--bg-base)', borderRadius: 'var(--radius-full)' }}>
                    <div style={{ width: `${Math.min(100, (cartelResult.reportedPrices[0] / 40000) * 100)}%`, height: '100%', background: 'var(--accent-rose)', borderRadius: 'var(--radius-full)' }} />
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Consensus Sanitized:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-cyan-light)', fontWeight: 700 }}>
                      ₹{cartelResult.sanitizedPrices[0].toLocaleString()} / t
                    </span>
                  </div>
                  <div style={{ width: '100%', height: '8px', background: 'var(--bg-base)', borderRadius: 'var(--radius-full)' }}>
                    <div style={{ width: `${Math.min(100, (cartelResult.sanitizedPrices[0] / 40000) * 100)}%`, height: '100%', background: 'var(--accent-cyan)', borderRadius: 'var(--radius-full)' }} />
                  </div>
                </div>
              </div>

              <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', margin: '1rem 0 0' }}>
                Spatial neighbor consensus prevents artificial price spikes from diverting regional truck fleets into localized gluts.
              </p>
            </div>
          </div>
        </div>

        {/* ========================================================= */}
        {/* SUBSECTION 5B: DIESEL FUEL SENSITIVITY */}
        {/* ========================================================= */}
        <div className="editorial-card editorial-card-turmeric" style={{ padding: '2rem', marginBottom: '3rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <Fuel size={22} color="var(--accent-turmeric)" />
              <div>
                <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
                  6B. Diesel Tariff Inflation &amp; Macroeconomic Bifurcation (<InlineMath math="D^*" />)
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Mapping freight sensitivity across commercial medium logistics (4.0 km/L) to pinpoint the tipping point <InlineMath math="D^*" />.
                </p>
              </div>
            </div>
            <button
              onClick={() => setModalConfig({
                isOpen: true,
                src: '/visuals/06_diesel_bifurcation_phase_transition.png',
                title: 'Diesel Bifurcation & Phase Transition',
                subtitle: 'Sudden termination of long-haul metropolitan arbitrage at D* = INR 110/L',
              })}
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Bifurcation Curve
            </button>
          </div>

          <p style={{ color: 'var(--text-secondary)', fontSize: '0.925rem', marginBottom: '1rem' }}>
            At <strong><InlineMath math="D^* = \text{₹}110/\text{L}" /></strong>, the net marginal revenue of long-haul transit to Mumbai 
            drops below local returns. The system undergoes a sharp phase transition into <strong>localized lock-in</strong>:
          </p>

          <MathBlock
            math="c(d) = F_0 + \left(\frac{D_{\text{diesel}}}{\text{mileage}}\right) \cdot d \quad \implies \quad D^* = \text{₹}110/\text{L} \quad (\text{Phase Transition Tipping Point})"
            caption="Standard harvest dispatches to Mumbai terminate completely at ₹110/L. Surge volumes maintain a ~12% safety valve."
          />

          <div className="grid-2" style={{ gap: '2rem', marginTop: '1.5rem' }}>
            <div className="slider-container">
              <div className="slider-label">
                <span>Active Diesel Pump Tariff</span>
                <span className="slider-value" style={{ color: 'var(--accent-turmeric-light)' }}>₹{dieselPrice} / L</span>
              </div>
              <input
                type="range"
                min="70"
                max="150"
                step="5"
                value={dieselPrice}
                onChange={(e) => setDieselPrice(Number(e.target.value))}
              />
              <div style={{ marginTop: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                {dieselPrice >= 110 ? (
                  <span className="badge badge-turmeric" style={{ fontSize: '0.75rem' }}>
                    <TrendingDown size={12} /> Regime: Localized Lock-in Active (0% Long-Haul)
                  </span>
                ) : (
                  <span className="badge badge-moss" style={{ fontSize: '0.75rem' }}>
                    <CheckCircle size={12} /> Regime: Long-Haul Arbitrage Viable
                  </span>
                )}
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                Harvest Surge Safety Valve Protection
              </div>
              <p style={{ fontSize: '0.825rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
                Under normal harvest (<InlineMath math="V = 400\text{ t}" />), distant dispatch shuts off completely at ₹110/L. 
                However, under bumper harvest surges (<InlineMath math="V = 600\text{ t} > \text{Capacity}" />), the game-theoretic router 
                automatically maintains a <strong>~12% distant dispatch safety valve even at ₹150/L</strong> to prevent catastrophic 
                localized market collapse.
              </p>
            </div>
          </div>
        </div>

        {/* ========================================================= */}
        {/* SUBSECTION 5C: BAYESIAN RESIDUAL DISRUPTION GATE */}
        {/* ========================================================= */}
        <div className="editorial-card editorial-card-indigo" style={{ padding: '2rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <CloudRain size={22} color="var(--accent-cyan)" />
              <div>
                <h3 style={{ fontSize: '1.2rem', color: 'var(--text-primary)', margin: 0 }}>
                  6C. Exogenous Weather Overrides &amp; Bayesian Residual Gate
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0' }}>
                  Overruling false machine learning crash forecasts during catastrophic weather events (July 2023 Tomato Floods).
                </p>
              </div>
            </div>
            <button
              onClick={() => setModalConfig({
                isOpen: true,
                src: '/visuals/03_flood_disruption_rerouting.png',
                title: 'Flood Disruption & AI Dynamic Rerouting',
                subtitle: '+53.67% farmer income protection via dynamic highway impedance rerouting',
              })}
              className="btn btn-outline"
              style={{ fontSize: '0.78rem', padding: '0.4rem 0.8rem' }}
            >
              <Maximize2 size={13} /> View Flood Visual
            </button>
          </div>

          <p style={{ color: 'var(--text-secondary)', fontSize: '0.925rem', marginBottom: '1rem' }}>
            Purely historical models predict false seasonal price crashes when supply has actually been destroyed by weather. 
            The <strong>Bayesian Residual Gate</strong> modulates priors with real-time disruption telemetry:
          </p>

          <MathBlock
            math="\mathbf{p}^* = \text{BayesianUpdate}\left(\mathbf{p}_{\text{gnn}}, S_{\text{disruption}}, R_{\text{access}}\right)"
            caption="Where S \in [-1, 1] is physical crop disruption, and R \in [0, 1] is highway corridor accessibility."
          />

          {/* Interactive Scenario Bank Switcher */}
          <div style={{ marginTop: '1.5rem' }}>
            <div style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '0.75rem' }}>
              Select Historical Weather / Supply Shock Scenario:
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '1.25rem' }}>
              {SHOCK_SCENARIOS.map((scenario) => (
                <button
                  key={scenario.id}
                  onClick={() => setSelectedScenarioId(scenario.id)}
                  className={`btn ${selectedScenarioId === scenario.id ? 'btn-primary' : 'btn-outline'}`}
                  style={{ fontSize: '0.8rem', padding: '0.45rem 0.85rem' }}
                >
                  {scenario.title}
                </button>
              ))}
            </div>

            {/* Active Scenario Card */}
            <div style={{ background: 'var(--bg-surface)', padding: '1.5rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-medium)' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                <span className="badge badge-cyan">{activeScenario.badge}</span>
                <span className={`badge ${activeScenario.status === 'OVERRULED' ? 'badge-rose' : 'badge-emerald'}`}>
                  {activeScenario.status === 'OVERRULED' ? 'OVERRULED FALSE ALARM' : 'CONFIRMED BASELINE'}
                </span>
              </div>

              <h4 style={{ fontSize: '1.1rem', color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
                {activeScenario.title}
              </h4>
              <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
                {activeScenario.historicalEvent}
              </p>

              <div className="grid-3" style={{ gap: '1rem', marginBottom: '1rem' }}>
                <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Historical GNN Baseline:</div>
                  <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-rose-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                    {activeScenario.gnnBaseline}
                  </div>
                </div>

                <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Bayesian Residual Output:</div>
                  <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-emerald-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                    {activeScenario.bayesianOutcome}
                  </div>
                </div>

                <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.75rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Corridor Accessibility (R):</div>
                  <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-cyan-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                    {(activeScenario.accessibilityRatio * 100).toFixed(0)}% Accessible
                  </div>
                </div>
              </div>

              <div style={{ fontSize: '0.85rem', color: 'var(--accent-emerald-light)', fontWeight: 600 }}>
                💡 Impact: {activeScenario.economicImpact}
              </div>
            </div>
          </div>
        </div>

        {/* Global Modal Viewer */}
        <ImageModal
          isOpen={modalConfig.isOpen}
          imageSrc={modalConfig.src}
          title={modalConfig.title}
          subtitle={modalConfig.subtitle}
          onClose={() => setModalConfig({ ...modalConfig, isOpen: false })}
        />
      </div>
    </section>
  );
};
