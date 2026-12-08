/**
 * File: web/src/components/sections/HeroSection.tsx
 * Role: Chapter 1: The Performative Prediction Paradox & Calibrated Baselines
 * Description: First main chapter of the research walkthrough. Examines why naive 
 * AgriTech advisory triggers the Herding Dilemma (El Farol Bar problem), presents the 
 * calibrated economic baselines from the Reserve Bank of India and Agmarknet, and 
 * highlights our core operational research breakthroughs.
 * Dependencies: react, lucide-react, ../common/MetricCard.tsx, ../data/researchConstants.ts
 */

import React from 'react';
import { 
  TrendingUp, 
  ShieldAlert, 
  Zap, 
  Scale, 
  ArrowRight,
  Truck
} from 'lucide-react';
import { MetricCard } from '../common/MetricCard';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { ECONOMIC_BASELINES } from '../../data/researchConstants';

export const HeroSection: React.FC = () => {
  return (
    <section id="chapter-1-paradox" className="section-wrapper" style={{ paddingTop: '4rem', paddingBottom: '4.5rem' }}>
      <div className="container">
        {/* Chapter Kicker */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '1.25rem', flexWrap: 'wrap' }}>
          <span className="chapter-kicker" style={{ margin: 0 }}>
            Chapter 01 • The Performative Paradox
          </span>
          <span className="badge badge-turmeric">
            Theoretical Mechanism
          </span>
          <span className="badge badge-indigo">
            1,058 APMC Mandis Mapped
          </span>
        </div>

        {/* Section Heading */}
        <div style={{ maxWidth: '940px', marginBottom: '2.5rem' }}>
          <h2 style={{ marginBottom: '1rem', color: 'var(--text-heading)' }}>
            Why Deterministic Advisory Destroys Its Own Predictions
          </h2>
          <p style={{ fontSize: '1.15rem', color: 'var(--text-secondary)', lineHeight: 1.8 }}>
            Standard machine learning assumes empirical risk minimization: training a model on historical data 
            and deploying it passively. In social and economic networks, however, <strong>the prediction is an intervention</strong>. 
            The moment thousands of autonomous farmers act on a published advisory, the underlying distribution collapses.
          </p>
        </div>

        {/* Core Scientific Breakthroughs Scorecard */}
        <div className="grid-4" style={{ marginBottom: '3rem' }}>
          <MetricCard
            label="Macro Volatility"
            value="-78.7%"
            delta="PDI: 0.3637 → 0.0774"
            deltaType="positive"
            subtext="Eliminates regional price divergence"
            badge="Wardrop Equilibrium"
            accentColor="moss"
            icon={TrendingUp}
          />
          <MetricCard
            label="Solver Latency"
            value={`${ECONOMIC_BASELINES.frankWolfeAvgSolveTimeMs} ms`}
            delta="Sub-50ms CPU Target"
            deltaType="positive"
            subtext="Pairwise Frank-Wolfe LMO"
            badge="Linear Convergence"
            accentColor="turmeric"
            icon={Zap}
          />
          <MetricCard
            label="Flood Income Shield"
            value="+7.83%"
            delta="INR 15,235 vs 14,129"
            deltaType="positive"
            subtext="Dynamic flood impedance rerouting"
            badge="July 2023 Real Shock"
            accentColor="tomato"
            icon={ShieldAlert}
          />
          <MetricCard
            label="Model Portability"
            value="0.0% Drift"
            delta="7.2 × 10⁻⁷ Max Delta"
            deltaType="positive"
            subtext="Zero-accuracy-loss ONNX Runtime"
            badge="1,054 APMC Mandis"
            accentColor="indigo"
            icon={Scale}
          />
        </div>

        {/* The Performative Prediction Mechanism Card */}
        <div className="editorial-card editorial-card-turmeric" style={{ marginBottom: '3rem' }}>
          <div className="performative-card-inner">
            <div className="performative-card-icon">
              <Scale size={24} />
            </div>
            <div className="performative-card-content">
              <h3 className="performative-card-title">
                The El Farol Bar Problem in Indian Agricultural Logistics
              </h3>
              <p style={{ color: 'var(--text-secondary)', marginBottom: '1rem', lineHeight: 1.75 }}>
                In 1994, economist W. Brian Arthur introduced the El Farol Bar problem: if everyone believes the bar will be empty, 
                everyone attends and it becomes overcrowded; if everyone believes it will be crowded, nobody attends and it sits empty. 
                Agricultural spatial routing exhibits this exact reflexivity:
              </p>
              <MathBlock
                math="P_j(t) = \begin{cases} P_0 & \text{if } V_j(t) \le V_0 \\ P_0 \cdot \exp\!\left(-\gamma \left(\frac{V_j(t)}{V_0} - 1\right)\right) & \text{if } V_j(t) > V_0 \end{cases}"
                caption="Where P_0 is the base modal price, V_0 is the terminal daily absorption capacity, and \gamma = 0.721 is the congestion price-decay sensitivity calibrated from RBI tomato elasticity studies."
              />
              <p style={{ color: 'var(--text-secondary)', margin: '1rem 0 0', lineHeight: 1.75 }}>
                If an informational advisory deterministically broadcasts: <em>"Market A offers the highest price,"</em> 
                independent farmers simultaneously divert their trucks. This influx overwhelms local absorption capacity <InlineMath math="V_0" />, 
                causing clearing prices <InlineMath math="P_j(t)" /> to crash below freight haulage costs. The recommendation is <strong>performatively invalidated</strong>. 
                To stabilize the market, our router computes a <strong>Wardrop User Equilibrium</strong>: a decentralized stochastic probability 
                vector where every recommended mandi yields identical net margins after transit friction.
              </p>
            </div>
          </div>
        </div>

        {/* Calibrated Economic Baselines Strip */}
        <div className="editorial-card" style={{ padding: '1.75rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '0.5rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Truck size={18} color="var(--accent-turmeric)" />
              <span style={{ fontSize: '0.825rem', fontWeight: 700, color: 'var(--text-heading)', textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'JetBrains Mono, monospace' }}>
                Calibrated Economic Baselines &amp; Field Constants
              </span>
            </div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'JetBrains Mono, monospace' }}>
              Source: Reserve Bank of India Horticultural Bulletin &amp; Agmarknet
            </span>
          </div>

          <div className="grid-4" style={{ gap: '1rem' }}>
            <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Diesel Freight Benchmark</div>
              <div style={{ fontSize: '1.15rem', fontWeight: 600, color: 'var(--text-heading)', fontFamily: 'Newsreader, Georgia, serif' }}>
                ₹{ECONOMIC_BASELINES.dieselPriceBenchmark.toFixed(2)} / L
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Commercial Mileage</div>
              <div style={{ fontSize: '1.15rem', fontWeight: 600, color: 'var(--text-heading)', fontFamily: 'Newsreader, Georgia, serif' }}>
                {ECONOMIC_BASELINES.truckMileageKmpl.toFixed(1)} km / L
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Transit Perishability</div>
              <div style={{ fontSize: '1.15rem', fontWeight: 600, color: 'var(--text-heading)', fontFamily: 'Newsreader, Georgia, serif' }}>
                {(ECONOMIC_BASELINES.transitSpoilageHourlyRate * 100).toFixed(2)}% / hr
              </div>
            </div>

            <div style={{ background: 'var(--bg-surface)', padding: '1rem 1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Maharashtra Mandi Cess</div>
              <div style={{ fontSize: '1.15rem', fontWeight: 600, color: 'var(--text-heading)', fontFamily: 'Newsreader, Georgia, serif' }}>
                {(ECONOMIC_BASELINES.apmcFeeRateMaharashtra * 100).toFixed(2)}% gross
              </div>
            </div>
          </div>
        </div>

        {/* Quick Progression Navigation */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginTop: '2.5rem', flexWrap: 'wrap' }}>
          <a href="#step-2-economics" className="btn btn-turmeric">
            Examine Spatial Payoff Mechanics <ArrowRight size={16} />
          </a>
          <a href="#step-3-routing" className="btn btn-outline">
            Jump to Multi-Origin Frank-Wolfe Router
          </a>
        </div>
      </div>
    </section>
  );
};
