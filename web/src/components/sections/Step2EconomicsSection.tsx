/**
 * File: web/src/components/sections/Step2EconomicsSection.tsx
 * Role: Microeconomic Foundations & Statutory Payoff Engine
 * Description: Step 2 of the research walkthrough. Mathematical formulation of 
 * the spatial arbitrage payoff equation, transit decay spoilage, state-by-state 
 * statutory APMC market cess analysis, inverse demand elasticity, and an interactive 
 * net realization calculator.
 * Dependencies: react, lucide-react, ../common/MathBlock.tsx, ../common/SectionHeader.tsx, ../data/researchConstants.ts
 */

import React, { useState, useMemo } from 'react';
import { Landmark, Calculator, AlertTriangle, Scale, Coins } from 'lucide-react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { SectionHeader } from '../common/SectionHeader';
import { STATUTORY_STATE_TAXES, ECONOMIC_BASELINES } from '../../data/researchConstants';

export const Step2EconomicsSection: React.FC = () => {
  // Interactive Net Realization Calculator State
  const [calcDistanceKm, setCalcDistanceKm] = useState<number>(180);
  const [calcDieselPrice, setCalcDieselPrice] = useState<number>(90);
  const [calcBasePrice, setCalcBasePrice] = useState<number>(26000);
  const [calcTaxRate, setCalcTaxRate] = useState<number>(2.0);
  const [calcVolumeTonnes, setCalcVolumeTonnes] = useState<number>(3.0);

  // Compute breakdown in real time
  const payoffMetrics = useMemo(() => {
    const transitHours = calcDistanceKm / ECONOMIC_BASELINES.averageTruckSpeedKmph;
    const spoilageFraction = Math.min(1.0, Math.max(0.0, transitHours * ECONOMIC_BASELINES.transitSpoilageHourlyRate));
    const effectiveVolume = calcVolumeTonnes * (1.0 - spoilageFraction);

    const grossRevenue = effectiveVolume * calcBasePrice;
    const spoilageLossValue = (calcVolumeTonnes - effectiveVolume) * calcBasePrice;

    const fuelCostPerKm = calcDieselPrice / ECONOMIC_BASELINES.truckMileageKmpl;
    const freightCost = ECONOMIC_BASELINES.baseLoadingCharge + (fuelCostPerKm * calcDistanceKm * calcVolumeTonnes);

    const statutoryTax = grossRevenue * (calcTaxRate / 100.0);
    const netPayout = grossRevenue - freightCost - statutoryTax;
    const netRealizationPerTonne = netPayout / calcVolumeTonnes;

    return {
      transitHours: Math.round(transitHours * 10) / 10,
      spoilageLossValue: Math.round(spoilageLossValue),
      grossRevenue: Math.round(grossRevenue),
      freightCost: Math.round(freightCost),
      statutoryTax: Math.round(statutoryTax),
      netPayout: Math.round(netPayout),
      netRealizationPerTonne: Math.round(netRealizationPerTonne),
    };
  }, [calcDistanceKm, calcDieselPrice, calcBasePrice, calcTaxRate, calcVolumeTonnes]);

  return (
    <section id="step-2-economics" className="section-wrapper">
      <div className="container">
        <SectionHeader
          chapterKicker="Chapter 02 • Spatial Friction"
          badge="Microeconomic Foundations"
          badgeColor="turmeric"
          title="The Physics of Transit Decay & The Realized Payoff Equation"
          subtitle="Nominal price differentials are an illusion. True spatial profitability must account for hourly road perishability, diesel-pegged freight tariffs, and heterogeneous state APMC transaction taxes."
        />

        {/* Mathematical Formulations Grid */}
        <div className="grid-2" style={{ marginBottom: '2.5rem' }}>
          {/* Payoff Equation */}
          <div className="editorial-card editorial-card-turmeric">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Scale size={20} color="var(--accent-emerald)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                2.1 The Spatial Arbitrage Payoff Equation
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              The true net realization <InlineMath math="\Pi_j(V_j)" /> realized per tonne of produce arriving at mandi <InlineMath math="j" /> is rigorously formalized as:
            </p>

            <MathBlock
              math="\Pi_j(V_j) = (1 - \gamma_j)(1 - \delta \cdot \tau_j) P_j(V_j) - \left(F_0 + \kappa \cdot d_j\right)"
              caption="Where \delta is spoilage rate (0.10%/hr), \tau_j is transit duration, \kappa is diesel haulage, and \gamma_j is statutory APMC cess applied to net saleable revenue."
            />

            <ul style={{ listStyle: 'none', padding: 0, margin: '1rem 0 0', fontSize: '0.825rem', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
              <li>• <strong style={{ color: 'var(--text-primary)' }}><InlineMath math="(1 - \delta \cdot \tau_j) P_j" />:</strong> Net saleable mass after physical highway perishability and shrinkage.</li>
              <li>• <strong style={{ color: 'var(--text-primary)' }}><InlineMath math="F_0 + \kappa \cdot d_j" />:</strong> Freight haulage cost pegged directly to pump fuel prices: <InlineMath math="\kappa = \frac{D_{\text{diesel}}}{\text{mileage}}" />.</li>
              <li>• <strong style={{ color: 'var(--text-primary)' }}><InlineMath math="\gamma_j (1 - \delta \cdot \tau_j) P_j" />:</strong> Mandi Shulk, infrastructure development cess, and commission deductions.</li>
            </ul>
          </div>

          {/* Inverse Demand Equation */}
          <div className="editorial-card editorial-card-moss">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Coins size={20} color="var(--accent-moss)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                2.2 Inverse Demand Function &amp; Market Clearing
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem', fontSize: '0.925rem' }}>
              Mandi prices are not static scalars. When total arrival volume <InlineMath math="V_j(t)" /> exceeds baseline absorption capacity <InlineMath math="V_0" />, 
              the market clearing price decays exponentially according to congestion sensitivity <InlineMath math="\gamma" />:
            </p>

            <MathBlock
              math="P_j(t) = \begin{cases} P_0 & \text{if } V_j(t) \le V_0 \\ P_0 \cdot \exp\!\left(-\gamma \left(\frac{V_j(t)}{V_0} - 1\right)\right) & \text{if } V_j(t) > V_0 \end{cases}, \quad \gamma = 0.721"
              caption="Piecewise-exponential inverse demand curve calibrated to RBI tomato elasticity benchmarks."
            />

            <div style={{ background: 'var(--bg-surface)', padding: '1rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', marginTop: '0.85rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: 'var(--accent-turmeric-light)', fontWeight: 700, marginBottom: '0.25rem', fontSize: '0.825rem' }}>
                <AlertTriangle size={14} /> The Flaw of Naive Arbitrage
              </div>
              <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', margin: 0 }}>
                An uncoordinated single-origin rush seeing ₹30,000 in Mumbai dumps 2,593 tonnes into a 900t terminal. Under <InlineMath math="\gamma = 0.721" />, 
                that overload crashes the clearing price to ₹7,726—wiping out farmer margins.
              </p>
            </div>
          </div>
        </div>

        {/* State-by-State APMC Statutory Fee Table */}
        <div className="editorial-card" style={{ marginBottom: '2.5rem', overflowX: 'auto' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1.25rem' }}>
            <Landmark size={20} color="var(--accent-turmeric)" />
            <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)', margin: 0 }}>
              Indian State APMC Statutory Fee &amp; Commission Disparities
            </h3>
          </div>
          <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginBottom: '1.25rem' }}>
            Under the Constitution of India, agricultural marketing is a State subject. The statutory deductions deducted 
            from settlement receipts (patti) vary wildly across states, heavily altering cross-border spatial routing viability.
          </p>

          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem', textAlign: 'left' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-medium)', background: 'var(--bg-surface-elevated)' }}>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-primary)', fontWeight: 700 }}>State</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)' }}>Primary Mandi Cess</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)' }}>Rural Dev Fund</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-secondary)' }}>Commission (Arhat)</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--accent-turmeric-light)', fontWeight: 700 }}>Total Deduction</th>
                <th style={{ padding: '0.75rem 1rem', color: 'var(--text-muted)' }}>Regulatory Context</th>
              </tr>
            </thead>
            <tbody>
              {STATUTORY_STATE_TAXES.map((tax, idx) => (
                <tr
                  key={tax.state}
                  style={{
                    borderBottom: '1px solid var(--border-subtle)',
                    background: idx % 2 === 0 ? 'transparent' : 'rgba(14, 22, 38, 0.4)',
                  }}
                >
                  <td style={{ padding: '0.75rem 1rem', fontWeight: 700, color: 'var(--text-primary)' }}>{tax.state}</td>
                  <td style={{ padding: '0.75rem 1rem', fontFamily: 'JetBrains Mono, monospace' }}>{tax.marketFee}</td>
                  <td style={{ padding: '0.75rem 1rem', fontFamily: 'JetBrains Mono, monospace' }}>{tax.ruralDev}</td>
                  <td style={{ padding: '0.75rem 1rem', fontFamily: 'JetBrains Mono, monospace' }}>{tax.arhat}</td>
                  <td style={{ padding: '0.75rem 1rem', fontFamily: 'JetBrains Mono, monospace', fontWeight: 700, color: 'var(--accent-turmeric-light)' }}>
                    {tax.total}
                  </td>
                  <td style={{ padding: '0.75rem 1rem', color: 'var(--text-muted)', fontSize: '0.8rem' }}>{tax.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Interactive Net Realization Calculator */}
        <div className="editorial-card editorial-card-turmeric" style={{ padding: '2rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '0.5rem' }}>
            <Calculator size={20} color="var(--accent-emerald)" />
            <h3 style={{ fontSize: '1.25rem', color: 'var(--text-primary)', margin: 0 }}>
              Interactive Net Realization Calculator
            </h3>
          </div>
          <p style={{ fontSize: '0.875rem', color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
            Adjust logistics parameters to observe how perishability, haulage tariffs, and statutory fees reshape the farmer’s true take-home pay.
          </p>

          <div className="grid-2" style={{ gap: '2rem' }}>
            {/* Input Controls */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
              <div className="slider-container">
                <div className="slider-label">
                  <span>Transit Highway Distance</span>
                  <span className="slider-value">{calcDistanceKm} km</span>
                </div>
                <input
                  type="range"
                  aria-label="Transit Highway Distance"
                  min="10"
                  max="450"
                  step="10"
                  value={calcDistanceKm}
                  onChange={(e) => setCalcDistanceKm(Number(e.target.value))}
                />
              </div>

              <div className="slider-container">
                <div className="slider-label">
                  <span>Diesel Fuel Price</span>
                  <span className="slider-value">₹{calcDieselPrice} / L</span>
                </div>
                <input
                  type="range"
                  aria-label="Diesel Fuel Price"
                  min="70"
                  max="140"
                  step="2"
                  value={calcDieselPrice}
                  onChange={(e) => setCalcDieselPrice(Number(e.target.value))}
                />
              </div>

              <div className="slider-container">
                <div className="slider-label">
                  <span>Destination APMC Base Price</span>
                  <span className="slider-value">₹{calcBasePrice.toLocaleString()} / tonne</span>
                </div>
                <input
                  type="range"
                  aria-label="Destination APMC Base Price"
                  min="12000"
                  max="35000"
                  step="1000"
                  value={calcBasePrice}
                  onChange={(e) => setCalcBasePrice(Number(e.target.value))}
                />
              </div>

              <div className="grid-2" style={{ gap: '1rem' }}>
                <div className="slider-container">
                  <div className="slider-label">
                    <span>APMC Statutory Cess</span>
                    <span className="slider-value">{calcTaxRate.toFixed(1)}%</span>
                  </div>
                  <input
                    type="range"
                    aria-label="APMC Statutory Cess"
                    min="0"
                    max="8.5"
                    step="0.5"
                    value={calcTaxRate}
                    onChange={(e) => setCalcTaxRate(Number(e.target.value))}
                  />
                </div>

                <div className="slider-container">
                  <div className="slider-label">
                    <span>Produce Load Volume</span>
                    <span className="slider-value">{calcVolumeTonnes.toFixed(1)} t</span>
                  </div>
                  <input
                    type="range"
                    aria-label="Produce Load Volume"
                    min="1.0"
                    max="10.0"
                    step="0.5"
                    value={calcVolumeTonnes}
                    onChange={(e) => setCalcVolumeTonnes(Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            {/* Live Financial Breakdown Card */}
            <div style={{ background: 'var(--bg-surface)', padding: '1.5rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-medium)', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div>
                <span style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Disaggregated Cost &amp; Revenue Waterfall
                </span>

                <div style={{ marginTop: '1.25rem', display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.875rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Gross Auction Value:</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
                      +₹{payoffMetrics.grossRevenue.toLocaleString()}
                    </span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.875rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Transit Spoilage Loss ({payoffMetrics.transitHours}h):</span>
                    <span style={{ fontWeight: 600, color: 'var(--accent-rose-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                      -₹{payoffMetrics.spoilageLossValue.toLocaleString()}
                    </span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.875rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Diesel Freight Haulage ({calcDistanceKm} km):</span>
                    <span style={{ fontWeight: 600, color: 'var(--accent-amber-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                      -₹{payoffMetrics.freightCost.toLocaleString()}
                    </span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.875rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Statutory APMC Deductions ({calcTaxRate}%):</span>
                    <span style={{ fontWeight: 600, color: 'var(--accent-rose-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                      -₹{payoffMetrics.statutoryTax.toLocaleString()}
                    </span>
                  </div>
                </div>
              </div>

              <div style={{ borderTop: '1px solid var(--border-medium)', paddingTop: '1rem', marginTop: '1rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Net Realization / Tonne</div>
                    <div style={{ fontSize: '1.5rem', fontWeight: 800, color: 'var(--accent-emerald-light)', fontFamily: 'Newsreader, Georgia, serif' }}>
                      ₹{payoffMetrics.netRealizationPerTonne.toLocaleString()}
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Total Net Take-Home Payout</div>
                    <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
                      ₹{payoffMetrics.netPayout.toLocaleString()}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
