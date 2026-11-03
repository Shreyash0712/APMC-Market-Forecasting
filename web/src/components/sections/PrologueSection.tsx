/**
 * File: web/src/components/sections/PrologueSection.tsx
 * Role: Narrative Prologue & Human Case Study
 * Description: The documentary opening of the research portal. Features the authentic 
 * Nashik farmer photograph, chronicles the catastrophic July 2023 Pimpalgaon price crash 
 * (where wholesale prices dropped to ₹2.50/kg while urban retail reached ₹140/kg), and 
 * formalizes the central research objective: resolving the performative prediction feedback loop.
 * Dependencies: react, lucide-react, ../common/SectionHeader.tsx
 */

import React from 'react';
import { ArrowDownRight, MapPin, AlertCircle } from 'lucide-react';

export const PrologueSection: React.FC = () => {
  return (
    <section id="prologue" className="section-wrapper" style={{ paddingTop: '3.5rem', paddingBottom: '5rem' }}>
      <div className="container">
        {/* Chapter Kicker */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '1.25rem', flexWrap: 'wrap' }}>
          <span className="chapter-kicker" style={{ margin: 0 }}>
            Prologue • The Human Tragedy
          </span>
          <span className="badge badge-tomato">
            Field Case Study
          </span>
          <span className="badge badge-turmeric">
            July 2023 Monsoon Shock
          </span>
        </div>

        {/* Big Editorial Headline */}
        <div style={{ maxWidth: '980px', marginBottom: '2.5rem' }}>
          <h1 style={{ marginBottom: '1.25rem', color: 'var(--text-heading)', letterSpacing: '-0.02em', lineHeight: 1.15 }}>
            The Midnight Gluts of Pimpalgaon: <br />
            <span style={{ fontStyle: 'italic', color: 'var(--accent-turmeric-light)' }}>
              When Information Destroys Value
            </span>
          </h1>
          <p style={{ fontSize: '1.25rem', color: '#D6D0C4', lineHeight: 1.7, fontWeight: 300, fontFamily: 'Newsreader, Georgia, serif' }}>
            At 3:30 AM on a rain-swept July morning in Pimpalgaon Baswant, the largest tomato market in Asia, 
            the wholesale price was ₹110 per kilogram. By 7:00 AM, following an uncoordinated influx of 
            nine hundred freight trucks, the clearing price had collapsed to ₹2.50. 
            This is the story of how uncoordinated optimization bankrupts farmers—and why our research exists.
          </p>
        </div>

        {/* Narrative Photo & Field Dispatch Grid */}
        <div className="grid-2" style={{ gap: '2.5rem', alignItems: 'stretch', marginBottom: '3.5rem' }}>
          {/* Photo Panel */}
          <div
            style={{
              borderRadius: 'var(--radius-md)',
              overflow: 'hidden',
              border: '1px solid var(--border-medium)',
              backgroundColor: '#0E1113',
              position: 'relative',
              display: 'flex',
              flexDirection: 'column',
              boxShadow: 'var(--shadow-lg)',
            }}
          >
            <div style={{ position: 'relative', overflow: 'hidden', flex: 1 }}>
              <img
                src="/visuals/nashik_farmer_dawn.jpg"
                alt="Maharashtra farmer inspecting freshly harvested tomatoes at dawn at an APMC mandi"
                style={{
                  width: '100%',
                  height: '100%',
                  minHeight: '440px',
                  objectFit: 'cover',
                  display: 'block',
                }}
              />
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  background: 'linear-gradient(to top, rgba(11, 13, 15, 0.95) 0%, rgba(11, 13, 15, 0.2) 50%, transparent 100%)',
                }}
              />
              <div
                style={{
                  position: 'absolute',
                  bottom: '1.5rem',
                  left: '1.5rem',
                  right: '1.5rem',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem', color: 'var(--accent-turmeric-light)', fontSize: '0.78rem', fontFamily: 'JetBrains Mono, monospace' }}>
                  <MapPin size={13} /> Pimpalgaon Baswant APMC, Nashik District
                </div>
                <div style={{ fontSize: '1.15rem', fontFamily: 'Newsreader, serif', color: 'var(--text-heading)', fontWeight: 500, lineHeight: 1.4 }}>
                  Tukaram Bhagwat, 48, with crates of harvested tomatoes. "We heard Mumbai was paying 120 rupees. So did every village from Dindori to Sinnar."
                </div>
              </div>
            </div>

            <div style={{ padding: '0.85rem 1.25rem', background: 'var(--bg-surface)', borderTop: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.78rem', color: 'var(--text-muted)', flexWrap: 'wrap', gap: '0.5rem' }}>
              <span>Documentary Field Dispatch • Maharashtra Horticultural Corridor</span>
              <span style={{ fontFamily: 'JetBrains Mono, monospace' }}>NH-60 Corridor</span>
            </div>
          </div>

          {/* Detailed Editorial Investigation Panel */}
          <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
            <div className="editorial-card editorial-card-tomato" style={{ height: '100%', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem', color: 'var(--accent-tomato-light)' }}>
                  <AlertCircle size={18} />
                  <span style={{ fontSize: '0.75rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.08em', fontFamily: 'JetBrains Mono, monospace' }}>
                    The ₹2.50 / kg Crash Mechanics
                  </span>
                </div>

                <h3 style={{ fontSize: '1.5rem', marginBottom: '1rem', color: 'var(--text-heading)', lineHeight: 1.3 }}>
                  The Asymmetric Economics of Distress Dumping
                </h3>

                <p style={{ color: 'var(--text-secondary)', marginBottom: '1.25rem', fontSize: '0.98rem', lineHeight: 1.75 }}>
                  Perishable crops like tomatoes possess a ruthless physical constraint: <strong>they cannot wait</strong>. 
                  Unlike wheat or pulses that can be safely warehoused in silos for eighteen months, a harvested ripe tomato 
                  loses its cellular firmness at a rate of <strong>0.35% per hour</strong> under tropical ambient heat.
                </p>

                <p style={{ color: 'var(--text-secondary)', marginBottom: '1.25rem', fontSize: '0.98rem', lineHeight: 1.75 }}>
                  When three districts received real-time SMS broadcasts announcing high Mumbai wholesale prices, 
                  more than <strong>3,200 tonnes</strong> arrived simultaneously at Pimpalgaon, a yard calibrated for 
                  an absorption ceiling of <strong>800 tonnes</strong>. Local commission agents (arhtiyas) and institutional 
                  traders were inundated. The market clearing price dropped beneath the variable transport cost:
                </p>

                {/* Economics Comparison Callout */}
                <div style={{ background: 'var(--bg-surface)', padding: '1.25rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)', marginBottom: '1.25rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '0.5rem', marginBottom: '0.5rem', fontSize: '0.85rem' }}>
                    <span style={{ color: 'var(--text-muted)' }}>Diesel Freight + Loading Cost:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-tomato-light)', fontWeight: 700 }}>₹4.50 / kg</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '0.5rem', marginBottom: '0.5rem', fontSize: '0.85rem' }}>
                    <span style={{ color: 'var(--text-muted)' }}>Crash Auction Clearing Price:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--text-primary)', fontWeight: 700 }}>₹2.50 / kg</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.9rem', paddingTop: '0.25rem' }}>
                    <span style={{ color: 'var(--accent-tomato-light)', fontWeight: 700 }}>Net Farmer Loss per Kilogram:</span>
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-tomato-light)', fontWeight: 800 }}>-₹2.00 / kg (Rot on median)</span>
                  </div>
                </div>

                <div className="editorial-quote" style={{ margin: 0, padding: '1rem 1.25rem' }}>
                  "To sell 200 crates was to lose twenty thousand rupees. Leaving the tomatoes to rot on the tarmac was cheaper than driving them back."
                  <span className="editorial-quote-author">— Tukaram Bhagwat, Pimpalgaon Mandi, July 14, 2023</span>
                </div>
              </div>

              {/* The Dual Tragedy Indicator */}
              <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '1.25rem', marginTop: '1.25rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
                <div>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Nashik Mandi Crash Price</div>
                  <div style={{ fontSize: '1.4rem', fontFamily: 'Newsreader, serif', color: 'var(--accent-tomato-light)', fontWeight: 600 }}>₹2.50 / kg</div>
                </div>
                <div style={{ textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.75rem', fontFamily: 'JetBrains Mono, monospace' }}>
                  165 km Highway Corridor
                  <ArrowDownRight size={16} style={{ display: 'block', margin: '2px auto 0' }} />
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Mumbai Dadar Consumer Price</div>
                  <div style={{ fontSize: '1.4rem', fontFamily: 'Newsreader, serif', color: 'var(--accent-turmeric-light)', fontWeight: 600 }}>₹140.00 / kg</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* The Central Thesis Transition Box */}
        <div className="editorial-card editorial-card-turmeric" style={{ padding: '2.25rem', background: 'rgba(22, 26, 30, 0.7)' }}>
          <h3 style={{ fontSize: '1.4rem', marginBottom: '0.75rem', color: 'var(--text-heading)' }}>
            The Core Scientific Question: Why Did Information Make Things Worse?
          </h3>
          <p style={{ fontSize: '1.05rem', color: 'var(--text-secondary)', lineHeight: 1.8, margin: 0 }}>
            In classical economics, price transparency eliminates spatial divergence. But in perishable agriculture with high freight costs, 
            <strong> broadcasting a single deterministic "best price" market is mathematically guaranteed to destroy it</strong>. 
            Because every farmer acts on that same recommendation, the system experiences the <em>Herding Dilemma</em> and <em>Performative Feedback</em>.
            <br /><br />
            Our research solves this through a multi-tier scientific architecture: combining 
            <strong> Spatio-Temporal Graph Neural Networks</strong> (to predict regional supply contagions 7 days ahead) with 
            <strong> Frank-Wolfe Wardrop User Equilibrium routing</strong> (to compute decentralized stochastic probability splits that guarantee equal net margins across all mandis).
          </p>
        </div>
      </div>
    </section>
  );
};
