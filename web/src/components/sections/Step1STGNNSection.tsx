/**
 * File: web/src/components/sections/Step1STGNNSection.tsx
 * Role: Predictive Neural Core & Spatial Topology Architecture
 * Description: Step 1 of the research walkthrough. Details the Spatio-Temporal 
 * Graph Neural Network (ST-GNN), Gaussian highway adjacency kernel, dynamic 
 * GATv2Conv spatial attention, Dilated TCN temporal momentum, ONNX zero-loss 
 * compilation proof, and interactive APMC mandi cartography.
 * Dependencies: react, lucide-react, ../common/MathBlock.tsx, ../common/SectionHeader.tsx, ../common/ImageModal.tsx
 */

import React, { useState } from 'react';
import { Network, Cpu, Maximize2, Layers, CheckCircle2, Navigation } from 'lucide-react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { SectionHeader } from '../common/SectionHeader';
import { ImageModal } from '../common/ImageModal';
import { DESTINATION_MANDIS, PRODUCTION_BELTS, HIGHWAY_DISTANCE_MATRIX_KM } from '../../data/researchConstants';

export const Step1STGNNSection: React.FC = () => {
  const [modalOpen, setModalOpen] = useState(false);
  const [selectedMandiIndex, setSelectedMandiIndex] = useState<number>(0);

  const selectedMandi = DESTINATION_MANDIS[selectedMandiIndex];

  return (
    <section id="step-1-stgnn" className="section-wrapper">
      <div className="container">
        <SectionHeader
          chapterKicker="Chapter 03 • Spatio-Temporal AI"
          badge="Predictive Neural Core"
          badgeColor="indigo"
          title="Spatio-Temporal Graph Neural Networks & Highway Cartography"
          subtitle="Modeling non-linear agricultural price contagion across interconnected Indian highway corridors using GATv2Conv dynamic spatial attention and Dilated Temporal Convolutions."
        />

        {/* Theoretical Architecture Cards */}
        <div className="grid-2" style={{ marginBottom: '2.5rem' }}>
          {/* Card 1: Graph Representation */}
          <div className="editorial-card editorial-card-indigo">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Network size={20} color="var(--accent-cyan)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                3.1 Spatial Highway Adjacency Kernel
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '1rem', fontSize: '0.925rem' }}>
              APMC mandis do not operate in economic isolation. When a price shock hits a major metropolitan 
              terminal, price contagion ripples along physical freight corridors. Spatial adjacency is modeled 
              using a Gaussian decay kernel over geodesic highway distances:
            </p>

            <MathBlock
              math="W_{ij} = \exp\left(-\frac{d_{ij}^2}{2\sigma^2}\right) \quad \text{for } d_{ij} \le d_{\text{max}}"
              caption="Where d_{ij} is the Haversine highway driving distance in km, and \sigma is the calibrated spatial bandwidth."
            />

            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', margin: '0.75rem 0 0' }}>
              Nearby markets (e.g., Nashik to Vashi: 165 km at <InlineMath math="\sigma = 180\text{ km}" />, or Pune to Vashi: 148 km) exhibit strong edge weights (<InlineMath math="W_{ij} \approx 0.66\text{–}0.71" />), enabling the 
              neural network to transmit arrival volume pressure, whereas distant markets (<InlineMath math="d > 500\text{ km}" />) decay to zero.
            </p>
          </div>

          {/* Card 2: GATv2 + TCN */}
          <div className="editorial-card editorial-card-turmeric">
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '1rem' }}>
              <Layers size={20} color="var(--accent-turmeric)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                3.2 Dynamic Attention (GATv2) &amp; Dilated TCN
              </h3>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '1rem', fontSize: '0.925rem' }}>
              Standard Graph Attention Networks suffer from the static attention flaw (node ranking is independent 
              of query features). We implement <strong>GATv2Conv</strong> to compute dynamic, context-conditioned weights:
            </p>

            <MathBlock
              math="\alpha_{ij} = \frac{\exp\left(\mathbf{a}^T \text{LeakyReLU}(\mathbf{W}_1 h_i + \mathbf{W}_2 h_j)\right)}{\sum_{k \in \mathcal{N}(i)} \exp\left(\mathbf{a}^T \text{LeakyReLU}(\mathbf{W}_1 h_i + \mathbf{W}_2 h_k)\right)}"
              caption="Dynamic spatial attention allows a mandi to selectively focus on neighbors experiencing active supply panics."
            />

            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', margin: '0.75rem 0 0' }}>
              Extracted spatial embeddings are sequenced through <strong>Temporal Convolutional Networks (TCN)</strong> with 
              dilated causal convolutions, capturing 14-day rolling price momentum without vanishing gradients.
            </p>
          </div>
        </div>

        {/* ONNX Zero-Loss Compilation Callout */}
        <div className="editorial-card editorial-card-moss" style={{ marginBottom: '2.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem', marginBottom: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
              <Cpu size={20} color="var(--accent-moss)" />
              <h3 style={{ fontSize: '1.15rem', color: 'var(--text-primary)' }}>
                Zero-Accuracy-Loss ONNX Runtime CPU Portability
              </h3>
            </div>
            <span className="badge badge-moss">
              <CheckCircle2 size={13} /> 0.0% Prediction Drift Verified
            </span>
          </div>

          <p style={{ color: 'var(--text-secondary)', fontSize: '0.925rem', marginBottom: '1rem', overflowWrap: 'break-word' }}>
            For hardware-agnostic inference, the trained PyTorch Geometric v2 model 
            was compiled into an optimized <strong>ONNX computation graph</strong> (<code className="break-code">data/processed/st_gnn_v2.onnx</code>). 
            Numerical verification across all 1,054 canonical APMC nodes (both batch=1 and batch=2) established exact parity:
          </p>

          <MathBlock
            math="\max_{i \in \mathcal{V}} \left|\hat{y}_i^{\text{onnx}} - \hat{y}_i^{\text{pytorch}}\right| \le 7.2 \times 10^{-7} \quad \implies \quad \text{Classification Mismatch} = 0.0\%"
            caption="Zero classification mismatch across all 1,054 canonical APMC mandis in India."
          />
        </div>

        {/* Spatial Topology Interactive Cartography Explorer */}
        <div className="editorial-card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <h3 style={{ fontSize: '1.25rem', color: 'var(--text-primary)', marginBottom: '0.35rem' }}>
                Maharashtra APMC Highway Network &amp; Corridor Cartography
              </h3>
              <p style={{ fontSize: '0.875rem', color: 'var(--text-muted)', margin: 0 }}>
                Visualizing spatial adjacency corridors, terminal absorption limits, and distance matrices.
              </p>
            </div>
            <button
              onClick={() => setModalOpen(true)}
              className="btn btn-outline"
              style={{ fontSize: '0.8rem', padding: '0.45rem 0.9rem' }}
            >
              <Maximize2 size={14} /> Expand 300-DPI Network Map
            </button>
          </div>

          <div className="grid-2" style={{ alignItems: 'center', gap: '2rem' }}>
            {/* Embedded 300-DPI Map Preview */}
            <div
              role="button"
              tabIndex={0}
              aria-label="Expand Maharashtra APMC Spatial Network Map"
              onClick={() => setModalOpen(true)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  setModalOpen(true);
                }
              }}
              style={{
                position: 'relative',
                borderRadius: 'var(--radius-md)',
                overflow: 'hidden',
                border: '1px solid var(--border-medium)',
                cursor: 'pointer',
                backgroundColor: '#040711',
              }}
            >
              <img
                src="/visuals/07_spatial_mandi_network.png"
                alt="Maharashtra APMC Spatial Network Map"
                style={{ width: '100%', height: 'auto', display: 'block', transition: 'transform var(--transition-normal)' }}
                onMouseEnter={(e) => { e.currentTarget.style.transform = 'scale(1.02)'; }}
                onMouseLeave={(e) => { e.currentTarget.style.transform = 'scale(1.0)'; }}
              />
              <div
                style={{
                  position: 'absolute',
                  bottom: '10px',
                  right: '10px',
                  backgroundColor: 'rgba(7, 11, 20, 0.85)',
                  padding: '0.3rem 0.65rem',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: '0.72rem',
                  color: 'var(--accent-cyan-light)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.35rem',
                  backdropFilter: 'blur(8px)',
                }}
              >
                <Maximize2 size={12} /> Click to expand high-res figure
              </div>
            </div>

            {/* Interactive Mandi Node Explorer */}
            <div>
              <div style={{ marginBottom: '1.25rem' }}>
                <span style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 700, letterSpacing: '0.05em' }}>
                  Select Candidate Mandi Node:
                </span>
                <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.5rem', flexWrap: 'wrap' }}>
                  {DESTINATION_MANDIS.map((m, idx) => (
                    <button
                      key={m.id}
                      onClick={() => setSelectedMandiIndex(idx)}
                      className={`btn ${selectedMandiIndex === idx ? 'btn-primary' : 'btn-outline'}`}
                      style={{ fontSize: '0.8rem', padding: '0.4rem 0.8rem' }}
                    >
                      {m.name}
                    </button>
                  ))}
                </div>
              </div>

              {/* Mandi Profile Card */}
              <div style={{ backgroundColor: 'var(--bg-surface)', padding: '1.25rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-subtle)' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
                  <h4 style={{ fontSize: '1.05rem', color: 'var(--text-primary)', margin: 0 }}>
                    {selectedMandi.name}
                  </h4>
                  <span className="badge badge-cyan" style={{ fontSize: '0.7rem' }}>
                    {selectedMandi.state}
                  </span>
                </div>

                <div className="grid-2" style={{ gap: '0.75rem', marginBottom: '1rem' }}>
                  <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.65rem 0.85rem', borderRadius: 'var(--radius-sm)' }}>
                    <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Base Modal Price</div>
                    <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
                      ₹{selectedMandi.basePrice.toLocaleString()} / tonne
                    </div>
                  </div>
                  <div style={{ background: 'var(--bg-surface-elevated)', padding: '0.65rem 0.85rem', borderRadius: 'var(--radius-sm)' }}>
                    <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Physical Daily Capacity</div>
                    <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--accent-emerald-light)', fontFamily: 'JetBrains Mono, monospace' }}>
                      {selectedMandi.capacityTonnes} tonnes
                    </div>
                  </div>
                </div>

                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: '0.5rem', fontWeight: 600 }}>
                  <Navigation size={12} style={{ display: 'inline', marginRight: '4px' }} />
                  Highway Distance from Production Belts:
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                  {PRODUCTION_BELTS.map((belt, bIdx) => (
                    <div
                      key={belt.id}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        fontSize: '0.8rem',
                        padding: '0.4rem 0.65rem',
                        background: 'rgba(7, 11, 20, 0.4)',
                        borderRadius: 'var(--radius-sm)',
                      }}
                    >
                      <span style={{ color: 'var(--text-secondary)' }}>{belt.name}</span>
                      <span style={{ fontFamily: 'JetBrains Mono, monospace', color: 'var(--accent-cyan-light)', fontWeight: 600 }}>
                        {HIGHWAY_DISTANCE_MATRIX_KM[bIdx][selectedMandiIndex]} km
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Full Screen Image Modal */}
        <ImageModal
          isOpen={modalOpen}
          imageSrc="/visuals/07_spatial_mandi_network.png"
          title="Maharashtra APMC Spatial Network Topology"
          subtitle="300-DPI Cartography of Maharashtra Mandis, Highway Distance Corridors, and GATv2 Attention Weights"
          onClose={() => setModalOpen(false)}
        />
      </div>
    </section>
  );
};
