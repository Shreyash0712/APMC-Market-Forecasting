/**
 * File: web/src/components/paper/Section2Phase1STGNN.tsx
 * Role: Section 2 (Phase 1) — Data Engineering, Canonical Graph & ST-GNN v2
 * Description: Details TimescaleDB/PostGIS ingestion, canonical market disambiguation,
 * the v1->v2 missing-data leakage audit (IGNORE_INDEX=-100), Causal TCN + GATv2
 * architecture, and an interactive spatial Gaussian kernel & pipeline inspector.
 * Dependencies: react, ../common/MathBlock.tsx, ./PaperPrimitives.tsx
 */

import React, { useState } from 'react';
import { MathBlock, InlineMath } from '../common/MathBlock';
import { AuditNote, Cite, InteractivePanel } from './PaperPrimitives';

export const Section2Phase1STGNN: React.FC = () => {
  const [pipelineVersion, setPipelineVersion] = useState<'v2' | 'v1'>('v2');
  const [distanceKm, setDistanceKm] = useState<number>(85);
  const [sigmaKm, setSigmaKm] = useState<number>(100);

  const gaussianWeight = Math.exp(-(distanceKm * distanceKm) / (2 * sigmaKm * sigmaKm));
  const passesThreshold = gaussianWeight >= 0.05;

  return (
    <section id="sec-2-phase1" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">
        2. Phase 1: Data Engineering, Canonical Spatial Graph &amp; Leak-Free ST-GNN
      </h2>

      <div className="paper-prose paper-column">
        <h3 className="paper-h3">2.1 TimescaleDB / PostGIS Infrastructure &amp; Ingestion</h3>
        <p>
          Phase 1 established a reproducible, idempotent persistence tier built on{' '}
          <strong>PostgreSQL 15 + TimescaleDB + PostGIS</strong> (<code>docker-compose.yml</code>,{' '}
          <code>db_init/01_enable_extensions.sql</code>&ndash;<code>03_constraints_and_cagg.sql</code>
          ). The ingestion pipeline (<code>scripts/filter_dataset.py</code>,{' '}
          <code>scripts/ingest_to_db.py</code>) filters raw Agmarknet commodity bulletins down to{' '}
          <strong>481,123 perishable records</strong>, persisting them inside the{' '}
          <code>market_arrivals</code> hypertable with PostGIS <code>Point(4326)</code> GiST spatial
          indexes, natural-key deduplication (<code>ON CONFLICT DO NOTHING</code>), and an
          incremental continuous aggregate (<code>daily_mandi_commodity_agg</code>). From this
          corpus, we isolate a contiguous <strong>217-day Tomato panel</strong> spanning October 27,
          2025 through May 31, 2026 (<strong>119,983</strong> active modal-price quotes).
        </p>

        <h3 className="paper-h3">2.2 Canonical Market Disambiguation &amp; Spatial Topology</h3>
        <p>
          Early inspection revealed that raw Indian mandi names collide across state and district
          boundaries (for instance, generic labels such as <em>Model Market</em> or{' '}
          <em>Main Mandi</em> appearing independently in multiple states). In{' '}
          <code>scripts/build_graph.py</code>, we disambiguate every vertex by its canonical triple{' '}
          <code>(state_name, district_name, market_center_name)</code> and filter geocoding
          outliers outside geographic India (<InlineMath math="\text{lat} \in [6, 38]^\circ" />,{' '}
          <InlineMath math="\text{lon} \in [68, 98]^\circ" />
          ), yielding exactly <strong>N = 1,054 canonical APMC vertices</strong>. Using great-circle
          Haversine distances <InlineMath math="d_{ij}" /> (km), we build a sparse spatial affinity
          matrix <InlineMath math="\mathbf{W} \in \mathbb{R}_{\ge 0}^{N \times N}" /> via a Gaussian
          kernel:
        </p>

        <MathBlock
          math="W_{ij} = \exp\!\left(-\frac{d_{ij}^2}{2\sigma^2}\right) \cdot \mathbb{I}\!\left\{W_{ij} \ge 0.05 \;\wedge\; j \in \mathrm{TopK}_{16}(i)\right\}, \qquad W_{ii} = 1.0, \quad \sigma = 100\text{ km}."
          caption="Equation (1): Sparse Haversine Gaussian spatial affinity graph (1,054 nodes, 16,805 directed edges in market_spatial_graph_v2.pt)."
        />

        <h3 className="paper-h3">
          2.3 The v1 &rarr; v2 Leakage Audit &amp; <code>IGNORE_INDEX = -100</code> Masking
        </h3>
        <p>
          A critical methodological turning point occurred between prototype <code>v1</code> and
          production <code>v2</code>. Public mandi bulletins contain frequent holiday closures and
          missing reporting sessions. Prototype <code>v1</code> (<code>st_gnn_weights.pt</code>)
          zero-filled non-trading days (<InlineMath math="P_{t,i} = 0" />
          ), which caused the forward price-shift classifier to treat missing rows as catastrophic
          &ldquo;zero-price Crashes.&rdquo; Predicting <code>0 &rarr; 0</code> transitions inflated
          apparent PR-AUC to <code>0.89&ndash;0.93</code>, whereas evaluating strictly on genuine
          active market days exposed a real-node PR-AUC of only <strong>0.1308</strong>.
        </p>

        <AuditNote label="Leak-Free v2 Protocol (src/data/apmc_dataset.py)">
          Each market is reindexed onto a contiguous 217-day calendar carrying a three-channel state
          vector <InlineMath math="[\tilde{p}_{t,i}, \tilde{v}_{t,i}, m_{t,i}]^\top" />, where{' '}
          <InlineMath math="m_{t,i} \in \{0,1\}" /> is an explicit observation mask and{' '}
          <InlineMath math="\log(1+P)" /> / <InlineMath math="\log(1+V)" /> are standardized using{' '}
          <strong>training-slice observed statistics only</strong> (
          <InlineMath math="\mu_p = 7.844, \sigma_p = 0.523; \mu_v = 1.710, \sigma_v = 1.432" />
          ). Every target day with <InlineMath math="m_{t+7,i}=0" /> or{' '}
          <InlineMath math="\mathrm{SMA}_{14}(t,i) \le 0" /> receives{' '}
          <code>IGNORE_INDEX = -100</code> so unobserved days never enter gradients or metrics. On
          valid observed days, the 7-day forward shift{' '}
          <InlineMath math="(P_{t+7,i} - \mathrm{SMA}_{14}(t,i)) / \mathrm{SMA}_{14}(t,i)" />{' '}
          defines <strong>Crash</strong> (<InlineMath math="\le -20\%" />
          ), <strong>Spike</strong> (<InlineMath math="\ge +20\%" />
          ), and <strong>Stable</strong>.
        </AuditNote>

        <h3 className="paper-h3">2.4 ST-GNN v2 Architecture &amp; Embargoed Chronological Evaluation</h3>
        <p>
          To enforce strict causality across 14-day input windows, <code>ST_GNN v2</code> (
          <code>src/models/st_gnn.py</code>) passes each node&rsquo;s sequence through three
          left-padded <code>CausalConv1dBlock</code> layers (kernel size 3, dilations{' '}
          <InlineMath math="d \in \{1, 2, 4\}" />, hidden width 32, LayerNorm, and{' '}
          <InlineMath math="1{\times}1" /> residuals), concatenating the final causal step with the
          sequence mean pool into <InlineMath math="\mathbf{e}_i^{\text{temp}} \in \mathbb{R}^{32}" />
          . Spatial contagion is then computed via a 2-head <code>GATv2Conv</code> layer{' '}
          <Cite ids={[7]} /> with <code>add_self_loops=False</code> (preserving the exact{' '}
          <InlineMath math="W_{ii}=1.0" /> weight) and block-diagonal offset batching for arbitrary{' '}
          <InlineMath math="B \ge 1" />. Concatenating{' '}
          <InlineMath math="[\mathbf{e}_i^{\text{temp}} \,\|\, \mathbf{e}_i^{\text{spat}}] \in \mathbb{R}^{64}" />{' '}
          feeds a 2-layer MLP trained with smoothed inverse-frequency weights (1.25&times; Crash
          emphasis) over a chronological <strong>56% / 21% / 22% split</strong> separated by a{' '}
          <strong>7-day embargo</strong> (101 Train / 25 Val / 17 Test windows; 6,233 valid held-out
          test targets). Fixing observation masking and batch graph indexing more than doubled
          real-market Crash PR-AUC from <strong>0.1308 to 0.2663</strong> (Spike PR-AUC{' '}
          <strong>0.4422</strong>), executing CPU forward passes in{' '}
          <strong>38.06&ndash;46.55 ms</strong>.
        </p>
      </div>

      <InteractivePanel
        kicker="Interactive Diagnostic · Phase 1 Audit & Spatial Kernel"
        title="v1 Leaky vs. v2 Masked Pipeline Audit & Haversine Edge Weight Calculator"
        description="Compare the v1 vs. v2 modeling audit and explore how inter-mandi distance and Gaussian bandwidth control edge weight W_ij."
        action={
          <div style={{ display: 'flex', gap: '0.4rem' }}>
            <button
              type="button"
              className={`paper-btn ${pipelineVersion === 'v2' ? 'active' : ''}`}
              onClick={() => setPipelineVersion('v2')}
            >
              ST_GNN v2 (Masked)
            </button>
            <button
              type="button"
              className={`paper-btn ${pipelineVersion === 'v1' ? 'active' : ''}`}
              onClick={() => setPipelineVersion('v1')}
            >
              v1 Prototype (Audit)
            </button>
          </div>
        }
      >
        <div className="paper-stat-strip" style={{ marginBottom: '1rem' }}>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Target Masking</div>
            <div className="paper-stat-value">
              {pipelineVersion === 'v2' ? 'IGNORE_INDEX = -100' : 'Zero-filled (0 -> 0)'}
            </div>
            <div className="paper-stat-sub">
              {pipelineVersion === 'v2'
                ? 'Explicit m_{t,i} channel + masked loss'
                : 'Holiday zeros treated as crashes'}
            </div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Active-Node Crash PR-AUC</div>
            <div
              className="paper-stat-value"
              style={{
                color: pipelineVersion === 'v2' ? 'var(--accent-forest)' : 'var(--accent-crimson)',
              }}
            >
              {pipelineVersion === 'v2' ? '0.2663 (+103.6%)' : '0.1308 (inflated 0.93*)'}
            </div>
            <div className="paper-stat-sub">Held-out 6,233 valid Tomato targets</div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Batched Graph Indexing</div>
            <div className="paper-stat-value">
              {pipelineVersion === 'v2' ? 'Block-Diagonal Offset' : 'Static Single-Graph'}
            </div>
            <div className="paper-stat-sub">
              {pipelineVersion === 'v2' ? 'B=2 equivariance: 1.34e-7' : 'B>1 batch contamination'}
            </div>
          </div>
        </div>

        <div className="paper-control-grid">
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Inter-Mandi Distance d_ij</span>
              <span className="paper-control-val">{distanceKm} km</span>
            </div>
            <input
              type="range"
              aria-label="Inter-Mandi Distance"
              min={10}
              max={350}
              step={5}
              value={distanceKm}
              onChange={(e) => setDistanceKm(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Kernel Bandwidth sigma</span>
              <span className="paper-control-val">{sigmaKm} km</span>
            </div>
            <input
              type="range"
              aria-label="Gaussian Kernel Bandwidth"
              min={50}
              max={220}
              step={10}
              value={sigmaKm}
              onChange={(e) => setSigmaKm(Number(e.target.value))}
            />
          </div>
          <div className="paper-control" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
            <div className="paper-stat-label">Spatial Affinity W_ij</div>
            <div
              className="paper-stat-value"
              style={{ color: passesThreshold ? 'var(--accent-forest)' : 'var(--ink-muted)' }}
            >
              {gaussianWeight.toFixed(4)} ({passesThreshold ? 'Retained >= 0.05' : 'Pruned < 0.05'})
            </div>
          </div>
        </div>
      </InteractivePanel>
    </section>
  );
};
