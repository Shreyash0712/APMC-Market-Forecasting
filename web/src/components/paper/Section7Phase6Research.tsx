/**
 * File: web/src/components/paper/Section7Phase6Research.tsx
 * Role: Section 7 (Phase 6A–6E) — Rigor Upgrades, Theorems 1–3 & Literature Synthesis
 * Description: Comprehensive presentation of Phase 6A (10-model forecasting baselines,
 * Temperature+Class-Bias calibration, spatial tertile ablation), Phase 6B (68-episode
 * closed-loop coupling, Price of Anarchy, non-circular Mesa misspecification),
 * Phase 6C (Theorems 1–3 proofs, Gauss-Seidel VI fix, 10–60% collusion sweep,
 * Prospect Theory q*(lambda) boundary, RBI/NABCONS grid), Phase 6D–6E (modular LaTeX
 * manuscript), plus an interactive q*(lambda) phase-diagram explorer.
 * Dependencies: react, ../../data/paperData.ts, ../common/MathBlock.tsx,
 * ./PaperPrimitives.tsx
 */

import React, { useState } from 'react';
import {
  CLOSED_LOOP_EPISODE_ROWS,
  COLLUSION_SWEEP_ROWS,
  FORECASTING_BASELINES_ROWS,
  MESA_MISSPECIFICATION_ROWS,
  POA_SWEEP_ROWS,
  SPATIAL_ABLATION_ROWS,
} from '../../data/paperData';
import { MathBlock, InlineMath } from '../common/MathBlock';
import {
  AuditNote,
  Cite,
  InteractivePanel,
  PaperFigure,
  ProofBox,
  TheoremBox,
} from './PaperPrimitives';

export const Section7Phase6Research: React.FC = () => {
  // Interactive Theorem 3 Prospect Theory Explorer
  const [lambdaPT, setLambdaPT] = useState<number>(2.25);
  const [precisionQ, setPrecisionQ] = useState<number>(0.62);
  const [gainG, setGainG] = useState<number>(0.517);
  const [lossL, setLossL] = useState<number>(0.421);

  const ratioPow = Math.pow(lossL / Math.max(0.05, gainG), 0.88);
  const qStar = (lambdaPT * ratioPow) / (1 + lambdaPT * ratioPow);
  const qMoneyBreakEven = lossL / (gainG + lossL);
  const expectedMonetary = precisionQ * gainG - (1 - precisionQ) * lossL;
  const expectedPT =
    precisionQ * Math.pow(gainG, 0.88) - (1 - precisionQ) * lambdaPT * Math.pow(lossL, 0.88);

  const regimeLabel =
    precisionQ < qStar
      ? expectedMonetary > 0
        ? 'Regime I · Positive-EV Abandonment Paradox (q_EV < q < q*)'
        : 'Regime I · Trust Collapse (q < q*)'
      : 'Regime II · Stable High Compliance (q > q*)';

  // SVG Phase Boundary Curve q*(lambda) for lambda in [1.0, 3.0]
  const W = 540;
  const H = 200;
  const pad = { top: 16, right: 20, bottom: 28, left: 46 };
  const iw = W - pad.left - pad.right;
  const ih = H - pad.top - pad.bottom;
  const xLam = (lam: number) => pad.left + ((lam - 1.0) / 2.0) * iw;
  const yQ = (q: number) => pad.top + ih - ((Math.min(0.95, Math.max(0.2, q)) - 0.2) / 0.75) * ih;

  const boundaryPath = Array.from({ length: 41 }, (_, idx) => {
    const lam = 1.0 + (idx / 40) * 2.0;
    const qs = (lam * ratioPow) / (1 + lam * ratioPow);
    return `${idx === 0 ? 'M' : 'L'} ${xLam(lam).toFixed(1)} ${yQ(qs).toFixed(1)}`;
  }).join(' ');

  return (
    <section id="sec-7-phase6" style={{ scrollMarginTop: '4.5rem' }}>
      <h2 className="paper-h2">
        7. Phase 6 (6A&ndash;6E): Calibration, Misspecification, Formal Theorems &amp; Manuscript
      </h2>

      {/* 7.1 Phase 6A */}
      <div className="paper-prose paper-column">
        <h3 className="paper-h3">
          7.1 Phase 6A: Ten-Model Forecasting Baselines, Calibration &amp; Spatial Ablation
        </h3>
        <p>
          Phase 6A (<code>scripts/benchmark_forecasting_baselines.py</code>) rigorously evaluated{' '}
          <code>ST_GNN v2</code> against nine classical, tabular, and neural baselines across all{' '}
          <strong>6,233 valid held-out embargoed Tomato targets</strong> (test prevalence: 66.45%
          Stable, 10.64% Crash, 22.91% Spike vs. 54.60% / 27.79% / 17.61% on Train).
        </p>

        <AuditNote label="Methodological Audit (Tie-Safe AP vs. Trapezoidal PR-AUC)">
          <code>src/models/trainer.py</code> originally used <code>auc(recall, precision)</code>,
          which linearly interpolates tied constant scores to <code>(0, 1)</code> and inflates the
          constant <code>Prior</code> baseline to 0.5532 Crash / 0.6146 Spike. Table 2 reports
          tie-safe step-function <code>average_precision_score</code> (AP) alongside ECE,
          one-vs-rest Crash ECE, multiclass Brier Score, and Negative Log-Likelihood (NLL).
        </AuditNote>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 2.</strong> Held-out embargoed Tomato forecasting and calibration benchmark (N
          = 6,233 valid targets; 101 / 25 / 17 windows, 7-day embargo,{' '}
          <code>phase6a_benchmark_results.json</code>).
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Crash AP</th>
              <th className="num">Spike AP</th>
              <th className="num">Macro-F1</th>
              <th className="num">ECE</th>
              <th className="num">Crash ECE</th>
              <th className="num">Brier</th>
              <th className="num">NLL</th>
            </tr>
          </thead>
          <tbody>
            {FORECASTING_BASELINES_ROWS.map((r) => (
              <tr key={r.model} className={r.highlight ? 'row-highlight' : ''}>
                <td>{r.model}</td>
                <td className="num">{r.crashAp}</td>
                <td className="num">{r.spikeAp}</td>
                <td className="num">{r.macroF1}</td>
                <td className="num">{r.ece}</td>
                <td className="num">{r.crashEce}</td>
                <td className="num">{r.brier}</td>
                <td className="num">{r.nll}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-prose paper-column">
        <p>
          Three empirical findings emerge from Table 2 and Figure 8: (1) Adding{' '}
          <code>GATv2Conv</code> over the identical <code>Causal TCN (No-Graph)</code> backbone
          raises held-out <strong>Crash AP by +0.0443</strong> (0.2229 &rarr; 0.2672) and{' '}
          <strong>Spike AP by +0.0257</strong> (0.4170 &rarr; <strong>0.4427</strong>, highest
          across all ten models), outperforming <code>GCN + TCN</code> <Cite ids={[11]} /> (0.2444 / 0.4343),{' '}
          <code>GraphSAGE + TCN</code> <Cite ids={[12]} /> (0.2433 / 0.4114), and 104-feature spatial GBDTs (0.1792 /
          0.3522, which overfit sparse neighbor lags). (2) Stratifying by regime reveals clear
          functional complementarity: <code>ST_GNN v2</code> leads on{' '}
          <strong>Emergent Spikes</strong> (<em>n</em> = 5,007 currently Stable markets:{' '}
          <strong>0.3165</strong> vs. 0.2578 for <code>7-Day Seasonal Naive</code>), whereas{' '}
          <code>7-Day Seasonal Naive</code> leads on <strong>Ongoing Extreme regimes</strong> (
          <em>n</em> = 1,226 already <InlineMath math="\ge 20\%" /> below{' '}
          <InlineMath math="\mathrm{SMA}_{14}" />: 0.6270 vs. 0.5415 Crash AP). (3) Extending temperature scaling <Cite ids={[9]} /> via{' '}
          <strong>Temperature + Class-Bias</strong> calibration (<InlineMath math="T = 2.060" />,{' '}
          <InlineMath math="\mathbf{b} = [0.0, -1.506, -0.854]" />) strictly on the 25-window
          validation split slashes overall ECE by <strong>&minus;66.6%</strong> (0.1396 &rarr;
          0.0466), cuts <strong>Crash ECE by &minus;80.1%</strong> (0.2448 &rarr; 0.0487), and
          improves <code>BayesianExogenousGate</code> moderate-disruption override sensitivity from{' '}
          <strong>0.8086 to 0.9997</strong>.
        </p>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 3.</strong> Spatial coupling tertile ablation (<code>Causal TCN</code> &rarr;{' '}
          <code>ST_GNN v2</code>) and decomposed <code>Fidelity+</code> across 45 state-diverse
          active test nodes (overall <code>Fidelity+ = +0.0977</code>, <code>Fidelity- = 0.0272</code>
          ).
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Coupling Tertile (&Sigma; W_ij)</th>
              <th className="num">Valid (Crashes)</th>
              <th className="num">Crash AP (&Delta;)</th>
              <th className="num">Spike AP (&Delta;)</th>
              <th className="num">Temp. Fid+</th>
              <th className="num">All-Nbr Fid+</th>
            </tr>
          </thead>
          <tbody>
            {SPATIAL_ABLATION_ROWS.map((r) => (
              <tr key={r.tertile}>
                <td>{r.tertile}</td>
                <td className="num">{r.targets}</td>
                <td className="num">{r.crashDelta}</td>
                <td className="num">{r.spikeDelta}</td>
                <td className="num">{r.tempFid}</td>
                <td className="num">{r.nbrFid}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <PaperFigure
        number="8"
        src="/visuals/08_forecasting_baselines_calibration.png"
        alt="Phase 6A 10-model forecasting benchmark, regime stratification, calibration, and spatial ablation"
        caption="Phase 6A Benchmark (6,233 held-out Tomato targets): (A) Tie-safe AP across 10 models, (B) Emergent vs. Ongoing Extreme regime stratification, (C) Validation-fit Temperature + Class-Bias calibration (-80.1% Crash ECE), and (D) GATv2 gain and decomposed Fidelity+ across spatial coupling tertiles."
      />

      {/* 7.2 Phase 6B */}
      <div className="paper-prose paper-column">
        <h3 className="paper-h3">
          7.2 Phase 6B: Closed-Loop Forecast Coupling, Price of Anarchy &amp; Non-Circular
          Misspecification
        </h3>
        <p>
          Phase 6B (<code>src/routing/forecast_coupling.py</code>,{' '}
          <code>scripts/benchmark_phase6b.py</code>) closed the predict-then-optimize loop on{' '}
          <strong>68 held-out real Tomato dispatch episodes</strong> spanning Maharashtra,
          Karnataka, Gujarat, and Uttar Pradesh. Using strictly training-split empirical 7-day
          conditional shifts <InlineMath math="\boldsymbol{\Delta}_{\text{train}} = (-0.0141, -0.3136, +0.4400)" />{' '}
          and CVaR semi-deviation penalty <InlineMath math="w_{\text{cvar}} = 0.35" />,{' '}
          <code>Calibrated ST-GNN + PFW</code> achieves <strong>+INR 13,822.53/t</strong> (
          <code>PDI = 0.1781</code>), beating uninformed Static PFW by{' '}
          <strong>+INR 122.40/t</strong>, avoiding the volatility jump of uncalibrated logits (
          <code>PDI = 0.2015</code>), and outperforming greedy <code>Herding (Max SMA)</code> (
          <code>&minus;INR 1,053.24/t</code>) by <strong>+INR 14,875.77/t</strong>.
        </p>

        <p>
          Benchmarking convergence on congested dispatch (<InlineMath math="V = 1,200\text{ t}" /> vs.{' '}
          <InlineMath math="1,000\text{ t}" /> capacity), Pairwise Frank&ndash;Wolfe reaches a{' '}
          <code>0.0011 INR/t</code> duality gap in <strong>10 iterations (0.72 ms)</strong>,
          whereas open-loop <InlineMath math="2/(k+2)" /> Standard FW oscillates at{' '}
          <code>811.92 INR/t</code> (25 iters) and stalls at <code>120.82 INR/t</code> even after
          200 iterations. Comparing Wardrop UE against a centralized <strong>Social Optimum</strong>{' '}
          (incorporating Pigouvian congestion externality{' '}
          <InlineMath math="-\gamma \mathbb{I}_{\{y_j>C_j\}} (y_j/C_j) m_j P_j" />) yields a Price
          of Anarchy <InlineMath math="\mathrm{PoA} \in [1.0816, 1.3249]" /> (Table 4).
        </p>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 4.</strong> Closed-loop real Tomato dispatch (68 held-out episodes) and
          Wardrop UE vs. Centralized Social Optimum Price of Anarchy across congestion load{' '}
          <InlineMath math="\rho = V / \sum C_j" />.
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Real-Data Dispatch Policy (68 Episodes)</th>
              <th className="num">Realized Profit (INR/t)</th>
              <th className="num">Crash Exp.</th>
              <th className="num">Spike Cap.</th>
              <th className="num">Realized PDI</th>
            </tr>
          </thead>
          <tbody>
            {CLOSED_LOOP_EPISODE_ROWS.map((r) => (
              <tr key={r.policy} className={r.highlight ? 'row-highlight' : ''}>
                <td>{r.policy}</td>
                <td className="num">{r.profit}</td>
                <td className="num">{r.crashExp}</td>
                <td className="num">{r.spikeCap}</td>
                <td className="num">{r.pdi}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <table className="booktabs" style={{ marginTop: '0.85rem' }}>
          <thead>
            <tr>
              <th>Load Factor &rho; (Volume)</th>
              <th className="num">Wardrop UE Welfare (INR)</th>
              <th className="num">Social Opt Welfare (INR)</th>
              <th className="num">PoA</th>
              <th className="num">Welfare Gap</th>
              <th className="num">PDI (UE / SO)</th>
            </tr>
          </thead>
          <tbody>
            {POA_SWEEP_ROWS.map((r) => (
              <tr key={r.rho}>
                <td>{r.rho}</td>
                <td className="num">{r.wUe}</td>
                <td className="num">{r.wSo}</td>
                <td className="num">{r.poa}</td>
                <td className="num">{r.gap}</td>
                <td className="num">{r.pdiPair}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-prose paper-column">
        <p>
          To break circular simulator&ndash;planner validation, we injected an isolated real-world
          RNG inside <code>APMCMesaModel</code> across 5 seeds &times; 30 days &times; 1,000
          farmers (<InlineMath math="10\%/25\%/65\%" /> local catchment, ~3,000 t vs. 2,200 t
          capacity). Under <strong>Severe Misspecification</strong> (&plusmn;25% daily capacity
          shocks, &plusmn;0.20 mandi / &plusmn;0.10 daily elasticity noise, &plusmn;15% baseline
          price shocks, &plusmn;12% observation noise), Wardrop UE still delivers{' '}
          <strong>+65.43%</strong> higher daily profit and <strong>&minus;65.42%</strong> lower
          PDI than <code>StatusQuo</code>, while <code>HerdingApp</code> destroys{' '}
          <strong>&minus;23.9%</strong> of <code>StatusQuo</code> income even under zero noise
          (Table 5).
        </p>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 5.</strong> Non-circular Mesa ABM policy comparison (1,000 farmers &times; 30
          days &times; 5 seeds, mean &plusmn; 1&sigma;) from Oracle (0% mismatch) to Severe
          Misspecification.
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Policy</th>
              <th className="num">Oracle PDI</th>
              <th className="num">Oracle Profit (INR/d)</th>
              <th className="num">Mod. Misspec PDI</th>
              <th className="num">Mod. Profit</th>
              <th className="num">Sev. Misspec PDI</th>
              <th className="num">Sev. Profit</th>
            </tr>
          </thead>
          <tbody>
            {MESA_MISSPECIFICATION_ROWS.map((r) => (
              <tr key={r.policy} className={r.highlight ? 'row-highlight' : ''}>
                <td>{r.policy}</td>
                <td className="num">{r.oraclePdi}</td>
                <td className="num">{r.oracleProfit}</td>
                <td className="num">{r.modPdi}</td>
                <td className="num">{r.modProfit}</td>
                <td className="num">{r.sevPdi}</td>
                <td className="num">{r.sevProfit}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-grid-2">
        <PaperFigure
          number="9"
          src="/visuals/09_equilibrium_herding_poa.png"
          alt="Phase 6B closed-loop dispatch, PFW convergence, PoA, and Mesa 6-policy comparison"
          caption="Phase 6B Closed-Loop Coupling & PoA: (A) 68 real episodes, (B) Pairwise FW vs. 2/(k+2) FW, (C) PoA across load rho, and (D) 1,000-farmer Mesa policy comparison."
        />
        <PaperFigure
          number="10"
          src="/visuals/10_misspecification_mesa_trajectories.png"
          alt="5-seed 30-day Mesa trajectories under Oracle vs Severe Misspecification"
          caption="Non-circular 5-seed x 30-day Mesa trajectories (+/-1 sigma): Wardrop UE maintains +65.43% profit and -65.42% PDI over StatusQuo under Severe Misspecification."
        />
      </div>

      {/* 7.3 Phase 6C */}
      <div className="paper-prose paper-column">
        <h3 className="paper-h3">
          7.3 Phase 6C: Formal Theoretical Guarantees (Theorems 1&ndash;3) &amp; Stress Sweeps
        </h3>
        <p>
          Phase 6C established formal proofs (<code>docs/THEOREMS_PHASE_6C.md</code>) and systematic
          parameter sweeps (<code>scripts/benchmark_phase6c.py</code>), while upgrading{' '}
          <code>multi_origin_frank_wolfe.py</code> to Gauss&ndash;Seidel origin-block PFW with
          Auslender&ndash;Fukushima merit-gap tracking&mdash;eliminating a 2-cycle oscillation on the
          3&times;4 corridor (cutting iterations 250 &rarr; <strong>21</strong> and latency 328.79 ms
          &rarr; <strong>20.99 ms</strong> at <code>4.09e-4 INR/t</code> VI gap).
        </p>

        <TheoremBox
          number="1"
          title="Multi-Origin VI Existence, Monotonicity Dichotomy & Spectral Hypomonotonicity"
        >
          <ol style={{ margin: '0.25rem 0 0', paddingLeft: '1.25rem' }}>
            <li>
              <strong>Existence:</strong> For arbitrary <InlineMath math="O, M \ge 1" />,{' '}
              <InlineMath math="\gamma > 0" />, and heterogeneous retention{' '}
              <InlineMath math="m_{oj} \in [0, 1]" />, at least one Wardrop equilibrium{' '}
              <InlineMath math="X^* \in \mathcal{K}" /> solving VI (6) exists.
            </li>
            <li>
              <strong>Uniform-Spoilage Potential:</strong> If <InlineMath math="O=1" /> or{' '}
              <InlineMath math="m_{oj} \equiv m_j" />, <InlineMath math="F(X) = -\nabla \Phi(X)" />{' '}
              is globally monotone and strictly monotone on congested terminals{' '}
              <InlineMath math="\{y_j > C_j\}" />, guaranteeing unique congested prices and linear
              active-set PFW convergence.
            </li>
            <li>
              <strong>Heterogeneous Asymmetry:</strong> When <InlineMath math="m_{oj}" /> varies
              across origins (<InlineMath math="\delta > 0" />
              ), potential symmetry breaks; at any congested terminal <InlineMath math="j" /> with{' '}
              <InlineMath math="\kappa_j = \frac{\gamma}{C_j}P_j(y_j)" /> and{' '}
              <InlineMath math="\mathrm{CV}_j = \sigma(m_{\cdot j})/\bar{m}_j" />, the symmetrized
              Jacobian block <InlineMath math="S_j = \frac{1}{2}(J_j + J_j^\top)" /> satisfies:
            </li>
          </ol>
          <MathBlock math="\lambda_{\min}(S_j) = \frac{O\kappa_j\bar{m}_j}{2}\!\left(1 - \sqrt{1 + \mathrm{CV}_j^2}\right) \approx -\frac{O\kappa_j\bar{m}_j}{4}\mathrm{CV}_j^2 \le 0," />
          confirming <InlineMath math="F" /> is <InlineMath math="\rho" />-hypomonotone with
          modulus <InlineMath math="O(\mathrm{CV}_j^2)" />.
        </TheoremBox>
        <ProofBox>
          Compact convexity of <InlineMath math="\mathcal{K}" /> and continuity of{' '}
          <InlineMath math="P_j" /> at <InlineMath math="y_j = C_j" /> ensure existence by
          Hartman&ndash;Stampacchia. Under heterogeneous spoilage, rank-1 Jacobian blocks{' '}
          <InlineMath math="J_j = \kappa_j \mathbf{m}_{\cdot j}\mathbf{1}_O^\top" /> give{' '}
          <InlineMath math="O-2" /> zero eigenvalues and two nonzero eigenvalues summing to{' '}
          <InlineMath math="O\kappa_j\bar{m}_j" /> with difference{' '}
          <InlineMath math="O\kappa_j\bar{m}_j\sqrt{1+\mathrm{CV}_j^2}" />. Across 30 randomized
          multi-origin VI instances (<InlineMath math="O \le 8, M \le 10" />
          ), Gauss&ndash;Seidel PFW matches this spectral bound within{' '}
          <strong>1.03 &times; 10<sup>&minus;13</sup></strong> (mean VI gap 0.003&ndash;0.261 INR/t
          in 84.8&ndash;122.7 ms).
        </ProofBox>

        <TheoremBox number="2" title="Byzantine Breakdown Point of Two-Pass Spatial Consensus">
          Partition <InlineMath math="\mathcal{V}" /> into honest mandis{' '}
          <InlineMath math="\mathcal{H}" /> (spread <InlineMath math="\Delta_H \le \tau" />) and
          colluding mandis <InlineMath math="\mathcal{C}" /> reporting{' '}
          <InlineMath math="p_c^{\text{spoof}} > (1+\tau)p_{\max}^H" />. Define node{' '}
          <InlineMath math="i" />
          &rsquo;s corrupted neighbor weight fraction{' '}
          <InlineMath math="\alpha_i = \sum_{j \in \mathcal{C}\setminus\{i\}} W_{ij} / \sum_{j \neq i} W_{ij}" />
          . Whenever <InlineMath math="\alpha_i \le 0.50" /> (under left-closed cumulative-weight
          search), Pass 1 isolates <strong>100% of manipulators with 0% false positives</strong>{' '}
          and Pass 2 recovers the exact uncorrupted honest weighted mean{' '}
          <InlineMath math="\bar{p}_i^{(2)}" />. Immediately above <InlineMath math="\alpha_c > 0.50" />
          , Pass-1 medians jump into the spoofed cluster and detection collapses.
        </TheoremBox>
        <ProofBox>
          In ascending price order, all honest neighbors precede all cartel neighbors; at the last
          honest neighbor <InlineMath math="r_H" />, cumulative weight equals{' '}
          <InlineMath math="(1-\alpha_i)W_i^{\text{tot}} \ge 0.5 W_i^{\text{tot}}" /> whenever{' '}
          <InlineMath math="\alpha_i \le 0.5" />, halting <code>np.searchsorted</code> inside{' '}
          <InlineMath math="[p_{\min}^H, p_{\max}^H]" />. Table 6 confirms exact 1.00 TPR / 0.00
          FPR / 0.00% Pass-2 MAPE up to 50% collusion (<InlineMath math="\alpha_c \le 0.4834" />)
          across both controlled and real 20-mandi Maharashtra subgraphs, collapsing sharply at 55%.
        </ProofBox>
      </div>

      <div className="booktabs-wrap">
        <div className="booktabs-caption">
          <strong>Table 6.</strong> Theorem 2 Byzantine cartel collusion sweep (10%&ndash;60%) across
          controlled 20-mandi and real Maharashtra 20-mandi subgraphs from{' '}
          <code>market_spatial_graph_v2.pt</code>.
        </div>
        <table className="booktabs">
          <thead>
            <tr>
              <th>Colluding Mandis</th>
              <th className="num">Ctrl &alpha;_c</th>
              <th className="num">Ctrl TPR / FPR</th>
              <th className="num">Ctrl Cons. MAPE</th>
              <th className="num">Real MH max &alpha;_c</th>
              <th className="num">Real MH TPR / FPR</th>
            </tr>
          </thead>
          <tbody>
            {COLLUSION_SWEEP_ROWS.map((r) => (
              <tr key={r.colluding} className={r.breakdown ? 'row-highlight' : ''}>
                <td>{r.colluding}</td>
                <td className="num">{r.ctrlAlpha}</td>
                <td className="num">{r.ctrlTprFpr}</td>
                <td className="num">{r.ctrlMape}</td>
                <td className="num">{r.mhAlpha}</td>
                <td className="num">{r.mhTprFpr}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="paper-prose paper-column">
        <TheoremBox
          number="3"
          title="Prospect-Theoretic Trust Phase Boundary & Economic Comparative Statics"
        >
          Let daily routing yield relative net-margin gain <InlineMath math="g > 0" /> with
          precision <InlineMath math="q \in (0, 1)" /> and false-alarm loss{' '}
          <InlineMath math="\ell > 0" /> with probability <InlineMath math="1 - q" /> under
          Prospect value <InlineMath math="v(g) = g^{0.88}" />,{' '}
          <InlineMath math="v(-\ell) = -\lambda \ell^{0.88}" />. Define the critical precision
          separatrix:
          <MathBlock math="q^*(\lambda) = \frac{\lambda(\ell/g)^{0.88}}{1 + \lambda(\ell/g)^{0.88}}." />
          Whenever <InlineMath math="q < q^*(\lambda)" />, negative expected Prospect drift drives
          almost-sure convergence to the abandonment floor <InlineMath math="\theta_{\min}" />&mdash;
          <strong>
            even inside the strictly profitable interval{' '}
            <InlineMath math="q \in (\frac{\ell}{g+\ell},\, q^*(\lambda))" />
          </strong>
          . Conversely, <InlineMath math="q > q^*(\lambda)" /> stabilizes high compliance. Across the
          <InlineMath math="(\lambda, q)" /> Mesa sweep (<code>200</code> agents &times;{' '}
          <code>35</code> days &times; <code>3</code> seeds), this boundary achieves{' '}
          <strong>38 / 38 (100%) regime agreement</strong>, while across 36 RBI/NABCONS{' '}
          <InlineMath math="(\gamma, \delta)" /> grid points Wardrop UE dominates{' '}
          <code>StatusQuo</code> (+73.5% to +88.4%) and <code>HerdingApp</code> (+39.5% to +694.2%).
        </TheoremBox>
      </div>

      <InteractivePanel
        kicker="Interactive Theorem 3 Explorer · Prospect Theory Phase Boundary"
        title="Critical Precision Separatrix q*(lambda) & Positive-EV Abandonment Paradox"
        description="Explore the analytical phase boundary from Theorem 3 (calibrated default g = 0.517, l = 0.421). Observe how loss aversion lambda > 1 creates a band where AI routing is monetarily profitable yet abandoned by farmers."
      >
        <div className="paper-control-grid">
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Loss Aversion lambda</span>
              <span className="paper-control-val">{lambdaPT.toFixed(2)}</span>
            </div>
            <input
              type="range"
              aria-label="Loss Aversion lambda"
              min={1.0}
              max={3.0}
              step={0.05}
              value={lambdaPT}
              onChange={(e) => setLambdaPT(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Forecast Precision q</span>
              <span className="paper-control-val">{(precisionQ * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              aria-label="Forecast Precision q"
              min={0.25}
              max={0.85}
              step={0.01}
              value={precisionQ}
              onChange={(e) => setPrecisionQ(Number(e.target.value))}
            />
          </div>
          <div className="paper-control">
            <div className="paper-control-label">
              <span>Gain g / Loss l Ratio</span>
              <span className="paper-control-val">
                {gainG.toFixed(2)} / {lossL.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              aria-label="Normalized Relative Gain g"
              min={0.25}
              max={0.8}
              step={0.02}
              value={gainG}
              onChange={(e) => setGainG(Number(e.target.value))}
            />
            <input
              type="range"
              aria-label="Normalized Relative Loss l"
              min={0.25}
              max={0.8}
              step={0.02}
              value={lossL}
              onChange={(e) => setLossL(Number(e.target.value))}
              style={{ marginTop: '0.35rem' }}
            />
          </div>
        </div>

        <div className="paper-stat-strip">
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Monetary Break-Even</div>
            <div className="paper-stat-value">{(qMoneyBreakEven * 100).toFixed(1)}%</div>
            <div className="paper-stat-sub">E[monetary] = {(expectedMonetary * 100).toFixed(1)}%</div>
          </div>
          <div className="paper-stat-cell">
            <div className="paper-stat-label">Critical Threshold q*(lambda)</div>
            <div className="paper-stat-value" style={{ color: 'var(--accent-cobalt)' }}>
              {(qStar * 100).toFixed(1)}%
            </div>
            <div className="paper-stat-sub">E[PT utility] = {expectedPT.toFixed(3)}</div>
          </div>
          <div className="paper-stat-cell" style={{ gridColumn: 'span 2' }}>
            <div className="paper-stat-label">Behavioral Stability Classification</div>
            <div
              className="paper-stat-value"
              style={{
                fontSize: '0.92rem',
                color:
                  precisionQ < qStar
                    ? expectedMonetary > 0
                      ? 'var(--accent-ochre)'
                      : 'var(--accent-crimson)'
                    : 'var(--accent-forest)',
              }}
            >
              {regimeLabel}
            </div>
          </div>
        </div>

        <div
          style={{
            background: 'var(--paper-tint)',
            padding: '0.65rem 0.75rem',
            borderRadius: '4px',
            border: '1px solid var(--paper-rule)',
          }}
        >
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', maxHeight: '210px', display: 'block' }}>
            {[0.25, 0.5, 0.75, 0.9].map((qv) => (
              <g key={qv}>
                <line
                  x1={pad.left}
                  x2={W - pad.right}
                  y1={yQ(qv)}
                  y2={yQ(qv)}
                  stroke="#e2dfd7"
                  strokeWidth={1}
                />
                <text x={pad.left - 6} y={yQ(qv) + 3} textAnchor="end" fontSize={10} fill="#71717a">
                  {(qv * 100).toFixed(0)}%
                </text>
              </g>
            ))}
            <line
              x1={pad.left}
              x2={W - pad.right}
              y1={yQ(qMoneyBreakEven)}
              y2={yQ(qMoneyBreakEven)}
              stroke="#71717a"
              strokeWidth={1.2}
              strokeDasharray="4 3"
            />
            <path d={boundaryPath} fill="none" stroke="#1e40af" strokeWidth={2.2} />
            <circle
              cx={xLam(lambdaPT)}
              cy={yQ(precisionQ)}
              r={5}
              fill={precisionQ >= qStar ? '#166534' : '#991b1b'}
              stroke="#ffffff"
              strokeWidth={1.5}
            />
            <text x={xLam(lambdaPT) + 8} y={yQ(precisionQ) + 4} fontSize={10} fill="#18181b" fontWeight={600}>
              (&lambda;={lambdaPT.toFixed(2)}, q={(precisionQ * 100).toFixed(0)}%)
            </text>
          </svg>
          <div style={{ fontSize: '0.71rem', color: 'var(--ink-secondary)' }}>
            Blue curve: analytical separatrix <InlineMath math="q^*(\lambda)" /> · Dashed line:
            monetary break-even <InlineMath math="\ell/(g+\ell)" />.
          </div>
        </div>
      </InteractivePanel>

      <div className="paper-grid-2">
        <PaperFigure
          number="11"
          src="/visuals/11_cartel_collusion_breakdown.png"
          alt="Theorem 2 Byzantine cartel breakdown sweep from 10% to 60% collusion"
          caption="Theorem 2 Byzantine collusion sweep (10%–60%): exact 1.00 TPR / 0.00% Pass-2 contamination up to alpha_c <= 0.4834 < 0.50, followed by sharp breakdown past 0.50."
        />
        <PaperFigure
          number="12"
          src="/visuals/12_prospect_rbi_sensitivity_heatmaps.png"
          alt="Theorem 3 Prospect Theory compliance heatmaps and RBI/NABCONS sensitivity surfaces"
          caption="Theorem 3 Sensitivity Surfaces: (A–B) (lambda, q) adherence & PDI heatmaps with q*(lambda) boundary (38/38 exact match); (C–D) (gamma, delta) PoA & Mesa profit dominance."
        />
      </div>

      {/* 7.4 Phase 6D-6E */}
      <div className="paper-prose paper-column">
        <h3 className="paper-h3">
          7.4 Phases 6D&ndash;6E: Automated Artifact Pipeline &amp; Modular LaTeX Manuscript
        </h3>
        <p>
          Phases 6D and 6E unified all empirical JSONs (<code>data/processed/phase6a–6c/</code>),
          primary PDF parameter provenance (<code>docs/PARAMETER_PROVENANCE.md</code>), 300-DPI
          multi-panel visualizers (<code>src/visualization/paper_figures.py</code>), and{' '}
          <code>booktabs</code> LaTeX table generators (<code>src/visualization/latex_tables.py</code>
          ) into a modular 14-file LaTeX manuscript (<code>docs/paper/main.tex</code>, 7 section
          files, 6 table wrappers, 14-entry <code>references.bib</code>). An automated cross-file
          audit verified <strong>45 defined labels</strong>, <strong>0 missing references</strong>,{' '}
          <strong>0 missing citations</strong>, and <strong>0 unescaped syntax errors</strong>.
        </p>
      </div>
    </section>
  );
};
