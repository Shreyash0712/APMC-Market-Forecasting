/**
 * File: web/src/data/paperData.ts
 * Role: Verified Research Data & Tables for Phases 1–6E
 * Description: Single source of truth for all verified empirical benchmarks,
 * parameter provenance rows, phase progression logs, latency budgets, and
 * academic bibliography entries matching docs/PHASE_*_SUMMARY.md and docs/paper/.
 * Dependencies: None
 */

export interface TocItem {
  id: string;
  num: string;
  label: string;
}

export const PAPER_TOC: TocItem[] = [
  { id: 'abstract', num: '0', label: 'Abstract & Phase Map' },
  { id: 'sec-1-intro', num: '1', label: 'Introduction & Paradox' },
  { id: 'sec-2-phase1', num: '2', label: 'Phase 1: Data & ST-GNN v2' },
  { id: 'sec-3-phase2', num: '3', label: 'Phase 2: Economics & PFW' },
  { id: 'sec-4-phase3', num: '4', label: 'Phase 3: Mesa ABM' },
  { id: 'sec-5-phase4', num: '5', label: 'Phase 4: XAI & Bayes Gate' },
  { id: 'sec-6-phase5', num: '6', label: 'Phase 5: ONNX & Stress' },
  { id: 'sec-7-phase6', num: '7', label: 'Phase 6: Proofs & Rigor' },
  { id: 'sec-7b-phase7', num: '7B', label: 'Phase 7: Live Data & v3' },
  { id: 'sec-8-deploy', num: '8', label: 'Deployment & Limitations' },
  { id: 'references', num: 'Ref', label: 'References' },
];

export interface PhaseMilestone {
  phase: string;
  title: string;
  anchor: string;
  modules: string;
  breakthrough: string;
  keyMetric: string;
}

export const PHASE_CHRONICLE: PhaseMilestone[] = [
  {
    phase: 'Phase 1',
    title: 'Data Engineering, Canonical Graph & ST-GNN v2',
    anchor: 'sec-2-phase1',
    modules: 'db_init/, build_graph.py, apmc_dataset.py, st_gnn.py, train.py',
    breakthrough:
      'Eliminated missing-day 0->0 Crash leakage via IGNORE_INDEX=-100 masking and canonical (state, district, market) disambiguation across 1,054 mandis & 16,805 edges.',
    keyMetric: 'Crash PR-AUC 0.1308 -> 0.2663; Spike 0.4422; 38.06 ms CPU',
  },
  {
    phase: 'Phase 2',
    title: 'Game-Theoretic Wardrop Routing Engine',
    anchor: 'sec-3-phase2',
    modules: 'payoff_functions.py, frank_wolfe.py, router.py, init_tax_db.py',
    breakthrough:
      'Formulated concave Beckmann potential with RBI elasticity (gamma=0.721), NABCONS spoilage (0.1%/hr), diesel haulage, state fees, and Pairwise Frank-Wolfe.',
    keyMetric: '68.45%/31.55% split; INR 1.48/t spread in 4.15 ms',
  },
  {
    phase: 'Phase 3',
    title: 'Mesa 3.5 Agent-Based Simulation & Prospect Theory',
    anchor: 'sec-4-phase3',
    modules: 'src/simulation/agents.py, model.py, metrics.py, run_simulation.py',
    breakthrough:
      'Simulated 1,000 heterogeneous farmers (1-5t/day, 30 days) with Kahneman-Tversky loss aversion (lambda=2.25) comparing herding vs. Wardrop equilibrium.',
    keyMetric: 'PDI 0.7858 -> 0.1611 (-79.50%); Profit -891.63 -> +10,834.55 INR/d',
  },
  {
    phase: 'Phase 4',
    title: 'Neuro-Symbolic Explainability & Bayesian Disruption Gate',
    anchor: 'sec-5-phase4',
    modules: 'graph_explainer.py, exogenous_gate.py, news_retriever.py, advisory_generator.py',
    breakthrough:
      'Paired GATv2 attention + input saliency with Tavily/Groq synthesis (deterministic offline fallback) and log-odds Bayesian override for monsoon floods & strikes.',
    keyMetric: 'Fidelity- 0.0459; Flood Profit +7.83%; Override Crash->Spike 95.7%',
  },
  {
    phase: 'Phase 5',
    title: 'ONNX Portability, Multi-Origin VI & Adversarial Defense',
    anchor: 'sec-6-phase5',
    modules: 'onnx_inference.py, multi_origin_frank_wolfe.py, adversarial_defense.py',
    breakthrough:
      'Compiled zero-loss st_gnn_v2.onnx, coordinated 3x4 Maharashtra dispatch, neutralized +60% Pune cartel bait via two-pass consensus, and mapped D*=110 INR/L bifurcation.',
    keyMetric: '7.2e-7 ONNX parity; Vashi overload 288.2%->137.0%; Cartel -30.3% crash blocked',
  },
  {
    phase: 'Phase 6A',
    title: '10-Model Baselines, Calibration & Spatial Ablations',
    anchor: 'sec-7-phase6',
    modules: 'src/models/calibration.py, baselines.py, benchmark_forecasting_baselines.py',
    breakthrough:
      'Audited trapezoidal vs. tie-safe AP, proved ST-GNN v2 leads Emergent Spikes (0.3165), and fitted Temperature+Bias (T=2.060) cutting Crash ECE by 80.1%.',
    keyMetric: 'Crash ECE 0.2448 -> 0.0487 (-80.1%); Gate override 0.8086 -> 0.9997',
  },
  {
    phase: 'Phase 6B',
    title: 'Closed-Loop Coupling, PoA & Non-Circular Misspecification',
    anchor: 'sec-7-phase6',
    modules: 'src/routing/forecast_coupling.py, benchmark_phase6b.py',
    breakthrough:
      'Coupled calibrated posteriors into PFW across 68 real episodes, benchmarked Social Optimum PoA (1.08-1.32), and decoupled simulator vs. planner under severe shocks.',
    keyMetric: '+13,822.53 INR/t real dispatch; +65.43% profit under Severe Misspecification',
  },
  {
    phase: 'Phase 6C',
    title: 'Theorems 1–3 Proofs, Gauss-Seidel VI & Stress Sweeps',
    anchor: 'sec-7-phase6',
    modules: 'docs/THEOREMS_PHASE_6C.md, benchmark_phase6c.py',
    breakthrough:
      'Upgraded Multi-Origin VI to Gauss-Seidel PFW (eliminating 2-cycle oscillation), proved O(CV^2) hypomonotonicity, 50% Byzantine breakdown, and q*(lambda) boundary.',
    keyMetric: 'VI gap <= 1.03e-13 match; 100% TPR <=50% collusion; 38/38 PT match',
  },
  {
    phase: 'Phase 6D–6E',
    title: 'Primary Literature Provenance & Modular LaTeX Manuscript',
    anchor: 'sec-7-phase6',
    modules: 'PARAMETER_PROVENANCE.md, paper_figures.py, latex_tables.py, docs/paper/',
    breakthrough:
      'Traced every parameter to RBI TOP, NABCONS, Kumar et al., & Motkuri PDFs; generated 300-DPI Figs 08–12, 6 booktabs tables, and 14-file LaTeX manuscript.',
    keyMetric: '45 labels, 0 broken refs, 14 BibTeX citations, 12 publication figures',
  },
];

export const PARAMETER_PROVENANCE_ROWS = [
  {
    param: 'Congestion sensitivity γ',
    value: '0.721',
    category: 'A · Literature',
    source: 'RBI TOP ARDL [2] (Table 6, p. 38)',
    notes: 'Local inverse price flexibility ∂ln P / ∂ln AVU; swept γ ∈ [0.40, 1.20]',
  },
  {
    param: 'Consumer demand elasticity ε_d',
    value: '-0.515 / -0.917',
    category: 'A · Literature',
    source: 'Kumar et al. [1] (Tables 6, 8); Motkuri [4]',
    notes: 'FCDS (-0.515) vs QUAIDS (-0.917) vegetable elasticity reference audit',
  },
  {
    param: 'Transit spoilage δ',
    value: '0.001 / hr',
    category: 'A · Literature',
    source: 'NABCONS [3] (Ann.-II Table 2, p. 9)',
    notes: '3.25% market loss (vs 8.37% farm loss); swept δ ∈ [0.0005, 0.003]/hr',
  },
  {
    param: 'Prospect loss aversion λ, α=β',
    value: '2.25, 0.88',
    category: 'A · Literature',
    source: 'Tversky & Kahneman [5] (p. 311)',
    notes: 'Applied in Mesa decision weighting & EWMA trust; swept λ ∈ [1.0, 3.0]',
  },
  {
    param: 'APMC statutory fee τ',
    value: '1.5% – 8.5%',
    category: 'B · Statutory',
    source: 'State APMC Schedules [2] (pp. 21–26)',
    notes: 'MH 2.0%, GJ 1.5%, MP 3.5%, HR 6.5%, PB 8.5%, Default 3.0%',
  },
  {
    param: 'Loading charge / freight mileage',
    value: 'INR 500, 15 / 4 km/L',
    category: 'A/D · Hybrid',
    source: 'RBI [2] (p. 24: INR 9.02/q) / Ops',
    notes: '15 km/L light pickup default; 4.0 km/L heavy truck diesel sweep [70, 150]',
  },
  {
    param: 'Calibration (T, b)',
    value: '2.060, [0, -1.506, -0.854]',
    category: 'C · Val-Fit',
    source: 'Phase 6A 25-window Validation Split',
    notes: 'Cuts Test Crash ECE by -80.1% (0.2448 -> 0.0487)',
  },
];

export const FORECASTING_BASELINES_ROWS = [
  { model: 'Prior (Train Frequency)', crashAp: '0.1064', spikeAp: '0.2291', macroF1: '0.2662', ece: '0.1110', crashEce: '0.1552', brier: '0.5329', nll: '0.9224', highlight: false },
  { model: 'Persistence (Latest Shift)', crashAp: '0.3623', spikeAp: '0.4377', macroF1: '0.5330', ece: '0.1024', crashEce: '0.1142', brier: '0.5445', nll: '1.1310', highlight: false },
  { model: '7-Day Seasonal Naive', crashAp: '0.3863', spikeAp: '0.4221', macroF1: '0.5380', ece: '0.0301', crashEce: '0.0683', brier: '0.4598', nll: '0.8805', highlight: false },
  { model: 'GBDT (Weighted, Local, 49f)', crashAp: '0.2857', spikeAp: '0.3889', macroF1: '0.4674', ece: '0.0648', crashEce: '0.1379', brier: '0.5641', nll: '0.9392', highlight: false },
  { model: 'GBDT (Weighted, L+S, 104f)', crashAp: '0.1792', spikeAp: '0.3522', macroF1: '0.4356', ece: '0.0915', crashEce: '0.0963', brier: '0.5848', nll: '0.9697', highlight: false },
  { model: 'GBDT (Unweighted, L+S, 104f)', crashAp: '0.1816', spikeAp: '0.3422', macroF1: '0.4224', ece: '0.0961', crashEce: '0.0679', brier: '0.5504', nll: '0.9241', highlight: false },
  { model: 'Causal TCN (No-Graph Ablation)', crashAp: '0.2229', spikeAp: '0.4170', macroF1: '0.4670', ece: '0.0970', crashEce: '0.1818', brier: '0.5658', nll: '0.9323', highlight: false },
  { model: 'GraphSAGE + Causal TCN', crashAp: '0.2433', spikeAp: '0.4114', macroF1: '0.4794', ece: '0.1278', crashEce: '0.1901', brier: '0.5742', nll: '0.9481', highlight: false },
  { model: 'GCN + Causal TCN', crashAp: '0.2444', spikeAp: '0.4343', macroF1: '0.4821', ece: '0.1555', crashEce: '0.1984', brier: '0.5719', nll: '0.9426', highlight: false },
  { model: 'ST_GNN v2 (Raw Uncalibrated)', crashAp: '0.2672', spikeAp: '0.4427', macroF1: '0.4749', ece: '0.1396', crashEce: '0.2448', brier: '0.5841', nll: '0.9694', highlight: true },
  { model: 'ST_GNN v2 (Temp+Bias Calibrated)', crashAp: '0.2686', spikeAp: '0.4391', macroF1: '0.2662', ece: '0.0466', crashEce: '0.0487', brier: '0.4697', nll: '0.8000', highlight: true },
];

export const SPATIAL_ABLATION_ROWS = [
  { tertile: 'Low Coupling (<= 11.34)', targets: '2,091 (250)', crashDelta: '0.2659 -> 0.3060 (+0.0401)', spikeDelta: '0.3642 -> 0.3721 (+0.0079)', tempFid: '+0.0752', nbrFid: '-0.0092' },
  { tertile: 'Medium Coupling (11.34–13.25)', targets: '2,066 (152)', crashDelta: '0.1963 -> 0.2440 (+0.0477)', spikeDelta: '0.5450 -> 0.5612 (+0.0162)', tempFid: '+0.1332', nbrFid: '-0.0055' },
  { tertile: 'High Coupling (> 13.25)', targets: '2,076 (261)', crashDelta: '0.2112 -> 0.2543 (+0.0431)', spikeDelta: '0.3005 -> 0.3428 (+0.0424)', tempFid: '+0.0405', nbrFid: '+0.0182' },
];

export const CLOSED_LOOP_EPISODE_ROWS = [
  { policy: 'Herding (Max SMA)', profit: '-1,053.24', crashExp: '16.18%', spikeCap: '27.94%', pdi: '0.4299', highlight: false },
  { policy: 'Static PFW (Uninformed)', profit: '13,700.13', crashExp: '10.28%', spikeCap: '14.44%', pdi: '0.1718', highlight: false },
  { policy: 'Uncalibrated ST-GNN + PFW', profit: '13,785.23', crashExp: '9.78%', spikeCap: '14.84%', pdi: '0.2015', highlight: false },
  { policy: 'Calibrated ST-GNN + PFW', profit: '13,822.53', crashExp: '10.14%', spikeCap: '14.64%', pdi: '0.1781', highlight: true },
];

export const POA_SWEEP_ROWS = [
  { rho: '0.6 (600 t)', wUe: '11.96M', wSo: '13.00M', poa: '1.0872', gap: '8.02%', pdiPair: '0.3067 / 0.3742' },
  { rho: '0.8 (800 t)', wUe: '11.70M', wSo: '15.50M', poa: '1.3249', gap: '24.52%', pdiPair: '0.1959 / 0.3742' },
  { rho: '1.0 (1,000 t)', wUe: '13.95M', wSo: '17.63M', poa: '1.2645', gap: '20.92%', pdiPair: '0.1843 / 0.3742' },
  { rho: '1.2 (1,200 t)', wUe: '15.64M', wSo: '18.18M', poa: '1.1618', gap: '13.93%', pdiPair: '0.1593 / 0.3472' },
  { rho: '1.5 (1,500 t)', wUe: '14.55M', wSo: '18.04M', poa: '1.2397', gap: '19.34%', pdiPair: '0.0455 / 0.4333' },
  { rho: '1.8 (1,800 t)', wUe: '15.97M', wSo: '17.27M', poa: '1.0816', gap: '7.55%', pdiPair: '0.0299 / 0.5673' },
];

export const MESA_MISSPECIFICATION_ROWS = [
  { policy: 'StatusQuo (100% Local)', oraclePdi: '0.7142 ± 0.0051', oracleProfit: '19,510 ± 621', modPdi: '0.7251 ± 0.0159', modProfit: '19,289 ± 1,105', sevPdi: '0.7377 ± 0.0278', sevProfit: '19,046 ± 1,762', highlight: false },
  { policy: 'HerdingApp (Greedy Chaser)', oraclePdi: '0.3556 ± 0.0058', oracleProfit: '14,846 ± 203', modPdi: '0.3755 ± 0.0369', modProfit: '14,413 ± 2,869', sevPdi: '0.4078 ± 0.0669', sevProfit: '14,242 ± 4,753', highlight: false },
  { policy: 'Baseline (Cobweb Herding)', oraclePdi: '0.5786 ± 0.0040', oracleProfit: '8,912 ± 145', modPdi: '—', modProfit: '—', sevPdi: '—', sevProfit: '—', highlight: false },
  { policy: 'Wardrop UE (Intervention)', oraclePdi: '0.1066 ± 0.0054', oracleProfit: '32,624 ± 119', modPdi: '0.1690 ± 0.0067', modProfit: '32,192 ± 1,861', sevPdi: '0.2551 ± 0.0086', sevProfit: '31,508 ± 2,957', highlight: true },
  { policy: 'SocialOptimum (Centralized)', oraclePdi: '0.3858 ± 0.0023', oracleProfit: '39,759 ± 7', modPdi: '0.3961 ± 0.0191', modProfit: '38,786 ± 1,111', sevPdi: '0.4186 ± 0.0321', sevProfit: '37,615 ± 1,776', highlight: false },
];

export const COLLUSION_SWEEP_ROWS = [
  { colluding: '2 / 20 (10%)', ctrlAlpha: '0.0538', ctrlTprFpr: '1.00 / 0.00', ctrlMape: '0.00%', mhAlpha: '0.0541', mhTprFpr: '1.00 / 0.00', breakdown: false },
  { colluding: '4 / 20 (20%)', ctrlAlpha: '0.1613', ctrlTprFpr: '1.00 / 0.00', ctrlMape: '0.00%', mhAlpha: '0.1636', mhTprFpr: '1.00 / 0.00', breakdown: false },
  { colluding: '6 / 20 (30%)', ctrlAlpha: '0.2684', ctrlTprFpr: '1.00 / 0.00', ctrlMape: '0.00%', mhAlpha: '0.2672', mhTprFpr: '1.00 / 0.00', breakdown: false },
  { colluding: '8 / 20 (40%)', ctrlAlpha: '0.3748', ctrlTprFpr: '1.00 / 0.00', ctrlMape: '0.00%', mhAlpha: '0.3723', mhTprFpr: '1.00 / 0.00', breakdown: false },
  { colluding: '10 / 20 (50%)', ctrlAlpha: '0.4805', ctrlTprFpr: '1.00 / 0.00', ctrlMape: '0.00%', mhAlpha: '0.4834', mhTprFpr: '1.00 / 0.00', breakdown: false },
  { colluding: '11 / 20 (55%)', ctrlAlpha: '0.5332', ctrlTprFpr: '0.00 / 0.00', ctrlMape: '38.24%', mhAlpha: '0.5360', mhTprFpr: '0.00 / 0.00', breakdown: true },
  { colluding: '12 / 20 (60%)', ctrlAlpha: '0.5856', ctrlTprFpr: '0.00 / 0.00', ctrlMape: '41.18%', mhAlpha: '0.5951', mhTprFpr: '0.00 / 0.00', breakdown: true },
];

export const LATENCY_BUDGET_ROWS = [
  { component: 'ST_GNN v2 Forward Pass (PyTorch CPU, 1,054 nodes)', latency: '38.06 – 46.55 ms', notes: 'Within < 50 ms target; B=2 equivariance 1.34e-7' },
  { component: 'ST_GNN v2 Tuned ONNX Runtime CPU (st_gnn_v2.onnx)', latency: '125.77 ms', notes: '10.3x faster than untuned ORT (1,292 ms); 7.2e-7 max B=1 logit delta' },
  { component: 'Single-Origin Pairwise Frank-Wolfe (frank_wolfe.py)', latency: '0.72 – 15.83 ms', notes: '4.15 ms baseline 3-mandi solve; 10 iters (0.0011 INR/t gap) on V=1,200t' },
  { component: 'Multi-Origin Gauss-Seidel PFW VI (3x4 Corridor)', latency: '20.99 ms', notes: '21 sweeps, 4.09e-4 INR/t VI gap (down from 328.79 ms / 250 sweeps)' },
  { component: 'Multi-Origin VI Mean Across 30 Random Instances (O<=8, M<=10)', latency: '84.83 – 122.66 ms', notes: 'All modules inside 150–200 ms end-to-end interactive budget' },
];

export interface BibEntry {
  id: number;
  key: string;
  citation: string;
}

export const PAPER_REFERENCES: BibEntry[] = [
  {
    id: 1,
    key: 'kumar2011estimation',
    citation:
      'Kumar, P., Kumar, A., Parappurathu, S., & Raju, S. S. (2011). Estimation of Demand Elasticity for Food Commodities in India. Agricultural Economics Research Review, 24(Jan–Jun), 1–14.',
  },
  {
    id: 2,
    key: 'roy2024top',
    citation:
      'Roy, R., Gupta, S., Wardhan, H., Sarkar, S., Tewari, S., Bansal, R., Bhatia, S., & Gulati, A. (2024). Vegetables Inflation in India: A Study of Tomato, Onion and Potato (TOP). Reserve Bank of India Working Paper Series, WPS (DEPR): 08/2024, pp. 1–55.',
  },
  {
    id: 3,
    key: 'nabcons2022postharvest',
    citation:
      'NABARD Consultancy Services (NABCONS) & MoFPI (2022). Study to Determine Post-Harvest Losses of Agri Produce in India (Reference Year 2020–22). Summarized in PIB Release ID 2151371.',
  },
  {
    id: 4,
    key: 'motkuri2020vegetable',
    citation:
      'Motkuri, V. (2020). Vegetable Consumption in India: Supply Chain and Prices. Munich Personal RePEc Archive (MPRA), Paper No. 101979, pp. 1–6.',
  },
  {
    id: 5,
    key: 'tversky1992advances',
    citation:
      'Tversky, A., & Kahneman, D. (1992). Advances in Prospect Theory: Cumulative Representation of Uncertainty. Journal of Risk and Uncertainty, 5(4), 297–323.',
  },
  {
    id: 6,
    key: 'lacoste2015global',
    citation:
      'Lacoste-Julien, S., & Jaggi, M. (2015). On the Global Linear Convergence of Frank-Wolfe Optimization Variants. Advances in Neural Information Processing Systems (NeurIPS), 28.',
  },
  {
    id: 7,
    key: 'brody2022gatv2',
    citation:
      'Brody, S., Alon, U., & Yahav, E. (2022). How Attentive are Graph Attention Networks? International Conference on Learning Representations (ICLR).',
  },
  {
    id: 8,
    key: 'perdomo2020performative',
    citation:
      'Perdomo, J., Zrnic, T., Mendler-Dünner, C., & Hardt, M. (2020). Performative Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 7599–7609.',
  },
  {
    id: 9,
    key: 'guo2017calibration',
    citation:
      'Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70, 1321–1330.',
  },
  {
    id: 10,
    key: 'wardrop1952theoretical',
    citation:
      'Wardrop, J. G. (1952). Some Theoretical Aspects of Road Traffic Research. Proceedings of the Institution of Civil Engineers, 1(3), 325–362.',
  },
  {
    id: 11,
    key: 'kipf2017semi',
    citation:
      'Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. International Conference on Learning Representations (ICLR).',
  },
  {
    id: 12,
    key: 'hamilton2017inductive',
    citation:
      'Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. Advances in Neural Information Processing Systems (NeurIPS), 30.',
  },
  {
    id: 13,
    key: 'pope2019explainability',
    citation:
      'Pope, P. E., Kolouri, S., Rostami, M., Martin, C. E., & Hoffmann, H. (2019). Explainability Methods for Graph Convolutional Neural Networks. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).',
  },
  {
    id: 14,
    key: 'kazil2020mesa',
    citation:
      'Kazil, J., Masad, D., & Crooks, A. (2020). Utilizing Python for Agent-Based Modeling: The Mesa Framework. Social, Cultural, and Behavioral Modeling (SBP-BRiMS), LNCS 12268, 308–317.',
  },
];

export interface Phase7V3Row {
  crop: string;
  split: string;
  validN: string;
  crashAp: string;
  naiveCrashAp: string;
  spikeAp: string;
  naiveSpikeAp: string;
  noVolAp: string;
  ece: string;
  naiveEce: string;
  latency: string;
  winCrash: boolean;
}

export const PHASE_7_V3_ROWS: Phase7V3Row[] = [
  {
    crop: 'Tomato',
    split: 'Test A (Full)',
    validN: '99,175',
    crashAp: '0.5446',
    naiveCrashAp: '0.5204',
    spikeAp: '0.5702',
    naiveSpikeAp: '0.5006',
    noVolAp: '0.5382 / 0.5620',
    ece: '0.0058',
    naiveEce: '0.1657',
    latency: '62.27 ms',
    winCrash: true,
  },
  {
    crop: 'Tomato',
    split: 'Test B (Live*)',
    validN: '80,668',
    crashAp: '0.4290',
    naiveCrashAp: '0.4094',
    spikeAp: '0.2701',
    naiveSpikeAp: '0.2570',
    noVolAp: '—',
    ece: '0.0194',
    naiveEce: '0.2597',
    latency: '245.97 ORT',
    winCrash: true,
  },
  {
    crop: 'Onion',
    split: 'Test A (Full)',
    validN: '102,896',
    crashAp: '0.1849',
    naiveCrashAp: '0.1983',
    spikeAp: '0.2930',
    naiveSpikeAp: '0.2395',
    noVolAp: '0.1723 / 0.2930',
    ece: '0.0153',
    naiveEce: '0.3844',
    latency: '28.55 ms',
    winCrash: false,
  },
  {
    crop: 'Onion',
    split: 'Test B (Live*)',
    validN: '75,356',
    crashAp: '0.3283',
    naiveCrashAp: '0.1932',
    spikeAp: '0.4942',
    naiveSpikeAp: '0.4579',
    noVolAp: '—',
    ece: '0.0826',
    naiveEce: '0.3203',
    latency: '110.80 ORT',
    winCrash: true,
  },
  {
    crop: 'Potato',
    split: 'Test A (Full)',
    validN: '100,168',
    crashAp: '0.3535',
    naiveCrashAp: '0.3066',
    spikeAp: '0.1937',
    naiveSpikeAp: '0.1517',
    noVolAp: '0.3540 / 0.1942',
    ece: '0.0118',
    naiveEce: '0.3750',
    latency: '33.76 ms',
    winCrash: true,
  },
  {
    crop: 'Potato',
    split: 'Test B (Live*)',
    validN: '79,715',
    crashAp: '0.1767',
    naiveCrashAp: '0.1672',
    spikeAp: '0.2227',
    naiveSpikeAp: '0.1789',
    noVolAp: '—',
    ece: '0.0102',
    naiveEce: '0.4295',
    latency: '100.21 ORT',
    winCrash: true,
  },
  {
    crop: 'Green Chilli',
    split: 'Test A (Full)',
    validN: '88,911',
    crashAp: '0.4003',
    naiveCrashAp: '0.3311',
    spikeAp: '0.3052',
    naiveSpikeAp: '0.2893',
    noVolAp: '0.3978 / 0.3152',
    ece: '0.0142',
    naiveEce: '0.2956',
    latency: '33.08 ms',
    winCrash: true,
  },
  {
    crop: 'Green Chilli',
    split: 'Test B (Live*)',
    validN: '64,946',
    crashAp: '0.3418',
    naiveCrashAp: '0.3162',
    spikeAp: '0.3268',
    naiveSpikeAp: '0.3099',
    noVolAp: '—',
    ece: '0.0118',
    naiveEce: '0.3038',
    latency: '95.55 ORT',
    winCrash: true,
  },
];

export interface Phase74ACoreRow {
  proof: string;
  scope: string;
  keyResult: string;
  statusNote: string;
}

export const PHASE_7_4A_CORE_ROWS: Phase74ACoreRow[] = [
  {
    proof: '6-Yr Spatial Ablation',
    scope: 'Tomato, 7-ch (s=42)',
    keyResult: 'GATv2 +0.024/+0.076 AP (Test A), +0.040/+0.013 (Test B*)',
    statusNote: 'CausalTCN loses on Test B* Crash (0.3886 vs 0.4094 Naive)',
  },
  {
    proof: '3-Seed Variance',
    scope: 'Seeds {42, 123, 2026}',
    keyResult: 'Test A: 0.5407±0.0145 / 0.5567±0.0157 AP',
    statusNote: 'Test B*: 0.4045±0.0234 / 0.2661±0.0036 (1/3 beat Crash Naive)',
  },
  {
    proof: 'Decomposed XAI',
    scope: '45 nodes, 22 states',
    keyResult: 'Spatial-all Fid+ 0.0225 (18.75× v2), Fid− 0.0412',
    statusNote: '44/45 predicted Stable; single Crash node temp Fid+ +0.2606',
  },
  {
    proof: 'Closed-Loop Routing',
    scope: '4 crops, 7,112 dispatches',
    keyResult: '16/16 wins vs Static PFW (+0.6 to +579.1 INR/t)',
    statusNote: 'Lower Crash exp. 16/16; 41.4–88.9 ms E2E; Uncal edges 15/16',
  },
];

export const PHASE_7_4_ROADMAP_ROWS = [
  {
    step: 'Phase 7.4A (Done)',
    focus: 'Core v3 Validation',
    deliverable:
      'PR alert thresholds, 6-yr Causal-TCN ablation, 3-seed variance, decomposed XAI, and 4-crop closed-loop PFW routing (7,112 dispatches).',
  },
  {
    step: 'Phase 7.4B (Next)',
    focus: 'Serving API (FastAPI)',
    deliverable:
      'Endpoints /v1/mandis, /v1/route, /v1/advisory, /v1/health/freshness using PyTorch Eager CPU (29–62 ms) + deterministic number slots.',
  },
  {
    step: 'Phase 7.4C',
    focus: 'Daily Sync & Live Scoring',
    deliverable:
      'Automated data.gov.in sync (scripts/sync_live_data.py) + prospective 7-day rolling forecast grader (zero-leakage live eval).',
  },
  {
    step: 'Phase 8',
    focus: 'Farmer PWA (22 Languages)',
    deliverable:
      'Separate mobile-first offline PWA with BHASHINI/AI4Bharat voice pipeline (IndicConformer → IndicTrans2 → Indic-TTS), slot-protected prices.',
  },
];
