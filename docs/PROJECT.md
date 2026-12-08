# APMC Market Price Volatility Forecasting & Game-Theoretic Congestion-Aware Routing System

## 1. Executive Summary & Project Background
Agricultural markets in India (APMC mandis) experience acute localized price volatility for perishable horticultural crops (tomatoes, onions, green chillies, potatoes). When harvesting gluts arrive simultaneously, local clearing prices crash below transport costs, causing distress sales and economic losses.

Publishing naive price forecasts or deterministic dispatch advisories creates a reflexive feedback loop: if thousands of farmers divert produce to a higher-priced neighboring market simultaneously, that destination immediately suffers an artificial glut and crashes.

This project resolves that paradox by combining a **Spatio-Temporal Graph Neural Network (ST-GNN)** for 7-day price volatility classification with a **Game-Theoretic Congestion-Aware Routing Engine** based on **Wardrop User Equilibrium** and **Pairwise Frank-Wolfe** optimization.

## 2. Core Economic & Algorithmic Foundations
1. **Performative Prediction & Reflexivity:** Predictions alter the underlying arrival distribution once farmers act on them; the system optimizes for performatively stable equilibrium allocations.
2. **The Herding Dilemma (El Farol Bar Problem / Cobweb Dynamics):** Deterministic "best mandi" advisories guarantee secondary crashes whenever total arriving volume exceeds local demand absorption capacity.
3. **Spatial Arbitrage Realized Payoff:** Profitability depends strictly on net realized revenue after transit perishability decay, diesel-pegged freight haulage, and state-specific statutory APMC deductions.
4. **Spatial Integration & Network Topology:** Mandis form an interconnected spatial graph linked by national and state highway corridors with dynamic price contagion.

## 3. Mathematical Framework & Problem Formulation

### 3.1 Net Spatial Arbitrage Realized Payoff
For a farmer located at origin $k$ dispatching produce to destination mandi $j$, the net realized payoff per tonne $\Pi_{kj}$ is:

$$\Pi_{kj}(V_j) = (1 - \gamma_j) \cdot \max\!\left(0,\, 1 - \delta \cdot \tau_{kj}\right) \cdot P_j(V_j) - \left(\frac{F_0}{q} + \kappa \cdot d_{kj}\right)$$

**Definitions:**
- $P_j(V_j)$: Clearing modal price at destination market $j$ given total arrival volume $V_j$.
- $\delta$: Perishability spoilage rate per hour of road transit (`0.001` / hr = `0.10%/hr`).
- $\tau_{kj} = d_{kj} / v_{\text{truck}}$: Expected road transit duration in hours (`40.0 km/h` baseline).
- $F_0 + \kappa \cdot d_{kj} \cdot q$: Logistics freight cost (`F_0 = 500` INR loading + $\kappa = D_{\text{diesel}} / \text{mileage}$ per km).
- $\gamma_j$: Destination state APMC statutory transaction rate (`2.0%` Maharashtra DB default).

### 3.2 Endogenous Arrival Volume & Inverse Demand Function
Let $a_n \in \{1, \dots, M\}$ denote the discrete routing choice of farmer $n$ with batch volume $q_n$, and $b_j$ denote fixed non-compliant rogue arrivals. Total arrival volume $V_j(t)$ at market $j$ is:

$$V_j(t) = b_j(t) + \sum_{n=1}^{N} q_n \cdot \mathbb{I}(a_n = j)$$

Using a piecewise-exponential congestion inverse demand curve calibrated to RBI tomato elasticity benchmarks ($\gamma = 0.721$):

$$P_j(V_j) = \begin{cases} P_{0,j} & \text{if } V_j \le C_j \\ P_{0,j} \exp\!\left(-\gamma \left(\frac{V_j}{C_j} - 1\right)\right) & \text{if } V_j > C_j \end{cases}$$

### 3.3 Game-Theoretic Resolution: Wardrop User Equilibrium
To prevent secondary market collapse, the routing engine maximizes the analytical concave **Beckmann Potential** $\Phi(v)$ (equivalently minimizing $-\Phi(v)$) over the feasible simplex $\sum_j v_j = V_{\text{compliant}}, v_j \ge 0$:

$$\max_{\mathbf{v} \ge 0} \sum_{j=1}^{M} \left[ (1 - \gamma_j) s_j \int_{0}^{b_j + v_j} P_j(w)\,dw - c_j v_j \right]$$

At optimality, every utilized mandi yields identical net marginal payoff $\Pi_j$, yielding an equilibrium split vector $\mathbf{p} = (p_1, \dots, p_M)$.

## 4. Prior Academic & Empirical Research Review
| Research Area | Key Citations | Primary Finding |
| :--- | :--- | :--- |
| Spatial Integration | Ghosh (2011), Sekhar (2012), Bathla (2014) | Perishable commodities exhibit asymmetric price transmission and high spatial friction. |
| IT & Market Access | Jensen (2007) | Mobile information eliminated price dispersion in Kerala sardine markets. |
| Informational Gains | Fafchamps & Minten (2012) | Purely informational SMS had muted gains due to credit ties and transport bottlenecks. |
| Performative Prediction | Perdomo et al. (2020) | Algorithms must optimize for performatively stable points to handle distribution shifts. |
| Congestion Games | Wardrop (1952), Rosenthal (1973) | Established the mathematical backbone for shared resource allocation and routing. |

## 5. Spatio-Temporal Machine Learning Architecture
- **Graph Representation:** $G = (\mathcal{V}, \mathcal{E}, \mathbf{W})$ over `1,054` canonical `(state, district, market)` nodes and `16,805` top-$k$ pruned highway edges with $W_{ij} = \exp(-d_{ij}^2 / (2\sigma^2))$ ($\sigma = 100\text{ km}$).
- **Network Components (`src/models/st_gnn.py`):** Causal Dilated 1D Temporal Convolutions (`dilations = 1, 2, 4`) + `GATv2Conv(heads=2, add_self_loops=False)`.
- **Target Classification States (`horizon = 7` days vs 14-day observed SMA):** `Crash` ($\le -20\%$), `Spike` ($\ge +20\%$), `Stable` ($-20\%$ to $+20\%$), masking unobserved days with `IGNORE_INDEX = -100`.

## 6. Implemented System Architecture & Engineering Pipeline
- **Storage Tier:** PostgreSQL 15 + TimescaleDB (`market_arrivals` hypertable + `daily_mandi_commodity_agg` continuous aggregate) + PostGIS (`GEOMETRY(Point, 4326)` + GiST index).
- **Inference & Explainability Tier:** PyTorch Geometric / ONNX Runtime (`st_gnn_v2.onnx`), `STGNNExplainer`, `NewsRetriever` (Tavily), `AdvisoryGenerator` (Groq `qwen/qwen3.8-27b` + template fallback), and `BayesianExogenousGate`.
- **Routing Allocator:** Single-origin (`frank_wolfe.py`) & multi-origin (`multi_origin_frank_wolfe.py`) Pairwise Frank-Wolfe solvers in NumPy with `CartelAnomalyDetector`.
- **Interactive Portal:** React 19 + TypeScript 6 + Vite 8 SPA (`web/`) executing client-side solvers and KaTeX formulations.

## 7. Rigorous Evaluation Protocol
- **Precision-Recall AUC:** Evaluates Crash/Spike detection on held-out embargoed valid targets.
- **Agent-Based Simulation (`Mesa 3.5`):** Evaluates 30-day (`1,000` agents) and 25-day compliance/flood (`800` agents) regimes with Kahneman-Tversky Prospect Theory ($\lambda = 2.25$).
- **Price Dispersion Index:** $\text{PDI}(t) = \sigma_{P,t} / \mu_{P,t}$ measuring spatial price convergence.
