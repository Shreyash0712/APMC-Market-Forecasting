# APMC Project Knowledge Chart

This document serves as a high-level map of the complex technologies and theoretical concepts being used in this project. It explains *what* each component is and *where* it fits in our architecture, so you can explore the *why* and *how* in deeper detail on your own.

---

## 1. Technologies & Infrastructure

### TimescaleDB
- **What it is:** A time-series database built as an extension on top of PostgreSQL. It optimizes how data ordered by time is stored and queried.
- **Where we use it:** Our core database (`apmc_timescaledb`). We use it to store the massive historical market arrivals and prices. It allows us to rapidly query 14-day rolling averages (momentum) using its "Continuous Aggregates" feature, which is crucial for our ML model.

### PostGIS
- **What it is:** A spatial database extender for PostgreSQL. It allows the database to understand geometry (points, lines, polygons) and perform geographical calculations.
- **Where we use it:** Also in our core database. When we inserted the market data, PostGIS converted the raw latitude/longitude into a `GEOMETRY` column. This allows us to instantly query things like "find all markets within a 150km radius of Market A."

### uv
- **What it is:** An extremely fast Python package installer and resolver written in Rust. It replaces standard `pip`.
- **Where we use it:** We used it to create our isolated virtual environment (`.venv`) and install massive ML dependencies (like PyTorch) in a fraction of the usual time, keeping our system clean and adhering to our efficiency rules.

### PyTorch Geometric (PyG) & Temporal
- **What it is:** PyG is an extension for PyTorch specifically designed to build Graph Neural Networks. The "Temporal" variant adds layers for graphs that change over time.
- **Where we use it:** This is the engine for our Spatio-Temporal Graph Neural Network (ST-GNN). We will use it to build the actual AI model that forecasts price crashes.

### Mesa (Agent-Based Modeling)
- **What it is:** An open-source Python framework that allows you to create Agent-Based Models (ABMs). It manages the spatial grid, the agents, the scheduler, and data collection.
- **Where we use it:** In `src/simulation/`. We used it to build a synthetic agricultural ecosystem populated by 1,000 autonomous AI farmers to scientifically prove our routing engine works.

### Groq Cloud (LPUs & Qwen3.8-27b)
- **What it is:** Groq Language Processing Units (LPUs) are purpose-built deterministic hardware accelerators for LLMs, delivering extreme inference speeds (500+ tokens/sec). Qwen 3.8 27B is an open-weights dense reasoning model.
- **Where we use it:** In `src/explainability/advisory_generator.py`. It verbalizes the mathematical graph attributions into clear, 2-3 sentence farmer advisories with sub-700ms generation latency.

### Plotly & Sankey Networks
- **What it is:** A high-performance interactive charting library that renders zoomable, hoverable charts and directed flow diagrams in standard web browsers.
- **Where we use it:** In `src/visualization/` and `docs/visuals/`. We use Plotly to render standalone interactive HTML telemetry and multi-origin directed Sankey flow diagrams showing how harvest volumes from Nashik, Sangli, and Satara are dynamically allocated to shared APMC terminals.

### Matplotlib & Seaborn Aesthetics
- **What it is:** The premier scientific visualization library in Python, configured with `seaborn-v0_8-whitegrid` styling and custom typography.
- **Where we use it:** In `src/visualization/` and `scripts/generate_all_visuals.py`. Generates 300-DPI publication-grade static figures (`01_simulation_herding_vs_wardrop.png` to `07_spatial_mandi_network.png`) with atomic file safety routines to prevent Windows/OneDrive locking collisions.

### React 19 & Vite Single-Page Application (SPA)
- **What it is:** A cutting-edge, high-performance web frontend architecture built with React 19, TypeScript, Vite 8, and pnpm. Delivers a unified, responsive single-page scientific research walkthrough with zero layout shift and sub-millisecond client-side recalculation.
- **Where we use it:** In `web/` and `scripts/launch_web_portal.py`. Provides a beautiful, bold scientific web application featuring interactive Frank-Wolfe solvers, Mesa agent simulation explorers, and KaTeX mathematical typography.

### KaTeX Mathematical Typography
- **What it is:** The fastest math typesetting library for the web, developed by Khan Academy. Renders complex LaTeX equations synchronously into semantic HTML and MathML.
- **Where we use it:** In `web/src/components/common/MathBlock.tsx` and all research step sections. Formulates the Spatial Arbitrage Payoff equation, Inverse Demand curve, Gaussian Spatial Adjacency kernel, and Joint Beckmann Congestion integral with zero flicker and crisp typography.

### Client-Side Frank-Wolfe & Mesa ABM Engines
- **What it is:** Fully browser-native TypeScript implementations of the Multi-Origin Frank-Wolfe Wardrop equilibrium solver and Mesa macroeconomic agent simulation model.
- **Where we use it:** In `web/src/services/frankWolfeSolver.ts` and `web/src/services/mesaSimulationEngine.ts`. Enables users to adjust harvest sliders and agent parameters in real time with instant sub-millisecond recomputation without backend API roundtrips.

### Oxlint & Rolldown/Vite 8
- **What it is:** Ultra-fast Rust-based JavaScript/TypeScript linter and bundler tooling designed for sub-100ms static analysis and modern module bundling.
- **Where we use it:** In `web/package.json`. Executes instant linting across all React TypeScript components and mathematical engine modules (`pnpm --dir web lint`).

---

## 2. Mathematical & ML Concepts

### Haversine Geodesic Math
- **What it is:** A formula used to calculate the great-circle distance between two points on a sphere given their longitudes and latitudes.
- **Where we use it:** In `scripts/build_graph.py`. The Earth is not flat, so simple Euclidean math (a² + b² = c²) is inaccurate over long distances. We use the Haversine formula to calculate the exact physical distance in kilometers between every single APMC market in India.

### Gaussian Kernel Adjacency Matrix ($W_{ij}$)
- **What it is:** A mathematical function that converts physical distance into a measure of "influence" or "similarity," ranging from 0 to 1. It decays exponentially.
- **Where we use it:** In `scripts/build_graph.py`. If two markets are 10km apart, their prices strongly influence each other (weight ~0.99). If they are 500km apart, they have almost zero influence (weight ~0.00). This matrix ($W_{ij}$) tells our Neural Network exactly how the markets are connected physically.

### Graph Attention Network (GATv2Conv)
- **What it is:** A specific type of neural network layer that allows a node (a market) to dynamically weigh the importance of its neighbors' features.
- **Where we use it:** This will be the spatial layer of our ST-GNN. If Market A is crashing, GATv2 allows Market B to "pay attention" to Market A's panic, ignoring other stable neighbors.

### Temporal Convolutional Network (TCN)
- **What it is:** A neural network architecture that uses 1D convolutions (looking back in time) to capture sequence patterns without suffering from the vanishing gradient problems of older models like LSTMs.
- **Where we use it:** This will be the temporal layer of our ST-GNN. It looks at the past 14 days of prices for a market to detect seasonal arrival cycles and momentum before a crash.

### Precision-Recall Area Under Curve (PR-AUC)
- **What it is:** A metric used to evaluate a model's performance when the classes are heavily imbalanced (i.e., normal days are common, market crashes are rare).
- **Where we use it:** In `src/models/trainer.py`. We explicitly avoid standard ROC-AUC because it can give overly optimistic scores when true negatives (normal days) dominate. PR-AUC focuses strictly on how well we detect the rare, catastrophic crashes.

### Class-Weighted Cross-Entropy Loss
- **What it is:** A modification to the standard loss function that penalizes the AI more heavily for making specific mistakes.
- **Where we use it:** In `scripts/train.py`. We assign a weight of 3.0 to the "Crash" class. If the AI misses a crash (false negative), it receives a massive error penalty, forcing it to learn early momentum indicators.

### ONNX Runtime
- **What it is:** Open Neural Network Exchange (ONNX) is an open format to represent deep learning models. The ONNX Runtime executes these models in highly optimized C++.
- **Where we use it:** In `scripts/export_to_onnx.py` and `src/models/onnx_inference.py`. We exported the ST-GNN into ONNX format and proved mathematical zero-loss accuracy ($1.91 \times 10^{-6}$ max logit discrepancy and 0% prediction mismatch across all 1,058 nodes).

### Multi-Origin Beckmann Network Flow (OD Matrix Game Theory)
- **What it is:** A mathematical formulation extending Wardrop User Equilibrium from a single origin to a network of multiple origin production belts dispatching to shared regional destination terminals. It minimizes the joint Beckmann integral over a product of simplices.
- **Where we use it:** In `src/routing/multi_origin_frank_wolfe.py` and `src/routing/multi_origin_router.py`. It eliminates cross-village traffic jams (where multiple districts independently dump harvest onto the same APMC at 4:00 AM), dropping regional price volatility by 77.47% (PDI: 0.3628 -> 0.0817).

### Frank-Wolfe Algorithm (Convex Optimization)
- **What it is:** An iterative optimization algorithm that solves complex geometry problems without requiring computationally expensive "projections" back into the feasible space. It relies on a Linear Minimization Oracle.
- **Where we use it:** In `src/routing/frank_wolfe.py`. It is the engine that calculates the Wardrop Equilibrium probability split in under 15 milliseconds.

### Anticipatory Capacity Buffering (Rogue Herder Immunization)
- **What it is:** A game-theoretic technique where the router anticipates human non-compliance ($\theta < 1.0$), calculating the rogue volume $(1-\theta)V$ and pre-deducting it from the target market's available capacity before computing the equilibrium for compliant actors.
- **Where we use it:** In `src/routing/router.py`. It immunizes the market against uncoordinated free-riders dumping produce into high-price markets.

### Real-Time Disruption Impedance Scaling
- **What it is:** Scaling physical network geodesic distances by the inverse of corridor accessibility ($d_{\text{eff}} = d / R_{\text{access}}$) when verified weather or transport shocks occur.
- **Where we use it:** In `src/routing/router.py`. It automatically reroutes compliant trucks away from flooded or blocked highways, preserving farmer profits by +53.67%.

### Price Dispersion Index (Coefficient of Variation)
- **What it is:** A statistical measure of how spread out data is relative to its mean ($CV = \sigma / \mu$). 
- **Where we use it:** In `src/simulation/metrics.py`. We use it to measure macroeconomic stability. A high index means prices are volatile (some markets crashed, some skyrocketed). A low index means perfect spatial market integration.

### GATv2 Attention Attribution
- **What it is:** Extracting the dynamic attention weights $\alpha_{ij}$ computed by the Graph Attention Network during the forward pass to measure which neighbor nodes had the strongest message-passing influence.
- **Where we use it:** In `src/explainability/graph_explainer.py`. It tells us which surrounding mandis drove price contagion or price stability for the target market.

### Temporal Gradient Saliency
- **What it is:** Computing the partial derivative of the model's output score with respect to its temporal inputs ($\left|\frac{\partial \hat{y}}{\partial X}\right|$).
- **Where we use it:** In `src/explainability/graph_explainer.py`. It pinpoints which specific days in the 14-day historical rolling window triggered the forecast.

### Bayesian Residual Disruption Gate
- **What it is:** A Bayesian belief-updating mechanism that dynamically modulates the ST-GNN's prior forecast probabilities $\mathbf{p} = [p_{\text{stable}}, p_{\text{crash}}, p_{\text{spike}}]$ when verified real-world supply disruption signals ($S_{\text{disruption}} \in [-1, 1]$) and highway accessibility ($R_{\text{access}} \in [0, 1]$) are detected.
- **Where we use it:** In `src/explainability/exogenous_gate.py` and `scripts/test_exogenous_override.py`. It overrules false crash warnings during catastrophic supply-destroying weather shocks (such as the real July 2023 tomato floods case), shifting beliefs from Crash to Spike.

### Sankey Mass-Conservation Flow Networks
- **What it is:** A directed network visualization where flow width is directly proportional to quantity, enforcing strict nodal mass balance $\sum_{j} X_{ij} = V_i$.
- **Where we use it:** In `src/visualization/multi_origin_visualizer.py` and `docs/visuals/04_multi_origin_dispatch_equilibrium.html`. Demonstrates how origin harvests from Nashik, Sangli, and Satara are decomposed into destination mandis to balance terminal capacity.

### Economic Phase Transition & Bifurcation Curves
- **What it is:** A mathematical diagram illustrating qualitative regime changes in equilibrium allocations as an external parameter (e.g., diesel fuel tariff) passes a critical threshold $D^*$.
- **Where we use it:** In `src/visualization/stress_test_visualizer.py` and `docs/visuals/06_diesel_bifurcation_phase_transition.png`. Visualizes the sudden termination of long-haul metropolitan arbitrage at INR 110/L diesel.

### Spatial Highway Graph & Attention Topology Mapping
- **What it is:** Geodesic 2D network cartography embedding spatial coordinates, road corridor physical distances, nodal absorption limits, and dynamic GATv2 spatial attention weights ($\alpha_{ij}$).
- **Where we use it:** In `src/visualization/spatial_network_visualizer.py` and `docs/visuals/07_spatial_mandi_network.png`. Maps Maharashtra APMC hubs, illustrating how price shocks propagate across interstate highway corridors.

---

## 3. Economic Theories

### Neuro-Symbolic AI
- **What it is:** The fusion of deep neural networks (sub-symbolic pattern recognition) with symbolic reasoning and language models to produce explainable, grounded intelligence.
- **Where we use it:** Our entire Phase 4 explainability tier. The ST-GNN extracts non-linear numerical features, while the LLM verbalizes the causal drivers without hallucination.

### Wardrop User Equilibrium
- **What it is:** A principle from traffic/congestion game theory stating that in an equilibrium state, no individual can achieve a lower cost (or higher payout) by unilaterally changing their route. 
- **Where we use it:** In our final Routing Engine. Instead of telling all farmers to go to the single "best" market (which would cause a massive traffic jam and price crash there), the engine calculates an equilibrium spread so that every recommended market offers exactly the same net payout after travel costs.

### Performative Prediction
- **What it is:** A scenario where the act of making a prediction publicly changes the behavior of the agents, thereby altering the outcome and invalidating the prediction.
- **Where we use it:** This is the core problem we are solving. If we just predict "Tomato prices will spike in Pune," thousands of farmers will drive to Pune, causing prices to crash. Our entire architecture is designed to achieve *performative stability*—making a prediction that remains true even after farmers act on it.

### Prospect Theory (Loss Aversion)
- **What it is:** A behavioral economics theory (Kahneman & Tversky) stating that humans feel the pain of a loss (e.g., losing money) roughly twice as intensely as the joy of an equivalent gain. They are inherently risk-averse.
- **Where we use it:** In `src/simulation/agents.py`. We injected this psychological bias into our synthetic farmers to ensure our simulation accurately reflects irrational human behavior, rather than perfectly rational robotic behavior.

### Inverse Demand Function (Price Elasticity)
- **What it is:** A mathematical relationship mapping the quantity of a good supplied to the price consumers are willing to pay. 
- **Where we use it:** In `src/routing/payoff_functions.py`. We used the exact elasticity coefficient for Indian Tomatoes ($-0.721$) sourced from the Reserve Bank of India to simulate how fast the price crashes when a market exceeds its capacity.

### Spatial Consensus Anomaly Detection (Cartel Spoofing Defense)
- **What it is:** A graph-theoretic defense algorithm that evaluates candidate APMC prices against a spatially-weighted Gaussian neighbor consensus ($\hat{P}_i = \sum_{j \in \mathcal{N}(i)} \frac{W_{ij}}{\sum_k W_{ik}} P_j$). If a mandi reports an artificial price pump exceeding +35% above its geographic neighbors, it is flagged as an unscrupulous cartel baiting trap and sanitized to safe bounds.
- **Where we use it:** In `src/routing/adversarial_defense.py` and `src/routing/router.py`. Neutralizes fake price spikes advertised by predatory traders, preventing catastrophic -30.3% post-arrival supply glut crashes.

### Diesel Fuel Price Elasticity & Arbitrage Tipping Point ($D^*$)
- **What it is:** A parametric sensitivity and bifurcation analysis evaluating how macroeconomic fuel inflation ($c(d) = \text{base} + (\text{diesel}/\text{mileage}) \cdot d$) interacts with perishable market elasticity. Pinpoints the critical diesel price threshold $D^*$ where long-haul arbitrage to distant metropolitan terminals ceases to be profitable, causing an abrupt bifurcation into local market lock-in.
- **Where we use it:** In `scripts/test_adversarial_and_diesel_stress.py` and `src/routing/router.py`. Quantified that under standard harvest (400t), $D^* = \text{INR } 110/\text{L}$ terminates long-haul arbitrage completely (100% local allocation), whereas under harvest surges (600t), capacity spillover dynamics preserve a residual ~12% distant flow to shield local mandis from localized price crashes.

### Price Dispersion Index (PDI) & Spatial Market Integration
- **What it is:** A macroeconomic metric defined as the spatial Coefficient of Variation ($\text{CV} = \sigma / \mu$) of commodity prices across interconnected regional mandis. Under uncoordinated El Farol herding, localized supply gluts drive PDI to extreme highs ($0.74 - 0.78$), whereas Wardrop equilibrium routing dampens regional price oscillation, collapsing PDI to $0.08 - 0.29$ (a 60% to 77.5% volatility reduction).
- **Where we use it:** In `src/simulation/metrics.py`, `scripts/test_trust_simulation.py`, `scripts/test_multi_origin_routing.py`, and `web/src/services/mesaSimulationEngine.ts`. Used as the primary quantitative objective proving macroeconomic supply chain stabilization.


