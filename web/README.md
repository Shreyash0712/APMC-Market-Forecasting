# APMC Spatial Intelligence & Game-Theoretic Routing Web Portal

Interactive React 19 + TypeScript + Vite 8 research walkthrough for the **APMC Market Forecasting & Game-Theoretic Routing** platform.

## Capabilities
- **Client-Side Mathematical Engines (`src/services/`):**
  - `frankWolfeSolver.ts`: Exact Golden-Section single-origin & 1D directional-VI multi-origin Frank-Wolfe Wardrop equilibrium solvers.
  - `mesaSimulationEngine.ts`: Seeded agent-based herding vs. Wardrop + Kahneman-Tversky Prospect Theory (`lambda = 2.25`) simulation.
  - `cartelDetector.ts`: Two-pass outlier-masked Gaussian spatial consensus defense against price spoofing.
  - `bayesianGate.ts`: Log-odds Bayesian belief updater for exogenous weather and freight shocks.
- **KaTeX Mathematical Typography (`src/components/common/MathBlock.tsx`)**
- **Synced 300-DPI Publication Figures (`public/visuals/`)**

## Commands
```bash
pnpm --dir web install
pnpm --dir web dev
pnpm --dir web lint
pnpm --dir web build
```

Or launch from the repository root:
```bash
uv run python scripts/launch_web_portal.py
```
