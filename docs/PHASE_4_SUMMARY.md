# Phase 4: Neuro-Symbolic Explainability Engine

This document summarizes the Phase 4 explainability architecture and offline/online verification behavior.

## 1. Architectural Setup
A **3-tier Neuro-Symbolic Pipeline** extracts mathematical graph/temporal attributions from `ST_GNN`, optionally retrieves external disruption context via Tavily, and synthesizes grounded farmer advisories via Groq (`qwen/qwen3.8-27b`) with deterministic template fallback.

```mermaid
flowchart LR
    A["Trained ST-GNN v2 Model"] --> B["src/explainability/graph_explainer.py<br>(GATv2 Attention & Saliency)"]
    B -->|Mathematical Drivers| C["src/explainability/advisory_generator.py<br>(Groq Qwen3.8-27b / Template Fallback)"]
    B -->|Cluster Targets| D["src/explainability/news_retriever.py<br>(Tavily Search API)"]
    D -->|Verified News Snippets| C
    C --> E["Grounded Farmer Advisory Bulletin"]
```

### Key Components:
- **[src/explainability/graph_explainer.py](../src/explainability/graph_explainer.py):** Calls `ST_GNN.forward_with_attention()` directly (zero forward-pass duplication) to extract `GATv2Conv` attention coefficients ($\alpha_{ij}$) and computes multi-channel input gradient saliency via `torch.autograd.grad` without mutating model parameter `.grad` buffers.
- **[src/explainability/news_retriever.py](../src/explainability/news_retriever.py):** Queries Tavily Search for localized weather/logistics disruptions, returning `[]` cleanly when API credentials or network access are unavailable.
- **[src/explainability/advisory_generator.py](../src/explainability/advisory_generator.py):** Synthesizes grounded 2–3 sentence advisories via Groq `qwen/qwen3.8-27b` (`reasoning_effort="none"`, `max_completion_tokens=250`), stripping prompt-injection markers from external snippets and falling back to a deterministic attribution template offline.
- **[src/explainability/exogenous_gate.py](../src/explainability/exogenous_gate.py):** Applies a **Bayesian log-odds likelihood update** across `[Stable, Crash, Spike]` given supply disruption $S \in [-1, 1]$ and road accessibility $R \in [0, 1]$.

## 2. End-to-End Verification (`scripts/test_explainability.py`)
Evaluated on a real observed 14-day Tomato window for `Pune Apmc | Pune, Maharashtra` from `market_spatial_graph_v2.pt` and `st_gnn_weights_v2.pt`:
- **Target Mandi:** `Pune Apmc | Pune, Maharashtra` (resolved via `resolve_node_index("Pune")`)
- **Offline Attribution & Deterministic Fallback Advisory:**
  > *"Pune Apmc | Pune, Maharashtra shows a Stable outlook (44.2% confidence), driven primarily by spatial price signals from Pune(Khadiki) Apmc | Pune, Maharashtra (peaking at day t-1). Farmers should follow the congestion-aware Wardrop dispatch split rather than concentrating at a single mandi."*
- When `TAVILY_API_KEY` and `GROQ_API_KEY` are configured in an online environment, live Tavily snippets and Groq LPU synthesis automatically enrich this template.
