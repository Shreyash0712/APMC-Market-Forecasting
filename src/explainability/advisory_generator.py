"""
File: src/explainability/advisory_generator.py
Role: Grounded Neuro-Symbolic Synthesizer
Description: Combines mathematical GNN feature/spatial attribution with verified Tavily
news context using Groq's Qwen3.8-27b (with reasoning_effort='none' and
max_completion_tokens) to generate concise farmer advisories, with a deterministic
template fallback when API credentials are unavailable.
Dependencies: groq, python-dotenv, re
"""

import os
import re
from dotenv import load_dotenv
import groq

load_dotenv()


class AdvisoryGenerator:
    def __init__(self, api_key=None, model="qwen/qwen3.8-27b"):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.model = model
        self.client = groq.Groq(api_key=self.api_key, timeout=15.0) if self.api_key else None

    @staticmethod
    def _sanitize_external_text(text: str, max_len: int = 200) -> str:
        """Strips prompt-injection bracket markers and trims cleanly."""
        cleaned = re.sub(r"[\[\]{}]", "", str(text)).replace("\n", " ").strip()
        return f"{cleaned[:max_len]}..." if len(cleaned) > max_len else cleaned

    @staticmethod
    def _fallback_advisory(target: str, pred_class: str, conf: float, top_neighbors, salient_days) -> str:
        nbr_note = (
            f"driven primarily by spatial price signals from {top_neighbors[0]['mandi']}"
            if top_neighbors
            else "reflecting localized market momentum"
        )
        lag_note = f" (peaking at day t{salient_days[0]['day_lag']})" if salient_days else ""
        return (
            f"{target} shows a {pred_class} outlook ({conf:.1f}% confidence), {nbr_note}{lag_note}. "
            "Farmers should follow the congestion-aware Wardrop dispatch split rather than concentrating at a single mandi."
        )

    def generate_advisory(
        self,
        attribution: dict,
        news_snippets=None,
        historical_trend="Historically, harvest peaks in this season trigger a price crash.",
    ) -> str:
        target = attribution.get("target_mandi", "Unknown")
        pred_class = attribution.get("predicted_class", "Stable")
        conf = float(attribution.get("confidence", 0.0)) * 100.0
        top_neighbors = attribution.get("top_influential_neighbors", [])
        salient_days = attribution.get("most_salient_days", [])

        if not self.client:
            return self._fallback_advisory(target, pred_class, conf, top_neighbors, salient_days)

        neighbors_str = ", ".join(
            f"{n['mandi']} (attention: {n['attention_weight']}, "
            f"distance: {n['distance_km']} km)" if n.get("distance_km") is not None
            else f"{n['mandi']} (attention: {n['attention_weight']})"
            for n in top_neighbors
        ) or "No strong spatial neighbor pull"

        salient_days_str = ", ".join(
            f"Day t{d['day_lag']} ({d['saliency_percent']}% influence)" for d in salient_days
        ) or "Gradual uniform momentum"

        news_lines = []
        if news_snippets:
            for item in news_snippets[:2]:
                content = item.get("content", "")
                if content and item.get("title") not in ("No Search Client", "Search Error"):
                    title = self._sanitize_external_text(item.get("title", "Report"), max_len=80)
                    snippet = self._sanitize_external_text(content, max_len=200)
                    news_lines.append(f"- {title}: {snippet}")

        news_str = (
            "\n".join(news_lines)
            if news_lines
            else "No verified external news disruption found. Rely strictly on spatial supply-demand metrics."
        )

        prompt = f"""You are an expert Agricultural Market Analyst advising Indian farmers and mandi traders.
Synthesize the mathematical neural network attribution and external evidence into a grounded advisory.

<telemetry>
Target Mandi: {target}
Forecasted State: {pred_class} (Confidence: {conf:.1f}%)
Historical Baseline Expectation: {historical_trend}
Spatial Influences (GATv2 Attention): {neighbors_str}
Temporal Momentum (Salient Lag Days): {salient_days_str}
</telemetry>

<external_news>
{news_str}
</external_news>

Rules:
1. Never invent government policies, strikes, or floods not present in <external_news>.
2. Explain why the forecast occurs using the neighbor attention or verified disruption context.
3. Limit the response strictly to 2 or 3 concise sentences suitable for SMS/WhatsApp."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise, evidence-grounded agricultural market economist. Be concise and factual.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_completion_tokens=250,
                reasoning_effort="none",
            )
            content = response.choices[0].message.content
            return content.strip() if content else self._fallback_advisory(target, pred_class, conf, top_neighbors, salient_days)
        except Exception as exc:
            print(f"Warning: Groq advisory generation failed ({exc}); using deterministic template.")
            return self._fallback_advisory(target, pred_class, conf, top_neighbors, salient_days)
